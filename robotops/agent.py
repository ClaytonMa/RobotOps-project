"""The RobotOps troubleshooting agent (Claude + tool calling + structured output).

Phase 1 — investigation: Claude calls the tools in ``tools.py`` (anomaly list,
signal statistics, sibling comparisons, event log, documentation search) in a
loop until it has enough evidence.

Phase 2 — report: one more request constrained by ``REPORT_JSON_SCHEMA``
(structured outputs), so the final report always parses into
``DiagnosticReport``.

A manual loop is used rather than the SDK tool runner so that every thinking
summary, tool call and tool result can be streamed to the web UI as a trace.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import anthropic

from .anomaly import detect_anomalies
from .rag import DocIndex
from .schemas import REPORT_JSON_SCHEMA, DiagnosticReport
from .telemetry import TelemetryLog
from .tools import TOOL_DEFINITIONS, ToolBox

MODEL = os.environ.get("ROBOTOPS_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("ROBOTOPS_EFFORT", "high")
MAX_TURNS = int(os.environ.get("ROBOTOPS_MAX_TURNS", "16"))
FALLBACK_BETA = "server-side-fallback-2026-07-01"
ENABLE_VAR = "ROBOTOPS_ENABLE_CLAUDE"


def claude_enabled() -> bool:
    """Billable Claude API calls are OFF unless this env var is exactly "1"."""
    return os.environ.get(ENABLE_VAR) == "1"


CLAUDE_DISABLED = (
    f"Claude agent mode is disabled, so no billable API calls are made. To enable it, set {ENABLE_VAR}=1 "
    "and provide Claude credentials. Offline mode is free."
)

SYSTEM_PROMPT = """You are RobotOps AI, a senior robotics field engineer diagnosing failures from robot test logs.

You have tools that run real analysis code over the uploaded telemetry log and search the robot's service \
documentation. Investigate like an engineer, then stop when the evidence is sufficient.

How to investigate:
- Start with get_log_overview and list_anomalies. The anomaly list comes from deterministic detectors; treat it \
as leads, not conclusions.
- Reconstruct the timeline: what deviated first, and which protections tripped afterwards. Error codes show where \
a protection tripped, not necessarily the root cause.
- Quantify: pull signal statistics for the suspect signals and compare against the configured limits and against \
the sibling joint on the other leg (compare_components). A fault on one joint versus all joints at once points \
to very different causes.
- Search the documentation for the specific symptoms and codes you found, and use it to rank causes and pick \
inspection steps. Use the manual's numbers and procedures rather than general knowledge where they differ.
- Check alternative explanations against the data and note the ones the data rules out.

Rules:
- Every number you state must come from a tool result. Do not invent thresholds, readings or procedures.
- Keep the investigation focused: usually 5-12 tool calls are enough. Call independent tools in parallel.
- When you are done investigating, reply with a short plain-text summary of your conclusion (no tool call)."""

REPORT_REQUEST = """Write the final diagnostic report now as JSON matching the required schema.

- status: "critical" if a protection stopped the robot or a critical limit was crossed, "warning" for \
abnormal-but-running, "ok" if nothing is wrong.
- evidence: specific, quantified observations with their source (signal and time, event code, or doc chunk id).
- potential_causes: ranked most likely first, each with a rationale tied to the evidence.
- recommended_checks: concrete actions from the documentation, ordered by priority.
- references: the doc chunk ids (e.g. "thermal_management#common-causes-of-overheating") you relied on.
- If the log shows no fault, say so plainly with an empty potential_causes list."""


NO_CREDENTIALS = (
    "No Claude credentials found. Sign in with `ant auth login` (or set ANTHROPIC_API_KEY), "
    "then retry, or use offline mode."
)


class AgentError(RuntimeError):
    pass


@dataclass
class AgentResult:
    report: DiagnosticReport
    trace: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    model: str = MODEL
    tool_calls: int = 0
    seconds: float = 0.0


EventSink = Callable[[dict], None]


def _initial_message(log: TelemetryLog, notes: str | None) -> str:
    msg = (
        f"A test run of the robot failed or behaved unexpectedly. The log file '{log.name}' has been loaded "
        f"({log.overview()['sample_count']} samples, {len(log.events)} events). Investigate it and determine "
        "what went wrong, why, and what the team should check before repeating the test."
    )
    if notes:
        msg += f"\n\nOperator notes from the test (unverified):\n<operator_notes>\n{notes.strip()}\n</operator_notes>"
    return msg


class RobotOpsAgent:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        index: DocIndex | None = None,
        model: str = MODEL,
        effort: str = EFFORT,
        max_turns: int = MAX_TURNS,
        use_fallbacks: bool = True,
    ):
        if client is None:
            # Hard lock: never construct a real (billable) client unless explicitly enabled.
            if not claude_enabled():
                raise AgentError(CLAUDE_DISABLED)
            client = anthropic.Anthropic()
        self.client = client
        self.index = index or DocIndex.from_dir()
        self.model = model
        self.effort = effort
        self.max_turns = max_turns
        self.use_fallbacks = use_fallbacks

    # ----------------------------------------------------------------- API
    def _create(self, messages: list, **extra):
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            thinking={"type": "adaptive", "display": "summarized"},
            cache_control={"type": "ephemeral"},
            messages=messages,
        )
        kwargs.update(extra)
        if self.use_fallbacks:
            # If the model declines on policy grounds, the API re-runs the request on
            # Anthropic's recommended fallback model inside the same call.
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        try:
            return self.client.beta.messages.create(**kwargs)
        except TypeError as e:
            if "authentication" in str(e).lower():
                raise AgentError(NO_CREDENTIALS) from None
            raise

    # ----------------------------------------------------------------- run
    def diagnose(self, log: TelemetryLog, notes: str | None = None, on_event: EventSink | None = None) -> AgentResult:
        started = time.time()
        trace: list[dict] = []
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

        def emit(ev: dict) -> None:
            ev = {"t": round(time.time() - started, 2), **ev}
            trace.append(ev)
            if on_event:
                on_event(ev)

        def account(resp) -> None:
            u = resp.usage
            for k in usage:
                usage[k] += getattr(u, k, 0) or 0

        def check_stop(resp) -> None:
            if resp.stop_reason == "refusal":
                details = getattr(resp, "stop_details", None)
                raise AgentError(f"The model declined this request ({getattr(details, 'category', None) or 'refusal'}).")

        def emit_blocks(resp) -> None:
            for b in resp.content:
                if b.type == "thinking" and getattr(b, "thinking", ""):
                    emit({"type": "thinking", "text": b.thinking})
                elif b.type == "text" and b.text.strip():
                    emit({"type": "text", "text": b.text})
                elif b.type == "fallback":
                    emit({"type": "info", "text": f"Request continued on fallback model {resp.model}."})

        toolbox = ToolBox(log, self.index, detect_anomalies(log))
        messages: list = [{"role": "user", "content": _initial_message(log, notes)}]
        emit({"type": "status", "text": f"Investigating with {self.model} (effort: {self.effort})"})
        tool_calls = 0

        for _turn in range(self.max_turns):
            resp = self._create(messages, output_config={"effort": self.effort})
            account(resp)
            check_stop(resp)
            emit_blocks(resp)
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason == "pause_turn":
                continue
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if resp.stop_reason == "max_tokens":
                raise AgentError("Model output hit max_tokens during the investigation.")
            if resp.stop_reason != "tool_use" or not tool_uses:
                break

            results = []
            for tu in tool_uses:
                tool_calls += 1
                emit({"type": "tool_call", "id": tu.id, "name": tu.name, "input": tu.input})
                text, is_error = toolbox.run(tu.name, tu.input)
                emit({"type": "tool_result", "id": tu.id, "name": tu.name, "is_error": is_error,
                      "preview": text[:600] + (" ..." if len(text) > 600 else "")})
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": text, "is_error": is_error})
            # all results for one assistant turn go back in a single user message
            messages.append({"role": "user", "content": results})
        else:
            emit({"type": "status", "text": f"Reached the {self.max_turns}-turn limit; writing report from evidence so far."})
            if messages[-1]["role"] == "assistant":
                # can't leave unanswered tool_use blocks behind
                pending = [b for b in messages[-1]["content"] if b.type == "tool_use"]
                if pending:
                    messages.append({"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": b.id, "content": "Turn limit reached; not executed.",
                         "is_error": True} for b in pending]})

        # ---- phase 2: structured report
        emit({"type": "status", "text": "Writing structured diagnostic report"})
        messages.append({"role": "user", "content": REPORT_REQUEST})
        resp = self._create(
            messages,
            tool_choice={"type": "none"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": REPORT_JSON_SCHEMA}},
        )
        account(resp)
        check_stop(resp)
        if resp.stop_reason == "max_tokens":
            raise AgentError("Report generation hit max_tokens.")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if not text:
            raise AgentError("Model returned no report text.")
        try:
            report = DiagnosticReport.model_validate_json(text)
        except ValueError as e:
            raise AgentError(f"Report did not match the schema: {e}") from e

        result = AgentResult(
            report=report, trace=trace, usage=usage, model=resp.model, tool_calls=tool_calls,
            seconds=round(time.time() - started, 1),
        )
        emit({"type": "report", "report": json.loads(report.model_dump_json())})
        return result
