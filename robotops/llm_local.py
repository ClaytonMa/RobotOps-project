"""Local-LLM agent: the same tool-calling investigation + structured report as
agent.py, run against a model served by Ollama on this machine.

Free to run: no API account, no network calls beyond localhost. To keep that
guarantee, this module refuses (1) any Ollama host that isn't the local
machine and (2) Ollama "cloud" models, which are proxied to a paid service.

Small local models are less reliable agents than frontier models, so this loop
adds scaffolding the Claude loop doesn't need:
- the log overview and top anomalies are put in the first message, so even a
  weak tool-caller starts from the evidence;
- tool calls written as plain-text JSON are recovered;
- the report is constrained by Ollama's JSON-schema structured output, then
  validated with Pydantic and repaired once if invalid;
- references are filtered to chunk ids that actually exist.
"""

from __future__ import annotations

import json
import os
import re
import time
from urllib.parse import urlparse

import httpx

from .agent import AgentError, AgentResult, EventSink
from .anomaly import detect_anomalies
from .rag import DocIndex
from .schemas import REPORT_JSON_SCHEMA, DiagnosticReport
from .telemetry import TelemetryLog
from .tools import TOOL_DEFINITIONS, ToolBox

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
LOCAL_MODEL = os.environ.get("ROBOTOPS_LOCAL_MODEL", "qwen3:4b-instruct")
LOCAL_MAX_TURNS = int(os.environ.get("ROBOTOPS_LOCAL_MAX_TURNS", "8"))
NUM_CTX = int(os.environ.get("ROBOTOPS_LOCAL_NUM_CTX", "16384"))
# Reasoning ("thinking") mode for models that support it (qwen3, deepseek-r1, ...). Off by default: on a CPU it
# multiplies run time. Set ROBOTOPS_LOCAL_THINK=1 to trade speed for better reasoning.
LOCAL_THINK = os.environ.get("ROBOTOPS_LOCAL_THINK", "0") == "1"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}

SYSTEM_PROMPT = """You are RobotOps AI, a robotics field engineer diagnosing a failed robot test from its log.

You have tools that run real analysis code on the log and search the robot's service manual.

Process:
1. Read the overview and detected anomalies you are given. Find what deviated FIRST; later error codes are often \
protections tripping, not the root cause.
2. Use get_signal_stats and compare_components to quantify the suspect signals, comparing a joint with its \
sibling on the other leg (left_knee vs right_knee, etc.). One joint abnormal = local fault; all joints at once = \
system-wide cause such as power.
3. Use search_docs with specific terms (error codes, symptoms) to find causes and inspection steps in the manual.
4. When you have enough evidence (usually 3-6 tool calls), stop calling tools and write a short conclusion.

Every number you state must come from a tool result or the anomaly list. Do not invent values or procedures."""

REPORT_REQUEST = """Now write the final diagnostic report as JSON in the required schema.
- status: "critical" if the robot was stopped or a critical limit was crossed, "warning" if abnormal but running, \
"ok" if no fault.
- detected_issue: one line naming the component and the problem.
- evidence: specific numbers with their source (signal + time, error code, or doc chunk id).
- potential_causes: most likely first, each with a rationale tied to the evidence.
- recommended_checks: concrete actions from the manual.
- references: doc chunk ids returned by search_docs (format "doc#section").
- Base causes and checks on the manual sections you retrieved, not on general knowledge."""


def assert_local(host: str, model: str) -> None:
    """Refuse anything that could leave this machine or incur charges."""
    hostname = (urlparse(host if "://" in host else f"http://{host}").hostname or "").lower()
    if hostname not in _LOCAL_HOSTS:
        raise AgentError(f"Refusing non-local LLM host '{host}': only this machine's Ollama is allowed (no billing).")
    if "cloud" in model.lower():
        raise AgentError(f"Refusing Ollama cloud model '{model}': cloud models run on a paid remote service.")


def _ollama_tools() -> list[dict]:
    def simplify(schema):
        if isinstance(schema, dict):
            out = {}
            for k, v in schema.items():
                if k == "type" and isinstance(v, list):  # ["number","null"] -> "number" for small-model templates
                    v = next((t for t in v if t != "null"), "string")
                out[k] = simplify(v)
            return out
        if isinstance(schema, list):
            return [simplify(x) for x in schema]
        return schema

    return [
        {"type": "function",
         "function": {"name": t["name"], "description": t["description"], "parameters": simplify(t["input_schema"])}}
        for t in TOOL_DEFINITIONS
    ]


_TOOL_NAMES = {t["name"] for t in TOOL_DEFINITIONS}


def _recover_text_tool_calls(text: str) -> list[dict]:
    """Small models sometimes write a tool call as JSON text instead of using the tool-call channel."""
    calls = []
    for m in re.finditer(r"\{.*?\}(?=\s*(?:\{|$|\n))", text, re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        name = obj.get("name") or obj.get("function")
        args = obj.get("arguments", obj.get("parameters", {}))
        if name in _TOOL_NAMES and isinstance(args, dict):
            calls.append({"function": {"name": name, "arguments": args}})
    return calls


def ollama_status(host: str = OLLAMA_HOST, model: str = LOCAL_MODEL) -> dict:
    """Is the local model ready? Never raises."""
    try:
        assert_local(host, model)
        r = httpx.get(f"{host}/api/tags", timeout=2.0)
        names = [m["name"] for m in r.json().get("models", [])]
        have = any(n == model or n.split(":")[0] == model.split(":")[0] and ":" not in model for n in names)
        return {"available": have, "model": model, "installed": names,
                "reason": None if have else f"Model '{model}' is not pulled. Run: ollama pull {model}"}
    except AgentError as e:
        return {"available": False, "model": model, "installed": [], "reason": str(e)}
    except (httpx.HTTPError, ValueError):
        return {"available": False, "model": model, "installed": [],
                "reason": "Ollama is not running. Start the Ollama app, then retry."}


class LocalLLMAgent:
    def __init__(self, index: DocIndex | None = None, model: str = LOCAL_MODEL, host: str = OLLAMA_HOST,
                 max_turns: int = LOCAL_MAX_TURNS, http: httpx.Client | None = None):
        assert_local(host, model)
        self.index = index or DocIndex.from_dir()
        self.model, self.host, self.max_turns = model, host.rstrip("/"), max_turns
        self.http = http or httpx.Client(timeout=httpx.Timeout(600.0, connect=5.0))

    def _chat(self, messages: list[dict], **extra) -> dict:
        body = {"model": self.model, "messages": messages, "stream": False, "think": LOCAL_THINK,
                "options": {"num_ctx": NUM_CTX, "temperature": 0.2}, **extra}
        try:
            r = self.http.post(f"{self.host}/api/chat", json=body)
            if r.status_code == 400 and "think" in r.text.lower():  # model has no thinking mode
                body.pop("think")
                r = self.http.post(f"{self.host}/api/chat", json=body)
        except httpx.ConnectError:
            raise AgentError("Ollama is not running. Start the Ollama app, then retry.") from None
        except httpx.HTTPError as e:
            raise AgentError(f"Local LLM request failed: {e}") from None
        if r.status_code == 404:
            raise AgentError(f"Model '{self.model}' is not installed. Run: ollama pull {self.model}")
        if r.status_code >= 400:
            raise AgentError(f"Local LLM error {r.status_code}: {r.text[:300]}")
        return r.json()

    def diagnose(self, log: TelemetryLog, notes: str | None = None, on_event: EventSink | None = None) -> AgentResult:
        started = time.time()
        trace: list[dict] = []
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

        def emit(ev: dict) -> None:
            ev = {"t": round(time.time() - started, 2), **ev}
            trace.append(ev)
            if on_event:
                on_event(ev)

        def account(resp: dict) -> None:
            usage["input_tokens"] += resp.get("prompt_eval_count", 0) or 0
            usage["output_tokens"] += resp.get("eval_count", 0) or 0

        anomalies = detect_anomalies(log)
        toolbox = ToolBox(log, self.index, anomalies)
        seed = {
            "overview": log.overview(),
            "top_anomalies": [a.to_dict() for a in anomalies[:12]],
            "more_anomalies": max(0, len(anomalies) - 12),
        }
        first = ("A robot test failed or behaved unexpectedly. Investigate the log and determine what went wrong, "
                 f"why, and what to check before repeating the test.\n\nLog data:\n{json.dumps(seed)}")
        if notes:
            first += f"\n\nOperator notes (unverified):\n<operator_notes>\n{notes.strip()}\n</operator_notes>"
        system = SYSTEM_PROMPT
        if not LOCAL_THINK and "qwen3" in self.model.lower():
            system += "\n/no_think"  # qwen3 ignores the API flag on some builds; this soft switch disables reasoning
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": first}]
        tools = _ollama_tools()
        emit({"type": "status", "text": f"Investigating with local model {self.model} via Ollama (free, on this machine)"})
        tool_calls = 0
        nudged = False
        failures = 0  # consecutive failed tool calls; stops a small model stuck repeating a bad call

        for _ in range(self.max_turns):
            resp = self._chat(messages, tools=tools)
            account(resp)
            msg = resp.get("message", {})
            content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
            calls = msg.get("tool_calls") or (_recover_text_tool_calls(content) if content else [])
            if msg.get("thinking"):
                emit({"type": "thinking", "text": msg["thinking"]})
            if content and not (calls and not msg.get("tool_calls")):
                emit({"type": "text", "text": content})
            messages.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
            if not calls:
                if not toolbox.cited_chunks and not nudged:
                    nudged = True
                    messages.append({"role": "user", "content": (
                        "Before concluding, call search_docs with the specific symptoms and error codes you found, "
                        "and use the manual's causes and inspection steps.")})
                    continue
                break
            for i, call in enumerate(calls):
                fn = call.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                tool_calls += 1
                cid = f"local-{tool_calls}"
                emit({"type": "tool_call", "id": cid, "name": name, "input": args})
                text, is_error = toolbox.run(name, args)
                emit({"type": "tool_result", "id": cid, "name": name, "is_error": is_error,
                      "preview": text[:600] + (" ..." if len(text) > 600 else "")})
                messages.append({"role": "tool", "tool_name": name, "content": text})
                failures = failures + 1 if is_error else 0
            if failures >= 3:
                emit({"type": "status", "text": "Model kept making invalid tool calls; moving on to the report."})
                break
        else:
            emit({"type": "status", "text": f"Reached the {self.max_turns}-turn limit; writing report from evidence so far."})

        # ---- guaranteed retrieval: if the model never searched the manual, do it for it
        if not toolbox.cited_chunks:
            query = " ".join([a.description for a in anomalies[:4]] + [content if "content" in locals() else ""])
            tool_calls += 1
            emit({"type": "tool_call", "id": "local-auto", "name": "search_docs",
                  "input": {"query": "(automatic, from top anomalies)"}})
            text, _ = toolbox.run("search_docs", {"query": query[:1500], "top_k": 4})
            emit({"type": "tool_result", "id": "local-auto", "name": "search_docs", "is_error": False,
                  "preview": text[:600] + " ..."})
            messages.append({"role": "user", "content": (
                "Relevant sections of the robot's service manual (cite their ids in references):\n" + text)})

        # ---- structured report (JSON-schema constrained), validated, one repair attempt
        emit({"type": "status", "text": "Writing structured diagnostic report"})
        messages.append({"role": "user", "content": REPORT_REQUEST})
        report, last_err = None, ""
        for attempt in range(2):
            resp = self._chat(messages, format=REPORT_JSON_SCHEMA)
            account(resp)
            raw = (resp.get("message", {}).get("content") or "").strip()
            try:
                report = DiagnosticReport.model_validate_json(raw)
                break
            except ValueError as e:
                last_err = str(e)[:400]
                emit({"type": "status", "text": "Report failed schema validation; asking the model to fix it"})
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"That JSON was invalid: {last_err}\nReturn corrected JSON only."}]
        if report is None:
            raise AgentError(f"Local model could not produce a valid report: {last_err}")

        # keep only references that exist in the index (small models invent ids)
        valid = [r for r in report.references if self.index.get(r)]
        report.references = list(dict.fromkeys(valid or sorted(toolbox.cited_chunks)[:5]))

        result = AgentResult(report=report, trace=trace, usage=usage, model=f"{self.model} (local, Ollama)",
                             tool_calls=tool_calls, seconds=round(time.time() - started, 1))
        emit({"type": "report", "report": json.loads(report.model_dump_json())})
        return result
