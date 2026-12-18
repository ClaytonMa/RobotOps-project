"""Tools the agent can call. Every tool runs real code over the uploaded log or
the documentation index; the model only decides *which* to call and *how* to
interpret the results."""

from __future__ import annotations

import json
from typing import Any, Callable

from .anomaly import SEVERITY_RANK, Anomaly, component_spec, detect_anomalies, signal_report
from .rag import DocIndex
from .telemetry import TelemetryLog, describe, downsample


class ToolError(Exception):
    """Bad tool input; reported back to the model as an is_error tool_result."""


_NUM_OR_NULL = {"type": ["number", "null"]}

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "get_log_overview",
        "description": "Summary of the uploaded log: test metadata, duration, every component and the signals it "
        "reports, sample count, and event counts by level. Call this first.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_anomalies",
        "description": "Findings from the deterministic anomaly detectors (threshold crossings against the robot "
        "profile limits, drift from early-run baseline, left/right asymmetry, sampling dropouts, position spikes, "
        "and WARN+ controller events). Sorted most severe first, each with an id, time range and description.",
        "input_schema": {
            "type": "object",
            "properties": {
                "min_severity": {"type": "string", "enum": ["info", "warning", "critical"],
                                 "description": "Default 'info' (everything)."},
                "component": {"type": ["string", "null"], "description": "Only anomalies on this component."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_signal_stats",
        "description": "Statistics for one signal on one component, optionally within a time window: min/max/mean/"
        "std/p95, value and time at max, linear trend per second, the configured limits, and a ~30-point "
        "downsampled series (bucket max) for seeing the shape over time.",
        "input_schema": {
            "type": "object",
            "properties": {
                "component": {"type": "string"},
                "signal": {"type": "string"},
                "start_s": {**_NUM_OR_NULL, "description": "Window start (s). Null for log start."},
                "end_s": {**_NUM_OR_NULL, "description": "Window end (s). Null for log end."},
            },
            "required": ["component", "signal"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_components",
        "description": "Compare the same signal across several components (e.g. left_knee vs right_knee current) "
        "over the same window. Use it to separate a single-joint fault from a system-wide one.",
        "input_schema": {
            "type": "object",
            "properties": {
                "signal": {"type": "string"},
                "components": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "start_s": _NUM_OR_NULL,
                "end_s": _NUM_OR_NULL,
            },
            "required": ["signal", "components"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_events",
        "description": "Controller event log entries (with error codes) filtered by minimum level, time window "
        "and/or source component.",
        "input_schema": {
            "type": "object",
            "properties": {
                "min_level": {"type": "string", "enum": ["DEBUG", "INFO", "WARN", "ERROR", "FATAL"]},
                "start_s": _NUM_OR_NULL,
                "end_s": _NUM_OR_NULL,
                "component": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_docs",
        "description": "Search the robot's service manual and component documentation (BM25 over sections). "
        "Use specific technical terms: error codes, part names, signal names, symptoms. Returns section chunks "
        "with ids you should cite in the report's references.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 8, "description": "Default 4."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_component_spec",
        "description": "Part number and configured operating limits for a component from the robot profile.",
        "input_schema": {
            "type": "object",
            "properties": {"component": {"type": "string"}},
            "required": ["component"],
            "additionalProperties": False,
        },
    },
]


_NULLISH = ("", "null", "none", "nan")


def _num(v: Any, name: str) -> float | None:
    # lenient: small local models often send numbers and null as strings ("58", "null")
    if isinstance(v, str):
        if v.strip().lower() in _NULLISH:
            return None
        try:
            return float(v)
        except ValueError:
            raise ToolError(f"'{name}' must be a number or null.") from None
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ToolError(f"'{name}' must be a number or null.")
    return float(v)


def _str(args: dict, name: str, required: bool = True) -> str | None:
    v = args.get(name)
    if not required and (v is None or (isinstance(v, str) and v.strip().lower() in _NULLISH)):
        return None
    if not isinstance(v, str) or not v.strip():
        raise ToolError(f"'{name}' is required and must be a non-empty string.")
    return v.strip()


class ToolBox:
    def __init__(self, log: TelemetryLog, index: DocIndex, anomalies: list[Anomaly] | None = None):
        self.log = log
        self.index = index
        self.anomalies = anomalies if anomalies is not None else detect_anomalies(log)
        self.cited_chunks: set[str] = set()
        self._handlers: dict[str, Callable[[dict], Any]] = {
            "get_log_overview": self._overview,
            "list_anomalies": self._anomalies,
            "get_signal_stats": self._signal,
            "compare_components": self._compare,
            "get_events": self._events,
            "search_docs": self._search,
            "get_component_spec": self._spec,
        }

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """Execute a tool. Returns (json_text, is_error)."""
        handler = self._handlers.get(name)
        if handler is None:
            return json.dumps({"error": f"Unknown tool '{name}'."}), True
        if not isinstance(args, dict):
            return json.dumps({"error": "Tool input must be a JSON object."}), True
        try:
            return json.dumps(handler(args), default=str), False
        except (ToolError, KeyError) as e:
            msg = e.args[0] if e.args else str(e)
            return json.dumps({"error": msg}), True

    # ------------------------------------------------------------ handlers
    def _overview(self, args: dict) -> dict:
        ov = self.log.overview()
        ov["anomaly_count"] = len(self.anomalies)
        return ov

    def _anomalies(self, args: dict) -> dict:
        floor = SEVERITY_RANK.get(args.get("min_severity") or "info", 0)
        comp = _str(args, "component", required=False)
        items = [
            a.to_dict()
            for a in self.anomalies
            if SEVERITY_RANK[a.severity] >= floor and (comp is None or a.component == comp)
        ]
        return {"count": len(items), "anomalies": items[:60], "truncated": len(items) > 60}

    def _signal(self, args: dict) -> dict:
        comp, sig = _str(args, "component"), _str(args, "signal")
        start, end = _num(args.get("start_s"), "start_s"), _num(args.get("end_s"), "end_s")
        out = signal_report(self.log, comp, sig, start, end)
        out["series_tmax"] = downsample(self.log.get(comp, sig).window(start, end), 30)
        return out

    def _compare(self, args: dict) -> dict:
        sig = _str(args, "signal")
        comps = args.get("components")
        if not isinstance(comps, list) or len(comps) < 2 or not all(isinstance(c, str) for c in comps):
            raise ToolError("'components' must be a list of at least two component names.")
        start, end = _num(args.get("start_s"), "start_s"), _num(args.get("end_s"), "end_s")
        rows = {}
        for c in comps[:8]:
            try:
                d = describe(self.log.get(c, sig).window(start, end))
                rows[c] = {k: d.get(k) for k in ("count", "mean", "std", "max", "t_at_max_s", "last", "trend_per_s")}
            except KeyError as e:
                rows[c] = {"error": e.args[0]}
        return {"signal": sig, "window_s": [start, end], "by_component": rows}

    def _events(self, args: dict) -> dict:
        level = args.get("min_level") or "INFO"
        start, end = _num(args.get("start_s"), "start_s"), _num(args.get("end_s"), "end_s")
        comp = _str(args, "component", required=False)
        evs = [e.to_dict() for e in self.log.filter_events(level, start, end) if comp is None or e.src == comp]
        return {"count": len(evs), "events": evs[:80], "truncated": len(evs) > 80}

    def _search(self, args: dict) -> dict:
        q = _str(args, "query")
        k = args.get("top_k") or 4
        if isinstance(k, str) and k.strip().isdigit():
            k = int(k)
        if not isinstance(k, int) or not 1 <= k <= 8:
            raise ToolError("'top_k' must be an integer from 1 to 8.")
        hits = self.index.search(q, k)
        self.cited_chunks.update(c.id for c, _ in hits)
        return {"query": q, "results": [{**c.to_dict(max_chars=1800), "score": s} for c, s in hits]}

    def _spec(self, args: dict) -> dict:
        return component_spec(_str(args, "component"))
