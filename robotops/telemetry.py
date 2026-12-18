"""Telemetry loading and querying.

Two log formats are accepted and normalized into the same in-memory model:

* **JSONL** (preferred) — one JSON object per line. Every record has ``t``
  (seconds) and ``src`` (component name). Numeric fields become signal samples;
  a record with ``msg`` becomes an event (optional ``level`` and ``code``).

      {"t": 1.20, "src": "left_knee", "motor_temp_c": 41.2, "current_a": 6.1, ...}
      {"t": 9.80, "src": "controller", "level": "ERROR", "code": "E-THERM-201", "msg": "..."}

* **CSV, long format** — header ``timestamp,component,signal,value``.

Derived signal: when a component has both ``cmd_pos_rad`` and ``act_pos_rad``,
``tracking_err_rad = |cmd - act|`` is added automatically.
"""

from __future__ import annotations

import csv
import io
import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Event:
    t: float
    src: str
    level: str
    msg: str
    code: str | None = None

    def to_dict(self) -> dict:
        d = {"t": round(self.t, 3), "src": self.src, "level": self.level, "msg": self.msg}
        if self.code:
            d["code"] = self.code
        return d


@dataclass
class Series:
    """A single time series, kept sorted by time."""

    t: list[float] = field(default_factory=list)
    v: list[float] = field(default_factory=list)

    def window(self, start: float | None = None, end: float | None = None) -> "Series":
        lo = 0 if start is None else bisect_left(self.t, start)
        hi = len(self.t) if end is None else bisect_right(self.t, end)
        return Series(self.t[lo:hi], self.v[lo:hi])

    def __len__(self) -> int:
        return len(self.t)


LEVEL_ORDER = {"DEBUG": 0, "INFO": 1, "WARN": 2, "WARNING": 2, "ERROR": 3, "FATAL": 4, "CRITICAL": 4}


class TelemetryLog:
    """Normalized telemetry: ``series[component][signal] -> Series`` plus events."""

    def __init__(self, name: str = "log"):
        self.name = name
        self.series: dict[str, dict[str, Series]] = {}
        self.events: list[Event] = []
        self.meta: dict = {}

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_path(cls, path: str | Path) -> "TelemetryLog":
        path = Path(path)
        return cls.from_text(path.read_text(encoding="utf-8"), name=path.name)

    @classmethod
    def from_text(cls, text: str, name: str = "log") -> "TelemetryLog":
        log = cls(name)
        stripped = text.lstrip()
        if not stripped:
            raise ValueError("Log file is empty.")
        if stripped.startswith("{"):
            log._load_jsonl(text)
        else:
            log._load_csv(text)
        log._finalize()
        if not log.series and not log.events:
            raise ValueError("No telemetry samples or events found in log.")
        return log

    def _add(self, src: str, signal: str, t: float, v: float) -> None:
        s = self.series.setdefault(src, {}).setdefault(signal, Series())
        s.t.append(t)
        s.v.append(v)

    def _load_jsonl(self, text: str) -> None:
        for lineno, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Line {lineno}: invalid JSON ({e.msg}).") from e
            if not isinstance(rec, dict):
                raise ValueError(f"Line {lineno}: expected a JSON object.")
            if rec.get("src") == "meta" or "meta" in rec:
                self.meta.update(rec.get("meta", rec))
                continue
            try:
                t = float(rec["t"])
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"Line {lineno}: missing or invalid 't'.") from e
            src = str(rec.get("src", "robot"))
            if "msg" in rec:
                self.events.append(
                    Event(t, src, str(rec.get("level", "INFO")).upper(), str(rec["msg"]), rec.get("code"))
                )
                continue
            for k, val in rec.items():
                if k in ("t", "src"):
                    continue
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    continue
                if math.isnan(val) or math.isinf(val):
                    continue
                self._add(src, k, t, float(val))

    def _load_csv(self, text: str) -> None:
        reader = csv.DictReader(io.StringIO(text))
        required = {"timestamp", "component", "signal", "value"}
        if not reader.fieldnames or not required <= {f.strip() for f in reader.fieldnames}:
            raise ValueError("CSV logs need the header: timestamp,component,signal,value")
        for lineno, row in enumerate(reader, 2):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            try:
                t = float(row["timestamp"])
            except ValueError as e:
                raise ValueError(f"CSV line {lineno}: invalid timestamp.") from e
            if row["signal"] == "event":
                self.events.append(Event(t, row["component"], "INFO", row["value"]))
                continue
            try:
                v = float(row["value"])
            except ValueError:
                continue
            self._add(row["component"], row["signal"], t, v)

    def _finalize(self) -> None:
        for sigs in self.series.values():
            for s in sigs.values():
                if any(a > b for a, b in zip(s.t, s.t[1:])):
                    pairs = sorted(zip(s.t, s.v))
                    s.t, s.v = [p[0] for p in pairs], [p[1] for p in pairs]
            cmd, act = sigs.get("cmd_pos_rad"), sigs.get("act_pos_rad")
            if cmd and act and "tracking_err_rad" not in sigs:
                act_at = dict(zip(act.t, act.v))
                err = Series()
                for t, c in zip(cmd.t, cmd.v):
                    if t in act_at:
                        err.t.append(t)
                        err.v.append(abs(c - act_at[t]))
                if err.t:
                    sigs["tracking_err_rad"] = err
        self.events.sort(key=lambda e: e.t)

    # -------------------------------------------------------------- querying
    @property
    def time_range(self) -> tuple[float, float]:
        ts = [s.t[0] for sigs in self.series.values() for s in sigs.values() if s.t]
        te = [s.t[-1] for sigs in self.series.values() for s in sigs.values() if s.t]
        ts += [e.t for e in self.events]
        te += [e.t for e in self.events]
        return (min(ts), max(te)) if ts else (0.0, 0.0)

    def components(self) -> list[str]:
        return sorted(self.series)

    def get(self, component: str, signal: str) -> Series:
        try:
            return self.series[component][signal]
        except KeyError:
            avail = ", ".join(sorted(self.series.get(component, {}))) or "none"
            raise KeyError(
                f"No signal '{signal}' on component '{component}'. "
                f"Components: {', '.join(self.components())}. Signals on '{component}': {avail}."
            ) from None

    def filter_events(
        self, min_level: str = "INFO", start: float | None = None, end: float | None = None
    ) -> list[Event]:
        floor = LEVEL_ORDER.get(min_level.upper(), 0)
        return [
            e
            for e in self.events
            if LEVEL_ORDER.get(e.level, 1) >= floor
            and (start is None or e.t >= start)
            and (end is None or e.t <= end)
        ]

    def overview(self) -> dict:
        t0, t1 = self.time_range
        counts: dict[str, int] = {}
        for e in self.events:
            counts[e.level] = counts.get(e.level, 0) + 1
        return {
            "log": self.name,
            "meta": self.meta,
            "duration_s": round(t1 - t0, 3),
            "time_range_s": [round(t0, 3), round(t1, 3)],
            "components": {c: sorted(sigs) for c, sigs in sorted(self.series.items())},
            "sample_count": sum(len(s) for sigs in self.series.values() for s in sigs.values()),
            "event_counts": counts,
        }


# ---------------------------------------------------------------- statistics
def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def describe(s: Series) -> dict:
    if not s.v:
        return {"count": 0}
    vals = sorted(s.v)
    n = len(vals)
    mean = sum(vals) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in vals) / n)
    imax = max(range(n), key=lambda i: s.v[i])
    # least-squares slope (units per second) — tells "rising" from "spiky"
    tm = sum(s.t) / n
    den = sum((t - tm) ** 2 for t in s.t)
    slope = sum((t - tm) * (v - mean) for t, v in zip(s.t, s.v)) / den if den else 0.0
    return {
        "count": n,
        "start_s": round(s.t[0], 3),
        "end_s": round(s.t[-1], 3),
        "first": round(s.v[0], 4),
        "last": round(s.v[-1], 4),
        "min": round(vals[0], 4),
        "max": round(vals[-1], 4),
        "t_at_max_s": round(s.t[imax], 3),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "p50": round(percentile(vals, 0.5), 4),
        "p95": round(percentile(vals, 0.95), 4),
        "trend_per_s": round(slope, 5),
    }


def downsample(s: Series, points: int = 40) -> list[list[float]]:
    """Bucket-average a series to at most ``points`` [t, v] pairs (keeps peaks visible via max)."""
    n = len(s)
    if n <= points:
        return [[round(t, 3), round(v, 4)] for t, v in zip(s.t, s.v)]
    out = []
    step = n / points
    for i in range(points):
        lo, hi = int(i * step), int((i + 1) * step)
        ts, vs = s.t[lo:hi], s.v[lo:hi]
        out.append([round(sum(ts) / len(ts), 3), round(max(vs), 4)])
    return out
