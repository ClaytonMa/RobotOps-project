"""Deterministic anomaly detection over telemetry.

The LLM never has to "eyeball" raw numbers: these detectors turn the log into a
short list of concrete, timestamped findings that the agent can then
investigate further and explain.

Detectors
---------
threshold  — signal crossed a configured warn / critical limit (from robot_profile.json)
trend      — monitored signal drifted far from its own early-run baseline
asymmetry  — left/right sibling joints diverged on the same signal
dropout    — gaps in sampling (sensor or bus dropout)
spike      — implausible single-step jumps (encoder glitches)
event      — WARN/ERROR/FATAL entries in the controller event log
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from .telemetry import Series, TelemetryLog, describe, percentile

PROFILE_PATH = Path(__file__).parent / "data" / "robot_profile.json"
SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}


@lru_cache(maxsize=1)
def load_profile() -> dict:
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))


def component_type(component: str, profile: dict | None = None) -> str | None:
    profile = profile or load_profile()
    if component in profile["components"]:
        return profile["components"][component]
    # tolerate unknown naming like "l_knee_actuator"
    for key in ("hip", "knee", "ankle", "actuator", "joint"):
        if key in component:
            return "actuator"
    if "imu" in component:
        return "imu"
    if "batt" in component or "power" in component:
        return "power"
    return None


def component_spec(component: str) -> dict:
    profile = load_profile()
    ctype = component_type(component, profile)
    if not ctype:
        return {"component": component, "type": None, "note": "No spec in robot profile."}
    spec = profile["component_types"][ctype]
    return {"component": component, "type": ctype, "part": spec["part"], "limits": spec["limits"]}


@dataclass
class Anomaly:
    id: str
    kind: str
    severity: str
    component: str
    signal: str | None
    t_start: float
    t_end: float
    description: str
    value: float | None = None
    limit: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["t_start"] = round(self.t_start, 3)
        d["t_end"] = round(self.t_end, 3)
        return {k: v for k, v in d.items() if v is not None}


# ------------------------------------------------------------------ helpers
def _first_crossing(s: Series, pred) -> int | None:
    for i, v in enumerate(s.v):
        if pred(v):
            return i
    return None


def _time_where(s: Series, pred) -> float:
    """Approximate seconds during which pred(value) held."""
    total = 0.0
    for i in range(len(s) - 1):
        if pred(s.v[i]):
            total += s.t[i + 1] - s.t[i]
    return total


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


# ---------------------------------------------------------------- detectors
def _threshold(log: TelemetryLog, comp: str, sig: str, s: Series, lim: dict) -> list[Anomaly]:
    out = []
    unit = lim.get("unit", "")
    checks = []
    if "max" in lim or "warn" in lim:
        checks.append(("above", lambda v, x: v > x, lim.get("warn"), lim.get("max"), max(s.v)))
    if "min" in lim or "min_warn" in lim:
        checks.append(("below", lambda v, x: v < x, lim.get("min_warn"), lim.get("min"), min(s.v)))
    if "abs_max" in lim or "abs_warn" in lim:
        checks.append(
            ("abs above", lambda v, x: abs(v) > x, lim.get("abs_warn"), lim.get("abs_max"), max(map(abs, s.v)))
        )
    for direction, cmp, warn, crit, peak in checks:
        for severity, limit in (("critical", crit), ("warning", warn)):
            if limit is None:
                continue
            i = _first_crossing(s, lambda v: cmp(v, limit))
            if i is None:
                continue
            dur = _time_where(s, lambda v: cmp(v, limit))
            word = {"above": "exceeded", "below": "fell below", "abs above": "exceeded (|x|)"}[direction]
            out.append(
                Anomaly(
                    id="",
                    kind="threshold",
                    severity=severity,
                    component=comp,
                    signal=sig,
                    t_start=s.t[i],
                    t_end=s.t[-1],
                    value=round(peak, 4),
                    limit=limit,
                    description=(
                        f"{comp}.{sig} {word} {severity} limit {limit} {unit} at t={s.t[i]:.1f}s "
                        f"(extreme {peak:.3g} {unit}, ~{dur:.1f}s beyond limit)."
                    ),
                )
            )
            break  # report only the most severe level crossed for this direction
    return out


def _trend(comp: str, sig: str, s: Series) -> Anomaly | None:
    n = len(s)
    if n < 20:
        return None
    k = max(5, n // 5)
    base, tail = s.v[:k], s.v[-k:]
    mb, mt = _mean(base), _mean(tail)
    sd = max(_std(base), 1e-9)
    z = (mt - mb) / sd
    rel = (mt - mb) / abs(mb) if abs(mb) > 1e-9 else float("inf")
    if abs(z) < 6 or abs(rel) < 0.30:
        return None
    sev = "warning" if abs(rel) >= 0.6 else "info"
    return Anomaly(
        id="",
        kind="trend",
        severity=sev,
        component=comp,
        signal=sig,
        t_start=s.t[0],
        t_end=s.t[-1],
        value=round(mt, 4),
        description=(
            f"{comp}.{sig} drifted from baseline mean {mb:.3g} (first {k} samples) to {mt:.3g} "
            f"(last {k} samples): {rel:+.0%} change, {z:+.1f} baseline std devs."
        ),
    )


def _asymmetry(log: TelemetryLog, a: str, b: str, sig: str) -> Anomaly | None:
    if sig not in log.series.get(a, {}) or sig not in log.series.get(b, {}):
        return None
    sa, sb = log.series[a][sig], log.series[b][sig]
    if len(sa) < 10 or len(sb) < 10:
        return None
    ta = sa.v[-max(5, len(sa) * 3 // 10):]
    tb = sb.v[-max(5, len(sb) * 3 // 10):]
    ma, mb = _mean(ta), _mean(tb)
    lo, hi = sorted([abs(ma), abs(mb)])
    if lo < 1e-9:
        ratio = float("inf") if hi > 1e-6 else 1.0
    else:
        ratio = hi / lo
    # absolute floor so tiny values (rad errors near zero) don't trigger on noise
    floors = {"motor_temp_c": 8.0, "current_a": 2.0, "tracking_err_rad": 0.02}
    if ratio < 1.35 or abs(ma - mb) < floors.get(sig, 0.0):
        return None
    hot, cold = (a, b) if abs(ma) > abs(mb) else (b, a)
    return Anomaly(
        id="",
        kind="asymmetry",
        severity="warning" if ratio >= 1.6 else "info",
        component=hot,
        signal=sig,
        t_start=sa.t[-len(ta)],
        t_end=sa.t[-1],
        value=round(max(ma, mb, key=abs), 4),
        description=(
            f"{hot}.{sig} averaged {max(ma, mb, key=abs):.3g} vs {min(ma, mb, key=abs):.3g} on sibling "
            f"{cold} over the last 30% of the run ({ratio:.2f}x)."
        ),
    )


def _dropouts(comp: str, sig: str, s: Series) -> Anomaly | None:
    if len(s) < 20:
        return None
    dts = [b - a for a, b in zip(s.t, s.t[1:])]
    med = percentile(sorted(dts), 0.5)
    if med <= 0:
        return None
    gaps = [(s.t[i], dt) for i, dt in enumerate(dts) if dt > 5 * med]
    if not gaps:
        return None
    lost = sum(dt for _, dt in gaps)
    return Anomaly(
        id="",
        kind="dropout",
        severity="warning" if len(gaps) >= 3 or lost > 1.0 else "info",
        component=comp,
        signal=sig,
        t_start=gaps[0][0],
        t_end=gaps[-1][0] + gaps[-1][1],
        value=len(gaps),
        description=(
            f"{comp}.{sig} has {len(gaps)} sampling gaps (> {5 * med:.3f}s; nominal period {med:.3f}s), "
            f"{lost:.2f}s of data missing in total. First gap at t={gaps[0][0]:.1f}s."
        ),
    )


def _spikes(comp: str, sig: str, s: Series) -> Anomaly | None:
    if len(s) < 20:
        return None
    jumps = [abs(b - a) for a, b in zip(s.v, s.v[1:])]
    med = percentile(sorted(jumps), 0.5)
    p99 = percentile(sorted(jumps), 0.99)
    limit = max(10 * med, 1e-6)
    idx = [i for i, j in enumerate(jumps) if j > limit and j > 0.5 * p99]
    if len(idx) < 2:
        return None
    worst = max(idx, key=lambda i: jumps[i])
    return Anomaly(
        id="",
        kind="spike",
        severity="warning" if len(idx) >= 4 else "info",
        component=comp,
        signal=sig,
        t_start=s.t[idx[0]],
        t_end=s.t[idx[-1] + 1],
        value=round(jumps[worst], 4),
        description=(
            f"{comp}.{sig} has {len(idx)} implausible single-step jumps (> {limit:.3g}, 10x the median step); "
            f"largest {jumps[worst]:.3g} at t={s.t[worst + 1]:.1f}s."
        ),
    )


def detect_anomalies(log: TelemetryLog) -> list[Anomaly]:
    profile = load_profile()
    found: list[Anomaly] = []

    for comp, sigs in log.series.items():
        ctype = component_type(comp, profile)
        spec = profile["component_types"].get(ctype or "", {})
        limits = spec.get("limits", {})
        for sig, s in sigs.items():
            if not s.v:
                continue
            if sig in limits:
                found += _threshold(log, comp, sig, s, limits[sig])
            if sig in spec.get("trend_signals", []):
                if (a := _trend(comp, sig, s)) is not None:
                    found.append(a)
            if sig in ("act_pos_rad", "motor_temp_c", "bus_voltage_v", "pitch_deg"):
                if (a := _dropouts(comp, sig, s)) is not None:
                    found.append(a)
            if sig == "act_pos_rad":
                if (a := _spikes(comp, sig, s)) is not None:
                    found.append(a)

    for a, b in profile["sibling_pairs"]:
        for sig in ("motor_temp_c", "current_a", "tracking_err_rad"):
            if (x := _asymmetry(log, a, b, sig)) is not None:
                found.append(x)

    for e in log.filter_events("WARN"):
        found.append(
            Anomaly(
                id="",
                kind="event",
                severity="critical" if e.level in ("ERROR", "FATAL", "CRITICAL") else "warning",
                component=e.src,
                signal=None,
                t_start=e.t,
                t_end=e.t,
                description=f"[{e.level}] {e.code + ' ' if e.code else ''}{e.msg}",
            )
        )

    found.sort(key=lambda a: (-SEVERITY_RANK[a.severity], a.t_start))
    for i, a in enumerate(found, 1):
        a.id = f"A{i:02d}"
    return found


def overall_status(anomalies: list[Anomaly]) -> str:
    if any(a.severity == "critical" for a in anomalies):
        return "critical"
    if any(a.severity == "warning" for a in anomalies):
        return "warning"
    return "ok"


def signal_report(log: TelemetryLog, component: str, signal: str, start=None, end=None) -> dict:
    s = log.get(component, signal).window(start, end)
    spec = component_spec(component)
    return {
        "component": component,
        "signal": signal,
        "limits": spec.get("limits", {}).get(signal),
        "stats": describe(s),
    }
