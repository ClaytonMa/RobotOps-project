"""Render a DiagnosticReport as Markdown (CLI output / download)."""

from __future__ import annotations

from .schemas import DiagnosticReport

_BADGE = {"ok": "OK", "warning": "Warning", "critical": "Critical"}
_PRIO = {"immediate": "Immediate", "before_next_test": "Before next test", "follow_up": "Follow-up"}


def to_markdown(r: DiagnosticReport, log_name: str = "", meta: dict | None = None) -> str:
    meta = meta or {}
    out = ["# Robot diagnostic report", ""]
    if log_name:
        out.append(f"Log: `{log_name}`" + (f" · {meta['model']}" if meta.get("model") else ""))
        out.append("")
    out += [
        f"**Status:** {_BADGE[r.status]} · **Confidence:** {r.confidence}",
        "",
        f"**Detected issue:** {r.detected_issue}",
        "",
    ]
    if r.affected_components:
        out += [f"**Affected components:** {', '.join(r.affected_components)}", ""]
    out += [r.summary, ""]
    if r.evidence:
        out += ["## Evidence", ""] + [f"- {e.observation} _({e.source})_" for e in r.evidence] + [""]
    if r.potential_causes:
        out += ["## Potential causes", ""]
        out += [f"{i}. **{c.cause}** ({c.likelihood} likelihood): {c.rationale}"
                for i, c in enumerate(r.potential_causes, 1)]
        out.append("")
    if r.ruled_out:
        out += ["## Ruled out", ""] + [f"- {x}" for x in r.ruled_out] + [""]
    if r.recommended_checks:
        out += ["## Recommended checks", ""]
        out += [f"{i}. [{_PRIO[c.priority]}] {c.action}: {c.rationale}"
                for i, c in enumerate(r.recommended_checks, 1)]
        out.append("")
    out += ["## Recommended next step", "", r.next_step, ""]
    if r.references:
        out += ["## References", ""] + [f"- `{ref}`" for ref in r.references] + [""]
    return "\n".join(out)
