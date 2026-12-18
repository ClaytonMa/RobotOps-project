"""Structured diagnostic report.

The Pydantic models validate what comes back; ``REPORT_JSON_SCHEMA`` is the
schema sent to the API as a structured-output constraint, so the model's final
answer is guaranteed to be parseable JSON in exactly this shape.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["ok", "warning", "critical"]
Level = Literal["low", "medium", "high"]
Priority = Literal["immediate", "before_next_test", "follow_up"]


class Evidence(BaseModel):
    observation: str = Field(description="A concrete, quantified observation.")
    source: str = Field(description="Where it came from: a telemetry signal + time, an event code, or a doc chunk id.")


class Cause(BaseModel):
    cause: str
    likelihood: Level
    rationale: str


class Check(BaseModel):
    action: str
    rationale: str
    priority: Priority


class DiagnosticReport(BaseModel):
    status: Status
    detected_issue: str
    affected_components: list[str]
    confidence: Level
    summary: str
    evidence: list[Evidence]
    potential_causes: list[Cause]
    ruled_out: list[str] = Field(default_factory=list)
    recommended_checks: list[Check]
    next_step: str
    references: list[str] = Field(default_factory=list, description="Doc chunk ids that support the report.")


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": required if required is not None else list(props),
        "additionalProperties": False,
    }


_S = {"type": "string"}
_LEVEL = {"type": "string", "enum": ["low", "medium", "high"]}

REPORT_JSON_SCHEMA = _obj(
    {
        "status": {"type": "string", "enum": ["ok", "warning", "critical"]},
        "detected_issue": {"type": "string", "description": "One line, e.g. 'Left leg (knee) actuator overheating.'"},
        "affected_components": {"type": "array", "items": _S},
        "confidence": _LEVEL,
        "summary": {"type": "string", "description": "2-4 sentences: what happened, in time order, and why."},
        "evidence": {"type": "array", "items": _obj({"observation": _S, "source": _S})},
        "potential_causes": {
            "type": "array",
            "items": _obj({"cause": _S, "likelihood": _LEVEL, "rationale": _S}),
        },
        "ruled_out": {"type": "array", "items": _S},
        "recommended_checks": {
            "type": "array",
            "items": _obj(
                {
                    "action": _S,
                    "rationale": _S,
                    "priority": {"type": "string", "enum": ["immediate", "before_next_test", "follow_up"]},
                }
            ),
        },
        "next_step": {"type": "string"},
        "references": {"type": "array", "items": _S},
    }
)
