"""Guardrail tests: schema validation and SOP override precedence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ADVISORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADVISORY))

from guardrails import apply_overrides, decide, load_rules, validate_llama_output  # noqa: E402
from template_advisor import advise  # noqa: E402


def summary(severity="none", score=0.1, area=0.0, rate=0.0):
    regions = [] if severity == "none" else [
        {"x": 1, "y": 1, "w": 10, "h": 10, "area_ratio": area, "score": score}
    ]
    return {
        "batch_id": "b1",
        "unit_id": "u1",
        "product": "pill",
        "anomaly_score": score,
        "severity": severity,
        "defect_regions": regions,
        "recent_defect_rate": rate,
    }


def proposal(verdict="accept"):
    return {"verdict": verdict, "reason": "model says so", "next_steps": ["keep going"]}


def test_template_output_is_schema_valid():
    for severity in ("none", "minor", "major", "critical"):
        valid, errors = validate_llama_output(advise(summary(severity)))
        assert valid, errors


def test_critical_severity_forces_reject():
    rules = load_rules()
    decision = decide(summary("critical", score=0.95), proposal("accept"), rules)
    assert decision["verdict"] == "reject"
    assert any(rule["id"] == "R1" for rule in decision["overrides"])


def test_major_raises_to_quarantine():
    rules = load_rules()
    decision = decide(summary("major"), proposal("accept"), rules)
    assert decision["verdict"] == "quarantine"


def test_high_defect_rate_raises_to_quarantine():
    rules = load_rules()
    decision = decide(summary("none", rate=0.2), proposal("accept"), rules)
    assert decision["verdict"] == "quarantine"


def test_override_never_softens_verdict():
    rules = load_rules()
    result = apply_overrides("reject", summary("none"), rules)
    assert result["verdict"] == "reject"


def test_invalid_llama_output_is_rejected():
    rules = load_rules()
    with pytest.raises(ValueError):
        decide(summary("none"), {"verdict": "maybe", "reason": "x", "next_steps": []}, rules)


def test_extra_properties_are_rejected():
    valid, errors = validate_llama_output(
        {"verdict": "accept", "reason": "ok", "next_steps": [], "confidence": 0.9}
    )
    assert not valid
    assert errors
