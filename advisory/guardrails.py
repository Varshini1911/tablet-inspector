"""Advisory guardrails: JSON-schema validation + SOP override table.

Llama never has the final say.  ``decide()`` takes the model's proposal, checks
it against ``llama_output_schema.json`` and then applies every matching rule
from ``sop_rules.json``.  The returned verdict is the one the app must show.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ADVISORY_DIR = Path(__file__).resolve().parent
SOP_RULES_PATH = ADVISORY_DIR / "sop_rules.json"
LLAMA_SCHEMA_PATH = ADVISORY_DIR / "llama_output_schema.json"
SUMMARY_SCHEMA_PATH = ADVISORY_DIR / "summary_schema.json"

VERDICT_ORDER = ("accept", "rework", "quarantine", "reject")

_CONDITION_RE = re.compile(r"^\s*(\w+)\s*(==|>=|<=|>|<)\s*([\w.]+)\s*$")


def load_rules(path: str | Path | None = None) -> dict:
    with Path(path or SOP_RULES_PATH).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_schema(path: str | Path | None = None) -> dict:
    with Path(path or LLAMA_SCHEMA_PATH).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_llama_output(payload: Any, schema: dict | None = None) -> tuple[bool, list[str]]:
    """Return ``(valid, errors)`` for a proposed advisory output."""
    validator = Draft202012Validator(schema or load_schema())
    errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
    return (not errors), [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors]


def validate_summary(summary: dict) -> tuple[bool, list[str]]:
    with SUMMARY_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(summary), key=lambda e: list(e.path))
    return (not errors), [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors]


def _resolve(field: str, summary: dict, rules: dict) -> Any:
    if field == "recent_defect_rate":
        return float(summary.get("recent_defect_rate", 0.0))
    if field == "severity":
        return summary.get("severity", "none")
    if field == "anomaly_score":
        return float(summary.get("anomaly_score", 0.0))
    if field in rules.get("severity", {}):
        return rules["severity"][field]
    raise KeyError(f"unknown guardrail field: {field}")


def _condition_holds(condition: str, summary: dict, rules: dict) -> bool:
    match = _CONDITION_RE.match(condition)
    if not match:
        return False
    field, operator, raw = match.groups()
    left = _resolve(field, summary, rules)
    try:
        right: Any = float(raw)
    except ValueError:
        right = raw
    if isinstance(left, str) or isinstance(right, str):
        left, right = str(left), str(right)
    return {
        "==": left == right,
        ">": left > right,
        "<": left < right,
        ">=": left >= right,
        "<=": left <= right,
    }[operator]


def _raise_to(verdict: str, minimum: str, order: tuple[str, ...] = VERDICT_ORDER) -> str:
    return minimum if order.index(minimum) > order.index(verdict) else verdict


def apply_overrides(proposed_verdict: str, summary: dict, rules: dict) -> dict:
    """Apply the SOP table to a proposed verdict and report what fired."""
    if proposed_verdict not in VERDICT_ORDER:
        raise ValueError(f"invalid verdict {proposed_verdict!r}")
    order = tuple(rules.get("verdict_order", VERDICT_ORDER))
    final = proposed_verdict
    triggered: list[dict] = []

    for rule in rules.get("overrides", []):
        if not _condition_holds(rule["when"], summary, rules):
            continue
        before = final
        if "force_verdict" in rule:
            forced = rule["force_verdict"]
            # A force rule sets the floor as well as the value; never soften a verdict.
            final = forced if order.index(forced) >= order.index(final) else final
        if "min_verdict" in rule:
            final = _raise_to(final, rule["min_verdict"], order)
        if final != before:
            triggered.append(
                {
                    "id": rule.get("id"),
                    "when": rule["when"],
                    "from": before,
                    "to": final,
                    "reason": rule.get("reason", ""),
                }
            )

    return {"verdict": final, "proposed": proposed_verdict, "overrides": triggered}


def decide(summary: dict, proposal: dict, rules: dict | None = None) -> dict:
    """Validate Llama's proposal, apply SOP overrides, return the final decision.

    ``proposal`` must be schema-valid.  Callers should validate first and fall
    back to ``template_advisor.advise`` when the model output is malformed.
    """
    rules = rules or load_rules()
    valid, errors = validate_llama_output(proposal)
    if not valid:
        raise ValueError("invalid Llama output: " + "; ".join(errors))

    decision = apply_overrides(proposal["verdict"], summary, rules)
    decision["reason"] = proposal.get("reason", "")
    decision["next_steps"] = list(proposal.get("next_steps", []))
    if decision["overrides"]:
        decision["reason"] = decision["overrides"][-1]["reason"] or decision["reason"]
    return decision
