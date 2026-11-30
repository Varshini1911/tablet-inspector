"""Deterministic, schema-valid advice used when Llama is unavailable or invalid.

This is the stopgap required by the plan: the app must never show malformed or
unsafe advice, so a template fills in until the ExecuTorch model returns a
schema-valid response.
"""

from __future__ import annotations

SEVERITY_VERDICT = {
    "none": "accept",
    "minor": "rework",
    "major": "quarantine",
    "critical": "reject",
}

NEXT_STEPS = {
    "none": [
        "Return the unit to the line.",
        "Continue the current batch and keep the fixed lighting setup.",
    ],
    "minor": [
        "Re-check the unit under the same lighting.",
        "If the mark repeats, inspect the punch or die for wear.",
    ],
    "major": [
        "Quarantine the unit for supervisor review.",
        "Inspect the last 20 units from the same batch.",
    ],
    "critical": [
        "Reject the unit and stop the line for a tooling check.",
        "Quarantine the current batch and notify the shift supervisor.",
    ],
}


def advise(summary: dict) -> dict:
    """Build a schema-conforming advisory payload from the vision summary."""
    severity = summary.get("severity", "none")
    verdict = SEVERITY_VERDICT.get(severity, "quarantine")
    regions = summary.get("defect_regions", [])
    score = float(summary.get("anomaly_score", 0.0))
    rate = float(summary.get("recent_defect_rate", 0.0))

    if severity == "none":
        reason = f"No defect regions found (anomaly score {score:.2f})."
    else:
        largest = max((region.get("area_ratio", 0.0) for region in regions), default=0.0)
        reason = (
            f"{severity.capitalize()} anomaly: {len(regions)} region(s), "
            f"largest {largest:.1%} of the surface, score {score:.2f}."
        )
        if rate > 0:
            reason += f" Recent defect rate is {rate:.1%}."

    return {
        "verdict": verdict,
        "reason": reason[:400],
        "next_steps": NEXT_STEPS.get(severity, NEXT_STEPS["major"])[:5],
    }
