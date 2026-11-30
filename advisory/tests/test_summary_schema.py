"""The vision summary schema accepts optional named-defect fields."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ADVISORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADVISORY))


def _schema() -> dict:
    return json.loads((ADVISORY / "summary_schema.json").read_text(encoding="utf-8"))


def _summary(**region_extra) -> dict:
    region = {"x": 10, "y": 12, "w": 40, "h": 30, "area_ratio": 0.01, "score": 0.7}
    region.update(region_extra)
    return {
        "batch_id": "b1",
        "unit_id": "u1",
        "product": "pill",
        "anomaly_score": 0.7,
        "severity": "major",
        "defect_regions": [region],
        "recent_defect_rate": 0.0,
    }


def test_region_without_type_is_valid():
    Draft202012Validator(_schema()).validate(_summary())


def test_region_with_named_defect_is_valid():
    Draft202012Validator(_schema()).validate(
        _summary(defect_type="crack", defect_type_confidence=0.82)
    )
