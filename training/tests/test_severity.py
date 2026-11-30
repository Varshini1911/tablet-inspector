"""Severity/localisation tests on synthetic heatmaps."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from severity import DefectRegion, classify_severity, extract_regions  # noqa: E402

RULES = {
    "severity": {
        "minor_max_area_ratio": 0.005,
        "major_max_area_ratio": 0.02,
        "critical_min_anomaly_score": 0.9,
    }
}


def test_no_hot_region_means_none():
    anomaly_map = np.zeros((256, 256), dtype=np.float32)
    regions = extract_regions(anomaly_map, map_threshold=0.5)
    assert regions == []
    assert classify_severity(0.1, regions, RULES) == "none"


def test_small_region_is_minor():
    anomaly_map = np.zeros((256, 256), dtype=np.float32)
    anomaly_map[100:110, 100:110] = 0.9  # 100 px / 65536 ~= 0.0015
    regions = extract_regions(anomaly_map, map_threshold=0.5)
    assert len(regions) == 1
    assert classify_severity(0.4, regions, RULES) == "minor"


def test_large_region_is_major():
    anomaly_map = np.zeros((256, 256), dtype=np.float32)
    anomaly_map[100:140, 100:140] = 0.9  # 1600 px ~= 0.024
    regions = extract_regions(anomaly_map, map_threshold=0.5)
    assert classify_severity(0.4, regions, RULES) in {"major", "critical"}


def test_high_score_is_critical():
    regions = [DefectRegion(0, 0, 4, 4, 0.0002, 0.95)]
    assert classify_severity(0.95, regions, RULES) == "critical"


def test_region_count_is_capped():
    anomaly_map = np.zeros((256, 256), dtype=np.float32)
    for i in range(20):
        y, x = divmod(i * 10, 256)
        anomaly_map[y : y + 4, x : x + 4] = 0.9
    regions = extract_regions(anomaly_map, map_threshold=0.5, max_regions=5)
    assert len(regions) <= 5
