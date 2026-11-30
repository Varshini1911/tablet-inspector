"""Calibrate image and heatmap thresholds on held-out good + synthetic defects.

Inputs
------
* ``<prepared>/<category>/calib/good``       - held-out defect-free images
* ``<TABLET_DATA>/calib_synth/<category>``   - CutPaste defects (see synth_defects.py)
* ``<exports>/efficientad_<category>.onnx``  - the same artefact Android runs

Output
------
``training/reports/<category>_thresholds.json`` with the image-level threshold,
the heatmap threshold used for localisation, and the calibration F1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import (
    CATEGORIES,
    EXPORTS_DIR,
    PREPARED_ROOT,
    TABLET_DATA,
    report_path,
    save_json,
)
from onnx_runner import OnnxDetector


def best_f1_threshold(good_scores: list[float], defect_scores: list[float]) -> tuple[float, float]:
    values = sorted(set(good_scores + defect_scores))
    if len(values) < 2:
        return (values[0] if values else 0.5), 0.0
    candidates = [(a + b) / 2 for a, b in zip(values, values[1:])]
    candidates += [values[0] - 1e-6, values[-1] + 1e-6]

    best_threshold, best_f1 = candidates[0], -1.0
    for threshold in candidates:
        tp = sum(score >= threshold for score in defect_scores)
        fn = len(defect_scores) - tp
        fp = sum(score >= threshold for score in good_scores)
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1
    return float(best_threshold), float(best_f1)


def calibrate(category: str) -> dict:
    onnx_path = EXPORTS_DIR / f"efficientad_{category}.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"missing {onnx_path}; run train.py first")
    detector = OnnxDetector(onnx_path)

    calib_dir = PREPARED_ROOT / category / "calib" / "good"
    synth_dir = TABLET_DATA / "calib_synth" / category
    good_images = sorted(calib_dir.iterdir())
    synth_images = sorted(synth_dir.glob("*.png")) if synth_dir.is_dir() else []
    if not synth_images:
        raise FileNotFoundError(f"no synthetic defects in {synth_dir}; run synth_defects.py")

    good_scores: list[float] = []
    pixel_samples: list[np.ndarray] = []
    good_map_maxes: list[float] = []
    for image_path in good_images:
        score, anomaly_map = detector.predict_path(image_path)
        good_scores.append(score)
        good_map_maxes.append(float(anomaly_map.max()))
        flat = anomaly_map.reshape(-1)
        if flat.size > 4096:
            flat = np.random.default_rng(0).choice(flat, 4096, replace=False)
        pixel_samples.append(flat)

    defect_scores: list[float] = []
    for image_path in synth_images:
        score, _ = detector.predict_path(image_path)
        defect_scores.append(score)

    image_threshold, f1 = best_f1_threshold(good_scores, defect_scores)
    pooled_pixels = np.concatenate(pixel_samples) if pixel_samples else np.array([0.0], dtype=np.float32)
    # A good image's hottest pixel is the practical floor for localisation.  The
    # pooled-pixel quantile collapses to zero because most of a tablet is flat.
    map_threshold = max(
        float(np.quantile(good_map_maxes, 0.99)) * 1.1,
        float(np.quantile(pooled_pixels, 0.999)),
        1e-3,
    )

    payload = {
        "category": category,
        "onnx": str(onnx_path),
        "calib_good_count": len(good_scores),
        "synth_count": len(defect_scores),
        "image_threshold": round(image_threshold, 6),
        "map_threshold": round(map_threshold, 8),
        "calib_f1": round(f1, 4),
        "good_score_p95": round(float(np.quantile(good_scores, 0.95)), 6),
        "good_score_max": round(float(np.max(good_scores)), 6),
        "synth_score_p50": round(float(np.median(defect_scores)), 6),
    }
    save_json(payload, report_path(f"{category}_thresholds"))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=(*CATEGORIES, "all"), default="all")
    args = parser.parse_args()

    categories = CATEGORIES if args.category == "all" else (args.category,)
    for category in categories:
        payload = calibrate(category)
        print(
            f"{category}: image_threshold={payload['image_threshold']:.4f} "
            f"map_threshold={payload['map_threshold']:.6f} "
            f"calib_F1={payload['calib_f1']:.3f} "
            f"(good p95={payload['good_score_p95']:.4f}, synth p50={payload['synth_score_p50']:.4f})"
        )


if __name__ == "__main__":
    main()
