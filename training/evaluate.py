"""Evaluate the exported ONNX detector on the untouched official MVTec test set.

Reports image AUROC, pixel AUROC, F1 at the calibrated threshold and a
per-defect-type detection rate.  Metrics are written to
``training/reports/<category>_test_metrics.json``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from common import (
    CATEGORIES,
    EXPORTS_DIR,
    PREPARED_ROOT,
    load_json,
    report_path,
    save_json,
)
from onnx_runner import OnnxDetector


def evaluate(category: str) -> dict:
    onnx_path = EXPORTS_DIR / f"efficientad_{category}.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"missing {onnx_path}; run train.py first")

    thresholds_path = report_path(f"{category}_thresholds")
    if not thresholds_path.is_file():
        raise FileNotFoundError(f"missing {thresholds_path}; run calibrate.py first")
    thresholds = load_json(thresholds_path)
    image_threshold = float(thresholds["image_threshold"])

    test_root = PREPARED_ROOT / category / "test"
    mask_root = PREPARED_ROOT / category / "ground_truth"
    detector = OnnxDetector(onnx_path)

    labels: list[int] = []
    scores: list[float] = []
    per_type_total: dict[str, int] = defaultdict(int)
    per_type_hit: dict[str, int] = defaultdict(int)

    pixel_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []

    for defect_dir in sorted(test_root.iterdir()):
        if not defect_dir.is_dir():
            continue
        defect_type = defect_dir.name
        for image_path in sorted(defect_dir.iterdir()):
            if not image_path.is_file():
                continue
            score, anomaly_map = detector.predict_path(image_path)

            is_defect = 0 if defect_type == "good" else 1
            labels.append(is_defect)
            scores.append(score)
            if is_defect:
                per_type_total[defect_type] += 1
                if score >= image_threshold:
                    per_type_hit[defect_type] += 1

                mask_path = mask_root / defect_type / f"{image_path.stem}_mask.png"
                if mask_path.is_file():
                    import cv2

                    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if mask is not None:
                        mask = (mask > 0).astype(np.uint8)
                        if mask.shape != anomaly_map.shape:
                            mask = cv2.resize(mask, anomaly_map.shape[::-1], interpolation=cv2.INTER_NEAREST)
                        pixel_scores.append(anomaly_map.reshape(-1))
                        pixel_labels.append(mask.reshape(-1))

    from sklearn.metrics import roc_auc_score

    image_auroc = float(roc_auc_score(labels, scores))
    predicted = [1 if score >= image_threshold else 0 for score in scores]
    tp = sum(1 for p, y in zip(predicted, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(predicted, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(predicted, labels) if p == 0 and y == 1)
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0

    pixel_auroc = None
    if pixel_scores:
        all_scores = np.concatenate(pixel_scores)
        all_labels = np.concatenate(pixel_labels)
        if all_scores.size > 2_000_000:
            rng = np.random.default_rng(0)
            idx = rng.choice(all_scores.size, 2_000_000, replace=False)
            all_scores, all_labels = all_scores[idx], all_labels[idx]
        pixel_auroc = float(roc_auc_score(all_labels, all_scores))

    payload = {
        "category": category,
        "onnx": str(onnx_path),
        "image_threshold": image_threshold,
        "image_auroc": round(image_auroc, 4),
        "pixel_auroc": round(pixel_auroc, 4) if pixel_auroc is not None else None,
        "f1_at_threshold": round(f1, 4),
        "counts": {"total": len(labels), "defective": sum(labels), "good": labels.count(0)},
        "per_defect_recall": {
            name: round(per_type_hit[name] / per_type_total[name], 3) for name in sorted(per_type_total)
        },
        "confusion": {"tp": tp, "fp": fp, "fn": fn},
    }
    save_json(payload, report_path(f"{category}_test_metrics"))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=(*CATEGORIES, "all"), default="all")
    args = parser.parse_args()

    categories = CATEGORIES if args.category == "all" else (args.category,)
    for category in categories:
        payload = evaluate(category)
        print(
            f"{category}: image_AUROC={payload['image_auroc']:.4f} "
            f"pixel_AUROC={payload['pixel_auroc']} "
            f"F1={payload['f1_at_threshold']:.3f} "
            f"recall={payload['per_defect_recall']}"
        )


if __name__ == "__main__":
    main()
