"""Cross-dataset validation of the exported detector.

The MVTec test split measures in-domain accuracy.  This script measures how the
same ONNX graph behaves on a *different* source of pharmaceutical images
(PharmaVision, CC BY 4.0).  It reports two numbers:

* ``zeroshot`` - the MVTec-calibrated threshold applied unchanged.  This is what
  the phone would do if a new product appeared on the line.
* ``recalibrated`` - a threshold fitted on the external validation split, then
  scored on the external test split.  This separates "the score ordering is
  wrong" (domain shift) from "the threshold is wrong" (decision shift).

Results are written to ``training/reports/<category>_<dataset>_external.json``
together with a per-image CSV.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common import (
    CATEGORIES,
    EXPORTS_DIR,
    PROJECT_ROOT,
    TABLET_DATA,
    load_json,
    report_path,
    save_json,
)
from onnx_runner import OnnxDetector

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_LABELS = {"normal": 0, "defective": 1}

DATASET_ROOTS = {
    "pharmavision": TABLET_DATA / "external" / "pharmavision" / "PharmaVision",
}


def collect(root: Path, split: str) -> list[tuple[Path, int]]:
    """Return ``(path, label)`` pairs for ``normal`` and ``defective`` folders."""
    pairs: list[tuple[Path, int]] = []
    for class_name, label in CLASS_LABELS.items():
        class_dir = root / split / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"missing {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                pairs.append((path, label))
    return pairs


def score_pairs(detector: OnnxDetector, pairs: list[tuple[Path, int]]) -> tuple[list[float], list[int], list[str]]:
    scores: list[float] = []
    labels: list[int] = []
    names: list[str] = []
    total = len(pairs)
    for index, (path, label) in enumerate(pairs, start=1):
        score, _ = detector.predict_path(path)
        scores.append(score)
        labels.append(label)
        names.append(str(path.relative_to(path.parents[2])))
        if index % 25 == 0 or index == total:
            print(f"  scored {index}/{total}", flush=True)
    return scores, labels, names


def confusion(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    positive = labels == 1
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & ~positive))
    fn = int(np.sum(~predicted & positive))
    tn = int(np.sum(~predicted & ~positive))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    accuracy = (tp + tn) / max(len(labels), 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold that maximises F1 on the supplied split."""
    candidates = np.unique(np.round(scores, 4))
    best_threshold = float(candidates[0])
    best = -1.0
    for threshold in candidates:
        f1 = confusion(labels, scores, float(threshold))["f1"]
        if f1 > best:
            best, best_threshold = f1, float(threshold)
    return best_threshold, best


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


def run(category: str, dataset: str, split: str, calib_split: str) -> dict:
    onnx_path = EXPORTS_DIR / f"efficientad_{category}.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"missing {onnx_path}; run train.py first")

    thresholds_path = report_path(f"{category}_thresholds")
    if not thresholds_path.is_file():
        raise FileNotFoundError(f"missing {thresholds_path}; run calibrate.py first")
    mvtec_threshold = float(load_json(thresholds_path)["image_threshold"])

    root = DATASET_ROOTS.get(dataset)
    if root is None:
        raise SystemExit(f"unknown dataset {dataset!r}; known: {sorted(DATASET_ROOTS)}")

    detector = OnnxDetector(onnx_path)

    print(f"[external] {dataset} {calib_split} split", flush=True)
    calib_scores, calib_labels, _ = score_pairs(detector, collect(root, calib_split))
    calib_scores_a = np.asarray(calib_scores)
    calib_labels_a = np.asarray(calib_labels)
    tuned_threshold, tuned_f1 = best_f1_threshold(calib_labels_a, calib_scores_a)

    print(f"[external] {dataset} {split} split", flush=True)
    scores, labels, names = score_pairs(detector, collect(root, split))
    scores_a = np.asarray(scores)
    labels_a = np.asarray(labels)

    payload = {
        "category": category,
        "dataset": dataset,
        "dataset_root": str(root),
        "onnx": str(onnx_path),
        "split": split,
        "calibration_split": calib_split,
        "counts": {
            "total": int(len(labels_a)),
            "normal": int(np.sum(labels_a == 0)),
            "defective": int(np.sum(labels_a == 1)),
        },
        "zeroshot": {
            "threshold": round(mvtec_threshold, 6),
            "image_auroc": round(auroc(labels_a, scores_a), 4),
            **confusion(labels_a, scores_a, mvtec_threshold),
        },
        "recalibrated": {
            "threshold": round(tuned_threshold, 6),
            "calibration_f1": round(tuned_f1, 4),
            "calibration_auroc": round(auroc(calib_labels_a, calib_scores_a), 4),
            "test_image_auroc": round(auroc(labels_a, scores_a), 4),
            **confusion(labels_a, scores_a, tuned_threshold),
        },
        "note": (
            "The detector was trained on MVTec defect-free images only. PharmaVision "
            "contains several tablet products and a smartphone camera, so this is a "
            "domain-shift test, not an in-domain accuracy claim."
        ),
    }

    save_json(payload, report_path(f"{category}_{dataset}_external"))

    csv_path = report_path(f"{category}_{dataset}_scores").with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "label", "score", "predicted_zeroshot"])
        for name, label, score in zip(names, labels, scores):
            writer.writerow([name, label, round(score, 6), int(score >= mvtec_threshold)])

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=CATEGORIES, default="pill")
    parser.add_argument("--dataset", choices=sorted(DATASET_ROOTS), default="pharmavision")
    parser.add_argument("--split", default="Test")
    parser.add_argument("--calib-split", default="Val")
    args = parser.parse_args()

    payload = run(args.category, args.dataset, args.split, args.calib_split)

    zero = payload["zeroshot"]
    tuned = payload["recalibrated"]
    print()
    print(f"{args.dataset} / {args.split} ({payload['counts']['total']} images)")
    print(f"  zero-shot   threshold={zero['threshold']:.4f}  AUROC={zero['image_auroc']:.4f}  F1={zero['f1']:.4f}  recall={zero['recall']:.4f}  specificity={zero['specificity']:.4f}")
    print(f"  recalibrated threshold={tuned['threshold']:.4f}  AUROC={tuned['test_image_auroc']:.4f}  F1={tuned['f1']:.4f}  recall={tuned['recall']:.4f}  specificity={tuned['specificity']:.4f}")
    print(f"  wrote {report_path(f'{args.category}_{args.dataset}_external')}")


if __name__ == "__main__":
    main()
