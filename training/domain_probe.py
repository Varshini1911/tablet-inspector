"""Probe why the MVTec-trained detector fails on PharmaVision images.

MVTec images are 800x800 with the tablet on a black background.  PharmaVision
images are phone photos with arbitrary backgrounds, so resizing the whole frame
to 256x256 makes background dominate the input.  This script compares three
preprocessing strategies:

1. ``full``    - current behaviour (resize whole frame)
2. ``center``  - central square crop (tablet is roughly centred)
3. ``contour`` - Otsu + largest external contour bounding box

Run from the ``training`` directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from external_validate import DATASET_ROOTS, collect
from onnx_runner import OnnxDetector


def center_crop(image: np.ndarray, fraction: float = 0.7) -> np.ndarray:
    h, w = image.shape[:2]
    side = int(min(h, w) * fraction)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return image[y0 : y0 + side, x0 : x0 + side]


def contour_crop(image: np.ndarray, pad: float = 0.12) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.02 * image.shape[0] * image.shape[1]:
        return image
    x, y, w, h = cv2.boundingRect(largest)
    px = int(w * pad)
    py = int(h * pad)
    x0 = max(0, x - px)
    y0 = max(0, y - py)
    x1 = min(image.shape[1], x + w + px)
    y1 = min(image.shape[0], y + h + py)
    return image[y0:y1, x0:x1]


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="pill")
    parser.add_argument("--dataset", default="pharmavision")
    parser.add_argument("--split", default="Test")
    args = parser.parse_args()

    detector = OnnxDetector(Path("../data/exports") / f"efficientad_{args.category}.onnx")
    pairs = collect(DATASET_ROOTS[args.dataset], args.split)
    labels = np.asarray([label for _, label in pairs])

    strategies = {
        "full": lambda image: image,
        "center": center_crop,
        "contour": contour_crop,
    }
    print(f"{args.dataset}/{args.split}: {len(pairs)} images")
    for name, transform in strategies.items():
        scores = []
        for path, _ in pairs:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            scores.append(detector.predict(transform(image))[0])
        scores_a = np.asarray(scores)
        print(
            f"  {name:8s} AUROC={auroc(labels, scores_a):.4f} "
            f"mean_good={scores_a[labels == 0].mean():.4f} "
            f"mean_defect={scores_a[labels == 1].mean():.4f} "
            f"unique={len(np.unique(np.round(scores_a, 4)))}"
        )


if __name__ == "__main__":
    main()
