"""Evaluate an exported EfficientAD model on domain-augmented test images.

The official MVTec test set uses the same tight framing as training, so it says
nothing about how the model behaves on a phone/tray frame.  This script
composites each labelled test pill at random positions, scales, rotations and
backgrounds (the same augmentation used for fine-tuning) and reports AUROC and
per-type recall.  It also reports the original, un-augmented scores as a
baseline.

Usage::

    python training/eval_domain.py --onnx data/exports/efficientad_pill.onnx
    python training/eval_domain.py --onnx data/exports_ft/efficientad_pill.onnx --variants 5
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

import augment_domain as aug
from common import PREPARED_ROOT

CATEGORY = "pill"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed-offset", type=int, default=500_000)
    parser.add_argument("--threshold", type=float, default=None)
    return parser.parse_args()


def load_session(path: Path):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]
    return session, input_name, output_names


def score(session, input_name, output_names, image: Image.Image) -> float:
    array = np.asarray(image.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    outputs = dict(
        zip(output_names, session.run(None, {input_name: np.transpose(array, (2, 0, 1))[None]}))
    )
    return float(np.asarray(outputs["pred_score"]).ravel()[0])


def main() -> None:
    args = parse_args()
    session, input_name, output_names = load_session(args.onnx)
    test_root = PREPARED_ROOT / CATEGORY / "test"
    good_files = sorted(glob.glob(str(test_root / "good" / "*.png")))
    defect_dirs = sorted(path for path in test_root.iterdir() if path.is_dir() and path.name != "good")
    if not good_files or not defect_dirs:
        raise SystemExit(f"missing test images under {test_root}")

    def score_set(files: list[str], variant: int) -> np.ndarray:
        values = []
        for index, path in enumerate(files):
            image = aug._make_one((args.seed_offset + index, variant, path))
            values.append(score(session, input_name, output_names, image))
        return np.asarray(values)

    print(f"[eval] model   {args.onnx}")
    print(f"[eval] good    {len(good_files)} images, {args.variants} augmented variants each")

    original_good = np.asarray(
        [score(session, input_name, output_names, Image.open(path)) for path in good_files]
    )
    augmented_good = np.stack([score_set(good_files, v) for v in range(args.variants)])

    threshold = args.threshold
    if threshold is None:
        threshold = float(np.percentile(augmented_good, 99.0))
    print(
        f"[eval] good scores: original p50={np.median(original_good):.3f} "
        f"p99={np.percentile(original_good, 99):.3f} | "
        f"augmented p50={np.median(augmented_good):.3f} "
        f"p99={np.percentile(augmented_good, 99):.3f} -> threshold {threshold:.3f}"
    )

    all_scores = []
    all_labels = []
    print(f"{'defect':18s} {'n':>4s} {'AUROC':>7s} {'recall':>7s} {'p50':>6s}")
    for directory in defect_dirs:
        files = sorted(glob.glob(str(directory / "*.png")))
        if not files:
            continue
        augmented = np.stack([score_set(files, v) for v in range(args.variants)])
        # Image-level score = mean over augmentations: a real defect should be
        # visible in most framings, while framing noise averages out.
        image_scores = augmented.mean(axis=0)
        good_reference = augmented_good.mean(axis=0)
        try:
            auroc = roc_auc_score(
                np.concatenate([np.zeros_like(good_reference), np.ones_like(image_scores)]),
                np.concatenate([good_reference, image_scores]),
            )
        except ValueError:
            auroc = float("nan")
        recall = float(np.mean(image_scores > threshold))
        print(
            f"{directory.name:18s} {len(files):4d} {auroc:7.3f} {recall:7.2f} "
            f"{np.median(image_scores):6.3f}"
        )
        all_scores.append(image_scores)
        all_labels.append(np.ones_like(image_scores))

    good_reference = augmented_good.mean(axis=0)
    try:
        overall = roc_auc_score(
            np.concatenate([np.zeros_like(good_reference)] + all_labels),
            np.concatenate([good_reference] + all_scores),
        )
        print(f"[eval] overall image AUROC (augmented, mean over variants): {overall:.4f}")
    except ValueError:
        pass
    print(f"[eval] good false-positive rate at threshold: {np.mean(good_reference > threshold):.3f}")


if __name__ == "__main__":
    main()
