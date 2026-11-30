"""Generate CutPaste-style synthetic defects for threshold calibration.

Synthetic images are written under ``<TABLET_DATA>/calib_synth/<category>/`` and
are never mixed into the official test set.  They only exist so the image-level
threshold can be chosen without touching MVTec's test split.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from common import CATEGORIES, PREPARED_ROOT, SEED, TABLET_DATA


def cut_paste(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Paste a rotated, slightly recoloured patch somewhere else in the image."""
    height, width = image.shape[:2]
    patch_w = rng.randint(max(16, width // 16), max(24, width // 5))
    patch_h = rng.randint(max(16, height // 16), max(24, height // 5))
    x0 = rng.randint(0, width - patch_w)
    y0 = rng.randint(0, height - patch_h)
    patch = image[y0 : y0 + patch_h, x0 : x0 + patch_w].copy()

    angle = rng.uniform(-30, 30)
    matrix = cv2.getRotationMatrix2D((patch_w / 2, patch_h / 2), angle, 1.0)
    patch = cv2.warpAffine(patch, matrix, (patch_w, patch_h), borderMode=cv2.BORDER_REFLECT)

    gain = rng.uniform(0.85, 1.15)
    patch = np.clip(patch.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    x1 = rng.randint(0, width - patch_w)
    y1 = rng.randint(0, height - patch_h)
    out = image.copy()
    out[y1 : y1 + patch_h, x1 : x1 + patch_w] = patch
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=(*CATEGORIES, "all"), default="all")
    parser.add_argument("--per-image", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    categories = CATEGORIES if args.category == "all" else (args.category,)
    for category in categories:
        source = PREPARED_ROOT / category / "calib" / "good"
        target = TABLET_DATA / "calib_synth" / category
        target.mkdir(parents=True, exist_ok=True)
        rng = random.Random(args.seed)
        count = 0
        for image_path in sorted(source.iterdir()):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            for index in range(args.per_image):
                out = cut_paste(image, rng)
                out_path = target / f"{image_path.stem}_synth{index}.png"
                cv2.imwrite(str(out_path), out)
                count += 1
        print(f"{category}: wrote {count} synthetic defects -> {target}")


if __name__ == "__main__":
    main()
