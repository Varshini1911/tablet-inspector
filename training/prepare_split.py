"""Build a leak-free MVTec split for EfficientAD.

The official test set is never touched.  A stratified holdout of the *training*
good images (default 20%) becomes the calibration set used by
``calibrate.py``; the remaining 80% is what the detector trains on.

Output layout (hard links, no image copies)::

    <prepared>/<category>/train/good/*.png
    <prepared>/<category>/calib/good/*.png
    <prepared>/<category>/test/<defect>/*.png
    <prepared>/<category>/ground_truth/<defect>/*_mask.png
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

from common import CATEGORIES, MVTEC_ROOT, PREPARED_ROOT, SEED, ensure_dirs, save_json


def _link(src: Path, dst: Path) -> None:
    """Hard-link a file into the prepared tree (symlinks are rejected by anomalib).

    anomalib validates that every sample resolves inside the dataset root, so a
    symlink pointing back at ``mvtec_ad`` would be filtered out.  Hard links keep
    the file inside the root without duplicating bytes; fall back to a copy if
    the filesystem refuses.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file())


def prepare_category(category: str, holdout_ratio: float, seed: int) -> dict:
    src = MVTEC_ROOT / category
    if not (src / "train" / "good").is_dir():
        raise FileNotFoundError(f"missing {src / 'train' / 'good'}")

    dst = PREPARED_ROOT / category
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    good = _image_files(src / "train" / "good")
    rng = random.Random(seed)
    rng.shuffle(good)
    n_holdout = max(1, int(round(len(good) * holdout_ratio)))
    holdout, train = good[:n_holdout], good[n_holdout:]

    for image in train:
        _link(image, dst / "train" / "good" / image.name)
    for image in holdout:
        _link(image, dst / "calib" / "good" / image.name)

    for split_dir in sorted((src / "test").iterdir()):
        if not split_dir.is_dir():
            continue
        for image in _image_files(split_dir):
            _link(image, dst / "test" / split_dir.name / image.name)

    mask_root = src / "ground_truth"
    if mask_root.is_dir():
        for mask in sorted(mask_root.rglob("*.png")):
            _link(mask, dst / "ground_truth" / mask.relative_to(mask_root))

    return {
        "category": category,
        "train_good": len(train),
        "calib_good": len(holdout),
        "test_good": len(_image_files(src / "test" / "good")),
        "defect_types": sorted(p.name for p in (src / "test").iterdir() if p.is_dir() and p.name != "good"),
        "seed": seed,
        "holdout_ratio": holdout_ratio,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=(*CATEGORIES, "all"), default="all")
    parser.add_argument("--holdout-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    ensure_dirs()
    categories = CATEGORIES if args.category == "all" else (args.category,)
    manifest = [prepare_category(c, args.holdout_ratio, args.seed) for c in categories]
    save_json(manifest, PREPARED_ROOT / "split_manifest.json")
    for entry in manifest:
        print(
            f"{entry['category']}: train={entry['train_good']} "
            f"calib={entry['calib_good']} test_good={entry['test_good']} "
            f"defects={entry['defect_types']}"
        )


if __name__ == "__main__":
    main()
