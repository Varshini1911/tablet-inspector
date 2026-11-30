"""Build masked single-pill crops from the public PharmaVision dataset.

Each photo goes through training/pill_roi.py (the mirror of the app's
PillRoi.kt), so the detector is trained on exactly what the app feeds it.

Layout written to $TABLET_DATA/prepared_pv/pharmavision/:
    train/good      Train/normal + Train_augmented/normal (fitting only)
    val/good        Val/normal       val/defective   Val/defective
    test/good       Test/normal      test/defective  Test/defective

Only defect-free images are used for fitting (AGENTS.md rule 4). Val and Test
are never seen during fitting.

Usage::

    python training/prepare_pharmavision.py
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

from PIL import Image

from common import TABLET_DATA
from pill_roi import all_crops

SOURCE = TABLET_DATA / "external" / "pharmavision" / "PharmaVision"
TARGET = TABLET_DATA / "prepared_pv" / "pharmavision"

SPLITS = {
    "train/good": ["Train/normal", "Train_augmented/normal"],
    "val/good": ["Val/normal"],
    "val/defective": ["Val/defective"],
    "test/good": ["Test/normal"],
    "test/defective": ["Test/defective"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args()

    if args.target.exists():
        shutil.rmtree(args.target)
    stats = {}
    for split, sources in SPLITS.items():
        out = args.target / split
        out.mkdir(parents=True, exist_ok=True)
        images = no_pill = crops = 0
        for source in sources:
            for path in sorted(glob.glob(str(args.source / source / "*"))):
                try:
                    image = Image.open(path).convert("RGB")
                except OSError:
                    continue
                images += 1
                # PharmaVision photos show one pill each; smaller blobs are
                # labels, text or debris, so keep only the largest pill.
                pills = all_crops(image, max_pills=1)
                if not pills:
                    no_pill += 1
                    continue
                stem = f"{Path(source).parent.name}_{Path(path).stem}"
                pills[0].save(out / f"{stem}.png")
                crops += 1
        stats[split] = {"images": images, "no_pill": no_pill, "crops": crops}
        print(f"[prepare] {split:15s} images={images:4d} no_pill={no_pill:3d} crops={crops:4d}", flush=True)
    (args.target / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
