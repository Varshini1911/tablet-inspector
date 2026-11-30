#!/usr/bin/env python3
"""Check that the environment and datasets are ready for the pipeline."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "training"))

from common import (  # noqa: E402
    CATEGORIES,
    IMAGENETTE_DIR,
    MVTEC_ROOT,
    TABLET_DATA,
)


def main() -> int:
    problems: list[str] = []

    print(f"project      : {PROJECT_ROOT}")
    print(f"TABLET_DATA  : {TABLET_DATA}")
    print(f"MVTec root   : {MVTEC_ROOT}")
    print(f"ImageNette   : {IMAGENETTE_DIR}")

    try:
        import torch

        print(f"torch        : {torch.__version__} cuda={torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            problems.append("CUDA is not available; training will be slow on CPU")
    except ImportError:
        problems.append("torch is not installed")

    try:
        import anomalib

        print(f"anomalib     : {anomalib.__version__}")
    except ImportError:
        problems.append("anomalib is not installed")

    for category in CATEGORIES:
        good = MVTEC_ROOT / category / "train" / "good"
        count = len(list(good.glob("*.png"))) if good.is_dir() else 0
        print(f"{category:<13}: {count} training good images")
        if count == 0:
            problems.append(f"missing training images for {category} at {good}")

    if not IMAGENETTE_DIR.is_dir():
        problems.append(f"missing ImageNette at {IMAGENETTE_DIR}")
    elif not any(IMAGENETTE_DIR.iterdir()):
        problems.append(f"ImageNette directory is empty: {IMAGENETTE_DIR}")

    if problems:
        print("\nPROBLEMS")
        for problem in problems:
            print(f" - {problem}")
        return 1

    print("\nOK: environment looks ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
