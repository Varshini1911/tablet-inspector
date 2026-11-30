"""Shared paths and helpers for the tablet/capsule inspection pipeline.

Datasets live outside the source tree when TABLET_DATA is set; the sandbox used
for development keeps them under ``<project>/data`` (gitignored).  Every path is
resolved from the environment so nothing is hard-coded.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLET_DATA = Path(
    os.environ.get("TABLET_DATA", PROJECT_ROOT / "data")
).expanduser().resolve()

MVTEC_ROOT = Path(os.environ.get("MVTEC_AD", TABLET_DATA / "mvtec_ad")).expanduser()
PREPARED_ROOT = Path(
    os.environ.get("TABLET_PREPARED", TABLET_DATA / "prepared")
).expanduser()
IMAGENETTE_DIR = Path(
    os.environ.get(
        "TABLET_IMAGENETTE",
        TABLET_DATA / "imagenette" / "imagenette2-160" / "train",
    )
).expanduser()

MODELS_DIR = Path(
    os.environ.get("TABLET_MODELS", TABLET_DATA / "models")
).expanduser()
EXPORTS_DIR = Path(
    os.environ.get("TABLET_EXPORTS", TABLET_DATA / "exports")
).expanduser()

REPORTS_DIR = PROJECT_ROOT / "training" / "reports"

CATEGORIES = ("pill", "capsule")
IMAGE_SIZE = (256, 256)
SEED = 42

SOP_RULES_PATH = PROJECT_ROOT / "advisory" / "sop_rules.json"
SUMMARY_SCHEMA_PATH = PROJECT_ROOT / "advisory" / "summary_schema.json"
LLAMA_SCHEMA_PATH = PROJECT_ROOT / "advisory" / "llama_output_schema.json"

# anomalib's TorchInferencer refuses to unpickle checkpoints unless this is set.
# We only load checkpoints produced by training/train.py on this machine.
os.environ.setdefault("TRUST_REMOTE_CODE", "1")


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for path in (TABLET_DATA, PREPARED_ROOT, MODELS_DIR, EXPORTS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(payload: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def checkpoint_path(category: str) -> Path:
    return MODELS_DIR / f"efficientad_{category}.ckpt"


def inference_checkpoint_path(category: str) -> Path:
    """anomalib's TorchInferencer only accepts ``.pt``/``.pth``."""
    return MODELS_DIR / f"efficientad_{category}.pt"


def ensure_inference_checkpoint(category: str) -> Path:
    """Return a ``.pt`` checkpoint, copying the Lightning ``.ckpt`` if needed."""
    import shutil

    pt_path = inference_checkpoint_path(category)
    if pt_path.is_file():
        return pt_path
    ckpt = checkpoint_path(category)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"missing checkpoint {ckpt}; run training/train.py --category {category}"
        )
    shutil.copy2(ckpt, pt_path)
    return pt_path


def report_path(name: str) -> Path:
    return REPORTS_DIR / f"{name}.json"
