"""Train EfficientAD-S on masked defect-free PharmaVision pills.

The MVTec model only knows one pill type, so every other pill scores 1.0.
This trains on real photos of many good pills (prepared by
prepare_pharmavision.py with the app's own crop/mask), fits only on
``train/good`` (AGENTS.md rule 4), and uses ``val/`` for validation.
``test/`` is never used here; evaluate it afterwards with
eval_pharmavision.py.

Usage::

    python training/train_pharmavision.py --epochs 6
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

from common import EXPORTS_DIR, IMAGE_SIZE, IMAGENETTE_DIR, MODELS_DIR, REPORTS_DIR, TABLET_DATA, save_json, seed_everything

DATA = TABLET_DATA / "prepared_pv" / "pharmavision"
NAME = "pharmavision"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)  # worker processes need sockets
    parser.add_argument("--limit-train-batches", type=float, default=1.0)
    args = parser.parse_args()
    seed_everything()

    import torch
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import EfficientAd

    torch.set_num_threads(12)
    datamodule = Folder(
        name=NAME,
        root=DATA,
        normal_dir="train/good",
        abnormal_dir="val/defective",
        normal_test_dir="val/good",
        train_batch_size=1,  # EfficientAD requires batch size 1
        eval_batch_size=8,
        num_workers=args.num_workers,
        val_split_mode="same_as_test",
        seed=42,
    )
    model = EfficientAd(model_size="small", lr=args.lr, imagenet_dir=IMAGENETTE_DIR)
    results = REPORTS_DIR / f"run_{NAME}"
    engine = Engine(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=results,
        logger=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_train_batches=args.limit_train_batches,
    )
    engine.fit(model=model, datamodule=datamodule)

    ckpt = Path(engine.trainer.checkpoint_callback.best_model_path or engine.trainer.checkpoint_callback.last_model_path or "")
    target = MODELS_DIR / f"efficientad_{NAME}.ckpt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if ckpt.is_file():
        shutil.copy2(ckpt, target)
    else:
        engine.trainer.save_checkpoint(target)
    print(f"[train] checkpoint -> {target}", flush=True)

    val_metrics = engine.test(model=model, datamodule=datamodule)
    onnx = engine.export(
        model=model,
        export_type="onnx",
        export_root=EXPORTS_DIR / NAME,
        model_file_name=f"efficientad_{NAME}",
        input_size=IMAGE_SIZE,
    )
    print(f"[train] onnx -> {onnx}", flush=True)
    save_json(
        {
            "dataset": "PharmaVision (masked, largest pill per photo)",
            "epochs": args.epochs,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(target),
            "onnx": str(onnx),
            "val_metrics": val_metrics,
        },
        REPORTS_DIR / f"{NAME}_train.json",
    )


if __name__ == "__main__":
    main()
