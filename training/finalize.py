"""Finalise an existing checkpoint: test on the official split + export ONNX.

Useful when a long training run is stopped early, or when the export step needs
to be retried without retraining.

Usage::

    python training/finalize.py --category pill
    python training/finalize.py --category pill --ckpt data/models/efficientad_pill.ckpt
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

from common import (
    EXPORTS_DIR,
    IMAGE_SIZE,
    PREPARED_ROOT,
    checkpoint_path,
    ensure_dirs,
    report_path,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=("pill", "capsule"), required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--no-export", action="store_true")
    return parser.parse_args()


def load_model(ckpt: Path):
    from anomalib.models import EfficientAd

    try:
        return EfficientAd.load_from_checkpoint(ckpt, map_location="cpu")
    except Exception:
        # Older checkpoints may carry non-tensor objects in hparams.
        return EfficientAd.load_from_checkpoint(ckpt, map_location="cpu", weights_only=False)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    ckpt = args.ckpt or checkpoint_path(args.category)
    if not ckpt.is_file():
        raise SystemExit(f"missing checkpoint {ckpt}")

    from anomalib.data import MVTecAD
    from anomalib.engine import Engine

    model = load_model(ckpt)
    datamodule = MVTecAD(
        root=PREPARED_ROOT,
        category=args.category,
        train_batch_size=1,
        eval_batch_size=4,
        num_workers=4,
        val_split_mode="from_train",
        val_split_ratio=0.1,
    )
    engine = Engine(
        accelerator="auto",
        devices=1,
        logger=False,
        enable_progress_bar=True,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )

    metrics = engine.test(model=model, datamodule=datamodule)

    export_info: dict = {"status": "skipped"}
    if not args.no_export:
        try:
            onnx_path = engine.export(
                model=model,
                export_type="onnx",
                export_root=EXPORTS_DIR,
                model_file_name=f"efficientad_{args.category}",
                input_size=IMAGE_SIZE,
            )
            stable = EXPORTS_DIR / f"efficientad_{args.category}.onnx"
            if Path(onnx_path) != stable:
                shutil.copy2(onnx_path, stable)
                onnx_path = stable
            export_info = {"status": "ok", "path": str(onnx_path)}
            print(f"[finalize] onnx -> {onnx_path}", flush=True)
        except Exception as exc:
            export_info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[finalize] ONNX export failed: {exc}", flush=True)

    payload = {
        "category": args.category,
        "checkpoint": str(ckpt),
        "finalised_at": datetime.now(timezone.utc).isoformat(),
        "test_metrics": metrics,
        "onnx_export": export_info,
    }
    out = save_json(payload, report_path(f"{args.category}_final_metrics"))
    print(f"[finalize] metrics -> {out}", flush=True)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
