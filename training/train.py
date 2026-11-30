"""Train EfficientAD-S on defect-free tablet/capsule images.

Usage::

    python training/train.py --category pill --epochs 20

Training uses only ``train/good`` from the prepared split (see
``prepare_split.py``).  The official MVTec test set is evaluated afterwards and
is never seen during fitting.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

from common import (
    EXPORTS_DIR,
    IMAGE_SIZE,
    IMAGENETTE_DIR,
    MODELS_DIR,
    PREPARED_ROOT,
    REPORTS_DIR,
    checkpoint_path,
    inference_checkpoint_path,
    ensure_dirs,
    report_path,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=("pill", "capsule"), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--limit-train-batches", type=float, default=1.0)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--no-export", action="store_true", help="skip the ONNX export step")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="fine-tune from this checkpoint instead of training from scratch",
    )
    parser.add_argument(
        "--reset-normalization",
        action="store_true",
        help="recompute mean/std and map quantiles on the new training data",
    )
    parser.add_argument("--precision", default="32-true", help="Lightning precision, e.g. 16-mixed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    seed_everything()

    import torch
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import EfficientAd

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    results_dir = args.results_dir or (REPORTS_DIR / f"run_{args.category}")
    results_dir.mkdir(parents=True, exist_ok=True)

    datamodule = MVTecAD(
        root=PREPARED_ROOT,
        category=args.category,
        train_batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        val_split_mode="from_train",
        val_split_ratio=0.1,
    )

    if args.init_checkpoint is not None:
        print(f"[train] fine-tuning from {args.init_checkpoint}", flush=True)
        try:
            model = EfficientAd.load_from_checkpoint(
                args.init_checkpoint, map_location="cpu", weights_only=False
            )
        except TypeError:
            model = EfficientAd.load_from_checkpoint(args.init_checkpoint, map_location="cpu")
        model.lr = args.lr
        if args.reset_normalization:
            # The old statistics describe the tight MVTec framing; recompute them
            # on the augmented set so the maps are not pre-scaled to the old domain.
            with torch.no_grad():
                for key in ("mean", "std"):
                    model.model.mean_std[key].zero_()
                for key in ("qa_st", "qb_st", "qa_ae", "qb_ae"):
                    model.model.quantiles[key].zero_()
    else:
        model = EfficientAd(
            model_size="small",
            lr=args.lr,
            imagenet_dir=IMAGENETTE_DIR,
        )

    engine = Engine(
        max_epochs=args.epochs,
        accelerator=accelerator,
        devices=1,
        default_root_dir=results_dir,
        logger=False,
        enable_progress_bar=True,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_train_batches=args.limit_train_batches,
        precision=args.precision,
    )

    print(f"[train] {args.category}: {args.epochs} epochs on {accelerator}", flush=True)
    engine.fit(model=model, datamodule=datamodule)

    ckpt = Path(engine.best_model_path or "")
    if not ckpt.is_file():
        raise RuntimeError("training finished but no checkpoint was produced")
    target = checkpoint_path(args.category)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, target)
    shutil.copy2(ckpt, inference_checkpoint_path(args.category))
    print(f"[train] checkpoint -> {target}", flush=True)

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
            print(f"[train] onnx -> {onnx_path}", flush=True)
        except Exception as exc:  # keep the trained checkpoint even if export fails
            export_info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[train] ONNX export failed: {exc}", flush=True)

    payload = {
        "category": args.category,
        "epochs": args.epochs,
        "image_size": list(IMAGE_SIZE),
        "accelerator": accelerator,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(target),
        "test_metrics": metrics,
        "onnx_export": export_info,
    }
    out = save_json(payload, report_path(f"{args.category}_train_test"))
    print(f"[train] metrics -> {out}", flush=True)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
