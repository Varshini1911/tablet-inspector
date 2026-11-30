#!/usr/bin/env bash
# End-to-end vision pipeline for one product.
# Usage: scripts/run_pipeline.sh pill [epochs]
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

CATEGORY="${1:-pill}"
EPOCHS="${2:-20}"

echo "==> 1/6 prepare split ($CATEGORY)"
python training/prepare_split.py --category "$CATEGORY"

echo "==> 2/6 train EfficientAD-S ($EPOCHS epochs)"
python training/train.py --category "$CATEGORY" --epochs "$EPOCHS"

echo "==> 3/6 synthetic defects for calibration"
python training/synth_defects.py --category "$CATEGORY" --per-image 1

echo "==> 4/6 calibrate thresholds"
python training/calibrate.py --category "$CATEGORY"

echo "==> 5/6 evaluate on the official test split"
python training/evaluate.py --category "$CATEGORY"

echo "==> 6/6 verify ONNX contract + CPU latency"
python export/verify_onnx.py --category "$CATEGORY"

echo "done: reports in training/reports/"
