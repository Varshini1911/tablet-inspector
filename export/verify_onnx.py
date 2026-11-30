"""Verify an exported EfficientAD ONNX model and print its I/O contract.

The Android app needs the exact input name/layout and output names, so this
script reports them, checks that an anomaly map is produced, and measures CPU
latency on a sample image.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import EXPORTS_DIR, MVTEC_ROOT, report_path, save_json
from onnx_runner import OnnxDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=("pill", "capsule"), required=True)
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--sample", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    onnx_path = args.onnx or (EXPORTS_DIR / f"efficientad_{args.category}.onnx")
    if not onnx_path.is_file():
        raise SystemExit(f"missing {onnx_path}; train with export enabled")

    detector = OnnxDetector(onnx_path)
    session = detector.session
    contract = {
        "model": str(onnx_path),
        "size_bytes": onnx_path.stat().st_size,
        "inputs": [
            {"name": i.name, "shape": i.shape, "type": i.type} for i in session.get_inputs()
        ],
        "outputs": [
            {"name": o.name, "shape": o.shape, "type": o.type} for o in session.get_outputs()
        ],
        "preprocessing": "RGB, resize to input HxW, float32 in [0,1], NCHW",
        "providers": session.get_providers(),
    }
    print("INPUT CONTRACT")
    for item in contract["inputs"]:
        print(" ", item)
    print("OUTPUT CONTRACT")
    for item in contract["outputs"]:
        print(" ", item)

    sample = args.sample
    if sample is None:
        candidates = sorted((MVTEC_ROOT / args.category / "test" / "good").glob("*.png"))
        sample = candidates[0]

    import cv2

    image = cv2.imread(str(sample), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {sample}")

    detector.predict(image)  # warm-up
    detector.predict(image)

    timings = []
    for _ in range(args.runs):
        start = time.perf_counter()
        score, anomaly_map = detector.predict(image)
        timings.append((time.perf_counter() - start) * 1000)

    stats = {
        "latency_ms_mean": round(float(np.mean(timings)), 2),
        "latency_ms_p95": round(float(np.percentile(timings, 95)), 2),
        "runs": args.runs,
    }
    print("LATENCY (CPU)", stats)
    print("SAMPLE", {"score": round(score, 4), "map_max": round(float(anomaly_map.max()), 4)})

    payload = {**contract, "latency": stats, "sample": str(sample)}
    out = save_json(payload, report_path(f"{args.category}_onnx_contract"))
    print(f"contract -> {out}")


if __name__ == "__main__":
    main()
