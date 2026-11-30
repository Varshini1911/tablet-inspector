"""Run the named-defect head on a crop or a region box.

This is the advisory-side companion to ``training/onnx_runner.py``.  The anomaly
detector proposes regions; this head names what is inside them.

Usage::

    # whole image (or an already-cropped defect patch)
    python training/defect_type_infer.py --image path/to/patch.png

    # crop a region from a full frame
    python training/defect_type_infer.py --image frame.png --box 120 80 260 210
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import EXPORTS_DIR, load_json


class DefectTypeHead:
    """ONNX wrapper for the MobileNetV3-Small defect-type classifier."""

    def __init__(self, onnx_path: str | Path | None = None, classes_path: str | Path | None = None) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path or EXPORTS_DIR / "defect_type_head.onnx")
        if not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"missing {self.onnx_path}; run training/defect_classifier.py first"
            )
        self.contract = load_json(classes_path or EXPORTS_DIR / "defect_type_classes.json")
        self.classes: list[str] = self.contract["classes"]
        self.size = int(self.contract["input"]["shape"][-1])
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(crop_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])

    def predict_crop(self, crop_bgr: np.ndarray) -> dict:
        probs = self.session.run(None, {self.input_name: self.preprocess(crop_bgr)})[0][0]
        order = np.argsort(probs)[::-1]
        return {
            "label": self.classes[int(order[0])],
            "confidence": float(probs[order[0]]),
            "top": [
                {"label": self.classes[int(index)], "probability": float(probs[index])}
                for index in order[:3]
            ],
        }

    def predict_box(self, image_bgr: np.ndarray, box: tuple[int, int, int, int]) -> dict:
        x0, y0, x1, y1 = box
        height, width = image_bgr.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"empty box {box}")
        return self.predict_crop(image_bgr[y0:y1, x0:x1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--box", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    args = parser.parse_args()

    head = DefectTypeHead()
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {args.image}")

    result = head.predict_box(image, tuple(args.box)) if args.box else head.predict_crop(image)
    print(f"{result['label']} ({result['confidence'] * 100:.1f}%)")
    for item in result["top"]:
        print(f"  {item['label']:14s} {item['probability'] * 100:5.1f}%")


if __name__ == "__main__":
    main()
