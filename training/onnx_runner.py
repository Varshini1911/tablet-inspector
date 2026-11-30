"""ONNX Runtime inference for the exported EfficientAD model.

Using the same artefact for calibration, evaluation and the demo keeps the
laptop numbers and the Android runtime aligned.  The exported graph already
contains anomalib's pre/post-processing, so the caller only resizes and feeds an
RGB image.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class OnnxDetector:
    """Thin wrapper around an exported EfficientAD ONNX graph."""

    def __init__(self, path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.session = ort.InferenceSession(
            str(self.path),
            providers=providers or ["CPUExecutionProvider"],
        )
        meta = self.session.get_inputs()[0]
        self.input_name = meta.name
        self.input_shape = meta.shape
        self.output_names = [output.name for output in self.session.get_outputs()]
        if "anomaly_map" not in self.output_names:
            raise ValueError(f"anomaly_map missing from outputs: {self.output_names}")
        # The exported graph expects NCHW at a fixed spatial size.
        self.height = int(self.input_shape[2]) if isinstance(self.input_shape[2], int) else 256
        self.width = int(self.input_shape[3]) if isinstance(self.input_shape[3], int) else 256

    def preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])

    def predict(self, image_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        outputs = self.session.run(None, {self.input_name: self.preprocess(image_bgr)})
        by_name = dict(zip(self.output_names, outputs))
        score = float(np.asarray(by_name["pred_score"]).reshape(-1)[0])
        anomaly_map = np.squeeze(np.asarray(by_name["anomaly_map"])).astype(np.float32)
        return score, anomaly_map

    def predict_path(self, path: str | Path) -> tuple[float, np.ndarray]:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        return self.predict(image)
