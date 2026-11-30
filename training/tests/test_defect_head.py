"""Contract tests for the optional named-defect head."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING))

from common import EXPORTS_DIR  # noqa: E402


def _contract():
    path = EXPORTS_DIR / "defect_type_classes.json"
    if not path.is_file():
        pytest.skip(f"{path} not built yet")
    return json.loads(path.read_text(encoding="utf-8"))


def test_contract_matches_export():
    contract = _contract()
    assert "none" in contract["classes"]
    assert len(contract["classes"]) == len(set(contract["classes"]))
    assert contract["input"]["shape"] == [1, 3, 128, 128]
    assert contract["input"]["range"] == [0, 1]
    assert contract["input"]["color"] == "RGB"
    # Normalisation is baked into the graph so the phone feeds raw [0,1] pixels.
    assert contract["normalisation"]["baked_into_onnx"] is True


def test_onnx_matches_contract():
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    onnx_path = EXPORTS_DIR / "defect_type_head.onnx"
    if not onnx_path.is_file():
        pytest.skip(f"{onnx_path} not built yet")
    contract = _contract()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    model_input = session.get_inputs()[0]
    model_output = session.get_outputs()[0]
    assert model_input.name == contract["input"]["name"]
    assert model_input.shape[1:] == contract["input"]["shape"][1:]
    assert model_output.name == contract["output"]["name"]
    assert model_output.shape[1] == len(contract["classes"])
