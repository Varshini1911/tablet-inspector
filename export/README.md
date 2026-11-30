# Export notes

Two independent exports feed the Android app. They are deliberately separate
pipelines and must stay that way.

## 1. Vision: EfficientAD-S -> ONNX

Produced automatically by `training/train.py` (unless `--no-export` is passed):

```bash
python training/train.py --category pill --epochs 20
# -> data/exports/efficientad_pill.onnx
```

Verify the contract and CPU latency:

```bash
python export/verify_onnx.py --category pill
# -> training/reports/pill_onnx_contract.json
```

The exported graph includes anomalib's pre/post-processing, so the Android side
feeds a resized RGB image (see the contract JSON for the exact name, shape and
dtype) and receives the anomaly map plus score. Do not re-normalise on the
device unless the contract says so.

Runtime: ONNX Runtime for Android (`onnxruntime-android`), CPU or NNAPI
delegate. If the delegate rejects an op it falls back to CPU; log which
provider actually ran.

## 2. Advisory: Llama 3.2 1B Instruct -> ExecuTorch `.pte`

Prerequisites:

1. Meta's Llama 3.2 licence accepted on Hugging Face for
   `meta-llama/Llama-3.2-1B-Instruct`.
2. `huggingface-cli login` (or `hf auth login`) on the build machine.
3. ExecuTorch installed in a separate environment from the vision stack.

Sketch:

```bash
python -m venv .venv-llama && source .venv-llama/bin/activate
pip install executorch
huggingface-cli login

# ExecuTorch ships an export script for Llama 3.2 1B; use its 8da4w recipe
python -m examples.models.llama.export_llama \
  --model "meta-llama/Llama-3.2-1B-Instruct" \
  --quantization 8da4w \
  --output data/exports/llama3_2_1b_8da4w.pte
```

The exact flag names move between ExecuTorch releases; check
`examples/models/llama/README.md` in the installed version. Record the
ExecuTorch commit/version in the report.

Runtime: `executorch-android` AAR with the XNNPACK backend on the Arm CPU.
The model is loaded once at app start; a single inspection runs one short
generation (temperature 0) and the result is validated before display.

## Model sizes (approximate)

| Artifact | Size |
| --- | --- |
| `efficientad_<category>.onnx` | ~5-10 MB |
| `llama3_2_1b_8da4w.pte` | ~1.2-1.5 GB |

Keep both out of git (`*.onnx` and `*.pte` are already ignored).
