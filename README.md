
# On-Device Tablet and Capsule Inspection Assistant

Offline Android app (Samsung Galaxy S26 Ultra) that inspects tablets and
capsules for surface defects, scores severity, and advises the operator with
Llama 3.2 1B running on ExecuTorch.

## Two separate pipelines
| Pipeline | Runtime | Job |
| --- | --- | --- |
| Vision | ONNX Runtime | EfficientAD-S anomaly heatmap, defect regions, severity |
| Advisory | ExecuTorch (XNNPACK, Arm CPU) | Llama 3.2 1B Instruct recommendation and explanation |

Vision output reaches Llama only as JSON (see `advisory/summary_schema.json`).
Guardrails (`advisory/sop_rules.json`) always override Llama.

## Folders
- `training/`   anomalib training, threshold calibration, evaluation
- `export/`     ONNX export of the detector, notes for the Llama .pte
- `advisory/`   prompt, JSON schemas, SOP rules, guardrail code
- `android/`    Kotlin app (CameraX, ONNX Runtime, ExecuTorch, SQLite)
- `benchmarks/` latency, RAM and temperature results
- `docs/`       report material and diagrams
- `scripts/`    helper scripts

Datasets and model files live OUTSIDE this folder (default `~/tablet-data`).
Paths are read from environment variables, see `scripts/env.example.sh`.

## Build and deploy

```bash
export ANDROID_HOME="$HOME/tablet-data/android-sdk"
export PATH="$ANDROID_HOME/platform-tools:$PATH"

./scripts/build_android.sh                     # assembleDebug
./scripts/deploy.sh                            # install + grant + push + launch
adb shell am start -n com.pharmavision.inspector/.MainActivity
```

`scripts/deploy.sh` requires the tablet to be connected and authorised; it
installs the APK, grants `CAMERA`, pushes the Llama payload when
`TABLET_MODELS` points at it, and starts the app.

The APK requests only `CAMERA`; there is no `INTERNET` permission. Until the
`.pte` and tokenizer are pushed the app runs in deterministic template mode.
See `docs/ANDROID_APP.md` and `DELIVERY_SUMMARY.md` for details.
=======
# tablet-inspector

