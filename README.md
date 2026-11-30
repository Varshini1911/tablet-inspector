# PharmaVision Inspector

Offline Android app that inspects pharmaceutical tablets for defects and advises the operator using **Llama 3.2 1B on ExecuTorch**.

Built for the **Bharat AI-SoC Challenge 2026–27**, PS5: Real-time Industrial Defect Detection & Quality-Control Assistant.

## What it does

- Finds each tablet in the camera frame
- Detects defects and shows where they are with a heatmap
- Names the defect type and grades its severity
- Gives a verdict with next steps: accept / rework / quarantine / reject
- Logs every result to SQLite, with CSV export
- Runs fully on the phone, with no internet permission

## How it works

```
Camera → Tablet segmentation
       → Vision (ONNX Runtime): EfficientAD-S + MobileNetV3 → score, defect type, severity
       → Advisory (ExecuTorch): Llama 3.2 1B → verdict proposal
       → SOP rules → final verdict → SQLite log
```

Llama only suggests a verdict. Its output is checked against a JSON schema, and fixed SOP rules always decide the final verdict. For example, a critical defect is always rejected. If Llama isn't available, a template advisor is used instead.

## Tech stack

| Part | Technology |
| --- | --- |
| Device | Arm64 Android phone (Samsung Galaxy S26 Ultra) |
| App | Kotlin, Jetpack Compose, CameraX |
| Vision | EfficientAD-S, MobileNetV3-Small, ONNX Runtime |
| Advisory | Llama 3.2 1B INT4, ExecuTorch (XNNPACK) |
| Training | Python, anomalib, PyTorch |

## Results (MVTec AD pill)

| Metric | Value |
| --- | --- |
| Image AUROC | 0.898 |
| Pixel AUROC | 0.822 |
| Defect-type accuracy (5-fold CV) | 84.6 % |

## Quick start

```bash
export ANDROID_HOME="$HOME/tablet-data/android-sdk"
./scripts/build_android.sh
TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" ./scripts/deploy.sh
```

Then in the app:
1. Tap **Calibrate on good units** and capture about 10 good tablets.
2. Tap **Capture & Inspect**.

## Folders

| Folder | Contents |
| --- | --- |
| `android/` | Android app |
| `training/` | Model training and evaluation |
| `advisory/` | Prompt, schemas, SOP rules |
| `export/` | Model export |
| `docs/` | Technical report and documentation |
| `scripts/` | Build and deploy scripts |

## Limitations

- Needs fixed lighting and on-device calibration
- Only tablets are supported for now; capsule support is planned


| ______ | Faculty Mentor |

Datasets: MVTec AD (CC BY-NC-SA 4.0), PharmaVision (CC BY 4.0). For research use only.
