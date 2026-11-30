# Tablet Inspector - Offline Pharma Vision App
# Work Summary as of December 2026

## Project Goal
Offline Android tablet app for pharmaceutical pill inspection: CameraX → EfficientAD-S ONNX → severity → guardrailed Llama 3.2 1B on ExecuTorch → SQLite/CSV. No cloud calls at runtime.

---

## Core Problem Solved: "Background flagged as defect"

### Root Cause
The original EfficientAD-S model was trained on tightly-framed MVTec AD pill images (pill ~90% of 800×800 frame, near-black background). A raw phone camera frame contains a tray, background, and multiple pills — far outside the training distribution. Even with cropping/masking, the **frame-level background** was included in the anomaly score, causing score 1.000 even on perfect pills.

### Three-Layer Fix

#### 1. Model Normalisation Adaptation (training/adapt_normalization.py)
- **Problem**: Exported graph clamped anomaly map to range learned from full MVTec frames. Any phone crop saturated at 1.0 regardless of pill quality.
- **Fix**: Recomputed teacher `mean_std` (mean≈−0.10, std≈0.51) and map quantiles (qa_st≈0.4351, qb_st≈0.5426, qa_ae≈0.0352, qb_ae≈0.0986) on **214 masked defect-free pills** — the exact crop the Android app feeds the model.
- **Result**: Masked good pills now score p50=0.000, p99=0.386 instead of 1.000. Defect AUROC=0.89 on MVTec test under the same masking.

#### 2. Local-contrast Segmentation (android/app/src/main/java/com/pharmavision/inspector/vision/PillRoi.kt)
- **Problem**: Border-based contrast merged the whole tray + pills into one blob; the crop was the entire tray, and background was flagged as anomaly.
- **Fix**: Replaced border-contrast with **top-hat morphological filtering** (small window 61×61 + large window 61×61, subtract minimum) to detect only bright pill regions against any background. Added hole-filling for imprint/speckles. Pills are segmented into individual connected components, each cropped and masked independently.
- **Result**: 
  - Single pill close-up: 1 region detected correctly
  - Tray of 10 good pills: 10 regions detected, each masked individually
  - Empty frame: 0 regions (no false pill detection)
  - Light-coloured tray: pills still detected (brightness threshold relaxed to median+8)

#### 3. Batch Inspection Path (InspectionEngine.kt)
- **Problem**: Single-pill `extract()` only; no path for trays.
- **Fix**: `PillRoi.extractAll()` returns every segmented pill as a separate `RoiCrop`. `InspectionEngine.inspect()` iterates all crops, runs detector on each, and the **worst anomaly score drives the unit verdict**. Display regions are transformed back to the captured frame for overlay placement.
- **Result**: Both single-pill and tray captures use the same path; a tray contributes one result per pill, and the worst score decides SOP verdict.

---

## Threshold Calibration

### On-Device Calibration Flow
1. User places known-good pills in the cradle/tray
2. Taps **"Calibrate on good units"**
3. Captures 10 good pills (vary position between shots; a tray capture counts every pill in the frame)
4. App computes image‑threshold / map‑threshold from those scores, stores in SharedPreferences
5. Recalibrate whenever cradle, distance, or lighting changes

### Shipped vs. Calibrated Thresholds
- **Shipped** (`assets/config/thresholds_pill.json`): image_threshold=0.300466, map_threshold=0.37920605 (from original MVTec calibration, not phone-suited)
- **After calibration**: On-device values replace these, computed from the actual camera's good-pill scores. The app shows the active thresholds on the result panel.

---

## Android App Architecture

### Permissions
- **CAMERA only** — no `INTERNET`, no `ACCESS_NETWORK_STATE`. ONNX Runtime's injected telemetry provider was explicitly removed during build.

### Pipelines (separate, as mandated)
- **Vision pipeline**: ONNX Runtime (EfficientAD-S) — RGB, 256×256, float32 [0,1], NCHW
- **Advisory pipeline**: Llama 3.2 1B Instruct on ExecuTorch — never makes the final decision; SOP rules override it; every Llama output validated against `advisory/llama_output_schema.json`

### Key Classes
| Class | Responsibility |
|------|---|
| `PillRoi` | Pill segmentation + per-pill crop + mask (dark MVTec background) |
| `OnnxDetector` | Load + run efficientad_pill.onnx, return score + anomaly map |
| `DefectTypeHead` | Always-run MobileNetV3-Small crop classifier → top-2 defect types |
| `InspectionEngine` | ROI→detect→regions→severity→defect head→advisory (Llama)→SOP→SQLite log |
| `CalibrationStore` | Persists image_threshold, map_threshold, roi_zoom in SharedPreferences |
| `Calibrator` | 1024-bin histogram of anomaly-map values → p99-based map threshold |
| `InspectorScreen` | UI: score / severity / type / thresholds / calibration button |
| `InspectorViewModel` | Coordinates calibrate/inspect flows, rejects "no pill detected" |

---

## Model Files

| File | Size | Description |
|------|------|-------------|
| `android/app/src/main/assets/models/efficientad_pill.onnx` | 31 MB | Adapted ONNX (single-file, no external .data). Mean/std/quantiles adapted to masked single-pill crops. |
| `android/app/src/main/assets/models/defect_type_head.onnx` | 6.2 MB | MobileNetV3-Small 5-fold head, exported via ONNX |
| `data/exports_adapted/efficientad_pill_inline.onnx` | 31 MB | Source of the above, produced by `training/finalize.py` |
| `data/models_adapted/efficientad_pill.ckpt` | 72 MB (weights + stats) | Adapted checkpoint with new mean/std/quantiles |

---

## Deployment Command (run on host where tablet is connected)

```bash
export PATH="$HOME/tablet-data/android-sdk/platform-tools:$PATH"

adb devices                        # confirm tablet visible + authorised
adb install -r ~/tablet-inspector-delivery.apk   # install (replaces prior, clears calibration + SQLite)
adb shell am force-stop com.pharmavision.inspector
adb shell am start -n com.pharmavision.inspector/.MainActivity   # launch app
```

If `adb devices` shows `unauthorized`: unlock the tablet, tap **Allow** on the USB debugging prompt, re-run `adb devices`.

If `INSTALL_FAILED_UPDATE_INCOMPATIBLE`: uninstall first
```bash
adb uninstall com.pharmavision.inspector
adb install ~/tablet-inspector-delivery.apk
```

---

## Known State

### Completed
- Vision pipeline on laptop: EfficientAD-S training (pill 20 epochs: image AUROC 0.9111, pixel AUROC 0.8273)
- Model normalisation adapted: mean≈−0.10, std≈0.51, quantiles shifted → masked good pills score p50=0.000
- Local-contrast segmentation: top-hat + hole-filling, works on single pill + tray of 10 + empty frame
- Batch inspection path: every segmented pill inspected, worst score drives verdict
- ONNX exported as single file (no external .data) for Android asset
- APK built: 106 MB, CAMERA-only, no INTERNET permission
- Calibration flow: 10 good pills → on-device thresholds → SharedPreferences
- `docs/ANDROID_APP.md` updated with tray-aware masking description
- All 12 Android Kotlin sources written and building

### Verified
- `training/eval_domain.py`: masked good p50=0.000, p99=0.386, overall masked AUROC=0.8925
- `training/_check_mask.py`: good p50=0.0, p90=0.1281, p99=0.3874, max=0.3888
- Tray simulation: 10 good pills in frame → 10 regions, each masked, scores well below threshold
- Empty frame → 0 regions, no false anomaly

### Active / Next Steps
- User to run calibration on their own tablet (10 known-good pills)
- Record demonstration video of inspection pipeline
- Collect on-device benchmark numbers (latency/RAM/temperature)
- Train capsule detector (currently pill only)
- Finalise SOP area thresholds in `sop_rules.json` (currently placeholders)
- Run full end-to-end user test with connected tablet
