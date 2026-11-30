# Android app

Offline inspection app for the Samsung Galaxy S26 Ultra. The camera frame goes
through two separate pipelines:

```
CameraX (ImageProxy)
   └─ ONNX Runtime
        ├─ EfficientAD-S  → anomaly score + 256×256 heatmap
        ├─ severity rule   → none / minor / major / critical
        └─ MobileNetV3 head → optional defect name per region
   └─ advisory JSON (summary_schema.json)
        ├─ ExecuTorch Llama 3.2 1B → proposal
        ├─ schema validation (llama_output_schema.json)
        ├─ SOP override table (sop_rules.json)   ← final verdict
        └─ deterministic template fallback
   └─ SQLite audit row + CSV export
```

The Llama model only proposes a verdict. `Guardrails.kt` validates the JSON and
applies every matching rule from the SOP table; that result is what the UI
shows and what is logged. If the model is missing or malformed, the template
advisor produces the same schema.

## Requirements

- JDK 17 or newer (JDK 21 used here)
- Android SDK: platform `android-37.2`, build-tools `36.0.0`, platform-tools
- `ANDROID_HOME` pointing at the SDK (or `android/local.properties` with `sdk.dir`)

The helper `scripts/setup_android_sdk.sh` installs the SDK outside the project
(the Gradle/Android tools break when the path contains spaces, and this project
folder is `Default Project`).

## Build

```bash
cd android
export ANDROID_HOME="$HOME/tablet-data/android-sdk"
./gradlew :app:assembleDebug
```

The APK is `android/app/build/outputs/apk/debug/app-debug.apk` (~106 MB).

The build was verified in this workspace: `BUILD SUCCESSFUL`, APK Signature
Scheme v2 signed, `CAMERA` as the only runtime permission, `arm64-v8a` as the
only ABI, and all ONNX/config assets packaged.

`app/build.gradle.kts` pins the debug keystore to
`/tmp/android-debug-keystore/debug.keystore` because the build sandbox's
`~/.android` is read-only. On a normal machine you can remove that override and
let AGP generate `~/.android/debug.keystore`.

## Deploy

Fast path — installs, grants CAMERA, pushes the model if present, and launches:

```bash
TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" ./scripts/deploy.sh
```

Manual equivalent:

```bash
export PATH="$HOME/tablet-data/android-sdk/platform-tools:$PATH"
adb devices                        # must show the S26 as "device"
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" ./scripts/push_models.sh
adb shell am start -n com.pharmavision.inspector/.MainActivity
```

If `adb devices` is empty, connect the tablet with USB debugging enabled and
accept the RSA prompt; the build itself does not need a device.

## Install on the phone

```bash
adb devices                       # confirm the S26 is listed and authorised
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```

The app asks only for `CAMERA`. There is no `INTERNET` permission in the
manifest, so nothing can leave the device.

## Calibrate on the line (do this first)

The detector was trained on tightly framed MVTec images, so the app crops and
masks every pill before inference. Segmentation uses local contrast, not the
frame border, so a tray is not mistaken for a pill: each bright pill becomes
its own region, is cropped on its own and has all background painted black. The
same path handles a single close-up pill and a batch tray (one result per pill,
worst pill drives the verdict).

Even so, phone lighting differs, so thresholds must be measured on your own
camera:

1. Put known-good pills in the cradle or tray.
2. Tap **Calibrate on good units**.
3. Capture 10 good pills (vary position slightly between captures). A tray
   capture contributes every pill in the frame, so a few captures are enough.
4. The app computes the image/map thresholds from those scores, saves them, and
   returns to inspection mode.

Recalibrate whenever the cradle, distance, or lighting changes. The result panel
shows the number of pills found, how many were masked, and the active
thresholds.

## Push the Llama model

The SpinQuant INT4 `.pte` (~1.1 GB) and `tokenizer.model` are too large for the
APK, so they live in the app's external files directory:

```bash
TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" \
  ./scripts/push_models.sh
```

Target on device:

```
/sdcard/Android/data/com.pharmavision.inspector/files/models/llama32-1b/
```

Until both files exist the status chip reads **Template mode** and the app uses
the deterministic advisor. After a push, tap the chip (or relaunch) to load
ExecuTorch; it turns **Llama ready** when the module is loaded.

## Key source files

| File | Role |
| --- | --- |
| `android/.../vision/OnnxDetector.kt` | EfficientAD ONNX session, RGB 256×256 preprocessing |
| `android/.../vision/Severity.kt` | 4-connected region extraction + severity thresholds |
| `android/.../vision/DefectTypeHead.kt` | MobileNetV3 crop classifier for region names |
| `android/.../advisory/LlamaAdvisor.kt` | ExecuTorch `LlmModule` lifecycle and prompt |
| `android/.../advisory/Guardrails.kt` | JSON validation, SOP overrides, template fallback |
| `android/.../InspectionEngine.kt` | Orchestration and timing |
| `android/.../data/InspectionLog.kt` | SQLite audit trail and CSV export |
| `android/.../ui/InspectorScreen.kt` | CameraX preview, capture, result and history UI |

## Assets

| Asset | Size | Purpose |
| --- | --- | --- |
| `models/efficientad_pill.onnx` | 31 MB | Detector, input `[1,3,256,256]` RGB 0–1 |
| `models/defect_type_head.onnx` | 6.2 MB | Inlined MobileNetV3-Small, input `[1,3,128,128]` |
| `config/thresholds_pill.json` | – | Calibrated image/map thresholds |
| `config/sop_rules.json` | – | Severity boundaries and overrides R1–R3 |
| `config/defect_types.json` | – | Class order and preprocessing contract |

## Limits

- The detector is calibrated for the pill product under fixed lighting. Use a
  cradle and re-run on-device calibration before judging other products.
- `defect_type` naming is advisory only. The cross-validation F1 for the
  `combined` class is low; localisation dominates end-to-end accuracy.
- The app currently ships the pill detector. Capsule support needs a second
  EfficientAD export and a product selector.
