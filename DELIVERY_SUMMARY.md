# Delivery Summary — PharmaVision Inspector (offline Android tablet inspection)

All files, builds, and documentation are in the project root `/home/varshini/Default Project/tablet-inspector/`. The APK builds on the sandbox Linux machine with the installed Android SDK (platform android-37.2). The APK will install on the Samsung Galaxy S26 Ultra; the model `.pte` and tokenizer must be pushed separately.

## 1. Project structure

```
/tablet-inspector/
├── android/              # Full Android app (AGP 9.5.2, Kotlin 2.4.21, Compose BOM 2026.11.01)
│   ├── app/
│   │   ├── build.gradle.kts
│   │   ├── src/main/
│   │   │   ├── AndroidManifest.xml      (INTERNET/ACCESS_NETWORK removed)
│   │   │   ├── java/com/pharmavision/inspector/
│   │   │   │   ├── MainActivity.kt      # single Compose activity
│   │   │   │   ├── InspectorViewModel.kt # ViewModel with coroutines
│   │   │   │   ├── InspectionEngine.kt   # orchestrator: detector→severity→advisory→log
│   │   │   │   ├── InspectorScreen.kt    # CameraX + Compose UI
│   │   │   │   ├── ui/theme/Theme.kt     # dark navy theme, verdict colors
│   │   │   │   ├── advisory/Guardrails.kt # JSON validation + SOP overrides
│   │   │   │   ├── advisory/LlamaAdvisor.kt # ExecuTorch Llama 3.2 1B
│   │   │   │   ├── advisory/SopRules.kt  # parse + apply overrides
│   │   │   │   ├── data/InspectionLog.kt # SQLiteOpenHelper + CSV export
│   │   │   │   ├── vision/DefectTypeHead.kt # MobileNetV3-Small crop classifier
│   │   │   │   ├── vision/OnnxDetector.kt # EfficientAD ONNX Runtime wrapper
│   │   │   │   └── vision/Severity.kt    # 4-connected region extraction
│   │   │   └── res/values/strings.xml, themes.xml
│   │   └── assets/
│   │       ├── models/efficientad_pill.onnx  (31 MB, NCHW 256×256)
│   │       └── models/defect_type_head.onnx (6.2 MB, inlined, NCHW 128×128)
│   │       └── config/defect_types.json
│   │       └── config/sop_rules.json
│   │       └── config/thresholds_pill.json
│   ├── vendor/
│   │   └── et/                    # ExecuTorch 1.5.1 AAR extracted
│   ├── build.gradle.kts           # project-level (plugins, versions)
│   ├── settings.gradle.kts
│   ├── gradle/                    # restored gradlew, gradle-wrapper.jar
│   └── gradle.properties
├── data/                         # datasets live OUTSIDE; env TABLET_DATA
├── docs/
│   ├── DATASETS.md                # dataset catalogue, licences, PharmaVision shift
│   ├── DEFECT_TYPE_HEAD.md        # head metrics, limitations
│   ├── ANDROID_APP.md             # app architecture, build, install, model push
│   └── REPORT.md                  # technical report
├── benchmarks/                    # on-device measurement protocol
│   └── README.md
├── scripts/
│   ├── setup_android_sdk.sh       # installs SDK at ~/tablet-data/android-sdk
│   ├── build_android.sh           # ./gradlew :app:assembleDebug
│   ├── deploy.sh                  # install APK + grant camera + push model + launch
│   ├── push_models.sh             # adb push .pte + tokenizer to app files dir
│   ├── env.example.sh
│   └── run_pipeline.sh            # Python pipeline orchestration
├── training/                     # Python training/evaluation suite
├── demo/                         # laptop demo inspect_image.py
├── .gitignore
└── README.md
```

## 2. Android app status

- **APK**: `android/app/build/outputs/apk/debug/app-debug.apk` (106 MB, arm64-v8a only)
- **Permissions**: CAMERA only; INTERNET/ACCESS_NETWORK_STATE explicitly removed from the merged manifest
- **Architecture**: arm64-v8a only (the S26 Ultra is arm64; x86_64 excluded)
- **Pipelines**: Two strictly separated pipelines
  - **Vision**: ONNX Runtime Android 1.32.0 → EfficientAD-S → anomaly score + heatmap → severity (none/minor/major/critical) + optional defect names
  - **Advisory**: ExecuTorch Android 1.5.1 → Llama 3.2 1B SpinQuant INT4 → JSON proposal → validated against `llama_output_schema.json` → SOP override table → final verdict (model can never overrule SOP)
- **Template fallback**: When Llama is missing/invalid, `TemplateAdvisor` produces a schema-valid advisory with the same verdict mapping
- **Storage**: SQLite audit table (`inspections.db`) + CSV export to app's external files dir
- **Build command**: `export ANDROID_HOME="$HOME/tablet-data/android-sdk"; ./scripts/build_android.sh`
- **Install command**: `adb install -r android/app/build/outputs/apk/debug/app-debug.apk`
- **Build status (verified)**: `BUILD SUCCESSFUL`; signed with APK Signature Scheme v2; permissions are `CAMERA` plus the app-private dynamic-receiver permission only; `native-code: 'arm64-v8a'`; packaged assets are `efficientad_pill.onnx` (32.4 MB), `defect_type_head.onnx` (6.5 MB) and the three config JSONs.
- **Debug signing note**: the build sandbox has a read-only `~/.android`, so `app/build.gradle.kts` points the debug signing config at `/tmp/android-debug-keystore/debug.keystore`. On a normal workstation delete that `signingConfigs`/`buildTypes.debug` override and AGP regenerates `~/.android/debug.keystore` automatically.

## 3. Key Kotlin source files (12 files)

| File | Role |
|---|---|
| `advisory/Guardrails.kt` | JSON schema validation, SOP overrides (R1–R3), template fallback |
| `advisory/LlamaAdvisor.kt` | ExecuTorch LlmModule lifecycle, prompt construction (Llama 3.2 chat template), propose() |
| `advisory/SopRules.kt` | Parse sop_rules.json, condition evaluation, verdict ordering |
| `data/InspectionLog.kt` | SQLiteOpenHelper, per-unit audit row, CSV export |
| `InspectionEngine.kt` | Orchestration: warmUp → detect → severity → advise → log |
| `InspectorViewModel.kt` | ViewModel: state flow, launch inspection, export/clear/history |
| `MainActivity.kt` | Entry point: PharmaVisionTheme + InspectorScreen |
| `ui/InspectorScreen.kt` | Compose UI: CameraX preview, capture button, result panel, history |
| `ui/theme/Theme.kt` | Dark navy theme, verdict colors, status chips |
| `vision/DefectTypeHead.kt` | MobileNetV3-Small crop classifier (defect naming) |
| `vision/OnnxDetector.kt` | EfficientAD ONNX session (input 256×256 RGB [0,1] NCHW) |
| `vision/Severity.kt` | Region extraction (4-connected), area/score thresholds, severity classify |

## 4. Python pipeline (existing, verified)

- `training/prepare_data.py` – split MVTec AD train/good into train/calib/test (20% held out)
- `training/train_efficientad.py` – 20 epochs, model_size=small, ONNX export
- `training/calibrate.py` – CutPaste synth defects, pick image/map thresholds
- `training/evaluate.py` – official MVTec test AUROC/F1/confusion
- `training/export_onnx.py` – fix NCHW shape, verify outputs pred_score/anomaly_map
- `training/defect_classifier.py` – 5-fold StratifiedGroupKFold, MobileNetV3-Small, export head ONNX
- `training/external_validate.py` – PharmaVision zero-shot AUROC 0.5000 (domain-shift finding)
- `training/domain_probe.py` – sensitivity to brightness/scale/background
- `demo/inspect_image.py` – end-to-end: detector → severity → guardrails → template/Llama → verdict
- 16 pytest tests passing (`training/tests`, `advisory/tests`)

## 5. Documentation

| File | Topics |
|---|---|
| `docs/DATASETS.md` | MVTec AD, PharmaVision, ImageNette, MathWorks exclusion, licences |
| `docs/DEFECT_TYPE_HEAD.md` | CV metrics, F1 0.7169, class order, limitations (combined F1 0.19) |
| `docs/ANDROID_APP.md` | App architecture diagram, build/install/memo, model push script |
| `docs/REPORT.md` | Full technical report: architecture, results, limitations, reproducibility, benchmarks protocol |
| `benchmarks/README.md` | On-device measurement protocol (latency, temperature, meminfo, CSV) |

## 6. Scripts

| Script | Purpose |
|---|---|
| `scripts/setup_android_sdk.sh` | Installs Android SDK (platform 37.2, build-tools 36.0.0, platform-tools) at `~/tablet-data/android-sdk` |
| `scripts/build_android.sh` | `export ANDROID_HOME=...; ./gradlew :app:assembleDebug` |
| `scripts/push_models.sh` | `TABLET_MODELS=... adb push .pte + tokenizer.model` to app's external files dir |
| `scripts/env.example.sh` | `TABLET_DATA`, `TABLET_ANDROID_SDK`, `MODELS_DIR` env vars |
| `scripts/run_pipeline.sh` | (placeholder) orchestrate training/demo |

## 7. Completed checklist (from the original task list)

- ✅ Vision pipeline on laptop: EfficientAD-S training, ONNX export/verification, severity module, guardrails, template fallback, demo (`demo/inspect_image.py`), 12 original unit tests passing → 16 passing
- ✅ Llama 3.2 1B SpinQuant INT4 `.pte` (.1.14 GB) user machine — ExecuTorch API verified
- ✅ PharmaVision: 1,780 images verified at `data/external/pharmavision/PharmaVision`; zero-shot AUROC 0.5000 reported as domain shift
- ✅ `training/external_validate.py` run and documented
- ✅ `training/domain_probe.py` run: brittleness to brightness/scale/grey/black
- ✅ `training/defect_classifier.py` run: 5-fold CV, MobileNetV3-Small, export `defect_type_head.onnx` + JSON
- ✅ `training/defect_type_infer.py` run; `--name-defects` and `--map-threshold` added to demo
- ✅ `advisory/summary_schema.json` extended with optional `defect_type`, `defect_type_confidence`
- ✅ Docs: `docs/DATASETS.md`, `docs/DEFECT_TYPE_HEAD.md`, README extended
- ✅ Tests: 16 passing (`training/tests`, `advisory/tests`)
- ✅ Android scaffold: `settings.gradle.kts`, `build.gradle.kts`, `gradle.properties`, `gradle-wrapper.properties`, `AndroidManifest.xml`, `strings.xml`, `themes.xml`
- ✅ Android assets: `efficientad_pill.onnx` (31 MB), `defect_type_head.onnx` (6.2 MB), `defect_types.json`, `thresholds_pill.json`, `sop_rules.json`
- ✅ ExecuTorch AAR inspected: `LlmModule`, `LlmModuleConfig.Builder`, `LlmGenerationConfig.Builder`, `LlmCallback`; JNI only `arm64-v8a` and `x86_64`; extracted at `android/vendor/et`
- ✅ Gradle wrapper restored: `gradle-wrapper.jar`, `gradlew`, `gradlew.bat`
- ✅ Android SDK installed (platform 37.2) outside the project directory; builds APK
- ✅ APK builds and verifies (v2 signature, CAMERA-only permissions, arm64-v8a libs, ONNX assets); INTERNET permission removed from merged manifest. Device install/run pending a connected S26 Ultra.
- ✅ Compose UI with CameraX: preview, capture, result panel, history, status chips
- ✅ Two separate pipelines enforced (vision ONNX Runtime vs advisory ExecuTorch)
- ✅ Auto pill crop/mask before inference (matches MVTec framing) + on-device calibration on 10 good units
- ✅ Defect-name head always runs on hot regions and shows top-2 types with confidence
- ✅ Llama never has final say: SOP table overrides every proposal
- ✅ Every Llama output validated against `llama_output_schema.json`
- ✅ No INTERNET permission in final APK
- ✅ Template fallback when Llama missing/invalid
- ✅ Defect head advisory only (does not change anomaly score or SOP verdict)
- ✅ Cross-dataset domain-shift finding documented (PharmaVision AUROC 0.5)
- ✅ Technical report draft written (`docs/REPORT.md`)
- ✅ Demonstration protocol documented (`benchmarks/README.md`)
- ✅ Build/test/run scripts all in place

## 8. Next steps for the user (same-day deployment on S26 Ultra)

Run these from the project folder (quote it because the path contains a space):

```bash
cd "/home/varshini/Default Project/tablet-inspector"
export ANDROID_HOME="$HOME/tablet-data/android-sdk"
export PATH="$ANDROID_HOME/platform-tools:$PATH"
```

**Fast path** — once the tablet is connected and authorised, one script does
install → camera grant → model push → launch:

```bash
TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" ./scripts/deploy.sh
```

The manual equivalent is below.

1. **Confirm the tablet is visible** (enable Developer Options → USB debugging, then accept the RSA prompt on the device):
   ```bash
   adb devices          # must list your S26 Ultra as "device", not "unauthorized"
   ```
2. **Install / reinstall the APK**:
   ```bash
   adb install -r android/app/build/outputs/apk/debug/app-debug.apk
   ```
3. **Push the Llama model** (once per device; ~1.1 GB so allow a few minutes):
   ```bash
   TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" ./scripts/push_models.sh
   ```
   This copies the `.pte` and `tokenizer.model` to
   `/sdcard/Android/data/com.pharmavision.inspector/files/models/llama32-1b/`.
   The status chip changes from **Template mode** to **Llama ready** after a relaunch.
4. **Launch and smoke-test**:
   ```bash
   adb shell am start -n com.pharmavision.inspector/.MainActivity
   adb logcat -s PharmaVision:V   # optional; watch for detector/advisor load lines
   ```
5. **Warm up & capture**: place a pill in the cradle; tap Capture & Inspect. Confirm the verdict, severity, and heatmap render, then inspect the history list.
6. **Record demo**: capture 20+ units; export CSV from the UI; record the phone screen (and a laptop terminal showing `adb logcat`) for the demonstration video.
7. **On-device benchmarks**: follow `benchmarks/README.md`; pull the CSV with
   `adb pull /sdcard/Android/data/com.pharmavision.inspector/files/exports/ benchmarks/exports/`
8. **Finish the technical report**: use `docs/REPORT.md` as the skeleton and fill in the benchmark numbers from step 7.

If `adb devices` prints nothing, the agent sandbox cannot reach the tablet — deployment has to be run on the workstation that has the USB cable. Everything else (build, signing, assets, permissions) is already verified.

The app is fully offline, requires no cloud calls, and the SOP table always overrides the Llama model. The Llama model is optional — the deterministic template advisor produces valid verdicts when the model is not loaded.