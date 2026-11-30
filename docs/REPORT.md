# Technical report — On-device tablet inspection with Llama on ExecuTorch

Status: draft for the 22 Nov 2026 submission. Numbers below come from the
artefacts in `training/reports/` and the calibrated ONNX export.

## 1. Executive summary

The project delivers an offline Android inspection assistant for
pharmaceutical tablets. A camera frame is scored by an EfficientAD-S anomaly
detector on ONNX Runtime; the score and hot regions are turned into a severity
label; and a Llama 3.2 1B model on ExecuTorch proposes an operator advisory in
strict JSON. A deterministic SOP table validates and overrides that proposal,
so the language model can never approve a defective unit on its own. Results
are stored in SQLite and exportable as CSV.

On the MVTec AD pill hold-out the detector reaches **image AUROC 0.9111** and
**F1 0.7706** at the calibrated threshold. A separate MobileNetV3-Small head
names defects with **84.6 % cross-validated accuracy**. A cross-dataset test on
PharmaVision returns AUROC 0.50 because every image saturates the detector:
this is reported as a domain-shift limitation, not as accuracy.

## 2. Constraints

- Runtime is fully offline. The Android manifest requests CAMERA only; there
  is no INTERNET permission.
- Two pipelines must stay separate: ONNX Runtime for vision, ExecuTorch for the
  Llama advisory.
- The advisory model must be a Llama-family model deployed with ExecuTorch.
- Llama never has final authority. Every reply is checked against
  `advisory/llama_output_schema.json`, then the rules in
  `advisory/sop_rules.json` are applied.
- The detector is trained on defect-free images only (unsupervised anomaly
  detection); labelled defects are reserved for evaluation and the optional
  naming head.
- Public, non-commercial data only. MVTec AD is CC BY-NC-SA 4.0. The MathWorks
  `pillQC-main` set is excluded because its XSLA licence is not compatible with
  this use.

## 3. Architecture

```
CameraX frame
  │
  ├─ ONNX Runtime ─ EfficientAD-S ─→ score + 256×256 heatmap
  │                     │
  │                     ├─ threshold heatmap → connected hot regions
  │                     ├─ area/score rules → none | minor | major | critical
  │                     └─ MobileNetV3-Small → optional defect name per region
  │
  └─ advisory JSON (summary_schema.json)
        │
        ├─ ExecuTorch Llama 3.2 1B → proposal JSON
        │      └─ validate against llama_output_schema.json
        ├─ SOP overrides (sop_rules.json) → final verdict
        └─ template advisor → fallback when Llama missing/invalid
              │
              └─ SQLite audit row + CSV export
```

The detector is a same-cell specialist: it learns the distribution of one
product under one lighting setup. It is not a general tablet classifier.

### Severity mapping

`training/severity.py` (mirrored in Kotlin) extracts 4-connected hot regions
from the anomaly map, keeps components of at least 16 px, and sorts by area.
Severity is:

1. `critical` if the image score exceeds `critical_min_anomaly_score`;
2. otherwise `critical` if total hot area exceeds `major_max_area_ratio`;
3. `major` above `minor_max_area_ratio`;
4. `minor` if regions exist or the image score clears the image threshold;
5. `none` otherwise.

### Guardrails

`advisory/guardrails.py` and `advisory/Guardrails.kt` implement the same
contract. A proposal is rejected unless it is a JSON object with exactly
`verdict`, `reason`, and `next_steps`; the verdict must be one of
`accept|rework|quarantine|reject`; the reason is at most 400 characters; and
there are at most five steps of at most 200 characters. The SOP table is then
applied in order and can only raise severity, never soften it:

| Rule | Condition | Effect |
| --- | --- | --- |
| R1 | `severity == critical` | force `reject` |
| R2 | `severity == major` | at least `quarantine` |
| R3 | `recent_defect_rate > 0.05` | at least `quarantine` |

If the model is not installed, fails to load, times out, or emits invalid JSON,
`TemplateAdvisor` produces a schema-valid proposal from the severity label. The
UI shows whether advice came from `llama` or `template`.

## 4. Data

| Dataset | Role | Licence |
| --- | --- | --- |
| MVTec AD `pill` | detector training + hold-out evaluation | CC BY-NC-SA 4.0 |
| MVTec AD `capsule` | second product, prepared in `data/mvtec_ad` | CC BY-NC-SA 4.0 |
| PharmaVision | external domain-shift test / teacher material | research use |
| ImageNette (160 px) | EfficientAD teacher penalty | Apache-2.0 |
| MathWorks `pillQC` | **excluded** | XSLA, incompatible |

For `pill`, 20 % of `train/good` is held out for threshold calibration; the
official `test` split is untouched until final evaluation. Calibration defects
are synthesised with CutPaste so the threshold is chosen without touching the
test labels. See `docs/DATASETS.md` for the download and licence details.

## 5. Vision results

Training: EfficientAD-S (`model_size="small"`), 256×256, 20 epochs, seed 42,
GPU. The export is a fixed-shape ONNX graph with preprocessing and
post-processing baked in; inference is RGB `[0,1]`, NCHW, `[1,3,256,256]`.

| Metric | Value |
| --- | --- |
| Image AUROC (test) | 0.9111 |
| Pixel AUROC (test) | 0.8273 |
| F1 at calibrated threshold | 0.7706 |
| Calibrated image threshold | 0.300466 |
| Calibrated heatmap threshold | 0.37920605 |
| Confusion (test) | TP 89, FP 1, FN 52 |

Per-defect recall on the official test set:

| Type | Recall |
| --- | --- |
| pill_type | 1.000 |
| combined | 0.882 |
| crack | 0.731 |
| color | 0.720 |
| scratch | 0.500 |
| contamination | 0.429 |
| faulty_imprint | 0.368 |

The weak classes are low-contrast surface changes. `faulty_imprint` in
particular is hard because the normal imprint varies between pills.

### Named-defect head

A MobileNetV3-Small classifier takes the detector's region box (padded by 45 %
of the longest side), resizes to 128×128, and predicts one of ten classes. It
is trained with 5-fold `StratifiedGroupKFold` on mask-derived crops plus random
good crops as `none`.

| Metric | Value |
| --- | --- |
| Overall CV accuracy | 0.8458 |
| Defect-only accuracy | 0.6452 |
| Macro F1 | 0.7169 |
| Weighted F1 | 0.8419 |
| Export size | 6.2 MB (inlined) |

The head is advisory only. It never changes the anomaly score or the SOP
verdict, and end-to-end naming is limited by detector localisation — the
`combined` class F1 is 0.19 in cross-validation.

## 6. Advisory model

- Model: Llama 3.2 1B Instruct, SpinQuant INT4 `.pte` (~1.1 GB), with the
  matching `tokenizer.model`.
- Runtime: ExecuTorch `LlmModule` (`MODEL_TYPE_TEXT`), temperature 0,
  `maxNewTokens=256`, context reset before every unit.
- Prompt: a short system instruction, the `summary_schema.json` JSON, the
  verdict vocabulary, and the exact response schema. The prompt asks for one
  JSON object and no markdown.
- Validation: the raw text is scanned for the first balanced `{...}` object
  (so stray prose or fences do not break parsing), then checked field by field.
- Failure policy: any parse/validation/load error falls back to the template.
  The app never displays unvalidated model text.

Because inference is on-device and offline, the model is shipped outside the
APK: `scripts/push_models.sh` copies the `.pte` and tokenizer to
`/sdcard/Android/data/com.pharmavision.inspector/files/models/llama32-1b/`.

## 7. Android implementation

| Layer | Choice |
| --- | --- |
| UI | Jetpack Compose, Material 3, single activity |
| Camera | CameraX 1.7.0, `ImageCapture` low-latency mode |
| Vision | ONNX Runtime Android 1.32.0, models loaded from assets bytes |
| Advisory | ExecuTorch Android 1.5.1, `LlmModule` |
| Storage | `SQLiteOpenHelper` (`inspections.db`) + CSV export |
| Build | AGP 9.5.2 with built-in Kotlin, Gradle 9.9.2, compileSdk 37.2, minSdk 26 |

The capture path converts the `ImageProxy` to a bitmap, applies the reported
rotation, and passes it to the engine. Detection and advice run on
`Dispatchers.IO`; the UI shows detection/advice/total latency and the source of
the advice. Each row records batch, unit, product, score, severity, verdict,
proposal, source, regions, defect names, and latency.

`InspectionEngine.warmUp()` opens the 31 MB detector and the naming head once.
Llama is loaded lazily and kept warm; a failed load is visible in the status
chip and does not block inspection.

## 8. Cross-dataset robustness (negative result)

The detector was evaluated zero-shot on PharmaVision (100 normal + 100
defective smartphone images). Every image scored exactly 1.0; AUROC 0.5000.
A domain probe confirmed the cause:

| Perturbation of an in-domain good image | Score |
| --- | --- |
| +30 brightness | 1.0 |
| tablet scaled to 50 % | 1.0 |
| grey background | 1.0 |
| black frame | 1.0 |

This is the expected behaviour of a same-cell anomaly detector: it has learned
the exact background, lighting, and scale of the MVTec capture rig, so any
change is anomalous. The result is reported as a **domain-shift finding**, not
as an accuracy claim, and drives two deployment requirements:

1. Use a fixed cradle and diffused lighting for the phone.
2. Recalibrate the image and map thresholds on-device with a handful of good
   units from the actual line before trusting verdicts.

Merging PharmaVision into detector training would make the model flag other
products as anomalous, so it is kept out of the training set. It remains
useful for external validation and for pretraining a future teacher.

## 9. Limitations

- One product per model. The shipped asset is the pill detector; capsule needs
  a second export and a product selector.
- Low-contrast defects (`faulty_imprint`, `contamination`) are the main misses.
- Region naming is weaker than detection; `combined` is especially confused.
- The SOP area thresholds in `sop_rules.json` are still placeholders. They must
  be calibrated per line before production use.
- Phone camera capture is not colour-calibrated. Use manual exposure / white
  balance lock in the cradle.
- The `.pte` is not bundled; the app starts in template mode until it is
  pushed.

## 10. Reproducibility

```bash
# 1. environment
source scripts/env.example.sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2. data split + detector
python training/prepare_data.py --category pill
python training/train_efficientad.py --category pill --epochs 20
python training/calibrate.py --category pill
python training/evaluate.py --category pill
python training/export_onnx.py --category pill

# 3. named-defect head
python training/defect_classifier.py

# 4. checks
PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ./.venv/bin/python -m pytest training/tests advisory/tests -q

# 5. Android
./scripts/setup_android_sdk.sh
./scripts/build_android.sh
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" ./scripts/push_models.sh
```

## 11. Demonstration script

1. Launch the app; confirm the **Offline** chip and **Llama ready**.
2. Place a good pill in the cradle; capture; show `accept`.
3. Place a scratched pill; capture; show `rework`/`quarantine` with a box.
4. Place a heavily damaged pill; show `reject`, and show the SOP override line
   when the model proposed something softer.
5. Capture 20 units to trip R3; show the batch defect rate rising.
6. Export CSV and show the file path.
7. Optional: rename the model folder to force **Template mode** and repeat a
   capture to show the deterministic fallback.
