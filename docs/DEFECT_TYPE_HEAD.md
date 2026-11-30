# Named-defect head (optional)

EfficientAD answers *"is something wrong, and where?"*. It does not answer
*"what is it?"*. This head adds the second answer without touching the anomaly
score, the severity rules or the SOP verdict.

| Property | Value |
| --- | --- |
| Model | MobileNetV3-Small, ImageNet-pretrained |
| Input | `[1, 3, 128, 128]` RGB float32 in `[0, 1]` (NCHW) |
| Output | `probs` `[1, 10]`, softmax over the class list |
| ONNX size | 0.38 MB (vs 31 MB for the detector) |
| Runtime | ONNX Runtime, CPU — suitable for the phone |
| File | `data/exports/defect_type_head.onnx` |
| Contract | `data/exports/defect_type_classes.json` |
| Report | `training/reports/defect_type_cv.json` |

Normalisation (ImageNet mean/std) is baked into the graph, so the app feeds raw
`[0,1]` pixels exactly like the detector.

## Classes

`none`, `color`, `combined`, `contamination`, `crack`, `faulty_imprint`,
`pill_type`, `poke`, `scratch`, `squeeze`.

`none` comes from random crops of defect-free `train/good` images; the rest come
from MVTec pixel masks, up to three crops per image. Total: 668 crops.

## Validation protocol

The labelled defect pool is small (250 images), so accuracy is measured with
**StratifiedGroupKFold (5 folds), grouped by source image**. No crop from an
image used in training is ever scored in validation. The exported deployment
model is then retrained on all crops — which is why scoring it on its own
training crops gives a meaningless 100%.

## Results (5-fold cross-validation)

| Metric | Value |
| --- | --- |
| Accuracy (all crops) | **0.8458** |
| Defect-only accuracy (excludes `none`) | **0.6452** |
| Macro F1 | **0.7169** |
| Weighted F1 | **0.8419** |

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| color | 0.74 | 0.84 | 0.79 | 31 |
| combined | 0.21 | 0.18 | 0.19 | 33 |
| contamination | 0.83 | 0.65 | 0.73 | 23 |
| crack | 0.63 | 0.62 | 0.63 | 50 |
| faulty_imprint | 0.76 | 0.74 | 0.75 | 42 |
| none | 0.96 | 0.99 | 0.98 | 389 |
| pill_type | 1.00 | 1.00 | 1.00 | 9 |
| poke | 0.56 | 0.67 | 0.61 | 21 |
| scratch | 0.78 | 0.62 | 0.69 | 50 |
| squeeze | 0.77 | 0.85 | 0.81 | 20 |

Per-fold accuracy: 0.80, 0.82, 0.87, 0.86, 0.88.

## How to use it

```bash
# Train + export (about 5 minutes on the RTX 3050)
cd training
../.venv/bin/python defect_classifier.py --folds 5 --epochs 30 --final-epochs 40

# Name a whole patch
../.venv/bin/python defect_type_infer.py --image patch.png

# Name a box inside a full frame
../.venv/bin/python defect_type_infer.py --image frame.png --box 120 80 260 210
```

The laptop demo can name detected regions:

```bash
./.venv/bin/python demo/inspect_image.py --category pill \
  --image data/mvtec_ad/pill/test/crack/000.png \
  --map-threshold 0.25 --name-defects \
  --save-overlay demo/out/named_crack.png
```

Each region in the JSON summary then carries `defect_type` and
`defect_type_confidence`. The fields are optional in `advisory/summary_schema.json`,
so the rest of the pipeline keeps working when the head is absent.

## Honest limitations

- **`combined` is not learnable as a class.** It is a mixture of defects, not a
  visual category (F1 0.19). Treat it as "multiple defects" at the UI level.
- **Small labelled pool.** 9–50 crops per class from 250 images. The numbers are
  cross-validated but have wide confidence intervals.
- **Naming is only as good as localisation.** Running the full chain, the
  detector's low-threshold regions are sometimes tablet edges rather than the
  defect, so the head names the wrong patch. On ground-truth defect regions the
  head is strong; end-to-end quality is limited by the detector's heatmap.
- **MVTec licence.** The head is trained on MVTec masks (CC BY-NC-SA 4.0), so it
  inherits the non-commercial restriction.
- **Never advisory-critical.** The head only supplies a label for the operator.
  Severity and the final verdict still come from the detector score and
  `advisory/sop_rules.json`.

## Why not Roboflow?

The Roboflow "Defective Pill Classifier" (191 images) and "Pharmaceutical Tablet
Defects" (34 images) sets are listed in `docs/DATASETS.md` but need a free
account/API key to download. MVTec already provides labelled, pixel-accurate,
in-domain defects for both products, so it was the better source for a first
version. If more labelled defects become available, retrain with the same script.
