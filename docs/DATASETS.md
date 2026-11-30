# Datasets

Two products are supported: **pill** and **capsule**. The primary benchmark is
MVTec AD; everything else is either an optional training aid or an external
validation set.

## Used for training and evaluation

| Dataset | Location | Content | Licence | Role |
| --- | --- | --- | --- | --- |
| **MVTec AD — pill** | `data/mvtec_ad/pill` | 267 defect-free train, 26 test-good, 141 test-defective across 7 types, pixel masks | CC BY-NC-SA 4.0 | Train (good only), calibrate, final metrics |
| **MVTec AD — capsule** | `data/mvtec_ad/capsule` | 219 defect-free train, 23 test-good, 109 test-defective across 5 types, pixel masks | CC BY-NC-SA 4.0 | Same as pill |
| **ImageNette 160** | `data/imagenette/imagenette2-160/train` | 10 ImageNet classes | Apache 2.0 | EfficientAD teacher penalty only |

`prepare_split.py` hard-links 80% of `train/good` for fitting and holds out 20%
for threshold calibration. The official MVTec test split is never used for
fitting, so the reported AUROC/F1 are honest.

`pillQC-main/` is **excluded**. Its MathWorks XSLA licence restricts use to
MathWorks products. It is not read by any script.

## External datasets

### PharmaVision (downloaded)

| Field | Value |
| --- | --- |
| Source | Zenodo `10.5281/zenodo.22773411` (paper: Pharmaceutics 2026, 18(10), 1287) |
| Location | `data/external/pharmavision/PharmaVision` |
| Content | 640 smartphone photos of compressed tablets; 190 normal / 190 defective train, 30/30 val, 100/100 test, plus 570/570 augmented |
| Defects | chipping, cracking, colour variation, imprint defects |
| Licence | **CC BY 4.0** (commercial use allowed with attribution) |
| Role | External validation, teacher-pretraining pool |

PharmaVision is **not** merged into the detector's training set. EfficientAD
learns one product's appearance; adding other tablet products would make the
model flag those products as anomalous.

### Candidate datasets (not yet downloaded)

| Dataset | Source | Content | Licence | Role |
| --- | --- | --- | --- | --- |
| C3PI / RxIMAGE | NLM `data.lhncbc.nlm.nih.gov/public/Pills` | 4,000 lab pill photos + 133,000 consumer photos | ODC-ODbL | Large good-pill pool |
| Pillbox | NLM (retired 2021) | 8,693 pill photos + shape/colour/imprint metadata | Research/education | Good-pill variety |
| Pharmassist | Mendeley `10.17632/zbnhmbbymd.1` | 4,997 images, 53 tablet classes | CC BY 4.0 | Normal-tablet variety |
| SCOA Blister | Mendeley `10.17632/5vrffvkt96.1` | 8,532 blister images, 4 classes | CC BY 4.0 | Packaging-stage inspection |
| Defective Pill Classifier | Roboflow Universe | 191 images, Normal / Edge Defect | varies | Named-defect head |
| Pharmaceutical Tablet Defects | Roboflow Universe | 34 images, 5 defect classes | CC BY 4.0 | Named-defect head |
| Capsule inspection | Roboflow Universe | cracked / dented / discoloured / empty | varies | Capsule named-defect head |
| Pill Detection | Roboflow Universe | 2,103 images, 1 class `Pill` | CC BY 4.0 | Tablet localisation before cropping |

Roboflow downloads need a free account/API key, so they are listed but not
fetched automatically.

## Cross-dataset result (important)

`training/external_validate.py` applies the MVTec-calibrated pill detector to
PharmaVision's held-out test split:

| Split | Threshold | Image AUROC | F1 | Recall | Specificity |
| --- | --- | --- | --- | --- | --- |
| PharmaVision test (zero-shot) | MVTec 0.3005 | 0.5000 | 0.6667 | 1.0000 | 0.0000 |

Every PharmaVision image scores exactly `1.0` (the exported graph clamps the
anomaly score to `[0, 1]`). `training/domain_probe.py` shows why: the detector is
trained on 800×800 MVTec frames with the tablet on a black background. Scaling
the tablet, adding a grey background, or lifting brightness by +30 already
drives a *defect-free* MVTec image to `1.0`.

Interpretation:

- EfficientAD here is a **same-cell specialist**, not a general tablet model.
- The Android app must use a fixed cradle/lighting setup and calibrate
  thresholds on-device with a handful of good units.
- Cross-dataset numbers should be reported as a domain-shift finding, not as an
  accuracy claim.

## Licences

MVTec AD is **non-commercial**. Any model trained on it, and this prototype as a
whole, is for research/evaluation only. PharmaVision, Pharmassist and SCOA are
CC BY 4.0 and require attribution. C3PI is ODC-ODbL (share-alike). Keep this file
with any redistributed weights.
