# Datasets

Two products are supported: **pill** and **capsule**.

The primary benchmark is MVTec AD. All other datasets are either optional training aids or external validation datasets.

## 1. Datasets Used for Training and Evaluation

| Dataset                | Location                                | Content                                                                                                                      | Licence         | Role                                                                    |
| ---------------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------------------------------------------------------------------- |
| **MVTec AD — pill**    | `data/mvtec_ad/pill`                    | 267 defect-free training images, 26 test-good images, 141 test-defective images across 7 defect types, and pixel-level masks | CC BY-NC-SA 4.0 | Train on good samples, calibrate thresholds, and evaluate final metrics |
| **MVTec AD — capsule** | `data/mvtec_ad/capsule`                 | 219 defect-free training images, 23 test-good images, 109 test-defective images across 5 defect types, and pixel-level masks | CC BY-NC-SA 4.0 | Same as pill                                                            |
| **ImageNette 160**     | `data/imagenette/imagenette2-160/train` | Images from 10 ImageNet classes                                                                                              | Apache 2.0      | EfficientAD teacher penalty only                                        |

### Training and Evaluation Split

`prepare_split.py` hard-links 80% of `train/good` images for model fitting and reserves the remaining 20% for threshold calibration.

The official MVTec AD test split is never used for model fitting. This separation ensures that the reported AUROC and F1 metrics are evaluated on data that was not used during training.

## 2. External Datasets

### PharmaVision (Downloaded)

| Field    | Value                                                                                                                                                                                                                                      |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Source   | Zenodo: `10.5281/zenodo.22773411` (paper: *Pharmaceutics* 2026, 18(10), 1287)                                                                                                                                                              |
| Location | `data/external/pharmavision/PharmaVision`                                                                                                                                                                                                  |
| Content  | 640 smartphone photographs of compressed tablets; 190 normal and 190 defective training images, 30 normal and 30 defective validation images, 100 normal and 100 defective test images, plus 570 normal and 570 defective augmented images |
| Defects  | Chipping, cracking, colour variation, and imprint defects                                                                                                                                                                                  |
| Licence  | **CC BY 4.0** — commercial use allowed with attribution                                                                                                                                                                                    |
| Role     | External validation and teacher-pretraining pool                                                                                                                                                                                           |

## 3. Cross-Dataset Evaluation Results

`training/external_validate.py` applies the MVTec-calibrated pill detector to the held-out PharmaVision test split.

### PharmaVision Zero-Shot Results

| Split                         | Threshold    | Image AUROC | F1     | Recall | Specificity |
| ----------------------------- | ------------ | ----------- | ------ | ------ | ----------- |
| PharmaVision test (zero-shot) | MVTec 0.3005 | 0.5000      | 0.6667 | 1.0000 | 0.0000      |

### Domain-Shift Finding

Every PharmaVision image receives an anomaly score of exactly `1.0`. The exported graph clamps anomaly scores to the range `[0, 1]`.

`training/domain_probe.py` helps explain this behaviour:

- The detector is trained on 800 × 800 MVTec frames.
- The tablet is presented against a black background during training.
- Scaling the tablet, introducing a grey background, or increasing brightness by `+30` is already sufficient to drive a defect-free MVTec image to an anomaly score of `1.0`.

### Interpretation

These results indicate that:

- EfficientAD, in its current configuration, is a **same-cell specialist**, rather than a general-purpose tablet inspection model.
- The Android application should use a fixed cradle and controlled lighting setup.
- Thresholds should be calibrated on-device using a small collection of known-good units.
- Cross-dataset results should be reported as a **domain-shift finding**, not as evidence of general defect-detection accuracy.

The PharmaVision zero-shot results therefore highlight the limitations of transferring a detector trained on one imaging setup to a different smartphone-based imaging environment.
