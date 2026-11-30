# Benchmark Results

| Evaluation | Test size | Result |
|---|---|---|
| Detector, baseline model | 167 MVTec pill test images | AUROC 0.911, pixel AUROC 0.827, F1 0.771 |
| Detector, deployed (adapted) model | 167 MVTec pill test images | AUROC 0.898, pixel AUROC 0.822, F1 0.682 |
| Detector on masked phone-style crops | MVTec pill test, masked | AUROC 0.8925 (from the work log only; re-run before citing) |
| Defect-type head, 5-fold CV | 668 crops | Accuracy 0.846, macro F1 0.717 |
| Defect-type head, defects only | 279 defect crops | Accuracy 0.645 |
| PharmaVision zero-shot | 200 smartphone images | AUROC 0.50: all 100 good pills rejected |
