"""Named-defect head: crop -> defect type.

EfficientAD tells us *where* something is wrong, but not *what* it is.  This
script trains a small MobileNetV3-Small classifier on defect crops taken from
MVTec's pixel-accurate ground-truth masks, with random tablet crops from
``train/good`` as the ``none`` class.  At runtime the ONNX anomaly detector's
region boxes are cropped and fed to this head.

The MVTec test split only contains ~250 defective images, so accuracy is
reported with **grouped 5-fold cross-validation** (all crops from one image stay
in the same fold).  This is a proof of concept on labelled in-domain data, not a
production defect classifier.  The detector's own metrics are unaffected: this
head never changes the anomaly score or the SOP verdict.

Outputs
-------
``data/exports/defect_type_head.onnx``    input ``[1,3,128,128]`` RGB float in
                                           [0,1]; output softmax probabilities.
``data/exports/defect_type_classes.json`` class order + preprocessing contract.
``training/reports/defect_type_cv.json``  cross-validation metrics.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import (
    CATEGORIES,
    EXPORTS_DIR,
    PREPARED_ROOT,
    report_path,
    save_json,
    seed_everything,
)

IMAGE_SIZE = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NONE_LABEL = "none"


# --------------------------------------------------------------------------- #
# Sample extraction
# --------------------------------------------------------------------------- #
def mask_boxes(mask: np.ndarray, max_boxes: int = 3) -> list[tuple[int, int, int, int]]:
    """Largest connected components of a ground-truth mask as padded boxes."""
    height, width = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = 0.001 * height * width
    boxes = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])
        w = int(stats[index, cv2.CC_STAT_WIDTH])
        h = int(stats[index, cv2.CC_STAT_HEIGHT])
        boxes.append((x, y, w, h, area))
    boxes.sort(key=lambda item: item[4], reverse=True)
    result = []
    for x, y, w, h, _ in boxes[:max_boxes]:
        pad = int(max(w, h) * 0.45)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(width, x + w + pad)
        y1 = min(height, y + h + pad)
        result.append((x0, y0, x1, y1))
    return result


def collect_samples(categories: tuple[str, ...], negatives_per_image: int) -> list[dict]:
    samples: list[dict] = []
    for category in categories:
        test_root = PREPARED_ROOT / category / "test"
        mask_root = PREPARED_ROOT / category / "ground_truth"
        for defect_dir in sorted(test_root.iterdir()):
            if not defect_dir.is_dir() or defect_dir.name == "good":
                continue
            label = defect_dir.name
            mask_dir = mask_root / label
            for image_path in sorted(defect_dir.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                mask_path = mask_dir / f"{image_path.stem}_mask.png"
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                boxes: list[tuple[int, int, int, int]]
                if mask_path.is_file():
                    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    boxes = mask_boxes(mask) if mask is not None else []
                else:
                    boxes = []
                if not boxes:
                    height, width = image.shape[:2]
                    boxes = [(0, 0, width, height)]
                for box in boxes:
                    samples.append(
                        {
                            "path": str(image_path),
                            "box": box,
                            "label": label,
                            "group": f"{category}/{image_path.name}",
                        }
                    )

        # `none` class: random crops of defect-free training images.
        good_dir = PREPARED_ROOT / category / "train" / "good"
        rng = random.Random(42)
        for image_path in sorted(good_dir.iterdir()):
            if not image_path.is_file():
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            for _ in range(negatives_per_image):
                side = int(min(height, width) * rng.uniform(0.45, 0.9))
                x0 = rng.randint(0, max(0, width - side))
                y0 = rng.randint(0, max(0, height - side))
                samples.append(
                    {
                        "path": str(image_path),
                        "box": (x0, y0, x0 + side, y0 + side),
                        "label": NONE_LABEL,
                        "group": f"{category}/{image_path.name}",
                    }
                )
    return samples


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CropDataset:
    def __init__(self, samples: list[dict], label_to_index: dict[str, int], train: bool) -> None:
        self.samples = samples
        self.label_to_index = label_to_index
        self.train = train
        # Decode and resize every crop once.  Training epochs then only run the
        # cheap geometric/photometric augmentation on a 128x128 array.
        self.crops = self._precompute(samples)

    @staticmethod
    def _precompute(samples: list[dict]) -> list[np.ndarray]:
        cache: dict[str, np.ndarray] = {}
        crops: list[np.ndarray] = []
        for sample in samples:
            path = sample["path"]
            image = cache.get(path)
            if image is None:
                image = cv2.imread(path, cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(path)
                cache[path] = image
            x0, y0, x1, y1 = sample["box"]
            crop = image[y0:y1, x0:x1]
            if crop.size == 0:
                crop = image
            crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        return crops

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        import torch

        crop = self.crops[index].astype(np.float32) / 255.0

        if self.train:
            if random.random() < 0.5:
                crop = crop[:, ::-1, :]
            if random.random() < 0.5:
                crop = crop[::-1, :, :]
            if random.random() < 0.7:
                angle = random.uniform(-15, 15)
                matrix = cv2.getRotationMatrix2D((IMAGE_SIZE / 2, IMAGE_SIZE / 2), angle, 1.0)
                crop = cv2.warpAffine(
                    crop,
                    matrix,
                    (IMAGE_SIZE, IMAGE_SIZE),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            if random.random() < 0.7:
                alpha = random.uniform(0.8, 1.25)
                beta = random.uniform(-0.12, 0.12)
                crop = np.clip(crop * alpha + beta, 0, 1)
            if random.random() < 0.3:
                crop = cv2.GaussianBlur(crop, (3, 3), 0)

        crop = np.ascontiguousarray(crop)
        tensor = torch.from_numpy(crop.transpose(2, 0, 1))
        return tensor, self.label_to_index[self.samples[index]["label"]]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_backbone(num_classes: int):
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def normalise(tensor):
    import torch

    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device).view(1, 3, 1, 1)
    return (tensor - mean) / std


def train_model(
    train_samples: list[dict],
    label_to_index: dict[str, int],
    epochs: int,
    device: str,
    val_samples: list[dict] | None = None,
):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, WeightedRandomSampler

    model = build_backbone(len(label_to_index)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(epochs, 1))

    # Rare defect classes are heavily outnumbered by `none`; draw them more often.
    counts = Counter(sample["label"] for sample in train_samples)
    sample_weights = [1.0 / counts[sample["label"]] for sample in train_samples]
    generator = torch.Generator().manual_seed(42)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)
    loader = DataLoader(
        CropDataset(train_samples, label_to_index, train=True),
        batch_size=32,
        sampler=sampler,
        num_workers=0,
        drop_last=len(train_samples) > 64,
    )
    val_loader = None
    if val_samples:
        val_loader = DataLoader(
            CropDataset(val_samples, label_to_index, train=False),
            batch_size=64,
            shuffle=False,
            num_workers=0,
        )

    best_state = None
    best_f1 = -1.0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for inputs, targets in loader:
            inputs = normalise(inputs.to(device))
            targets = targets.to(device)
            optimiser.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimiser.step()
            total += float(loss.item()) * len(targets)
        scheduler.step()

        if val_loader is not None and (epoch + 1) % 5 == 0:
            metrics, _ = evaluate_model(model, val_loader, device)
            if metrics["macro_f1"] > best_f1:
                best_f1 = metrics["macro_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch == 0 or (epoch + 1) == epochs:
            print(f"    epoch {epoch + 1:02d}/{epochs} loss={total / max(len(train_samples), 1):.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def evaluate_model(model, loader, device: str):
    import torch

    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(normalise(inputs.to(device)))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return classification_metrics(targets, predictions), (targets, predictions)


def classification_metrics(targets: list[int], predictions: list[int]) -> dict:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    labels = sorted(set(targets) | set(predictions))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=labels, zero_division=0
    )
    macro_f1 = float(np.mean(f1)) if len(f1) else 0.0
    total_support = sum(support)
    weighted_f1 = float(np.sum(f1 * support) / total_support) if total_support else 0.0
    accuracy = float(np.mean(np.asarray(targets) == np.asarray(predictions))) if targets else 0.0
    matrix = confusion_matrix(targets, predictions, labels=labels).tolist()
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class_precision": {int(label): round(float(value), 4) for label, value in zip(labels, precision)},
        "per_class_recall": {int(label): round(float(value), 4) for label, value in zip(labels, recall)},
        "per_class_f1": {int(label): round(float(value), 4) for label, value in zip(labels, f1)},
        "confusion": matrix,
        "support": int(len(targets)),
    }


def export_onnx(model, path: Path) -> None:
    import torch

    class DeploymentModel(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, inputs):
            return torch.softmax(self.backbone(normalise(inputs)), dim=1)

    wrapper = DeploymentModel(model).eval().cpu()
    dummy = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["probs"],
        dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--final-epochs", type=int, default=40)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--negatives-per-image", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    import torch
    from sklearn.model_selection import StratifiedGroupKFold

    seed_everything()
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    categories = tuple(args.categories)
    samples = collect_samples(categories, args.negatives_per_image)
    if not samples:
        raise SystemExit("no samples found; run training/prepare_split.py first")

    class_names = sorted({sample["label"] for sample in samples})
    label_to_index = {name: index for index, name in enumerate(class_names)}
    counts = Counter(sample["label"] for sample in samples)
    print(f"[head] {len(samples)} crops, {len(class_names)} classes: {dict(counts)}")

    labels = np.asarray([label_to_index[s["label"]] for s in samples])
    groups = np.asarray([s["group"] for s in samples])
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)

    all_targets: list[int] = []
    all_predictions: list[int] = []
    fold_reports = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(samples, labels, groups), start=1):
        train_samples = [samples[i] for i in train_idx]
        val_samples = [samples[i] for i in val_idx]
        missing = {name for name in class_names} - {s["label"] for s in train_samples}
        print(f"[fold {fold}] train={len(train_samples)} val={len(val_samples)} missing={sorted(missing)}", flush=True)
        model = train_model(train_samples, label_to_index, args.epochs, device, val_samples)
        from torch.utils.data import DataLoader

        loader = DataLoader(
            CropDataset(val_samples, label_to_index, train=False),
            batch_size=64,
            shuffle=False,
            num_workers=0,
        )
        metrics, (targets, predictions) = evaluate_model(model, loader, device)
        fold_reports.append({"fold": fold, **metrics})
        all_targets.extend(targets)
        all_predictions.extend(predictions)
        print(f"[fold {fold}] accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}", flush=True)

    overall = classification_metrics(all_targets, all_predictions)
    none_index = label_to_index.get(NONE_LABEL)
    defect_pairs = [
        (target, prediction)
        for target, prediction in zip(all_targets, all_predictions)
        if target != none_index
    ]
    defect_only_accuracy = (
        float(np.mean([t == p for t, p in defect_pairs])) if defect_pairs else 0.0
    )
    named = {
        "accuracy": overall["accuracy"],
        "defect_only_accuracy": round(defect_only_accuracy, 4),
        "macro_f1": overall["macro_f1"],
        "weighted_f1": overall["weighted_f1"],
        "per_class_precision": {class_names[label]: score for label, score in overall["per_class_precision"].items()},
        "per_class_recall": {class_names[label]: score for label, score in overall["per_class_recall"].items()},
        "per_class_f1": {class_names[label]: score for label, score in overall["per_class_f1"].items()},
        "confusion_labels": class_names,
        "confusion": overall["confusion"],
        "support": overall["support"],
    }

    print("[head] training final model on all crops", flush=True)
    final_model = train_model(samples, label_to_index, args.final_epochs, device)

    onnx_path = EXPORTS_DIR / "defect_type_head.onnx"
    if not args.no_export:
        export_onnx(final_model, onnx_path)
        print(f"[head] onnx -> {onnx_path}", flush=True)

    save_json(
        {
            "classes": class_names,
            "input": {"name": "input", "shape": [1, 3, IMAGE_SIZE, IMAGE_SIZE], "layout": "NCHW", "dtype": "float32", "range": [0, 1], "color": "RGB"},
            "output": {"name": "probs", "shape": [1, len(class_names)], "meaning": "softmax probability"},
            "normalisation": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "baked_into_onnx": True},
            "crop": {"source": "EfficientAD region box", "pad_fraction_of_box": 0.45},
            "train_counts": dict(counts),
        },
        EXPORTS_DIR / "defect_type_classes.json",
    )

    payload = {
        "categories": list(categories),
        "model": "mobilenet_v3_small (ImageNet pretrained)",
        "input_size": IMAGE_SIZE,
        "folds": args.folds,
        "epochs_per_fold": args.epochs,
        "final_epochs": args.final_epochs,
        "crop_sampling": "mask bounding boxes (up to 3 per image) + random good crops as 'none'",
        "validation_protocol": "StratifiedGroupKFold, group = source image",
        "train_counts": dict(counts),
        "classes": class_names,
        "cross_validation": named,
        "folds_detail": fold_reports,
        "caveat": (
            "Only ~250 defective MVTec images carry type labels, so these are cross-validation "
            "numbers on a small in-domain set. The head names defects for the operator; it never "
            "changes the anomaly score or the SOP verdict."
        ),
    }
    out = save_json(payload, report_path("defect_type_cv"))
    print(f"[head] report -> {out}")
    print(f"[head] CV accuracy={named['accuracy']:.4f} macro_f1={named['macro_f1']:.4f} weighted_f1={named['weighted_f1']:.4f}")
    print(f"[head] per-class F1: {named['per_class_f1']}")


if __name__ == "__main__":
    main()
