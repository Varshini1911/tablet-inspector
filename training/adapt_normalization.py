"""Adapt EfficientAD's normalisation constants to masked, single-pill crops.

The exported graph clamps its anomaly map to the range learned from full MVTec
frames.  A masked phone crop is far outside that range, so *every* crop
saturates at 1.0 and no threshold can separate good from bad.

The student and autoencoder weights are fine; only the teacher mean/std and the
map quantiles are wrong for the new framing.  This script recomputes both on
masked defect-free pills (the exact crop the Android app feeds the model),
evaluates the adapted model on masked test images, and saves a checkpoint that
can be exported to ONNX.

Usage::

    python training/adapt_normalization.py \
        --ckpt data/models/efficientad_pill.ckpt \
        --out data/models_adapted/efficientad_pill.ckpt
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from common import PREPARED_ROOT

CATEGORY = "pill"
OUTPUT = 256
SEG = 128
CONTRAST = 12
RADIUS_SMALL = 10
RADIUS_LARGE = 40
DARK_BG = (13, 13, 22)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path("data/models/efficientad_pill.ckpt"))
    parser.add_argument("--out", type=Path, default=Path("data/models_adapted/efficientad_pill.ckpt"))
    parser.add_argument("--max-train", type=int, default=0, help="limit teacher-stat images (0 = all)")
    return parser.parse_args()


def masked_pill(image: Image.Image) -> Image.Image:
    """Mirror of the Android PillRoi.

    Pills are found by local contrast: brighter than the *minimum* of a small
    and a large box mean, so a tray (uniform) is ignored while both tiny batch
    pills and a large close-up pill become solid regions.
    """
    w, h = image.size
    small = np.asarray(image.convert("RGB").resize((SEG, SEG), Image.BILINEAR), dtype=np.float32)
    lum = small.mean(axis=2)
    mean_small = ndimage.uniform_filter(lum, size=2 * RADIUS_SMALL + 1, mode="nearest")
    mean_large = ndimage.uniform_filter(lum, size=2 * RADIUS_LARGE + 1, mode="nearest")
    foreground = (lum - np.minimum(mean_small, mean_large)) > CONTRAST
    foreground = ndimage.binary_closing(foreground, structure=np.ones((3, 3)))

    labels, count = ndimage.label(foreground, structure=np.ones((3, 3)))
    median = float(np.median(lum))
    best = None
    total = SEG * SEG
    for label in range(1, count + 1):
        ys, xs = np.where(labels == label)
        area = len(xs)
        if area < 12:
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        fraction = area / total
        solidity = area / ((x1 - x0 + 1) * (y1 - y0 + 1))
        aspect = (x1 - x0 + 1) / (y1 - y0 + 1)
        mean_lum = float(lum[ys, xs].mean())
        touches_border = x0 == 0 or y0 == 0 or x1 == SEG - 1 or y1 == SEG - 1
        if (
            touches_border
            or not (0.0003 <= fraction <= 0.60)
            or solidity < 0.45
            or not (0.25 <= aspect <= 3.5)
            or mean_lum < median + 15
        ):
            continue
        if best is None or area > best[0]:
            best = (area, label, x0, y0, x1 + 1, y1 + 1)

    if best is None:
        side = int(min(w, h) * 0.72)
        x0 = (w - side) // 2
        y0 = (h - side) // 2
        crop = image.convert("RGB").crop((x0, y0, x0 + side, y0 + side)).resize((OUTPUT, OUTPUT), Image.BILINEAR)
        return crop

    _, label, min_x, min_y, max_x, max_y = best
    sx = w / SEG
    sy = h / SEG
    left, right = min_x * sx, max_x * sx
    top, bottom = min_y * sy, max_y * sy
    side = int(max(right - left, bottom - top) * 1.18)
    side = min(max(side, 24), min(w, h))
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0 = int(min(max(cx - side / 2, 0), w - side))
    y0 = int(min(max(cy - side / 2, 0), h - side))

    crop = image.convert("RGB").crop((x0, y0, x0 + side, y0 + side)).resize((OUTPUT, OUTPUT), Image.BILINEAR)
    yy, xx = np.mgrid[0:OUTPUT, 0:OUTPUT]
    src_x = x0 + (xx + 0.5) * side / OUTPUT
    src_y = y0 + (yy + 0.5) * side / OUTPUT
    mx = np.clip((src_x * SEG / w).astype(int), 0, SEG - 1)
    my = np.clip((src_y * SEG / h).astype(int), 0, SEG - 1)
    # Fill holes inside the pill itself (imprint letters, speckles) but never
    # the region outside it: the crop always has a margin of background, which
    # stays connected to the crop border and is therefore not a hole.
    mask = ndimage.binary_fill_holes(labels[my, mx] == label)
    mask = ndimage.binary_dilation(mask, iterations=1)

    array = np.asarray(crop, dtype=np.uint8).copy()
    array[~mask] = DARK_BG
    return Image.fromarray(array)


def tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1)[None]).float()


def main() -> None:
    args = parse_args()
    from anomalib.models import EfficientAd

    print(f"[adapt] loading {args.ckpt}", flush=True)
    model = EfficientAd.load_from_checkpoint(args.ckpt, map_location="cpu", weights_only=False).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_files = sorted(glob.glob(str(PREPARED_ROOT / CATEGORY / "train" / "good" / "*.png")))
    calib_files = sorted(glob.glob(str(PREPARED_ROOT / CATEGORY / "calib" / "good" / "*.png")))
    if args.max_train > 0:
        train_files = train_files[: args.max_train]
    print(f"[adapt] teacher stats from {len(train_files)} masked good pills", flush=True)

    # Channel-wise teacher mean/std on masked crops (mirrors teacher_channel_mean_std).
    with torch.no_grad():
        n = None
        channel_sum = None
        channel_sqr = None
        for index, path in enumerate(train_files):
            y = model.model.teacher(tensor(Image.open(path)).to(device))
            if n is None:
                channels = y.shape[1]
                n = torch.zeros(channels, dtype=torch.int64, device=device)
                channel_sum = torch.zeros(channels, dtype=torch.float32, device=device)
                channel_sqr = torch.zeros(channels, dtype=torch.float32, device=device)
            n += y[:, 0].numel()
            channel_sum += torch.sum(y, dim=[0, 2, 3])
            channel_sqr += torch.sum(y**2, dim=[0, 2, 3])
            if (index + 1) % 50 == 0:
                print(f"[adapt] teacher {index + 1}/{len(train_files)}", flush=True)
        mean = (channel_sum / n).float()[None, :, None, None]
        std = torch.sqrt((channel_sqr / n) - (channel_sum / n) ** 2).float()[None, :, None, None]

    model.model.mean_std["mean"].data.copy_(mean)
    model.model.mean_std["std"].data.copy_(std)
    print(f"[adapt] mean_std: mean {mean.mean():.4f}, std {std.mean():.4f}", flush=True)

    # Map quantiles on masked calibration-good pills.
    maps_st = []
    maps_ae = []
    with torch.no_grad():
        for index, path in enumerate(calib_files):
            map_st, map_ae = model.model.get_maps(tensor(Image.open(path)).to(device), normalize=False)
            maps_st.append(map_st.flatten())
            maps_ae.append(map_ae.flatten())
            if (index + 1) % 20 == 0:
                print(f"[adapt] quantiles {index + 1}/{len(calib_files)}", flush=True)

    def quantiles(maps: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        flat = torch.cat(maps)
        if flat.numel() > 2**24:
            flat = flat[torch.randperm(flat.numel(), device=flat.device)[: 2**24]]
        return torch.quantile(flat, 0.9), torch.quantile(flat, 0.995)

    qa_st, qb_st = quantiles(maps_st)
    qa_ae, qb_ae = quantiles(maps_ae)
    model.model.quantiles["qa_st"].data.copy_(qa_st)
    model.model.quantiles["qb_st"].data.copy_(qb_st)
    model.model.quantiles["qa_ae"].data.copy_(qa_ae)
    model.model.quantiles["qb_ae"].data.copy_(qb_ae)
    print(
        f"[adapt] quantiles st {qa_st:.4f}/{qb_st:.4f} ae {qa_ae:.4f}/{qb_ae:.4f}",
        flush=True,
    )

    # Evaluate on masked official test images.
    def score(path: str) -> float:
        with torch.no_grad():
            output = model(tensor(masked_pill(Image.open(path))).to(device))
        return float(output.pred_score.detach().cpu().numpy().ravel()[0])

    test_root = PREPARED_ROOT / CATEGORY / "test"
    good_files = sorted(glob.glob(str(test_root / "good" / "*.png")))
    good_scores = np.asarray([score(path) for path in good_files])
    threshold = float(np.percentile(good_scores, 99))
    print(
        f"[adapt] masked good: n={len(good_scores)} p50={np.median(good_scores):.3f} "
        f"p90={np.percentile(good_scores, 90):.3f} p99={threshold:.3f} max={good_scores.max():.3f}",
        flush=True,
    )

    all_scores = []
    all_labels = []
    for directory in sorted(path for path in test_root.iterdir() if path.is_dir() and path.name != "good"):
        files = sorted(glob.glob(str(directory / "*.png")))
        if not files:
            continue
        scores = np.asarray([score(path) for path in files])
        recall = float(np.mean(scores > threshold))
        try:
            auroc = roc_auc_score(
                np.concatenate([np.zeros_like(good_scores), np.ones_like(scores)]),
                np.concatenate([good_scores, scores]),
            )
        except ValueError:
            auroc = float("nan")
        print(
            f"[adapt] {directory.name:18s} n={len(files):3d} AUROC={auroc:6.3f} "
            f"recall={recall:4.2f} p50={np.median(scores):.3f}",
            flush=True,
        )
        all_scores.append(scores)
        all_labels.append(np.ones_like(scores))

    try:
        overall = roc_auc_score(
            np.concatenate([np.zeros_like(good_scores)] + all_labels),
            np.concatenate([good_scores] + all_scores),
        )
        print(f"[adapt] overall masked AUROC={overall:.4f}", flush=True)
    except ValueError:
        pass

    # Persist the adapted constants in a Lightning checkpoint.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    state["model.mean_std.mean"] = model.model.mean_std["mean"].detach().cpu()
    state["model.mean_std.std"] = model.model.mean_std["std"].detach().cpu()
    for key in ("qa_st", "qb_st", "qa_ae", "qb_ae"):
        state[f"model.quantiles.{key}"] = model.model.quantiles[key].detach().cpu()
    torch.save(checkpoint, args.out)
    print(f"[adapt] checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
