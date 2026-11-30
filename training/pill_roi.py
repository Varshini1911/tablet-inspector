"""Python mirror of android/.../vision/PillRoi.kt.

Training crops must be produced exactly the way the app produces them at run
time, otherwise the detector learns a different input distribution. Keep the
constants here in sync with PillRoi.kt.

Two passes, as in the app:
1. local contrast: a pill is brighter than the min of a 21 px and 81 px box
   mean around it (works for trays and small pills on dark backgrounds);
2. fallback when (1) finds nothing: RGB distance from the median border colour
   with an Otsu threshold, plus a sharp colour step across the outline
   (close-ups and pills darker than their background).
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

SEG = 128
OUTPUT = 256
DARK_BG = (13, 13, 22)
CONTRAST = 12.0
RADIUS_SMALL = 10
RADIUS_LARGE = 40
MIN_AREA = 12
MIN_FRACTION = 0.0003
MAX_FRACTION = 0.60
BG_MIN_DISTANCE = 30.0
BG_EDGE_CONTRAST = 20.0
BG_MAX_FRACTION = 0.85


def _box_mean(lum: np.ndarray, r: int) -> np.ndarray:
    """Box mean truncated at the image border, as PillRoi.boxMean does."""
    integral = np.zeros((SEG + 1, SEG + 1))
    integral[1:, 1:] = lum.cumsum(0).cumsum(1)
    idx = np.arange(SEG)
    lo = np.clip(idx - r, 0, SEG - 1)
    hi = np.clip(idx + r, 0, SEG - 1)
    y0, x0 = lo[:, None], lo[None, :]
    y1, x1 = hi[:, None], hi[None, :]
    total = integral[y1 + 1, x1 + 1] - integral[y0, x1 + 1] - integral[y1 + 1, x0] + integral[y0, x0]
    return total / ((x1 - x0 + 1) * (y1 - y0 + 1))


def _otsu(values: np.ndarray, bins: int = 256) -> float:
    hi = float(values.max())
    if hi <= 0:
        return 0.0
    hist = np.bincount(np.clip((values / hi * (bins - 1)).astype(int), 0, bins - 1).ravel(), minlength=bins)
    levels = np.arange(bins)
    w_b = np.cumsum(hist).astype(float)
    w_f = values.size - w_b
    sum_b = np.cumsum(hist * levels).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w_b * w_f * (sum_b / w_b - (sum_b[-1] - sum_b) / w_f) ** 2
    between[(w_b == 0) | (w_f == 0)] = -1
    t = int(np.argmax(between))
    return (t + 0.5) * hi / (bins - 1)


def _blob_stats(labels: np.ndarray, label: int):
    ys, xs = np.where(labels == label)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    area = len(xs)
    return area, (x0, y0, x1, y1), ys, xs


def _plausible_shape(area, box, max_fraction) -> bool:
    x0, y0, x1, y1 = box
    border = x0 == 0 or y0 == 0 or x1 == SEG - 1 or y1 == SEG - 1
    fraction = area / SEG**2
    solidity = area / ((x1 - x0 + 1) * (y1 - y0 + 1))
    aspect = (x1 - x0 + 1) / (y1 - y0 + 1)
    return (not border and MIN_FRACTION <= fraction <= max_fraction
            and solidity >= 0.45 and 0.25 <= aspect <= 3.5)


def find_pills(image: Image.Image):
    """Return (labels, [(area, label, box)]) for every plausible pill, largest first."""
    small = np.asarray(image.convert("RGB").resize((SEG, SEG), Image.BILINEAR), dtype=np.float32)
    lum = small[..., 0] * 0.299 + small[..., 1] * 0.587 + small[..., 2] * 0.114

    fg = (lum - np.minimum(_box_mean(lum, RADIUS_SMALL), _box_mean(lum, RADIUS_LARGE))) > CONTRAST
    fg = ndimage.binary_closing(fg, np.ones((3, 3)))
    labels, count = ndimage.label(fg, np.ones((3, 3)))
    median = float(np.median(lum))
    found = []
    for label in range(1, count + 1):
        area, box, ys, xs = _blob_stats(labels, label)
        if area < MIN_AREA:
            continue
        if _plausible_shape(area, box, MAX_FRACTION) and lum[ys, xs].mean() >= median + 15:
            found.append((area, label, box))
    if found:
        return labels, sorted(found, reverse=True)

    # Fallback: colour distance from the frame border.
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    bg = np.median(border, axis=0)
    distance = np.sqrt(((small - bg) ** 2).sum(-1))
    fg = distance > max(_otsu(distance), BG_MIN_DISTANCE)
    fg = ndimage.binary_closing(fg, np.ones((3, 3)))
    fg = ndimage.binary_fill_holes(fg)
    fg = ndimage.binary_opening(fg, np.ones((3, 3)))
    labels, count = ndimage.label(fg, np.ones((3, 3)))
    for label in range(1, count + 1):
        area, box, _, _ = _blob_stats(labels, label)
        if area < MIN_AREA or not _plausible_shape(area, box, BG_MAX_FRACTION):
            continue
        blob = labels == label
        inner = blob & ~ndimage.binary_erosion(blob, iterations=2)
        outer = ndimage.binary_dilation(blob, iterations=2) & ~blob
        if not inner.any() or not outer.any():
            continue
        edge = float(np.sqrt(((small[inner].mean(0) - small[outer].mean(0)) ** 2).sum()))
        if edge >= BG_EDGE_CONTRAST:
            found.append((area, label, box))
    return labels, sorted(found, reverse=True)


def masked_crop(image: Image.Image, labels: np.ndarray, pill) -> Image.Image:
    """256x256 square crop around one pill, everything else painted DARK_BG."""
    image = image.convert("RGB")
    w, h = image.size
    _, label, (bx0, by0, bx1, by1) = pill
    sx, sy = w / SEG, h / SEG
    left, right = bx0 * sx, (bx1 + 1) * sx
    top, bottom = by0 * sy, (by1 + 1) * sy
    side = int(min(max(max(right - left, bottom - top) * 1.18, 32), min(w, h)))
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0 = int(min(max(cx - side / 2, 0), w - side))
    y0 = int(min(max(cy - side / 2, 0), h - side))
    crop = image.crop((x0, y0, x0 + side, y0 + side)).resize((OUTPUT, OUTPUT), Image.BILINEAR)
    yy, xx = np.mgrid[0:OUTPUT, 0:OUTPUT]
    mx = np.clip(((x0 + (xx + 0.5) * side / OUTPUT) * SEG / w).astype(int), 0, SEG - 1)
    my = np.clip(((y0 + (yy + 0.5) * side / OUTPUT) * SEG / h).astype(int), 0, SEG - 1)
    mask = ndimage.binary_dilation(ndimage.binary_fill_holes(labels[my, mx] == label))
    array = np.asarray(crop).copy()
    if mask.sum() >= mask.size * 0.01:
        array[~mask] = DARK_BG
    return Image.fromarray(array)


def all_crops(image: Image.Image, max_pills: int = 60) -> list[Image.Image]:
    labels, pills = find_pills(image)
    return [masked_crop(image, labels, p) for p in pills[:max_pills]]
