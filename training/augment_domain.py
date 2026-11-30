"""Build a domain-augmented copy of the prepared split for EfficientAD.

The original MVTec frames put the pill at almost the same position and scale in
every image.  EfficientAD's student therefore memorises that layout and flags a
perfectly good pill as anomalous as soon as it moves or changes size by ~10%.

This script keeps the official test set untouched but rewrites ``train/good``
with the same defect-free pills composited at random positions, scales,
rotations and backgrounds.  Training on that copy teaches the student a
position- and scale-invariant representation while still seeing only good
pills.

Output layout matches the prepared split, so ``train.py`` can consume it with
``TABLET_PREPARED=<out>``::

    <out>/pill/train/good/*.png        # augmented
    <out>/pill/calib/good/*.png        # linked from source
    <out>/pill/test/<defect>/*.png     # linked from source (untouched)
    <out>/pill/ground_truth/<defect>/*_mask.png

Usage::

    python training/augment_domain.py --variants 12 --workers 8
"""

from __future__ import annotations

import argparse
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from common import PREPARED_ROOT, TABLET_DATA, ensure_dirs

CATEGORY = "pill"
CANVAS = 800
BG_DISTANCE = 30

# Backgrounds seen on a line: dark cradle, grey/white tray, blue/green plastic,
# and a few saturated colours.  Gradients and noise are added on top.
BG_COLOURS = [
    (13, 13, 22),
    (18, 20, 30),
    (45, 45, 50),
    (90, 90, 95),
    (140, 140, 140),
    (200, 200, 200),
    (235, 235, 235),
    (20, 140, 40),
    (15, 90, 55),
    (30, 60, 120),
    (120, 30, 30),
    (180, 160, 40),
]


def _border_colour(a: np.ndarray) -> np.ndarray:
    border = np.concatenate(
        [a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)]
    )
    return np.median(border, axis=0)


def _pill_rgba(image: Image.Image) -> Image.Image:
    """Return the pill cropped to its bbox with a feathered alpha channel."""
    a = np.asarray(image.convert("RGB"), dtype=np.float32)
    bg = _border_colour(a)
    mask = np.linalg.norm(a - bg, axis=2) > BG_DISTANCE
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("no foreground found")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
    crop = image.convert("RGB").crop((x0, y0, x1, y1))
    alpha = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8))
    alpha = alpha.filter(ImageFilter.GaussianBlur(3))
    rgba = crop.convert("RGBA")
    rgba.putalpha(alpha)
    return rgba


def _background(rng: random.Random) -> Image.Image:
    if rng.random() < 0.55:
        base = np.broadcast_to(
            np.array(rng.choice(BG_COLOURS), dtype=np.float32), (CANVAS, CANVAS, 3)
        ).copy()
    else:
        c0 = np.array(rng.choice(BG_COLOURS), dtype=np.float32)
        c1 = np.array(rng.choice(BG_COLOURS), dtype=np.float32)
        t = np.linspace(0.0, 1.0, CANVAS, dtype=np.float32)[:, None, None]
        base = c0[None, None, :] * (1 - t) + c1[None, None, :] * t
        base = np.broadcast_to(base, (CANVAS, CANVAS, 3)).copy()
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1.5, 6.0), base.shape)
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))


def _jitter(pill: Image.Image, rng: random.Random) -> Image.Image:
    rgb = pill.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.80, 1.20))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.85, 1.15))
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.80, 1.20))
    if rng.random() < 0.35:
        rgb = rgb.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    out = rgb.convert("RGBA")
    out.putalpha(pill.getchannel("A"))
    return out


def _paste(canvas: Image.Image, pill: Image.Image, rng: random.Random, target_frac: float) -> None:
    scale = (target_frac * CANVAS) / max(pill.width, pill.height)
    w = max(8, int(pill.width * scale))
    h = max(8, int(pill.height * scale))
    p = pill.resize((w, h), Image.BILINEAR)
    angle = rng.uniform(-25, 25)
    p = p.rotate(angle, resample=Image.BICUBIC, expand=True)
    w, h = p.size
    x = rng.randint(-w // 4, CANVAS - 3 * w // 4)
    y = rng.randint(-h // 4, CANVAS - 3 * h // 4)
    canvas.paste(p, (x, y), p)


def _make_one(args: tuple[int, int, str]) -> str:
    index, variant, src = args
    rng = random.Random(1000 * index + variant)
    np.random.seed((1000 * index + variant) % (2**32))

    source = Image.open(src).convert("RGB")
    pill = _pill_rgba(source)
    if rng.random() < 0.15:
        # Keep a few canonical frames so the original domain is not forgotten.
        out = source.copy()
    else:
        out = _background(rng)
        # Main pill: fill 35-95% of the frame, anywhere in it.
        _paste(out, _jitter(pill, rng), rng, rng.uniform(0.35, 0.95))
        # 0-2 neighbours, as seen at the edge of a tight crop from a tray.
        if rng.random() < 0.50:
            for _ in range(rng.randint(1, 2)):
                _paste(out, _jitter(pill, rng), rng, rng.uniform(0.20, 0.50))
    return out


def _write(task: tuple[int, int, str, str]) -> str:
    index, variant, src, dst = task
    image = _make_one((index, variant, src))
    image.save(dst, format="PNG", optimize=False, compress_level=1)
    return dst


def _link_tree(src_root: Path, dst_root: Path) -> None:
    """Hard-link every file below ``src_root`` into ``dst_root``."""
    for path in src_root.rglob("*"):
        if not path.is_file():
            continue
        target = dst_root / path.relative_to(src_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        try:
            os.link(path, target)
        except OSError:
            target.write_bytes(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PREPARED_ROOT / CATEGORY)
    parser.add_argument("--out", type=Path, default=TABLET_DATA / "prepared_aug" / CATEGORY)
    parser.add_argument("--variants", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ensure_dirs()

    src_train = args.source / "train" / "good"
    files = sorted(src_train.glob("*.png"))
    if not files:
        raise SystemExit(f"no training images in {src_train}")

    out_train = args.out / "train" / "good"
    if out_train.exists():
        for old in out_train.glob("*.png"):
            old.unlink()
    out_train.mkdir(parents=True, exist_ok=True)

    tasks = []
    for index, src in enumerate(files):
        for variant in range(args.variants):
            dst = out_train / f"{src.stem}_{variant:02d}.png"
            tasks.append((index, variant, str(src), str(dst)))

    print(f"[augment] {len(files)} sources x {args.variants} = {len(tasks)} images", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(_write, tasks, chunksize=4), start=1):
            if done % 200 == 0:
                print(f"[augment] {done}/{len(tasks)}", flush=True)

    # Test, calibration and ground-truth data stay exactly as they were.
    for name in ("calib", "test", "ground_truth"):
        if (args.source / name).is_dir():
            _link_tree(args.source / name, args.out / name)
    print(f"[augment] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
