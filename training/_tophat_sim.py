import glob
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

SEG = 128
TH = 12
SE = 61


def top_hat_mask(image, se=SE):
    small = np.asarray(image.convert("RGB").resize((SEG, SEG), Image.BILINEAR), dtype=np.float32)
    lum = small.mean(axis=2)
    opened = ndimage.grey_opening(lum, size=(se, se), mode="nearest")
    fg = (lum - opened) > TH
    fg = ndimage.binary_closing(fg, np.ones((3, 3)))
    return lum, fg


def blobs_of(fg, lum):
    labels, count = ndimage.label(fg, structure=np.ones((3, 3)))
    med = float(np.median(lum))
    total = SEG * SEG
    out = []
    for label in range(1, count + 1):
        mask = labels == label
        ys, xs = np.where(mask)
        area = len(xs)
        if area < 12:
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        # fill holes inside this blob before judging shape
        sub = mask[y0:y1 + 1, x0:x1 + 1]
        filled = ndimage.binary_fill_holes(sub)
        filled_area = int(filled.sum())
        frac = filled_area / total
        sol = filled_area / ((x1 - x0 + 1) * (y1 - y0 + 1))
        asp = (x1 - x0 + 1) / (y1 - y0 + 1)
        mean_lum = float(lum[ys, xs].mean())
        border = x0 == 0 or y0 == 0 or x1 == SEG - 1 or y1 == SEG - 1
        valid = (not border and 0.0003 <= frac <= 0.60 and sol >= 0.45
                 and 0.25 <= asp <= 3.5 and mean_lum >= med + 15)
        out.append((filled_area, label, x0, y0, x1, y1, valid, round(frac * 100, 2), round(sol, 2), round(mean_lum)))
    out.sort(reverse=True)
    return labels, out


def report(name, image):
    lum, fg = top_hat_mask(image)
    labels, blobs = blobs_of(fg, lum)
    valid = [b for b in blobs if b[6]]
    print(f"=== {name:22s} blobs={len(blobs):2d} valid={len(valid):2d} medL={np.median(lum):.0f}")
    for b in blobs[:4]:
        print("   area%%=%.2f sol=%.2f L=%.0f valid=%s bbox=%s" % (b[7], b[8], b[9], b[6], b[2:6]))
    print("   valid areas", [b[7] for b in valid[:12]])


def pill_cutout(path):
    """Pill with transparent background, so simulation has no dark halo."""
    im = Image.open(path).convert("RGB")
    # crude: pill is bright, background near black
    a = np.asarray(im).astype(np.float32)
    alpha = (a.max(axis=2) > 45).astype(np.uint8) * 255
    alpha = ndimage.binary_fill_holes(alpha > 0).astype(np.uint8) * 255
    rgba = im.convert("RGBA")
    rgba.putalpha(Image.fromarray(alpha))
    ys, xs = np.where(alpha > 0)
    return rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def make_tray(variant=0, pill_size=(150, 110), n=10):
    W, H = 1600, 1200
    table = [(120, 95, 70), (60, 60, 65), (150, 150, 140)][variant % 3]
    tray = [(70, 90, 115), (25, 30, 45), (90, 105, 80)][variant % 3]
    im = Image.new("RGB", (W, H), table)
    ImageDraw.Draw(im).rounded_rectangle((140, 300, 1460, 1050), radius=60, fill=tray)
    base = sorted(glob.glob("../data/prepared/pill/test/good/*.png"))
    for i in range(n):
        cut = pill_cutout(base[i]).resize(pill_size, Image.BILINEAR)
        im.paste(cut, (180 + (i % 5) * 260, 360 + (i // 5) * 300), cut)
    return im


report("pill close-up", make_tray(n=0) if False else Image.open("/tmp/tray_frame_final.png"))
for v in range(3):
    report(f"good tray v{v}", make_tray(v))
report("single pill", Image.new("RGB", (1200, 900), (35, 40, 55)))
base = sorted(glob.glob("../data/prepared/pill/test/good/*.png"))
frame = Image.new("RGB", (1200, 900), (35, 40, 55))
cut = pill_cutout(base[0]).resize((520, 400), Image.BILINEAR)
frame.paste(cut, (340, 250), cut)
report("single close-up", frame)
report("MVTec raw", Image.open(base[0]).convert("RGB"))
