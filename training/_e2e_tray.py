import glob
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from scipy import ndimage

SEG = 128
OUTPUT = 256
TH = 12
SE = 61
DARK = (13, 13, 22)

session = ort.InferenceSession("../data/exports_adapted/efficientad_pill_inline.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
names = [o.name for o in session.get_outputs()]


def segments(image):
    small = np.asarray(image.convert("RGB").resize((SEG, SEG), Image.BILINEAR), dtype=np.float32)
    lum = small.mean(axis=2)
    opened = ndimage.grey_opening(lum, size=(SE, SE), mode="nearest")
    fg = lum - opened > TH
    fg = ndimage.binary_closing(fg, np.ones((3, 3)))
    labels, count = ndimage.label(fg, np.ones((3, 3)))
    median = float(np.median(lum))
    total = SEG * SEG
    out = []
    for label in range(1, count + 1):
        mask = labels == label
        ys, xs = np.where(mask)
        if len(xs) < 12:
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        sub = mask[y0:y1 + 1, x0:x1 + 1]
        filled_area = int(ndimage.binary_fill_holes(sub).sum())
        frac = filled_area / total
        sol = filled_area / ((x1 - x0 + 1) * (y1 - y0 + 1))
        asp = (x1 - x0 + 1) / (y1 - y0 + 1)
        mean_lum = float(lum[ys, xs].mean())
        border = x0 == 0 or y0 == 0 or x1 == SEG - 1 or y1 == SEG - 1
        if border or not (0.0003 <= frac <= 0.60) or sol < 0.45 or not (0.25 <= asp <= 3.5) or mean_lum < median + 8:
            continue
        out.append((filled_area, label, x0, y0, x1, y1))
    out.sort(reverse=True)
    return labels, out


def crops(image):
    w, h = image.size
    labels, blobs = segments(image)
    result = []
    for area, label, x0, y0, x1, y1 in blobs:
        sx, sy = w / SEG, h / SEG
        left, right = x0 * sx, (x1 + 1) * sx
        top, bottom = y0 * sy, (y1 + 1) * sy
        side = int(max(right - left, bottom - top) * 1.18)
        side = min(max(side, 32), min(w, h))
        cx, cy = int((left + right) / 2), int((top + bottom) / 2)
        x = min(max(cx - side // 2, 0), w - side)
        y = min(max(cy - side // 2, 0), h - side)
        crop = image.convert("RGB").crop((x, y, x + side, y + side)).resize((OUTPUT, OUTPUT), Image.BILINEAR)
        yy, xx = np.mgrid[0:OUTPUT, 0:OUTPUT]
        src_x = x + (xx + 0.5) * side / OUTPUT
        src_y = y + (yy + 0.5) * side / OUTPUT
        mx = np.clip((src_x * SEG / w).astype(int), 0, SEG - 1)
        my = np.clip((src_y * SEG / h).astype(int), 0, SEG - 1)
        mask = ndimage.binary_fill_holes(labels[my, mx] == label)
        mask = ndimage.binary_dilation(mask, iterations=1)
        array = np.asarray(crop, dtype=np.uint8).copy()
        array[~mask] = DARK
        result.append(Image.fromarray(array))
    return result


def score(pil):
    a = np.asarray(pil, dtype=np.float32) / 255.0
    out = dict(zip(names, session.run(None, {input_name: np.transpose(a, (2, 0, 1))[None]})))
    return float(np.asarray(out["pred_score"]).ravel()[0])


def run(name, image):
    pills = crops(image)
    scores = [score(p) for p in pills]
    print(f"{name:26s} pills={len(pills):2d} max={max(scores) if scores else float('nan'):.3f} "
          f"p50={np.median(scores) if scores else float('nan'):.3f} "
          f"frac>0.386={np.mean(np.array(scores) > 0.386) if scores else 0:.2f}")
    return pills


def pill_cutout(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    alpha = (a.max(axis=2) > 45).astype(np.uint8) * 255
    alpha = ndimage.binary_fill_holes(alpha > 0).astype(np.uint8) * 255
    rgba = im.convert("RGBA")
    rgba.putalpha(Image.fromarray(alpha))
    ys, xs = np.where(alpha > 0)
    return rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def make_tray(variant=0, n=10, defect_path=None, scale=1.0):
    W, H = 1600, 1200
    table = [(120, 95, 70), (60, 60, 65), (150, 150, 140)][variant % 3]
    tray = [(70, 90, 115), (25, 30, 45), (90, 105, 80)][variant % 3]
    im = Image.new("RGB", (W, H), table)
    ImageDraw.Draw(im).rounded_rectangle((140, 300, 1460, 1050), radius=60, fill=tray)
    base = sorted(glob.glob("../data/prepared/pill/test/good/*.png"))
    for i in range(n):
        cut = pill_cutout(base[i]).resize((int(150 * scale), int(110 * scale)), Image.BILINEAR)
        im.paste(cut, (180 + (i % 5) * 260, 360 + (i // 5) * 300), cut)
    if defect_path:
        cut = pill_cutout(defect_path).resize((int(150 * scale), int(110 * scale)), Image.BILINEAR)
        im.paste(cut, (1180, 660), cut)
    return im


defects = {
    d.split("/")[-1]: sorted(glob.glob(d + "/*.png"))
    for d in sorted(glob.glob("../data/prepared/pill/test/*")) if not d.endswith("good")
}

kept = None
for v in range(3):
    kept = run(f"good tray v{v}", make_tray(v))
for defect, files in defects.items():
    if files:
        run(f"1x {defect}", make_tray(0, 9, files[0]))
run("good tray small scale", make_tray(0, 10, None, 0.6))
if kept:
    kept[0].save("../training/_tray_crop_final.png")
print("saved first tray crop")
