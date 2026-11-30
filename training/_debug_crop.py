import glob
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '.')
import _e2e_tray as e2e  # noqa: E402

base = sorted(glob.glob("../data/prepared/pill/test/good/*.png"))
W, H = 1600, 1200
im = Image.new("RGB", (W, H), (120, 95, 70))
ImageDraw.Draw(im).rounded_rectangle((140, 300, 1460, 1050), radius=60, fill=(70, 90, 115))
for i in range(10):
    p = Image.open(base[i]).convert("RGB").crop((150, 150, 650, 650)).resize((150, 150), Image.BILINEAR)
    im.paste(p, (180 + (i % 5) * 260, 360 + (i // 5) * 300))

labels, blobs, lum = e2e.segments(im)
print("blobs", [(a, b, (x0, y0, x1, y1)) for a, b, x0, y0, x1, y1 in blobs])
for idx, (area, label, x0, y0, x1, y1) in enumerate(blobs[:3]):
    sx, sy = W / e2e.SEG, H / e2e.SEG
    left, right = x0 * sx, (x1 + 1) * sx
    top, bottom = y0 * sy, (y1 + 1) * sy
    side = int(max(right - left, bottom - top) * 1.18)
    side = min(max(side, 32), min(W, H))
    cx, cy = int((left + right) / 2), int((top + bottom) / 2)
    x = min(max(cx - side // 2, 0), W - side)
    y = min(max(cy - side // 2, 0), H - side)
    crop = im.crop((x, y, x + side, y + side))
    yy, xx = np.mgrid[0:e2e.OUTPUT, 0:e2e.OUTPUT]
    src_x = x + (xx + 0.5) * side / e2e.OUTPUT
    src_y = y + (yy + 0.5) * side / e2e.OUTPUT
    mx = np.clip((src_x * e2e.SEG / W).astype(int), 0, e2e.SEG - 1)
    my = np.clip((src_y * e2e.SEG / H).astype(int), 0, e2e.SEG - 1)
    raw = labels[my, mx] == label
    filled = ndimage_fill = __import__('scipy').ndimage.binary_fill_holes(raw)
    print(idx, "bbox128", (x0, y0, x1, y1), "left/right/top/bottom", round(left), round(right), round(top), round(bottom),
          "side", side, "xy", x, y, "rawmaskfrac", raw.mean(), "filled", filled.mean())
    crop.save(f"/tmp/debug_crop_{idx}.png")
    Image.fromarray((raw * 255).astype(np.uint8)).save(f"/tmp/debug_mask_{idx}.png")
    Image.fromarray((labels == label).astype(np.uint8) * 255).resize((512, 512), Image.NEAREST).save(f"/tmp/debug_label_{idx}.png")
