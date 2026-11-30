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

pills = e2e.crops(im)
print("crops", len(pills))
for i, p in enumerate(pills[:3]):
    p.save(f"/tmp/tray_crop_{i}.png")
    a = np.asarray(p)
    print(i, "mean", a.mean(), "blackfrac", (a.sum(axis=2) < 40).mean(), "scores", e2e.score(p))
im.save("/tmp/tray_frame_final.png")

from adapt_normalization import masked_pill
m = masked_pill(Image.open(base[0]))
m.save("/tmp/mvtec_masked.png")
print("mvtec masked mean", np.asarray(m).mean(), "blackfrac", (np.asarray(m).sum(axis=2) < 40).mean(), "score", e2e.score(m))
