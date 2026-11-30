import numpy as np
from PIL import Image, ImageDraw
import glob
from scipy import ndimage

rng = np.random.default_rng(0)
W, H = 1600, 1200
im = Image.new('RGB', (W, H), (120, 95, 70))
d = ImageDraw.Draw(im)
tray = (140, 300, 1460, 1050)
d.rounded_rectangle(tray, radius=60, fill=(70, 90, 115))
files = sorted(glob.glob('../data/prepared/pill/test/good/*.png'))[:10]
positions = []
for i, f in enumerate(files):
    p = Image.open(f).convert('RGB').crop((150, 150, 650, 650)).resize((150, 110), Image.BILINEAR)
    x = 200 + (i % 5) * 250
    y = 380 + (i // 5) * 300
    im.paste(p, (x, y))
    positions.append((x, y))
im.save('/tmp/tray_frame.png')
print('frame', im.size, 'pills', positions)

SEG = 128
small = np.asarray(im.resize((SEG, SEG), Image.BILINEAR), dtype=np.float32)


def blobs(fg):
    lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
    out = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        if len(xs) < 8:
            continue
        out.append((len(xs), k, xs.min(), ys.min(), xs.max(), ys.max()))
    out.sort(reverse=True)
    return out


def describe(name, fg):
    bs = blobs(fg)
    print(name, 'nblobs', len(bs))
    for a, k, x0, y0, x1, y1 in bs[:6]:
        border = x0 == 0 or y0 == 0 or x1 == SEG - 1 or y1 == SEG - 1
        print('   area%%=%.1f bbox=%dx%d border=%s' % (100 * a / (SEG * SEG), x1 - x0 + 1, y1 - y0 + 1, border))


border = np.concatenate([small[:4].reshape(-1, 3), small[-4:].reshape(-1, 3), small[:, :4].reshape(-1, 3), small[:, -4:].reshape(-1, 3)])
bg = np.median(border, axis=0)
print('border bg', bg)
describe('border-color', np.linalg.norm(small - bg, axis=2) > 30)

q = (small // 16).astype(int)
keys = q[:, :, 0] * 1024 + q[:, :, 1] * 32 + q[:, :, 2]
vals, counts = np.unique(keys, return_counts=True)
dom = vals[counts.argmax()]
dr, dg, db = (dom // 1024) * 16, ((dom // 32) % 32) * 16, (dom % 32) * 16
print('dominant', dr, dg, db)
describe('dominant-color', np.linalg.norm(small - np.array([dr, dg, db]), axis=2) > 30)

L = small.mean(axis=2)
local = ndimage.uniform_filter(L, size=21, mode='nearest')
describe('local-brightness', L - local > 18)
