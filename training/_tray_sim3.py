import numpy as np
from PIL import Image
import glob
from scipy import ndimage

SEG = 128


def fg_mask(image):
    small = np.asarray(image.resize((SEG, SEG), Image.BILINEAR), dtype=np.float32)
    L = small.mean(axis=2)
    m10 = ndimage.uniform_filter(L, size=21, mode='nearest')
    m40 = ndimage.uniform_filter(L, size=81, mode='nearest')
    fg = (L - np.minimum(m10, m40)) > 12
    fg = ndimage.binary_closing(fg, np.ones((3, 3)))
    return L, fg


def describe(name, image):
    L, fg = fg_mask(image)
    lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
    med = float(np.median(L))
    rows = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        area = len(xs)
        if area < 12:
            continue
        frac = area / (SEG * SEG)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        border = x0 == 0 or y0 == 0 or x1 == SEG - 1 or y1 == SEG - 1
        sol = area / ((x1 - x0 + 1) * (y1 - y0 + 1))
        asp = (x1 - x0 + 1) / (y1 - y0 + 1)
        meanL = float(L[ys, xs].mean())
        valid = not border and 0.0003 <= frac <= 0.60 and sol >= 0.45 and 0.25 <= asp <= 3.5
        rows.append((area, frac, border, sol, asp, meanL, valid, (x0, y0, x1, y1)))
    rows.sort(key=lambda r: -r[0])
    valid = [r for r in rows if r[6]]
    print('===', name, image.size, 'nblobs', len(rows), 'medL %.0f' % med)
    for r in rows[:5]:
        print('   area%%=%.2f border=%s sol=%.2f asp=%.2f L=%.0f valid=%s bbox=%s'
              % (100 * r[1], r[2], r[3], r[4], r[5], r[6], r[7]))
    print('   VALID', len(valid), '->', [round(100 * r[1], 2) for r in valid[:12]])


describe('synthetic tray', Image.open('/tmp/tray_frame.png'))
good = sorted(glob.glob('../data/prepared/pill/test/good/*.png'))[0]
pill = Image.open(good).convert('RGB').crop((150, 150, 650, 650))
frame = Image.new('RGB', (1200, 900), (35, 40, 55))
frame.paste(pill.resize((520, 400), Image.BILINEAR), (340, 250))
describe('single close-up', frame)

# small pill in a big tray (tiny objects)
frame2 = Image.new('RGB', (1200, 900), (35, 40, 55))
for i in range(12):
    x = 100 + (i % 4) * 260
    y = 150 + (i // 4) * 220
    frame2.paste(Image.open(sorted(glob.glob('../data/prepared/pill/test/good/*.png'))[i]).convert('RGB')
                 .crop((150, 150, 650, 650)).resize((90, 70), Image.BILINEAR), (x, y))
describe('tiny pills tray', frame2)
describe('MVTec raw', Image.open(good).convert('RGB'))
