import numpy as np
from PIL import Image, ImageDraw
import glob
from scipy import ndimage

SEG = 128


def candidates(image, use_local=True):
    small = np.asarray(image.resize((SEG, SEG), Image.BILINEAR), dtype=np.float32)
    L = small.mean(axis=2)
    local = ndimage.uniform_filter(L, size=21, mode='nearest')
    fg = L - local > 12
    if use_local:
        # bright specks only; fill small holes so a pill interior is solid
        fg = ndimage.binary_closing(fg, np.ones((3, 3)))
        fg = ndimage.binary_fill_holes(fg)
    lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
    global_med = float(np.median(L))
    out = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        area = len(xs)
        frac = area / (SEG * SEG)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        border = x0 == 0 or y0 == 0 or x1 == SEG - 1 or y1 == SEG - 1
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        solidity = area / (bw * bh)
        aspect = bw / bh
        meanL = float(L[ys, xs].mean())
        valid = (
            not border
            and 0.0003 <= frac <= 0.60
            and solidity >= 0.45
            and 0.25 <= aspect <= 3.5
        )
        out.append(dict(area=area, frac=frac, border=border, solidity=solidity,
                        aspect=aspect, meanL=meanL, valid=valid, bbox=(x0, y0, x1, y1)))
    out.sort(key=lambda b: -b['area'])
    return out, global_med


def choose(image, rule):
    cands, med = candidates(image)
    valid = [c for c in cands if c['valid']]
    if rule == 'largest':
        return valid[0] if valid else None, med, cands
    if rule == 'bright':
        bright = [c for c in valid if c['meanL'] >= med + 15]
        if bright:
            return max(bright, key=lambda c: c['area']), med, cands
        small = [c for c in valid if c['frac'] <= 0.30]
        return (max(small, key=lambda c: c['area']) if small else (valid[0] if valid else None)), med, cands


def report(name, image):
    print('===', name, image.size)
    for rule in ('largest', 'bright'):
        c, med, allc = choose(image, rule)
        print(' rule', rule, 'globalMedL %.1f' % med)
        for b in allc[:4]:
            print('   area%%=%.1f bbox=%s border=%s sol=%.2f asp=%.2f L=%.1f valid=%s'
                  % (100 * b['frac'], b['bbox'], b['border'], b['solidity'], b['aspect'], b['meanL'], b['valid']))
        if c:
            b = c['bbox']
            print('   -> PICK area%%=%.1f L=%.1f bbox=%s' % (100 * c['frac'], c['meanL'], b))
        else:
            print('   -> NONE (fallback centre crop)')


report('synthetic tray', Image.open('/tmp/tray_frame.png'))

# single close-up: pill at 35% of frame on dark cradle
good = sorted(glob.glob('../data/prepared/pill/test/good/*.png'))[0]
pill = Image.open(good).convert('RGB').crop((150, 150, 650, 650))
frame = Image.new('RGB', (1200, 900), (35, 40, 55))
pill = pill.resize((520, 400), Image.BILINEAR)
frame.paste(pill, (340, 250))
report('single close-up', frame)

# raw MVTec training framing (pill fills ~90% on near-black)
report('MVTec raw', Image.open(good).convert('RGB'))
