"""Generate Android launcher icons from a square logo PNG.

Usage:
    python scripts/make_launcher_icons.py <logo.png> <android/app/src/main/res>

Writes legacy icons (ic_launcher / ic_launcher_round) for every density and an
adaptive-icon foreground (Android 8+) with a white background colour.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

DENSITIES = {"mdpi": 1.0, "hdpi": 1.5, "xhdpi": 2.0, "xxhdpi": 3.0, "xxxhdpi": 4.0}
BG = (255, 255, 255, 255)


def placed(logo: Image.Image, canvas: int, content: int) -> Image.Image:
    """Logo resized to `content` px, centred on a white `canvas` px square."""
    out = Image.new("RGBA", (canvas, canvas), BG)
    small = logo.resize((content, content), Image.LANCZOS)
    off = (canvas - content) // 2
    out.alpha_composite(small, (off, off))
    return out


def circle(img: Image.Image) -> Image.Image:
    n = img.size[0]
    scale = 4  # supersample the mask for a smooth edge
    mask = Image.new("L", (n * scale, n * scale), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, n * scale - 1, n * scale - 1), fill=255)
    mask = mask.resize((n, n), Image.LANCZOS)
    out = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out


def main(src: str, res: str) -> None:
    logo = Image.open(src).convert("RGBA")
    res_dir = Path(res)
    for name, f in DENSITIES.items():
        d = res_dir / f"mipmap-{name}"
        d.mkdir(parents=True, exist_ok=True)
        legacy = round(48 * f)
        # Square icon: full logo. Round icon: shrink so the corner brackets
        # stay inside the circle.
        placed(logo, legacy, legacy).save(d / "ic_launcher.png", optimize=True)
        circle(placed(logo, legacy, round(legacy * 0.84))).save(
            d / "ic_launcher_round.png", optimize=True)
        # Adaptive foreground: 108dp canvas; logo at 60dp keeps the bracket
        # corners inside the 72dp circular mask used by most launchers.
        fg = Image.new("RGBA", (round(108 * f),) * 2, (0, 0, 0, 0))
        small = logo.resize((round(60 * f),) * 2, Image.LANCZOS)
        off = (fg.size[0] - small.size[0]) // 2
        fg.alpha_composite(small, (off, off))
        fg.save(d / "ic_launcher_foreground.png", optimize=True)
    print(f"wrote icons for {len(DENSITIES)} densities under {res_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
