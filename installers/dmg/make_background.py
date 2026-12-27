#!/usr/bin/env python3
"""Draw the background picture of the Mac download window.

Run by hand, only when the design changes:

    python3 installers/dmg/make_background.py

It writes background.tiff (normal and Retina sizes in one file), which is
committed. The window layout itself is in settings.py, next to this file.
"""
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 660, 460


def draw(scale):
    img = Image.new("RGB", (WIDTH * scale, HEIGHT * scale), (246, 246, 248))
    d = ImageDraw.Draw(img)

    def font(size, bold=False):
        f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size * scale)
        f.set_variation_by_name("Bold" if bold else "Regular")
        return f

    def box(*v):
        return [n * scale for n in v]

    d.text(box(WIDTH / 2, 46), "Drag to Applications", font=font(28, True),
           fill=(30, 30, 32), anchor="mm")
    orange = (232, 120, 30)
    d.rounded_rectangle(box(262, 147, 372, 163), radius=8 * scale, fill=orange)
    d.polygon([tuple(box(366, 127)), tuple(box(402, 155)), tuple(box(366, 183))],
              fill=orange)
    d.line(box(60, 254, WIDTH - 60, 254), fill=(214, 214, 218), width=scale)
    d.text(box(WIDTH / 2, 430), "Then read this before you open the app",
           font=font(12), fill=(105, 105, 110), anchor="mm")
    return img


def write_background(target):
    with tempfile.TemporaryDirectory() as tmp:
        one, two = Path(tmp) / "one.png", Path(tmp) / "two.png"
        draw(1).save(one, dpi=(72, 72))
        draw(2).save(two, dpi=(144, 144))
        subprocess.run(["tiffutil", "-cathidpicheck", str(one), str(two),
                        "-out", str(target)], check=True, capture_output=True)


if __name__ == "__main__":
    write_background(HERE / "background.tiff")
    print("wrote", HERE / "background.tiff")
