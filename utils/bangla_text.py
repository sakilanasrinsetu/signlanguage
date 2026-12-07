"""Render Bengali with RAQM shaping and an explicit Latin font fallback."""

import re
from functools import lru_cache
from pathlib import Path

from PIL import ImageDraw, ImageFont, features

from config import FONT_PATH

LATIN_FONT = FONT_PATH.parent / "NotoSans-Regular.ttf"
SCRIPT_RUNS = re.compile(r"[\u0980-\u09ff]+|[^\u0980-\u09ff]+")


@lru_cache(maxsize=16)
def load_font(path=FONT_PATH, size=24):
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Font missing: {path}. Supply --font with a Bengali TTF."
        )
    if not features.check_feature("raqm"):
        raise RuntimeError(
            "Pillow needs libraqm/HarfBuzz for correct Bengali shaping. "
            "Install a Pillow wheel with RAQM support."
        )
    return ImageFont.truetype(
        str(path), size=size, layout_engine=ImageFont.Layout.RAQM
    )


def annotate(image, lines, font_path=FONT_PATH, size=24):
    """Draw shaped script runs; Bengali-only fonts lack English glyphs."""
    image = image.copy()
    bengali = load_font(font_path, size)
    latin = load_font(LATIN_FONT, size)
    draw = ImageDraw.Draw(image)
    y = 8
    for line in lines:
        runs = [
            (run, bengali if "\u0980" <= run[0] <= "\u09ff" else latin)
            for run in SCRIPT_RUNS.findall(line)
        ]
        width = sum(draw.textlength(run, font=font) for run, font in runs)
        draw.rectangle(
            (4, y, min(image.width, int(width) + 16), y + size + 12),
            fill=(15, 23, 42),
        )
        x = 8.0
        for run, font in runs:
            draw.text(
                (x, y + size + 2), run, font=font, fill="white", anchor="ls"
            )
            x += draw.textlength(run, font=font)
        y += size + 20
    return image
