"""Bake glyph PNGs used by the compositor (the master's pre-baked-glyph model).

Each character is rendered once from a TTF to a tight-cropped RGBA silhouette
(RGB=0, alpha=antialiased coverage). Glyph colour is applied per plate variant
at composite time, so one baked set serves white/black/yellow/red plates.

    python scripts/bake_glyphs.py                    # uses the bundled font
    python scripts/bake_glyphs.py --font MyPlate.ttf # swap in a different font

Some TTFs (old dafont-style "symbol" fonts among them) only expose their
glyphs through a (3,0) Microsoft-Symbol cmap, keyed at U+F0xx rather than
plain ASCII -- PIL renders those blank unless you pass encoding="symb" at
load time. This script auto-detects that per font (probes digits+letters
under "unic" then "symb" and picks whichever covers all of them) so a newly
dropped-in font doesn't need special-casing; --encoding overrides the guess.

Main/mini glyph heights come from project_configurations.jsonnet's plate_config
(main_height/mini_height) -- components/{numbers,letters,mini_numbers}/*.png was
already baked from those exact numbers, so changing them there does nothing
until this script is re-run.
"""
from __future__ import annotations

import argparse
import os
import string
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DIGITS = string.digits
LETTERS = string.ascii_uppercase
ALL_CHARS = DIGITS + LETTERS
CANDIDATE_ENCODINGS = ("unic", "symb")


def _renders(ch: str, font: ImageFont.FreeTypeFont) -> bool:
    canvas = Image.new("L", (600, 600), 0)
    ImageDraw.Draw(canvas).text((300, 300), ch, fill=255, font=font, anchor="mm")
    return canvas.getbbox() is not None


def _detect_encoding(font_path: str) -> str:
    """Probe DIGITS+LETTERS under each candidate encoding, return the first
    that covers all of them."""
    probe_size = 200
    missing_by_encoding = {}
    for encoding in CANDIDATE_ENCODINGS:
        try:
            font = ImageFont.truetype(font_path, probe_size, encoding=encoding)
        except OSError as e:
            # e.g. "invalid charmap handle" -- the font has no cmap subtable
            # for this encoding at all (this font has no (3,1) Windows-Unicode
            # table, only (1,0) Mac and (3,0) Symbol).
            missing_by_encoding[encoding] = f'unavailable ({e})'
            continue
        missing = [ch for ch in ALL_CHARS if not _renders(ch, font)]
        if not missing:
            return encoding
        missing_by_encoding[encoding] = missing
    raise RuntimeError(
        f"{font_path}: no candidate encoding covers 0-9/A-Z. "
        f"Missing glyphs per encoding: {missing_by_encoding}"
    )


def _render_char(ch: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    """Render one char as a tight-cropped RGBA silhouette (RGB=0, A=coverage)."""
    canvas = Image.new("L", (600, 600), 0)
    d = ImageDraw.Draw(canvas)
    d.text((300, 300), ch, fill=255, font=font, anchor="mm")
    bbox = canvas.getbbox()
    if bbox is None:
        raise ValueError(f"font renders '{ch}' as blank")
    alpha = canvas.crop(bbox)
    out = Image.new("RGBA", alpha.size, (0, 0, 0, 0))
    out.putalpha(alpha)  # RGB stays 0; alpha carries the shape
    return out


def _bake_set(chars, height, font_path, encoding, outdir, suffix=""):
    os.makedirs(outdir, exist_ok=True)
    font = ImageFont.truetype(font_path, int(height * 1.35), encoding=encoding)
    for ch in chars:
        glyph = _render_char(ch, font)
        scale = height / glyph.height
        glyph = glyph.resize(
            (max(1, round(glyph.width * scale)), height), Image.LANCZOS
        )
        glyph.save(os.path.join(outdir, f"{ch}{suffix}.png"))
    return len(chars)


def _bake_dot(height, outdir):
    """Expiry separator; drawn as a square so it never depends on font '.' glyph."""
    s = max(6, height // 5)
    dot = Image.new("RGBA", (s, s), (0, 0, 0, 255))
    dot.save(os.path.join(outdir, "dot.png"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--font", default=os.path.join(ROOT, "fonts", "Indonesia License Plate.ttf"))
    ap.add_argument("--encoding", default=None, choices=CANDIDATE_ENCODINGS,
                     help="override the auto-detected PIL/FreeType cmap encoding")
    args = ap.parse_args()

    encoding = args.encoding or _detect_encoding(args.font)

    import main as m
    plate_cfg = m.load_config()["plate_config"]
    main_h = plate_cfg["main_height"]
    mini_h = plate_cfg["mini_height"]

    comp = os.path.join(ROOT, "components")
    n = _bake_set(DIGITS, main_h, args.font, encoding, os.path.join(comp, "numbers"))
    n += _bake_set(LETTERS, main_h, args.font, encoding, os.path.join(comp, "letters"))
    n += _bake_set(DIGITS, mini_h, args.font, encoding, os.path.join(comp, "mini_numbers"), suffix="_mini")
    _bake_dot(mini_h, os.path.join(comp, "mini_numbers"))
    print(f"baked {n} glyphs (+dot) from {args.font} (encoding={encoding})")


if __name__ == "__main__":
    main()
