"""Generate Indonesian plate-template PNGs (no font required).

Produces one RGBA template per variant under components/plates/. Templates carry
only the coloured plate body + border; glyph colour is applied at composite time
(see plate_generator.TEXT_COLORS), so a single baked glyph set serves every
variant.

Real Indonesian plates are 430 x 135 mm. We render at 2 px/mm -> 860 x 270,
with rounded corners transparent so the plate drops cleanly onto backgrounds.
Dimensions, scale, corner radius and frame inset/width come from
project_configurations.jsonnet's plate_template_config -- components/plates/*.png
was already baked from those exact numbers, so changing them there does nothing
until this script is re-run.

    python scripts/make_plates.py
"""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUTDIR = os.path.join(ROOT, "components", "plates")

# name -> (body BGRA-ish RGBA fill, inner-border colour or None)
VARIANTS = {
    "white":  ((255, 255, 255, 255), (20, 20, 20, 255)),    # post-2022 civilian, black text
    "black":  ((24, 24, 24, 255),    (235, 235, 235, 255)),  # pre-2022 civilian, white text
    "yellow": ((250, 202, 21, 255),  (20, 20, 20, 255)),     # public transport, black text
    "red":    ((196, 30, 30, 255),   (245, 245, 245, 255)),  # government, white text
}


def make_variant(outdir, w, h, radius, inset, frame_width, name: str, body, border) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=body)
    if border is not None:
        d.rounded_rectangle(
            [inset, inset, w - 1 - inset, h - 1 - inset],
            radius=max(radius - inset // 2, 2),
            outline=border,
            width=frame_width,
        )
    img.save(os.path.join(outdir, f"{name}.png"))


def main() -> None:
    import main as m
    tpl = m.load_config()["plate_template_config"]
    w = round(tpl["width_mm"] * tpl["px_per_mm"])
    h = round(tpl["height_mm"] * tpl["px_per_mm"])
    radius = tpl["corner_radius_px"]
    inset = tpl["frame_inset_px"]
    frame_width = tpl["frame_width_px"]

    os.makedirs(OUTDIR, exist_ok=True)
    for name, (body, border) in VARIANTS.items():
        make_variant(OUTDIR, w, h, radius, inset, frame_width, name, body, border)
    print(f"wrote {len(VARIANTS)} plate templates ({w}x{h}) to {OUTDIR}")


if __name__ == "__main__":
    main()
