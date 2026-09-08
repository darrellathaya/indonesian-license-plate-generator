"""Render PlateContent into a clean plate image with pixel-exact boxes.

Glyphs are scaled to the slot height (uniform character height, like real
plates) and horizontally compressed only if they overflow the slot width, so
narrow characters stay narrow. The boxes returned are the tight paste
regions of each glyph — they match drawn pixels by construction.

The expiry-row separator '.' is always drawn as a filled square dot (real
plates use a stamped dot, and FE-Font has no '.' glyph anyway).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy
from PIL import Image, ImageDraw

from ilpg.content import PlateContent
from ilpg.render.fonts import MAIN_CHARSET, FontLibrary
from ilpg.render.template import (
    CharBox,
    PlateLayout,
    TemplateGeometry,
    layout_plate,
)

BORDER_RADIUS = 16
# oversample glyph rasterization, then downscale into the slot (crisper)
GLYPH_OVERSAMPLE = 2
DOT_SIZE_RATIO = 0.45  # square dot side relative to slot width


@dataclass
class RenderedPlate:
    image: numpy.ndarray  # HxWx3 uint8 RGB, clean plate on full canvas
    content: PlateContent
    layout: PlateLayout
    font_name: str
    char_boxes: tuple[CharBox, ...]  # tight boxes, main line
    expiry_boxes: tuple[CharBox, ...]  # tight boxes, expiry row

    @property
    def style_name(self) -> str:
        return self.layout.style.name

    @property
    def plate_box(self) -> tuple[int, int, int, int]:
        return (0, 0, self.image.shape[1], self.image.shape[0])


def _rasterize_glyph(font, char: str, slot: CharBox) -> tuple[Image.Image, int]:
    """Rasterize `char` and fit it to the slot; return (L-mask, paste width)."""
    base_size = slot.h * GLYPH_OVERSAMPLE
    canvas = Image.new("L", (base_size * 2, base_size * 2), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((base_size // 2, base_size // 2), char, fill=255, font=font)
    bbox = canvas.getbbox()
    if bbox is None:
        raise ValueError(f"font renders empty glyph for {char!r}")
    glyph = canvas.crop(bbox)
    scale = slot.h / glyph.height
    width = min(slot.w, max(1, round(glyph.width * scale)))
    return glyph.resize((width, slot.h), Image.LANCZOS), width


def _draw_row(
    image: Image.Image,
    boxes: tuple[CharBox, ...],
    font,
    text_color,
) -> tuple[CharBox, ...]:
    """Draw one row of characters; return tight boxes of what was drawn."""
    draw = ImageDraw.Draw(image)
    tight = []
    for slot in boxes:
        if slot.char == ".":
            side = max(2, round(slot.w * DOT_SIZE_RATIO))
            x = slot.x + (slot.w - side) // 2
            y = slot.y + slot.h - side
            draw.rectangle([x, y, x + side - 1, y + side - 1], fill=text_color)
            tight.append(CharBox(".", x, y, side, side))
        else:
            mask, width = _rasterize_glyph(font, slot.char, slot)
            x = slot.x + (slot.w - width) // 2
            image.paste(text_color, (x, slot.y), mask)
            tight.append(CharBox(slot.char, x, slot.y, width, slot.h))
    return tuple(tight)


def render_plate(
    content: PlateContent,
    style: str = "white",
    geometry: TemplateGeometry | None = None,
    library: FontLibrary | None = None,
    font: str | None = None,
    rng: random.Random | None = None,
) -> RenderedPlate:
    """Render a clean (unaugmented) plate.

    Picks a font from `library` using `rng` unless `font` names one
    explicitly. The chosen font must cover the main charset; expiry digits
    reuse it, and the expiry dot is drawn as a shape.
    """
    library = library or FontLibrary()
    if font is not None:
        spec = library.get(font)
        if not spec.covers(MAIN_CHARSET):
            raise ValueError(f"font {font!r} does not cover the main charset")
    else:
        spec = library.choose(rng or random.Random(), require=MAIN_CHARSET)

    layout = layout_plate(content, style, geometry)
    geo = layout.geometry

    image = Image.new("RGB", (geo.width, geo.height), layout.style.background)
    draw = ImageDraw.Draw(image)
    inset = geo.border_width // 2
    draw.rounded_rectangle(
        [inset, inset, geo.width - 1 - inset, geo.height - 1 - inset],
        radius=BORDER_RADIUS,
        outline=layout.style.border,
        width=geo.border_width,
    )

    main_font = library.load(spec, geo.main_height * GLYPH_OVERSAMPLE)
    expiry_font = library.load(spec, geo.expiry_height * GLYPH_OVERSAMPLE)
    char_boxes = _draw_row(image, layout.main_boxes, main_font, layout.style.text)
    expiry_boxes = _draw_row(image, layout.expiry_boxes, expiry_font, layout.style.text)

    return RenderedPlate(
        image=numpy.asarray(image, dtype=numpy.uint8),
        content=content,
        layout=layout,
        font_name=spec.name,
        char_boxes=char_boxes,
        expiry_boxes=expiry_boxes,
    )
