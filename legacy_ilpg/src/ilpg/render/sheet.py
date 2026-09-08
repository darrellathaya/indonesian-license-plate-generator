"""Contact sheets for visual verification of rendered plates."""

from __future__ import annotations

from pathlib import Path

import numpy
from PIL import Image, ImageDraw

from ilpg.render.plate_renderer import RenderedPlate

BOX_COLOR = (255, 0, 0)
EXPIRY_BOX_COLOR = (0, 140, 255)


def draw_boxes(plate: RenderedPlate) -> numpy.ndarray:
    """Copy of the plate image with tight char boxes drawn on it."""
    image = Image.fromarray(plate.image)
    draw = ImageDraw.Draw(image)
    for boxes, color in ((plate.char_boxes, BOX_COLOR), (plate.expiry_boxes, EXPIRY_BOX_COLOR)):
        for box in boxes:
            draw.rectangle([box.x, box.y, box.x + box.w - 1, box.y + box.h - 1],
                           outline=color, width=2)
    return numpy.asarray(image)


def contact_sheet(
    images: list[numpy.ndarray], cols: int = 4, pad: int = 16, bg: int = 70
) -> numpy.ndarray:
    """Tile same-sized RGB images into a grid."""
    if not images:
        raise ValueError("no images to tile")
    h, w = images[0].shape[:2]
    if any(img.shape != images[0].shape for img in images):
        raise ValueError("all images must share one shape")
    rows = (len(images) + cols - 1) // cols
    sheet = numpy.full(
        (rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), bg, dtype=numpy.uint8
    )
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        y = pad + r * (h + pad)
        x = pad + c * (w + pad)
        sheet[y:y + h, x:x + w] = img
    return sheet


def save_png(image: numpy.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    return path
