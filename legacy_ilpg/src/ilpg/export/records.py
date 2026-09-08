"""Dataset record model shared by all exporters.

A Sample is one image plus its labels: the OCR text string and zero or more
labeled boxes ("plate" or single characters). Renderer/compositor output is
converted here so exporters never depend on rendering internals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy

from ilpg.render.fonts import MAIN_CHARSET
from ilpg.render.plate_renderer import RenderedPlate

# class 0 is the plate itself; then one class per main-charset character
CLASSES: tuple[str, ...] = ("plate", *MAIN_CHARSET)
CLASS_IDS: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}


@dataclass(frozen=True)
class Annotation:
    """One labeled box, pixel coords, x/y is the top-left corner."""

    label: str
    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.label not in CLASS_IDS:
            raise ValueError(f"unknown label {self.label!r}")
        if self.w <= 0 or self.h <= 0:
            raise ValueError(f"box for {self.label!r} has non-positive size")

    @property
    def class_id(self) -> int:
        return CLASS_IDS[self.label]


@dataclass(frozen=True)
class Sample:
    image: numpy.ndarray  # HxWx3 uint8 RGB
    text: str  # OCR ground truth, e.g. "B 1234 XYZ"
    boxes: tuple[Annotation, ...]

    def __post_init__(self) -> None:
        height, width = self.image.shape[:2]
        for box in self.boxes:
            if box.x < 0 or box.y < 0 or box.x + box.w > width or box.y + box.h > height:
                raise ValueError(f"box for {box.label!r} exceeds image bounds")


def sample_from_plate(plate: RenderedPlate) -> Sample:
    """Crop-product sample: plate box + per-character boxes + text.

    Expiry-row boxes are deliberately excluded from labels: the expiry is
    not part of the OCR ground truth and its digits would pollute character
    detection with near-duplicate tiny instances.
    """
    height, width = plate.image.shape[:2]
    boxes = [Annotation("plate", 0, 0, width, height)]
    boxes += [Annotation(b.char, b.x, b.y, b.w, b.h) for b in plate.char_boxes]
    return Sample(image=plate.image, text=plate.content.text, boxes=tuple(boxes))
