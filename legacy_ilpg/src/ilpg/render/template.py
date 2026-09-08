"""Plate templates: variant colors and fixed-pitch character layout.

Real Indonesian plates are 430x135 mm with effectively fixed-pitch
characters. The canonical canvas is 2 px/mm (860x270). Layout is computed
here, independent of any font: each character gets a slot box the renderer
must fit the glyph into. That makes per-character annotations exact by
construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ilpg.content import PlateContent

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class PlateStyle:
    """Colors of one plate variant."""

    name: str
    background: RGB
    text: RGB
    border: RGB


# Nominal colors; photometric augmentation adds real-world variation later.
PLATE_STYLES: dict[str, PlateStyle] = {
    "white": PlateStyle("white", background=(245, 245, 245), text=(25, 25, 25), border=(25, 25, 25)),
    "black": PlateStyle("black", background=(18, 18, 18), text=(235, 235, 235), border=(235, 235, 235)),
    "yellow": PlateStyle("yellow", background=(235, 195, 35), text=(18, 18, 18), border=(18, 18, 18)),
    "red": PlateStyle("red", background=(180, 30, 35), text=(235, 235, 235), border=(235, 235, 235)),
}


@dataclass(frozen=True)
class TemplateGeometry:
    """Pixel geometry of the canonical plate canvas (2 px/mm of 430x135 mm)."""

    width: int = 860
    height: int = 270
    border_width: int = 8
    margin_x: int = 30
    # main text line
    main_top: int = 40
    main_height: int = 130
    char_width: int = 62
    char_gap: int = 12
    group_gap: int = 40
    # expiry row (MM.YY)
    expiry_top: int = 190
    expiry_height: int = 50
    expiry_char_width: int = 28
    expiry_char_gap: int = 8

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.inner_width <= 0:
            raise ValueError("border and margins leave no inner width")
        if self.main_top + self.main_height > self.expiry_top:
            raise ValueError("main line overlaps expiry row")
        if self.expiry_top + self.expiry_height > self.height - self.border_width:
            raise ValueError("expiry row extends below inner area")
        if self.main_top < self.border_width:
            raise ValueError("main line starts inside the border")

    @property
    def inner_left(self) -> int:
        return self.border_width + self.margin_x

    @property
    def inner_width(self) -> int:
        return self.width - 2 * self.inner_left


@dataclass(frozen=True)
class CharBox:
    """A character and the slot box it must be drawn into (x, y, w, h)."""

    char: str
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class PlateLayout:
    style: PlateStyle
    geometry: TemplateGeometry
    main_boxes: tuple[CharBox, ...]
    expiry_boxes: tuple[CharBox, ...]


def _layout_row(
    groups: list[str], y: int, h: int, char_w: int, char_gap: int, group_gap: int,
    geometry: TemplateGeometry,
) -> tuple[CharBox, ...]:
    n_chars = sum(len(g) for g in groups)
    total = n_chars * char_w + sum(len(g) - 1 for g in groups) * char_gap
    total += (len(groups) - 1) * group_gap
    if total > geometry.inner_width:
        raise ValueError(
            f"row {'|'.join(groups)} is {total}px wide, exceeds inner width "
            f"{geometry.inner_width}px"
        )
    boxes = []
    x = geometry.inner_left + (geometry.inner_width - total) // 2
    for i, group in enumerate(groups):
        if i:
            x += group_gap
        for j, char in enumerate(group):
            if j:
                x += char_gap
            boxes.append(CharBox(char, x, y, char_w, h))
            x += char_w
    return tuple(boxes)


def layout_plate(
    content: PlateContent,
    style: str | PlateStyle = "white",
    geometry: TemplateGeometry | None = None,
) -> PlateLayout:
    """Compute slot boxes for the main line and expiry row of one plate."""
    if isinstance(style, str):
        try:
            style = PLATE_STYLES[style]
        except KeyError:
            raise ValueError(f"unknown plate style {style!r}; have {sorted(PLATE_STYLES)}")
    geometry = geometry or TemplateGeometry()

    main = _layout_row(
        [content.prefix, str(content.number), content.suffix],
        y=geometry.main_top, h=geometry.main_height,
        char_w=geometry.char_width, char_gap=geometry.char_gap,
        group_gap=geometry.group_gap, geometry=geometry,
    )
    expiry = _layout_row(
        [content.expiry_text],
        y=geometry.expiry_top, h=geometry.expiry_height,
        char_w=geometry.expiry_char_width, char_gap=geometry.expiry_char_gap,
        group_gap=geometry.group_gap, geometry=geometry,
    )
    return PlateLayout(style=style, geometry=geometry, main_boxes=main, expiry_boxes=expiry)
