"""Font discovery, charset-coverage validation, and weighted selection.

Fonts live in the repo-root ``fonts/`` directory (see ``fonts/README.md``
for provenance and licensing). Coverage is read from each font's cmap, so a
font that cannot draw a required character is never selected for it — e.g.
FE-Font lacks '.', so it is ineligible for the expiry row.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import ImageFont

MAIN_CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
EXPIRY_CHARSET = "0123456789."

# fonts/ at the repo root (src/ilpg/render/fonts.py -> repo). Valid for the
# editable install this project uses; pass font_dir explicitly otherwise.
DEFAULT_FONT_DIR = Path(__file__).resolve().parents[3] / "fonts"

# Barlow Condensed is the primary face (OFL, plate-style letterforms);
# FE-Font is kept as a secondary variant for robustness.
DEFAULT_WEIGHTS = {"BarlowCondensed-SemiBold": 3.0, "fe": 1.0}


@dataclass(frozen=True)
class FontSpec:
    name: str  # file stem, the stable identifier
    path: Path
    weight: float
    coverage: frozenset[str]

    def covers(self, chars: str) -> bool:
        return set(chars) <= self.coverage


def _read_coverage(path: Path) -> frozenset[str]:
    font = TTFont(str(path), lazy=True)
    try:
        cmap = font.getBestCmap()
        return frozenset(chr(code) for code in cmap)
    finally:
        font.close()


class FontLibrary:
    def __init__(
        self,
        font_dir: Path | str | None = None,
        weights: dict[str, float] | None = None,
    ):
        self.font_dir = Path(font_dir) if font_dir else DEFAULT_FONT_DIR
        if not self.font_dir.is_dir():
            raise FileNotFoundError(f"font directory not found: {self.font_dir}")
        weights = dict(DEFAULT_WEIGHTS if weights is None else weights)

        paths = sorted(
            p for p in self.font_dir.iterdir() if p.suffix.lower() in (".ttf", ".otf")
        )
        if not paths:
            raise FileNotFoundError(f"no .ttf/.otf fonts in {self.font_dir}")
        known = {p.stem for p in paths}
        unknown = set(weights) - known
        if unknown:
            raise ValueError(f"weights for unknown fonts {sorted(unknown)}; have {sorted(known)}")

        self.fonts: tuple[FontSpec, ...] = tuple(
            FontSpec(
                name=p.stem,
                path=p,
                weight=weights.get(p.stem, 1.0),
                coverage=_read_coverage(p),
            )
            for p in paths
        )
        self._by_name = {spec.name: spec for spec in self.fonts}
        self._loaded: dict[tuple[Path, int], ImageFont.FreeTypeFont] = {}

    def get(self, name: str) -> FontSpec:
        try:
            return self._by_name[name]
        except KeyError:
            raise ValueError(f"unknown font {name!r}; have {sorted(self._by_name)}")

    def load(self, spec: FontSpec | str, size_px: int) -> ImageFont.FreeTypeFont:
        if isinstance(spec, str):
            spec = self.get(spec)
        key = (spec.path, size_px)
        if key not in self._loaded:
            self._loaded[key] = ImageFont.truetype(str(spec.path), size_px)
        return self._loaded[key]

    def choose(self, rng: random.Random, require: str = MAIN_CHARSET) -> FontSpec:
        """Weighted draw among fonts that cover all `require` characters."""
        eligible = [s for s in self.fonts if s.weight > 0 and s.covers(require)]
        if not eligible:
            raise ValueError(f"no font with positive weight covers {require!r}")
        return rng.choices(eligible, weights=[s.weight for s in eligible])[0]
