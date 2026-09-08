"""
Typography utilities for Indonesian license plates.
Handles font loading, kerning, character availability validation.
"""
import os
from typing import Optional, Dict
from PIL import ImageFont


# Indonesian regional codes with weights (based on registration volume)
INDONESIAN_REGIONS = [
    {"code": "A", "region": "Banten", "weight": 8.0, "types": ["car", "motorcycle"]},
    {"code": "B", "region": "DKI Jakarta", "weight": 15.0, "types": ["car", "motorcycle"]},
    {"code": "D", "region": "Bandung", "weight": 10.0, "types": ["car", "motorcycle"]},
    {"code": "DK", "region": "Bali", "weight": 7.0, "types": ["car", "motorcycle"]},
    {"code": "L", "region": "Surabaya", "weight": 9.0, "types": ["car", "motorcycle"]},
    {"code": "N", "region": "Malang", "weight": 6.0, "types": ["car", "motorcycle"]},
    {"code": "T", "region": "Bogor", "weight": 7.5, "types": ["car", "motorcycle"]},
    {"code": "Z", "region": "Garut", "weight": 4.0, "types": ["car", "motorcycle"]},
    {"code": "AB", "region": "Yogyakarta", "weight": 5.5, "types": ["car", "motorcycle"]},
    {"code": "AD", "region": "Kedu", "weight": 5.0, "types": ["car", "motorcycle"]},
    {"code": "H", "region": "Semarang", "weight": 7.0, "types": ["car", "motorcycle"]},
    {"code": "K", "region": "Pati", "weight": 5.5, "types": ["car", "motorcycle"]},
    {"code": "R", "region": "Banyumas", "weight": 4.5, "types": ["car", "motorcycle"]},
    {"code": "W", "region": "Sidoarjo", "weight": 6.5, "types": ["car", "motorcycle"]},
    {"code": "KT", "region": "Samarinda", "weight": 4.0, "types": ["car", "motorcycle"]},
    {"code": "BE", "region": "Bengkulu", "weight": 2.5, "types": ["car", "motorcycle"]},
    {"code": "BG", "region": "Palembang", "weight": 5.0, "types": ["car", "motorcycle"]},
    {"code": "BH", "region": "Jambi", "weight": 3.0, "types": ["car", "motorcycle"]},
    {"code": "BK", "region": "Medan", "weight": 8.0, "types": ["car", "motorcycle"]},
    {"code": "BM", "region": "Riau", "weight": 4.5, "types": ["car", "motorcycle"]},
    {"code": "BD", "region": "Manado", "weight": 3.0, "types": ["car", "motorcycle"]},
    {"code": "DB", "region": "Sulut", "weight": 2.5, "types": ["car", "motorcycle"]},
    {"code": "DL", "region": "Bitung", "weight": 2.0, "types": ["car", "motorcycle"]},
    {"code": "DA", "region": "Kalimantan Selatan", "weight": 4.0, "types": ["car", "motorcycle"]},
    {"code": "KB", "region": "Kalimantan Barat", "weight": 3.0, "types": ["car", "motorcycle"]},
    {"code": "KH", "region": "Tanah Laut", "weight": 1.5, "types": ["car", "motorcycle"]},
    {"code": "DR", "region": "Kalimantan Timur", "weight": 2.5, "types": ["car", "motorcycle"]},
    {"code": "PA", "region": "Papua", "weight": 2.0, "types": ["car", "motorcycle"]},
    {"code": "PB", "region": "Jayawijaya", "weight": 1.0, "types": ["car", "motorcycle"]},
    {"code": "DC", "region": "NTB", "weight": 2.5, "types": ["car", "motorcycle"]},
    {"code": "DD", "region": "Sulawesi Selatan", "weight": 5.0, "types": ["car", "motorcycle"]},
    {"code": "DT", "region": "Sulawesi Tengah", "weight": 2.0, "types": ["car", "motorcycle"]},
    {"code": "DG", "region": "Gorontalo", "weight": 1.5, "types": ["car", "motorcycle"]},
    {"code": "DS", "region": "Sulawesi Tenggara", "weight": 2.0, "types": ["car", "motorcycle"]},
    {"code": "F", "region": "Bogor (old)", "weight": 6.0, "types": ["car", "motorcycle"]},
    {"code": "E", "region": "Cirebon", "weight": 5.0, "types": ["car", "motorcycle"]},
    {"code": "G", "region": "Pekalongan", "weight": 4.0, "types": ["car", "motorcycle"]},
]


class FontManager:
    """Manages font loading and fallback for Indonesian plate characters."""

    VALID_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ")

    DEFAULT_FONTS = {
        "standard": ["fonts/plate_standard.ttf", "fonts/arial.ttf"],
        "bold": ["fonts/plate_bold.ttf", "fonts/arial_bold.ttf"],
        "condensed": ["fonts/plate_condensed.ttf", "fonts/arial_narrow.ttf"],
    }

    def __init__(self, font_dir: str = "./fonts"):
        self.font_dir = font_dir
        self._cache: Dict[str, ImageFont.FreeTypeFont] = {}
        self._fallback = None

    def get_font(self, font_name: str, size: int) -> ImageFont.FreeTypeFont:
        """Load font with fallback to system fonts."""
        key = f"{font_name}_{size}"
        if key in self._cache:
            return self._cache[key]

        paths = self.DEFAULT_FONTS.get(font_name, [f"{self.font_dir}/{font_name}.ttf"])

        for path in paths:
            try:
                font = ImageFont.truetype(path, size)
                if self._validate_font(font):
                    self._cache[key] = font
                    return font
            except (IOError, OSError):
                continue

        # Fallback to default PIL font
        if self._fallback is None:
            self._fallback = ImageFont.load_default()
        self._cache[key] = self._fallback
        return self._fallback

    def _validate_font(self, font: ImageFont.FreeTypeFont) -> bool:
        """Check if font supports required characters."""
        # Test render critical characters
        test_chars = "AB123"
        try:
            bbox = font.getbbox(test_chars)
            return bbox is not None
        except:
            return False

    def get_available_fonts(self) -> list:
        """List all available font families."""
        return list(self.DEFAULT_FONTS.keys())