"""
Plate template rendering: background, borders, rivets, reflective elements.
"""
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple, Optional
from generator.core.config_manager import TemplateConfig


class PlateRenderer:
    """
    Generates realistic Indonesian license plate backgrounds.
    
    Indonesian plates: black background, white text, white border.
    Motorcycle plates: smaller, often 2-line format.
    """

    def __init__(self, config: TemplateConfig):
        self.config = config

    def render_plate_background(
        self,
        plate_type: str = "car",
        rng: np.random.RandomState = None
    ) -> Image.Image:
        """
        Render base plate with border, rounded corners, and background.
        """
        if rng is None:
            rng = np.random.RandomState()

        # Motorcycle plates are typically smaller or have different proportions
        if plate_type == "motorcycle":
            width = int(self.config.width * 0.85)
            height = int(self.config.height * 0.75)
        else:
            width = self.config.width
            height = self.config.height

        # Create base image
        plate = Image.new('RGBA', (width, height), self._color_to_rgba(self.config.background_color))
        draw = ImageDraw.Draw(plate)

        # Draw border
        border_w = self.config.border_width
        border_color = self._color_to_rgba(self.config.border_color)

        # Draw border rectangle
        draw.rectangle(
            [border_w // 2, border_w // 2, width - border_w // 2 - 1, height - border_w // 2 - 1],
            outline=border_color,
            width=border_w
        )

        # Add subtle background texture variation
        plate = self._add_background_variation(plate, rng)

        # Add rivets/screws (Indonesian plates typically have 2-4 mounting holes)
        plate = self._add_rivets(plate, plate_type, rng)

        return plate

    def _color_to_rgba(self, color: str) -> Tuple[int, int, int, int]:
        if color == "black":
            return (0, 0, 0, 255)
        elif color == "white":
            return (255, 255, 255, 255)
        elif color == "yellow":
            return (255, 200, 0, 255)
        elif color == "red":
            return (200, 0, 0, 255)
        else:
            return (0, 0, 0, 255)

    def _add_background_variation(
        self, plate: Image.Image, rng: np.random.RandomState
    ) -> Image.Image:
        """Add subtle noise/variation to prevent perfect black background."""
        arr = np.array(plate, dtype=np.float32)
        # RGB channels only
        noise = rng.normal(0, 3, (arr.shape[0], arr.shape[1], 3))
        arr[:, :, :3] = np.clip(arr[:, :, :3] + noise, 0, 255)
        return Image.fromarray(arr.astype(np.uint8), 'RGBA')

    def _add_rivets(
        self, plate: Image.Image, plate_type: str, rng: np.random.RandomState
    ) -> Image.Image:
        """Add realistic mounting rivets."""
        w, h = plate.size
        draw = ImageDraw.Draw(plate)

        # Rivet positions
        if plate_type == "motorcycle":
            rivet_positions = [
                (10, h // 2),
                (w - 10, h // 2)
            ]
        else:
            rivet_positions = [
                (12, 12),
                (w - 12, 12),
                (12, h - 12),
                (w - 12, h - 12)
            ]

        rivet_color = (180, 180, 180, 255)
        rivet_radius = 3

        for x, y in rivet_positions:
            draw.ellipse(
                [x - rivet_radius, y - rivet_radius, x + rivet_radius, y + rivet_radius],
                fill=rivet_color
            )

        return plate

    def render_region_sticker(
        self, plate: Image.Image, region_code: str, rng: np.random.RandomState
    ) -> Image.Image:
        """
        Render small region sticker/label (some Indonesian plates have regional indicators).
        This is optional and controlled by probability.
        """
        if rng is None:
            rng = np.random.RandomState()

        # Only add sticker with 30% probability
        if rng.random() > 0.3:
            return plate

        w, h = plate.size
        sticker = Image.new('RGBA', (30, 20), (200, 0, 0, 255))
        draw = ImageDraw.Draw(sticker)
        
        from PIL import ImageFont
        try:
            font = ImageFont.truetype("fonts/fe.ttf", 10)
        except:
            font = ImageFont.load_default()
        
        draw.text((5, 3), region_code, fill=(255, 255, 255, 255), font=font)

        # Place sticker on top-right corner
        plate.paste(sticker, (w - 40, 5), sticker)
        return plate