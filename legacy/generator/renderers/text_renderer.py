"""
Font-based text rendering with procedural spacing, kerning,
and character-level domain randomization.
Replaces PNG glyph composition with vector-style rendering.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Optional
from generator.utils.typography import FontManager
from generator.utils.geometry import compute_text_positions


class TextRenderer:
    """
    Renders Indonesian license plate text onto PIL images.
    
    Supports:
    - Multiple font families
    - Procedural kerning/spacing
    - Per-character randomization
    - Baseline variation
    - Rotation per character (simulating slight misalignment)
    """

    def __init__(self, font_manager: FontManager, base_font_size: int = 64):
        self.font_manager = font_manager
        self.base_font_size = base_font_size

    def render_plate_text(
        self,
        plate_text: str,
        plate_width: int,
        plate_height: int,
        text_color: Tuple[int, int, int] = (255, 255, 255),
        font_name: str = "standard",
        alignment: str = "center",
        spacing_variance: float = 0.15,
        scale_variance: float = 0.08,
        rotation_variance: float = 2.0,
        rng: np.random.RandomState = None
    ) -> Image.Image:
        """
        Render license plate text with domain randomization.
        
        Args:
            plate_text: License plate string (e.g., "B 1234 XYZ")
            plate_width, plate_height: Plate dimensions
            text_color: RGB tuple for text color
            font_name: Font family name
            alignment: 'center', 'left', 'right'
            spacing_variance: Randomization factor for character spacing
            scale_variance: Randomization factor for character scale
            rotation_variance: Max rotation per character (degrees)
            rng: Random state
            
        Returns:
            PIL Image with rendered text (RGBA, transparent background)
        """
        if rng is None:
            rng = np.random.RandomState()

        # Create transparent canvas
        text_layer = Image.new('RGBA', (plate_width, plate_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(text_layer)

        # Calculate font size relative to plate height
        char_height = int(plate_height * 0.65)
        font_size = max(12, char_height)
        font = self.font_manager.get_font(font_name, font_size)

        # Get character dimensions
        char_bboxes = []
        for char in plate_text:
            bbox = font.getbbox(char)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            char_bboxes.append((w, h))

        avg_char_w = np.mean([b[0] for b in char_bboxes]) if char_bboxes else font_size * 0.6
        base_spacing = avg_char_w * spacing_variance

        # Compute base positions
        num_chars = len(plate_text)
        positions = compute_text_positions(
            num_chars=num_chars,
            plate_width=plate_width,
            plate_height=plate_height,
            char_width=avg_char_w * 0.8,
            char_height=char_height,
            spacing=base_spacing,
            alignment=alignment,
            rng=rng
        )

        # Render each character individually for per-character variation
        for i, (char, (cx, cy)) in enumerate(zip(plate_text, positions)):
            if char == ' ':
                continue

            # Random scale variation per character
            scale = 1.0 + rng.uniform(-scale_variance, scale_variance)
            scaled_font_size = max(12, int(font_size * scale))
            
            # Reload font at scaled size (or use transform)
            char_font = self.font_manager.get_font(font_name, scaled_font_size)

            # Random rotation per character
            rotation = rng.uniform(-rotation_variance, rotation_variance)

            # Get character bbox
            bbox = char_font.getbbox(char)
            char_w = bbox[2] - bbox[0]
            char_h = bbox[3] - bbox[1]

            # Create individual character layer for rotation
            char_layer = Image.new('RGBA', (char_w + 20, char_h + 20), (0, 0, 0, 0))
            char_draw = ImageDraw.Draw(char_layer)
            
            # Draw character
            char_draw.text((10, 10 - bbox[1]), char, font=char_font, fill=text_color + (255,))

            # Apply rotation if needed
            if abs(rotation) > 0.1:
                char_layer = char_layer.rotate(rotation, resample=Image.BICUBIC, expand=True)

            # Paste onto text layer
            paste_x = cx - char_layer.width // 2
            paste_y = cy - char_layer.height // 2
            text_layer.paste(char_layer, (paste_x, paste_y), char_layer)

        return text_layer

    def render_text_with_effects(
        self,
        text_layer: Image.Image,
        blur_text_prob: float = 0.0,
        text_erosion_prob: float = 0.0,
        rng: np.random.RandomState = None
    ) -> Image.Image:
        """Apply text-specific degradations."""
        if rng is None:
            rng = np.random.RandomState()

        if rng.random() < blur_text_prob:
            text_layer = text_layer.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))

        return text_layer


from PIL import ImageFilter