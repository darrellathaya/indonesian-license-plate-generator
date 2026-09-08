"""
Core plate generation: combines text rendering, plate templates,
and augmentation into a single generation pipeline.
"""
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Dict
from generator.core.config_manager import FullConfig, Difficulty
from generator.renderers.text_renderer import TextRenderer
from generator.renderers.plate_renderer import PlateRenderer
from generator.augmentations.pipeline import AugmentationPipeline
from generator.utils.rng import RNGManager
from generator.utils.typography import FontManager, INDONESIAN_REGIONS
from generator.utils.asset_manager import AssetManager
from generator.augmentations.asset_overlays import AssetOverlayAugmentation

class PlateGenerator:
    """
    Main plate generation class. Thread-safe, reusable, optimized for batch generation.
    
    Design principles:
    - Single initialization, multiple calls (no reinitialization in loops)
    - Deterministic seeding via RNGManager
    - Modular component injection
    - Metadata tracking for research logging
    """

    def __init__(self, config: FullConfig):
        self.config = config
        self.font_manager = FontManager()
        self.text_renderer = TextRenderer(self.font_manager)
        self.plate_renderer = PlateRenderer(config.template)
        self.augmentation_pipeline = AugmentationPipeline(config.augmentation)
        
        # Precompute region weights
        self._region_codes = [r['code'] for r in INDONESIAN_REGIONS]
        self._region_weights = np.array([r['weight'] for r in INDONESIAN_REGIONS])
        self._region_weights /= self._region_weights.sum()

        # Character pools
        self.letter_pool = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.digit_pool = list("0123456789")

        self.asset_manager = AssetManager("./assets")  # Adjust path as needed
        self.asset_aug = AssetOverlayAugmentation(self.asset_manager, {
            "dirt_prob": config.augmentation.dirt_prob,
            "misc_prob": min(1.0, config.augmentation.dirt_prob * 1.5)
        })

    def generate_plate_text(self, rng: np.random.RandomState) -> str:
        """
        Generate valid Indonesian license plate text.
        Format: [1-2 letters] [space] [1-4 digits] [space] [1-3 letters]
        Examples: B 1234 XYZ, DK 9081 AB, KT 12 Q
        """
        # Select region prefix
        prefix = rng.choice(self._region_codes, p=self._region_weights)

        # Generate digits (1-4)
        num_digits = rng.randint(1, 5)
        digits = ''.join(rng.choice(self.digit_pool, num_digits))

        # Generate suffix (1-3 letters)
        num_suffix = rng.randint(1, 4)
        suffix = ''.join(rng.choice(self.letter_pool, num_suffix))

        # Assemble with spaces
        plate_text = f"{prefix} {digits} {suffix}"
        return plate_text

    def generate(
        self,
        sample_id: int = 0,
        rng: Optional[np.random.RandomState] = None,
        difficulty: Optional[Difficulty] = None,
        plate_type: str = "car",
        custom_text: Optional[str] = None
    ) -> Tuple[Image.Image, Dict]:
        """
        Generate a single license plate image with metadata.
        
        Args:
            sample_id: Unique identifier for this sample
            rng: Random state for reproducibility
            difficulty: Override difficulty level
            plate_type: 'car' or 'motorcycle'
            custom_text: Optional custom plate text
            
        Returns:
            (plate_image, metadata_dict)
        """
        if rng is None:
            rng = np.random.RandomState()

        # Override augmentation for difficulty
        original_aug = None
        if difficulty is not None:
            original_aug = self.config.augmentation
            self.config.apply_difficulty(difficulty)
            self.augmentation_pipeline = AugmentationPipeline(self.config.augmentation)

        try:
            # Generate plate text
            plate_text = custom_text or self.generate_plate_text(rng)
            
            # Generate plate background
            plate_bg = self.plate_renderer.render_plate_background(plate_type, rng)
            
            # Render text
            text_layer = self.text_renderer.render_plate_text(
                plate_text=plate_text,
                plate_width=plate_bg.width,
                plate_height=plate_bg.height,
                text_color=self._hex_to_rgb(self.config.template.text_color),
                font_name=self.config.template.font_family,
                alignment=rng.choice(["center", "left", "right"]),
                spacing_variance=rng.uniform(0.1, 0.3),
                scale_variance=rng.uniform(0.02, 0.1),
                rotation_variance=rng.uniform(0, 3.0),
                rng=rng
            )

            # Composite text onto plate
            plate = plate_bg.copy()
            plate.paste(text_layer, (0, 0), text_layer)

            # Apply augmentations
            plate = self.asset_aug(plate, rng)

            # Resize to target OCR dimensions
            if self.config.generation.img_height != plate.height:
                plate = plate.resize(
                    (self.config.generation.img_width, self.config.generation.img_height),
                    Image.LANCZOS
                )

            # Convert to grayscale if configured
            if self.config.generation.grayscale:
                plate = plate.convert('L')
                # Add alpha back for consistent pipeline
                plate = plate.convert('RGB')

            # Build metadata
            metadata = {
                'sample_id': sample_id,
                'plate_text': plate_text,
                'plate_type': plate_type,
                'difficulty': difficulty.value if difficulty else self.config.augmentation.difficulty.value,
                'width': plate.width,
                'height': plate.height,
                'grayscale': self.config.generation.grayscale,
            }

            return plate, metadata

        finally:
            # Restore original augmentation
            if original_aug is not None:
                self.config.augmentation = original_aug
                self.augmentation_pipeline = AugmentationPipeline(self.config.augmentation)

    def generate_batch(
        self,
        num_samples: int,
        rng: Optional[np.random.RandomState] = None,
        callback=None
    ) -> list:
        """
        Generate a batch of plates efficiently.
        Optimized to avoid reinitialization overhead.
        """
        if rng is None:
            rng = np.random.RandomState()

        results = []
        for i in range(num_samples):
            plate, metadata = self.generate(sample_id=i, rng=rng.fork(i))
            results.append((plate, metadata))
            if callback and i % 100 == 0:
                callback(i, num_samples)
        
        return results

    def _hex_to_rgb(self, color_str: str) -> Tuple[int, int, int]:
        """Convert color name or hex string to RGB tuple."""
        color_map = {
            "white": (255, 255, 255),
            "black": (0, 0, 0),
            "red": (255, 0, 0),
            "green": (0, 255, 0),
            "blue": (0, 0, 255),
            "yellow": (255, 255, 0),
            "gray": (128, 128, 128),
            "grey": (128, 128, 128),
        }
        
        c_str = color_str.lower().strip()
        if c_str in color_map:
            return color_map[c_str]
        
        # Handle Hex
        hex_color = c_str.lstrip('#')
        if len(hex_color) == 3:
            hex_color = "".join([c*2 for c in hex_color])
            
        if len(hex_color) != 6:
            raise ValueError(f"Invalid color format: '{color_str}'. Use hex (#RRGGBB) or standard name.")
            
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))