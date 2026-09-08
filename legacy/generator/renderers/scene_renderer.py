"""
Full-scene synthetic generation: placing plates into backgrounds.
"""
import numpy as np
from PIL import Image, ImageDraw
from typing import Optional, Tuple
from generator.utils.geometry import BBox, generate_scene_plate_placement, compute_perspective_transform
import cv2


class SceneRenderer:
    """
    Composites rendered plates into full scene backgrounds.
    
    Supports:
    - Parking lot backgrounds
    - Street camera simulation
    - Vehicle silhouettes
    - Environmental context
    """

    def __init__(self):
        self._background_cache = {}

    def generate_full_scene(
        self,
        plate_image: Image.Image,
        background: Image.Image,
        rng: np.random.RandomState = None,
        perspective_strength: float = 0.0,
        plate_position: Optional[BBox] = None
    ) -> Tuple[Image.Image, BBox]:
        """
        Composite plate into scene with perspective transform and blending.
        
        Returns:
            scene_image, plate_bbox
        """
        if rng is None:
            rng = np.random.RandomState()

        # Convert to numpy for perspective transform
        plate_arr = np.array(plate_image)

        # Apply perspective transform to plate
        if perspective_strength > 0.01:
            h, w = plate_arr.shape[:2]
            transform = compute_perspective_transform(w, h, perspective_strength, rng)
            plate_arr = cv2.warpPerspective(plate_arr, transform, (w, h))

        # Convert back to PIL
        transformed_plate = Image.fromarray(plate_arr, 'RGBA')

        # Determine plate position in scene
        if plate_position is None:
            pw, ph = transformed_plate.size
            plate_position = generate_scene_placement(
                background.width, background.height, pw, ph, rng=rng
            )

        # Composite
        scene = background.copy()
        x, y = plate_position.x, plate_position.y
        scene.paste(transformed_plate, (x, y), transformed_plate)

        return scene, plate_position

    def generate_procedural_background(
        self,
        width: int,
        height: int,
        scene_type: str = "parking",
        rng: np.random.RandomState = None
    ) -> Image.Image:
        """
        Generate synthetic backgrounds for scene composition.
        """
        if rng is None:
            rng = np.random.RandomState()

        if scene_type == "parking":
            return self._generate_parking_bg(width, height, rng)
        elif scene_type == "street":
            return self._generate_street_bg(width, height, rng)
        elif scene_type == "gradient":
            return self._generate_gradient_bg(width, height, rng)
        else:
            return self._generate_simple_bg(width, height, rng)

    def _generate_parking_bg(self, w, h, rng):
        """Simulated parking lot with ground texture."""
        # Asphalt-like background
        bg = Image.new('RGB', (w, h), (60, 60, 65))
        arr = np.array(bg, dtype=np.float32)
        noise = rng.normal(0, 8, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

        # Add parking lines
        draw = ImageDraw.Draw(Image.fromarray(arr))
        line_color = (200, 200, 200)
        for y in range(50, h, 80):
            draw.line([(0, y), (w, y)], fill=line_color, width=2)

        return Image.fromarray(arr)

    def _generate_street_bg(self, w, h, rng):
        """Street camera view simulation."""
        bg = Image.new('RGB', (w, h), (80, 85, 90))
        arr = np.array(bg, dtype=np.float32)
        noise = rng.normal(0, 10, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _generate_gradient_bg(self, w, h, rng):
        """Simple gradient background."""
        bg = Image.new('RGB', (w, h))
        for y in range(h):
            val = int(40 + 60 * (y / h))
            from PIL import ImageDraw
            draw = ImageDraw.Draw(bg)
            draw.line([(0, y), (w, y)], fill=(val, val, val + 10))
        return bg

    def _generate_simple_bg(self, w, h, rng):
        """Simple noise background."""
        arr = rng.randint(30, 80, (h, w, 3)).astype(np.uint8)
        return Image.fromarray(arr)


# Fix function name reference
def generate_scene_placement(*args, **kwargs):
    return generate_scene_plate_placement(*args, **kwargs)