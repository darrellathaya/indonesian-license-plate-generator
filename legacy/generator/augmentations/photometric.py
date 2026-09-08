"""
Photometric augmentations: brightness, contrast, JPEG artifacts, color shifts.
"""
import numpy as np
from PIL import Image, ImageEnhance
from typing import Tuple
import io


def apply_brightness_contrast(
    image: Image.Image,
    brightness_range: Tuple[float, float] = (0.8, 1.2),
    contrast_range: Tuple[float, float] = (0.8, 1.2),
    rng: np.random.RandomState = None
) -> Image.Image:
    """Random brightness and contrast adjustment."""
    if rng is None:
        rng = np.random.RandomState()

    brightness_factor = rng.uniform(*brightness_range)
    contrast_factor = rng.uniform(*contrast_range)

    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(brightness_factor)
    
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(contrast_factor)

    return image


def apply_jpeg_artifacts(
    image: Image.Image,
    quality_range: Tuple[int, int] = (60, 95),
    rng: np.random.RandomState = None
) -> Image.Image:
    """
    Simulate JPEG compression artifacts.
    Critical for realistic OCR degradation.
    """
    if rng is None:
        rng = np.random.RandomState()

    quality = int(rng.uniform(*quality_range))
    
    # Convert to RGB if necessary
    if image.mode == 'RGBA':
        bg = Image.new('RGB', image.size, (0, 0, 0))
        bg.paste(image, mask=image.split()[3])
        image = bg
    elif image.mode != 'RGB':
        image = image.convert('RGB')

    # Compress and decompress
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer)
    
    return compressed.convert('RGBA')


def apply_color_shift(
    image: Image.Image,
    intensity: float = 0.1,
    rng: np.random.RandomState = None
) -> Image.Image:
    """Apply subtle color channel shifts."""
    if rng is None:
        rng = np.random.RandomState()

    arr = np.array(image, dtype=np.float32)
    shifts = rng.uniform(-intensity * 255, intensity * 255, 3)
    arr[:, :, :3] = np.clip(arr[:, :, :3] + shifts, 0, 255)
    
    return Image.fromarray(arr.astype(np.uint8), image.mode)