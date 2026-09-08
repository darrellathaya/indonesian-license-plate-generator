"""
Noise augmentations: sensor noise, salt-pepper, chromatic aberration.
"""
import numpy as np
from PIL import Image
import cv2


def apply_sensor_noise(
    image: Image.Image,
    std: float = 0.02,
    rng: np.random.RandomState = None
) -> Image.Image:
    """Add Gaussian sensor noise."""
    if rng is None:
        rng = np.random.RandomState()

    arr = np.array(image, dtype=np.float32) / 255.0
    noise = rng.normal(0, std, arr.shape[:3])
    arr[:, :, :3] = np.clip(arr[:, :, :3] + noise, 0, 1)
    
    return Image.fromarray((arr * 255).astype(np.uint8), image.mode)


def apply_salt_pepper(
    image: Image.Image,
    prob: float = 0.02,
    rng: np.random.RandomState = None
) -> Image.Image:
    """Add salt and pepper noise."""
    if rng is None:
        rng = np.random.RandomState()

    arr = np.array(image, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    
    # Create noise mask
    mask = rng.random((h, w))
    salt = mask < prob / 2
    pepper = (mask > 1 - prob / 2) & (mask < prob)
    
    arr[salt, :3] = 1.0
    arr[pepper, :3] = 0.0
    
    return Image.fromarray((arr * 255).astype(np.uint8), image.mode)


def apply_chromatic_aberration(
    image: Image.Image,
    shift: int = 2,
    rng: np.random.RandomState = None
) -> Image.Image:
    """
    Simulate chromatic aberration (RGB channel misalignment).
    Common in low-quality CCTV cameras.
    """
    if rng is None:
        rng = np.random.RandomState()

    arr = np.array(image)
    if arr.shape[2] < 3:
        return image

    shift_x = rng.randint(-shift, shift)
    shift_y = rng.randint(-shift, shift)

    # Shift red channel
    r = arr[:, :, 0]
    r_shifted = np.roll(r, (shift_y, shift_x), axis=(0, 1))

    # Shift blue channel (opposite direction)
    b = arr[:, :, 2]
    b_shifted = np.roll(b, (-shift_y, -shift_x), axis=(0, 1))

    arr[:, :, 0] = r_shifted
    arr[:, :, 2] = b_shifted

    return Image.fromarray(arr, image.mode)