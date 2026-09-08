"""
Weather simulation: rain, shadows, fog.
"""
import numpy as np
from PIL import Image, ImageDraw
from typing import Optional


def apply_rain(
    image: Image.Image,
    intensity: float = 0.5,
    num_drops: Optional[int] = None,
    rng: np.random.RandomState = None
) -> Image.Image:
    """
    Simulate rain droplets on plate surface.
    """
    if rng is None:
        rng = np.random.RandomState()

    if num_drops is None:
        num_drops = int(intensity * 150)

    arr = np.array(image, dtype=np.float32)
    h, w = arr.shape[:2]

    # Add rain streaks
    for _ in range(num_drops):
        x = rng.randint(0, w)
        y = rng.randint(0, h)
        length = rng.randint(3, int(intensity * 20))
        angle = rng.uniform(-0.2, 0.2)  # Slight tilt

        # Simple vertical streak
        for i in range(length):
            dy = int(i * np.cos(angle))
            dx = int(i * np.sin(angle))
            py, px = min(y + dy, h - 1), min(x + dx, w - 1)
            brightness = rng.uniform(0.6, 1.0)
            arr[py, px, :3] = np.clip(arr[py, px, :3] * brightness, 0, 255)

    return Image.fromarray(arr.astype(np.uint8), image.mode)


def apply_shadow(
    image: Image.Image,
    shadow_count: int = 2,
    rng: np.random.RandomState = None
) -> Image.Image:
    """
    Apply soft shadows across plate surface.
    """
    if rng is None:
        rng = np.random.RandomState()

    arr = np.array(image, dtype=np.float32)
    h, w = arr.shape[:2]

    for _ in range(shadow_count):
        # Random shadow position and size
        sx = rng.uniform(0, w)
        sy = rng.uniform(0, h)
        radius = rng.uniform(w * 0.2, w * 0.6)
        darkness = rng.uniform(0.3, 0.7)

        # Create soft shadow mask
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - sx) ** 2 + (y - sy) ** 2)
        mask = np.clip(1.0 - dist / radius, 0, 1)
        mask = mask ** 2  # Soften edges

        # Apply shadow
        shadow_factor = 1.0 - darkness * mask
        arr[:, :, :3] *= shadow_factor[:, :, np.newaxis]

    arr = np.clip(arr, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), image.mode)


def apply_dirt_scratches(
    image: Image.Image,
    dirt_intensity: float = 0.3,
    rng: np.random.RandomState = None
) -> Image.Image:
    """
    Simulate dirt, mud, and scratches on plate surface.
    """
    if rng is None:
        rng = np.random.RandomState()

    arr = np.array(image, dtype=np.float32)
    h, w = arr.shape[:2]

    # Dirt patches
    num_patches = int(dirt_intensity * 15)
    for _ in range(num_patches):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        size = rng.randint(5, int(dirt_intensity * 40))
        color = rng.randint(50, 120, 3)  # Brownish dirt

        y, x = np.ogrid[:h, :w]
        mask = ((x - cx) ** 2 + (y - cy) ** 2) < size ** 2
        mask = mask.astype(np.float32) * rng.uniform(0.3, 0.8)
        mask = mask[:, :, np.newaxis]

        arr = arr * (1 - mask) + np.array([color[0], color[1], color[2], 255])[np.newaxis, np.newaxis, :] * mask

    # Scratches (thin lines)
    num_scratches = int(dirt_intensity * 8)
    for _ in range(num_scratches):
        x1, y1 = rng.randint(0, w), rng.randint(0, h)
        x2 = x1 + rng.randint(-50, 50)
        y2 = y1 + rng.randint(-10, 10)
        brightness = rng.uniform(0.5, 0.9)
        
        # Draw line
        num_points = max(abs(x2 - x1), abs(y2 - y1))
        if num_points > 0:
            for t in np.linspace(0, 1, num_points):
                px = int(x1 + t * (x2 - x1))
                py = int(y1 + t * (y2 - y1))
                if 0 <= px < w and 0 <= py < h:
                    arr[py, px, :3] *= brightness

    arr = np.clip(arr, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), image.mode)