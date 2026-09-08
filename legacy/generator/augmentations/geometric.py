"""
Geometric augmentations: perspective, rotation, scaling, shear.
"""
import numpy as np
import cv2
from PIL import Image
from typing import Tuple


def apply_perspective_transform(
    image: Image.Image,
    strength: float = 0.1,
    rng: np.random.RandomState = None
) -> Image.Image:
    """Apply controlled perspective distortion."""
    if rng is None:
        rng = np.random.RandomState()

    arr = np.array(image)
    h, w = arr.shape[:2]

    # Source points
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    
    # Destination points with perturbation
    max_offset = strength * min(w, h) * 0.25
    dst = src.copy()
    for i in range(4):
        dst[i, 0] += rng.uniform(-max_offset, max_offset)
        dst[i, 1] += rng.uniform(-max_offset, max_offset)

    # Ensure monotonicity (prevent self-intersection)
    dst = np.array(sorted(dst, key=lambda p: (p[0], p[1])), dtype=np.float32)
    # Reorder to match corner order
    dst = np.float32([
        dst[0], dst[1], dst[3], dst[2]
    ])

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    return Image.fromarray(warped)


def apply_rotation(
    image: Image.Image,
    max_angle: float = 5.0,
    rng: np.random.RandomState = None
) -> Image.Image:
    """Apply random rotation."""
    if rng is None:
        rng = np.random.RandomState()

    angle = rng.uniform(-max_angle, max_angle)
    rotated = image.rotate(angle, resample=Image.BICUBIC, expand=False)
    return rotated


def apply_scale(
    image: Image.Image,
    scale_range: Tuple[float, float] = (0.9, 1.1),
    rng: np.random.RandomState = None
) -> Image.Image:
    """Apply random scaling."""
    if rng is None:
        rng = np.random.RandomState()

    scale = rng.uniform(*scale_range)
    w, h = image.size
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    
    resized = image.resize((new_w, new_h), Image.LANCZOS)
    
    # Pad/crop back to original size
    result = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    paste_x = (w - new_w) // 2
    paste_y = (h - new_h) // 2
    result.paste(resized, (paste_x, paste_y))
    
    return result