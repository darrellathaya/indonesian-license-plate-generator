"""
Geometric utilities for perspective transforms, bounding boxes,
and plate positioning.
"""
import numpy as np
from typing import Tuple, List
from dataclasses import dataclass


@dataclass
class BBox:
    x: int
    y: int
    width: int
    height: int

    def to_yolo(self, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
        """Convert to YOLO format: x_center, y_center, width, height (normalized)."""
        cx = (self.x + self.width / 2) / img_w
        cy = (self.y + self.height / 2) / img_h
        w = self.width / img_w
        h = self.height / img_h
        return (cx, cy, w, h)

    def area(self) -> int:
        return self.width * self.height


def compute_perspective_transform(
    src_w: int, src_h: int,
    strength: float = 0.1,
    rng: np.random.RandomState = None
) -> np.ndarray:
    """
    Generate a perspective transform matrix with controlled distortion.
    
    Args:
        src_w, src_h: Source image dimensions
        strength: 0.0 = identity, 1.0 = maximum distortion
        rng: Random state for reproducibility
    
    Returns:
        3x3 perspective transform matrix
    """
    if rng is None:
        rng = np.random.RandomState()

    # Source corners
    src = np.array([
        [0, 0],
        [src_w, 0],
        [src_w, src_h],
        [0, src_h]
    ], dtype=np.float32)

    # Destination corners with controlled perturbation
    max_offset = strength * min(src_w, src_h) * 0.3
    
    dst = src.copy()
    # Top-left
    dst[0, 0] += rng.uniform(-max_offset, max_offset)
    dst[0, 1] += rng.uniform(-max_offset, max_offset)
    # Top-right
    dst[1, 0] += rng.uniform(-max_offset, max_offset)
    dst[1, 1] += rng.uniform(-max_offset, max_offset)
    # Bottom-right
    dst[2, 0] += rng.uniform(-max_offset, max_offset)
    dst[2, 1] += rng.uniform(-max_offset, max_offset)
    # Bottom-left
    dst[3, 0] += rng.uniform(-max_offset, max_offset)
    dst[3, 1] += rng.uniform(-max_offset, max_offset)

    # Compute perspective transform
    transform_matrix = cv2.getPerspectiveTransform(src, dst)
    return transform_matrix


def compute_text_positions(
    num_chars: int,
    plate_width: int,
    plate_height: int,
    char_width: float,
    char_height: float,
    spacing: float = 0.0,
    alignment: str = "center",
    rng: np.random.RandomState = None
) -> List[Tuple[int, int]]:
    """
    Compute (x, y) positions for each character with domain randomization.
    
    Supports randomized spacing, alignment, and offsets to prevent
    OCR models from memorizing fixed layouts.
    """
    if rng is None:
        rng = np.random.RandomState()

    total_text_width = num_chars * char_width + (num_chars - 1) * spacing
    
    # Horizontal positioning
    if alignment == "center":
        start_x = (plate_width - total_text_width) / 2
        start_x += rng.uniform(-spacing * 2, spacing * 2)
    elif alignment == "left":
        start_x = plate_width * 0.05 + rng.uniform(0, spacing)
    elif alignment == "right":
        start_x = plate_width - total_text_width - plate_width * 0.05 + rng.uniform(-spacing, 0)
    else:
        start_x = (plate_width - total_text_width) / 2

    # Vertical positioning (baseline)
    baseline_y = plate_height * 0.72 + rng.uniform(-char_height * 0.1, char_height * 0.1)

    positions = []
    current_x = start_x
    for i in range(num_chars):
        # Add per-character random offset for domain randomization
        char_x = current_x + rng.uniform(-char_width * 0.05, char_width * 0.05)
        char_y = baseline_y + rng.uniform(-char_height * 0.05, char_height * 0.05)
        positions.append((int(char_x), int(char_y)))
        current_x += char_width + spacing + rng.uniform(-spacing * 0.3, spacing * 0.3)

    return positions


def generate_scene_plate_placement(
    scene_w: int, scene_h: int,
    plate_w: int, plate_h: int,
    min_margin: float = 0.1,
    rng: np.random.RandomState = None
) -> BBox:
    """Generate realistic plate position within a scene image."""
    if rng is None:
        rng = np.random.RandomState()

    margin_x = int(scene_w * min_margin)
    margin_y = int(scene_h * min_margin)

    # Plates typically appear in lower-middle portion of vehicle images
    # Bias toward realistic placement
    x = rng.randint(margin_x, scene_w - plate_w - margin_x)
    
    # Prefer lower half (where license plates typically appear)
    y_low = int(scene_h * 0.35)
    y = rng.randint(max(margin_y, y_low), scene_h - plate_h - margin_y)

    return BBox(x, y, plate_w, plate_h)


# Import cv2 at module level for geometry functions
import cv2