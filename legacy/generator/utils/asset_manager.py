"""
High-performance asset loader with robust alpha compositing.
Handles oversized overlays, boundary clipping, and multi-channel blending.
"""
import os
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2


class AssetManager:
    """
    Thread-safe, cache-optimized asset pipeline.
    """
    def __init__(self, asset_dir: str):
        self.asset_dir = Path(asset_dir)
        self._cache: Dict[str, List[np.ndarray]] = {}
        self._load_all_assets()

    def _load_all_assets(self):
        self._cache["dirt"] = self._load_category("dirt/*.png")
        self._cache["misc"] = self._load_category("misc/*.png")
        self._cache["plate"] = self._load_category("plates/*.png")
        self._cache["background"] = self._load_category("backgrounds/*.png")
        print(f"[AssetManager] Loaded: "
              f"{len(self._cache['dirt'])} dirt, "
              f"{len(self._cache['misc'])} misc, "
              f"{len(self._cache['plate'])} plates, "
              f"{len(self._cache['background'])} backgrounds")

    def _load_category(self, pattern: str) -> List[np.ndarray]:
        paths = sorted(self.asset_dir.glob(pattern))
        assets = []
        for p in paths:
            try:
                img = Image.open(p).convert("RGBA")
                # Normalize to [0,1] float32
                arr = np.array(img, dtype=np.float32) / 255.0
                assets.append(arr)
            except Exception as e:
                print(f"[AssetManager] Failed to load {p}: {e}")
        return assets

    def get_random(self, category: str) -> Optional[np.ndarray]:
        pool = self._cache.get(category, [])
        if not pool:
            return None
        return pool[np.random.randint(len(pool))]

    def transform_and_blend(
        self,
        base: np.ndarray,
        overlay: np.ndarray,
        position: Tuple[int, int],
        scale: float = 1.0,
        rotation: float = 0.0,
        alpha: float = 1.0,
        blend_mode: str = "normal"
    ) -> np.ndarray:
        """
        Apply geometric transform + alpha compositing with robust boundary handling.
        Handles oversized overlays, negative positions, and edge clipping.
        """
        h, w = base.shape[:2]
        oh, ow = overlay.shape[:2]

        # 1. Transform overlay (Scale & Rotate)
        # Use BORDER_CONSTANT with transparent black to avoid edge smearing
        center = (ow // 2, oh // 2)
        M = cv2.getRotationMatrix2D(center, rotation, scale)
        transformed = cv2.warpAffine(overlay, M, (ow, oh), 
                                     flags=cv2.INTER_LINEAR, 
                                     borderValue=[0, 0, 0, 0]) 

        # 2. Calculate Intersection (ROI)
        x, y = position
        
        # Define bounding box of overlay on base
        box_x1, box_y1 = x, y
        box_x2, box_y2 = x + ow, y + oh
        
        # Intersection with Base image boundaries (clamped)
        crop_x1 = max(0, box_x1)
        crop_y1 = max(0, box_y1)
        crop_x2 = min(w, box_x2)
        crop_y2 = min(h, box_y2)
        
        # If no overlap, return base unchanged
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            return base

        # 3. Extract ROI from Base
        roi_base = base[crop_y1:crop_y2, crop_x1:crop_x2]
        
        # 4. Extract corresponding ROI from Transformed Overlay
        # Calculate offset relative to overlay's top-left (0,0)
        # If box_x1 is negative (e.g. -10), we start reading overlay at index 10
        overlay_offset_x = max(0, crop_x1 - box_x1)
        overlay_offset_y = max(0, crop_y1 - box_y1)
        
        roi_w = crop_x2 - crop_x1
        roi_h = crop_y2 - crop_y1
        
        roi_overlay = transformed[
            overlay_offset_y : overlay_offset_y + roi_h,
            overlay_offset_x : overlay_offset_x + roi_w
        ]
        
        # Safety check: ensure shapes match
        if roi_base.shape[:2] != roi_overlay.shape[:2]:
            min_h = min(roi_base.shape[0], roi_overlay.shape[0])
            min_w = min(roi_base.shape[1], roi_overlay.shape[1])
            roi_base = roi_base[:min_h, :min_w]
            roi_overlay = roi_overlay[:min_h, :min_w]

        # 5. Blending
        # Ensure float32
        if roi_base.dtype != np.float32:
            roi_base = roi_base.astype(np.float32)
            
        overlay_rgb = roi_overlay[:, :, :3]
        overlay_a = roi_overlay[:, :, 3:] * alpha
        
        blended = roi_base.copy()
        
        if blend_mode == "normal":
            blended = roi_base * (1 - overlay_a) + overlay_rgb * overlay_a
        elif blend_mode == "multiply":
            # Multiply darkens the base by the overlay color, modulated by alpha
            # Formula: Base * (1 - Alpha) + (Base * Overlay) * Alpha
            blended = roi_base * (1 - overlay_a) + (roi_base * overlay_rgb) * overlay_a
        elif blend_mode == "screen":
            # Screen lightens the image
            blended = 1 - (1 - roi_base) * (1 - overlay_rgb * overlay_a)
        else:
            blended = roi_base

        # 6. Assign back to base
        base[crop_y1:crop_y2, crop_x1:crop_x2] = np.clip(blended, 0, 1)
        
        return base