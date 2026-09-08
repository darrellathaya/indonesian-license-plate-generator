"""
Real-world degradation blending using actual PNG assets.
"""
import numpy as np
from PIL import Image
from generator.utils.asset_manager import AssetManager


class AssetOverlayAugmentation:
    def __init__(self, asset_manager: AssetManager, config: dict):
        self.am = asset_manager
        self.config = config

    def __call__(self, image: Image.Image, rng: np.random.RandomState) -> Image.Image:
        # FIX: Convert RGBA to RGB to ensure consistent 3-channel blending
        # This prevents the shape mismatch (H,W,4) vs (H,W,3) error
        if image.mode == 'RGBA':
            image = image.convert('RGB')
            
        base = np.array(image, dtype=np.float32) / 255.0
        h, w = base.shape[:2]

        # Dirt overlay
        if rng.random() < self.config.get("dirt_prob", 0.0):
            dirt = self.am.get_random("dirt")
            if dirt is not None:
                x = rng.randint(-w//2, w)
                y = rng.randint(-h//2, h)
                scale = rng.uniform(0.3, 1.5)
                rot = rng.uniform(-45, 45)
                alpha = rng.uniform(0.2, 0.7)
                base = self.am.transform_and_blend(base, dirt, (x, y), scale, rot, alpha, "multiply")

        # Misc overlays (cracks, holes, rivets)
        if rng.random() < self.config.get("misc_prob", 0.0):
            for _ in range(rng.randint(1, 3)):
                misc = self.am.get_random("misc")
                if misc is not None:
                    x = rng.randint(0, max(1, w - misc.shape[1]))
                    y = rng.randint(0, max(1, h - misc.shape[0]))
                    scale = rng.uniform(0.2, 0.8)
                    alpha = rng.uniform(0.4, 0.9)
                    base = self.am.transform_and_blend(base, misc, (x, y), scale, 0.0, alpha, "normal")

        # Convert back to uint8 PIL
        base = np.clip(base * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(base, mode="RGB")