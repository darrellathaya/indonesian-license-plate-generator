"""
Probabilistic augmentation pipeline with difficulty-aware scheduling.
"""
import numpy as np
from PIL import Image
from typing import Optional, Dict, Any
from generator.core.config_manager import AugmentationConfig, Difficulty
from generator.utils.rng import RNGManager

# Import all augmentation functions
from generator.augmentations.geometric import apply_perspective_transform, apply_rotation, apply_scale
from generator.augmentations.photometric import apply_brightness_contrast, apply_jpeg_artifacts, apply_color_shift
from generator.augmentations.weather import apply_rain, apply_shadow, apply_dirt_scratches
from generator.augmentations.noise import apply_sensor_noise, apply_salt_pepper, apply_chromatic_aberration


class AugmentationPipeline:
    """
    Probabilistic augmentation pipeline that applies transforms based on
    configuration probabilities and difficulty settings.
    """

    def __init__(self, config: AugmentationConfig):
        self.config = config

    def __call__(
        self,
        image: Image.Image,
        rng: Optional[np.random.RandomState] = None
    ) -> Image.Image:
        """Apply augmentation pipeline to image."""
        if rng is None:
            rng = np.random.RandomState()

        result = image

        # Geometric augmentations
        if rng.random() < min(1.0, self.config.perspective_strength * 5):
            result = apply_perspective_transform(result, self.config.perspective_strength, rng)

        if self.config.max_rotation_deg > 0:
            result = apply_rotation(result, self.config.max_rotation_deg, rng)

        # Photometric augmentations
        if rng.random() < self.config.gaussian_blur_prob:
            result = result.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 2.0)))

        if rng.random() < self.config.motion_blur_prob:
            result = apply_motion_blur(result, rng)

        result = apply_brightness_contrast(
            result, self.config.brightness_range, self.config.contrast_range, rng
        )

        if self.config.jpeg_quality_range[0] < 100:
            result = apply_jpeg_artifacts(result, self.config.jpeg_quality_range, rng)

        # Weather/degradation augmentations
        if rng.random() < self.config.rain_prob:
            result = apply_rain(result, intensity=0.5, rng=rng)

        if rng.random() < self.config.shadow_prob:
            result = apply_shadow(result, shadow_count=rng.randint(1, 3), rng=rng)

        if rng.random() < self.config.dirt_prob:
            result = apply_dirt_scratches(result, dirt_intensity=rng.uniform(0.2, 0.8), rng=rng)

        # Noise augmentations
        if rng.random() < self.config.chromatic_aberration_prob:
            result = apply_chromatic_aberration(result, shift=rng.randint(1, 4), rng=rng)

        if self.config.sensor_noise_std > 0:
            result = apply_sensor_noise(result, self.config.sensor_noise_std, rng)

        if rng.random() < self.config.salt_pepper_prob:
            result = apply_salt_pepper(result, self.config.salt_pepper_prob, rng)

        return result

    def get_pipeline_description(self) -> Dict[str, float]:
        """Return active augmentation probabilities for logging."""
        return {
            'perspective': self.config.perspective_strength,
            'rotation': self.config.max_rotation_deg,
            'gaussian_blur': self.config.gaussian_blur_prob,
            'motion_blur': self.config.motion_blur_prob,
            'jpeg_artifacts': self.config.jpeg_quality_range[0],
            'brightness': self.config.brightness_range,
            'contrast': self.config.contrast_range,
            'rain': self.config.rain_prob,
            'shadow': self.config.shadow_prob,
            'dirt': self.config.dirt_prob,
            'chromatic_aberration': self.config.chromatic_aberration_prob,
            'sensor_noise': self.config.sensor_noise_std,
            'salt_pepper': self.config.salt_pepper_prob,
        }


def apply_motion_blur(image: Image.Image, rng: np.random.RandomState) -> Image.Image:
    """Apply directional motion blur."""
    import cv2
    arr = np.array(image)
    kernel_size = rng.randint(3, 9)
    angle = rng.uniform(-45, 45)
    
    # Create motion blur kernel
    kernel = np.zeros((kernel_size, kernel_size))
    center = kernel_size // 2
    kernel[center, :] = 1 / kernel_size
    
    # Rotate kernel
    M = cv2.getRotationMatrix2D((center, center), angle, 1)
    kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
    
    if arr.shape[2] == 4:
        alpha = arr[:, :, 3:4]
        rgb = arr[:, :, :3]
        blurred = cv2.filter2D(rgb, -1, kernel)
        arr = np.concatenate([blurred, alpha], axis=2)
    else:
        arr = cv2.filter2D(arr, -1, kernel)
    
    return Image.fromarray(arr, image.mode)


from PIL import ImageFilter