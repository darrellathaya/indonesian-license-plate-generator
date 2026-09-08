"""
Configuration manager supporting YAML and JSONnet-based settings.
Handles difficulty levels, curriculum scheduling, and reproducible seeding.
"""
import os
import yaml
import json
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    ADAPTIVE = "adaptive"


@dataclass
class PlateFormatConfig:
    """Indonesian plate format specification."""
    prefix_chars: int = 2
    min_digits: int = 1
    max_digits: int = 4
    suffix_chars: int = 3
    include_space: bool = True
    space_positions: List[int] = field(default_factory=lambda: [1, 5])  # after prefix, after digits


@dataclass
class RegionConfig:
    """Regional prefix configuration."""
    code: str
    region_name: str
    vehicle_types: List[str] = field(default_factory=lambda: ["car", "motorcycle"])
    weight: float = 1.0


@dataclass
class TemplateConfig:
    """Plate template specification."""
    width: int = 440
    height: int = 120
    background_color: str = "black"  # Indonesian: black bg, white text
    text_color: str = "white"
    border_width: int = 4
    border_color: str = "white"
    font_family: str = "standard"
    character_height_ratio: float = 0.65
    character_width_ratio: float = 0.45
    baseline_y_ratio: float = 0.72


@dataclass
class AugmentationConfig:
    """Probabilistic augmentation parameters."""
    # Geometric
    perspective_strength: float = 0.0
    max_rotation_deg: float = 0.0
    scale_range: tuple = (1.0, 1.0)

    # Photometric
    gaussian_blur_prob: float = 0.0
    motion_blur_prob: float = 0.0
    jpeg_quality_range: tuple = (100, 100)
    brightness_range: tuple = (1.0, 1.0)
    contrast_range: tuple = (1.0, 1.0)

    # Weather/Degradation
    rain_prob: float = 0.0
    shadow_prob: float = 0.0
    dirt_prob: float = 0.0
    chromatic_aberration_prob: float = 0.0

    # Noise
    sensor_noise_std: float = 0.0
    salt_pepper_prob: float = 0.0

    difficulty: Difficulty = Difficulty.EASY


@dataclass
class GenerationConfig:
    num_samples: int = 10000
    output_dir: str = "./output"
    img_height: int = 64
    img_width: int = 200
    grayscale: bool = True
    split_ratios: tuple = (0.8, 0.1, 0.1)
    export_formats: List[str] = field(default_factory=lambda: ["csv", "yolo"])
    seed: int = 42
    num_workers: int = 4
    batch_size: int = 256
    difficulty: Difficulty = Difficulty.EASY
    curriculum_steps: List[str] = field(default_factory=list)
    asset_dir: str = "../../assets"

@dataclass
class FullConfig:
    plate_format: PlateFormatConfig = field(default_factory=PlateFormatConfig)
    regions: List[RegionConfig] = field(default_factory=list)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    DIFFICULTY_PRESETS: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "easy": {
            "perspective_strength": 0.05,
            "max_rotation_deg": 2.0,
            "gaussian_blur_prob": 0.1,
            "motion_blur_prob": 0.05,
            "jpeg_quality_range": (85, 100),
            "brightness_range": (0.9, 1.1),
            "contrast_range": (0.95, 1.05),
            "rain_prob": 0.0,
            "shadow_prob": 0.05,
            "dirt_prob": 0.05,
            "chromatic_aberration_prob": 0.0,
            "sensor_noise_std": 0.005,
            "salt_pepper_prob": 0.0,
        },
        "medium": {
            "perspective_strength": 0.15,
            "max_rotation_deg": 5.0,
            "gaussian_blur_prob": 0.3,
            "motion_blur_prob": 0.2,
            "jpeg_quality_range": (60, 90),
            "brightness_range": (0.7, 1.3),
            "contrast_range": (0.8, 1.2),
            "rain_prob": 0.15,
            "shadow_prob": 0.2,
            "dirt_prob": 0.25,
            "chromatic_aberration_prob": 0.1,
            "sensor_noise_std": 0.015,
            "salt_pepper_prob": 0.02,
        },
        "hard": {
            "perspective_strength": 0.3,
            "max_rotation_deg": 12.0,
            "gaussian_blur_prob": 0.6,
            "motion_blur_prob": 0.4,
            "jpeg_quality_range": (30, 70),
            "brightness_range": (0.5, 1.5),
            "contrast_range": (0.6, 1.4),
            "rain_prob": 0.3,
            "shadow_prob": 0.4,
            "dirt_prob": 0.5,
            "chromatic_aberration_prob": 0.25,
            "sensor_noise_std": 0.03,
            "salt_pepper_prob": 0.05,
        }
    })

    def apply_difficulty(self, difficulty: Difficulty):
        if difficulty == Difficulty.ADAPTIVE:
            return
        presets = self.DIFFICULTY_PRESETS.get(difficulty.value, {})
        aug = self.augmentation
        for key, val in presets.items():
            setattr(aug, key, val)
        self.augmentation.difficulty = difficulty

    @classmethod
    def from_yaml(cls, path: str) -> "FullConfig":
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        cfg = cls()
        
        # Helper to safely unpack only known fields
        def safe_unpack(target_cls, raw_dict, target_attr):
            if raw_dict is None: return
            valid_keys = set(target_cls.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw_dict.items() if k in valid_keys}
            setattr(cfg, target_attr, target_cls(**filtered))

        if 'plate_format' in data:
            safe_unpack(PlateFormatConfig, data['plate_format'], 'plate_format')
        if 'template' in data:
            safe_unpack(TemplateConfig, data['template'], 'template')
        if 'augmentation' in data:
            safe_unpack(AugmentationConfig, data['augmentation'], 'augmentation')
        if 'generation' in data:
            safe_unpack(GenerationConfig, data['generation'], 'generation')
        if 'regions' in data:
            cfg.regions = [RegionConfig(**r) for r in data['regions']]
        if 'difficulty' in data.get('generation', {}):
            cfg.apply_difficulty(Difficulty(data['generation']['difficulty']))
            
        return cfg

    def seed_hash(self) -> str:
        """Generate deterministic hash for reproducibility."""
        content = yaml.dump({
            'plate_format': self.plate_format.__dict__,
            'template': self.template.__dict__,
            'augmentation': self.augmentation.__dict__,
            'generation': self.generation.__dict__,
        })
        return hashlib.md5(content.encode()).hexdigest()[:8]