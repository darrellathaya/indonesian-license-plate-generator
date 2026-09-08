"""Loads plate templates, baked glyphs, overlays and backgrounds.

Same role as the reference generator's AssetManager: read every component PNG
once, keep them in memory, and hand out copies on request. Glyphs are stored as
BGRA silhouettes (colour applied per variant at composite time). Content
sampling (region code + number + suffix + expiry) lives here too.
"""
import glob
import os
import random
import string

import cv2
import numpy

from regions import REGION_CODES, DEFAULT_REGION_WEIGHTS


class AssetManager:
    def __init__(self, config: dict):
        self.config = config
        comp = config['components']
        self.plate_config = config['plate_config']
        self.noise_config = config['noise_config']
        self.generator_config = config['generator_config']
        self.annotations_config = config['annotations_config']
        self.transformations_config = config['transformations_config']

        self.plates = self._load_map(comp['plates'])            # name -> BGRA
        self.numbers = self._load_map(comp['numbers'])          # '0'.. -> BGRA
        self.letters = self._load_map(comp['letters'])          # 'A'.. -> BGRA
        self.mini_numbers = self._load_map(comp['mini_numbers'])  # '0_mini','dot' -> BGRA
        self.dirt = [cv2.imread(p, -1) for p in glob.glob(comp['dirt'])]
        self.misc = [cv2.imread(p, -1) for p in glob.glob(comp['misc'])]

        self.__bg_addresses = sorted(glob.glob(comp['backgrounds']))
        self.__bg_counter = 0
        self.__out_size = tuple(self.transformations_config['output_size'])

        self._region_codes = list(REGION_CODES)
        self._region_weights = [DEFAULT_REGION_WEIGHTS[c] for c in self._region_codes]

        missing = [c for c in string.digits if c not in self.numbers] + \
                  [c for c in string.ascii_uppercase if c not in self.letters]
        if missing or not self.plates:
            raise RuntimeError(
                'components are empty/incomplete (missing glyphs or plates). '
                'Run: python scripts/make_plates.py && python scripts/bake_glyphs.py'
            )

    @staticmethod
    def _load_map(pattern: str) -> dict:
        out = {}
        for path in glob.glob(pattern):
            key = os.path.splitext(os.path.basename(path))[0]
            out[key] = cv2.imread(path, -1)
        return out

    # ---- content sampling -------------------------------------------------
    def sample_content(self) -> dict:
        prefix = random.choices(self._region_codes, weights=self._region_weights)[0]
        number = str(random.randint(1, 9999))  # 1-4 digits, no leading zero
        suffix_len = random.choice(self.plate_config['suffix_lengths'])
        suffix = ''.join(random.choice(string.ascii_uppercase) for _ in range(suffix_len))
        mm_lo, mm_hi = self.plate_config['expiry_month_range']
        yy_lo, yy_hi = self.plate_config['expiry_year_range']
        mm = f'{random.randint(mm_lo, mm_hi):02d}'
        yy = f'{random.randint(yy_lo, yy_hi):02d}'
        return {'prefix': prefix, 'number': number, 'suffix': suffix,
                'expiry': f'{mm}.{yy}'}

    # ---- component access -------------------------------------------------
    def get_rnd_plate(self):
        name = random.choice(list(self.plates))
        return name, self.plates[name].copy()

    def main_glyph(self, ch: str) -> numpy.ndarray:
        src = self.numbers if ch.isdigit() else self.letters
        return src[ch].copy()

    def mini_glyph(self, ch: str) -> numpy.ndarray:
        key = 'dot' if ch == '.' else f'{ch}_mini'
        return self.mini_numbers[key].copy()

    def get_rnd_dirt(self) -> numpy.ndarray:
        return random.choice(self.dirt).copy()

    def get_rnd_misc(self) -> numpy.ndarray:
        return random.choice(self.misc).copy()

    def get_nxt_background(self) -> numpy.ndarray:
        addr = self.__bg_addresses[self.__bg_counter % len(self.__bg_addresses)]
        self.__bg_counter += 1
        bg = cv2.imread(addr)
        return cv2.resize(bg, self.__out_size)
