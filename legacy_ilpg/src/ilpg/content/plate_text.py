"""Plate text content: value object and seeded sampler.

Format: ``{prefix} {number} {suffix}`` plus an expiry row ``MM.YY``.
prefix = 1-2 letter region code, number = 1-9999 (no leading zeros),
suffix = 1-3 letters.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field

from ilpg.content.regions import DEFAULT_REGION_WEIGHTS, REGION_CODES

LETTERS = string.ascii_uppercase


@dataclass(frozen=True)
class PlateContent:
    prefix: str
    number: int
    suffix: str
    expiry_month: int
    expiry_year: int  # two-digit year

    def __post_init__(self) -> None:
        if not (1 <= len(self.prefix) <= 2 and all(c in LETTERS for c in self.prefix)):
            raise ValueError(f"prefix must be 1-2 uppercase letters, got {self.prefix!r}")
        if not 1 <= self.number <= 9999:
            raise ValueError(f"number must be in 1..9999, got {self.number}")
        if not (1 <= len(self.suffix) <= 3 and all(c in LETTERS for c in self.suffix)):
            raise ValueError(f"suffix must be 1-3 uppercase letters, got {self.suffix!r}")
        if not 1 <= self.expiry_month <= 12:
            raise ValueError(f"expiry_month must be in 1..12, got {self.expiry_month}")
        if not 0 <= self.expiry_year <= 99:
            raise ValueError(f"expiry_year must be in 0..99, got {self.expiry_year}")

    @property
    def text(self) -> str:
        """The main plate line as written, e.g. 'B 1234 ABC'."""
        return f"{self.prefix} {self.number} {self.suffix}"

    @property
    def chars(self) -> str:
        """Main-line characters without separators, e.g. 'B1234ABC'."""
        return f"{self.prefix}{self.number}{self.suffix}"

    @property
    def expiry_text(self) -> str:
        """The expiry row as written, e.g. '05.28'."""
        return f"{self.expiry_month:02d}.{self.expiry_year:02d}"


@dataclass
class ContentConfig:
    """Sampling distribution knobs. Weights need not sum to 1."""

    # region code -> weight; keys must be valid region codes
    region_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_REGION_WEIGHTS)
    )
    # weight of drawing a 1-, 2-, 3-, 4-digit number; real plates skew long
    digit_count_weights: tuple[float, float, float, float] = (0.05, 0.10, 0.25, 0.60)
    # weight of drawing a 1-, 2-, 3-letter suffix
    suffix_length_weights: tuple[float, float, float] = (0.10, 0.30, 0.60)
    suffix_alphabet: str = LETTERS
    # inclusive two-digit-year bounds for the expiry row
    expiry_year_range: tuple[int, int] = (26, 31)

    def __post_init__(self) -> None:
        unknown = set(self.region_weights) - set(REGION_CODES)
        if unknown:
            raise ValueError(f"unknown region codes in region_weights: {sorted(unknown)}")
        self._check_weights("region_weights", self.region_weights.values())
        self._check_weights("digit_count_weights", self.digit_count_weights)
        self._check_weights("suffix_length_weights", self.suffix_length_weights)
        if not self.suffix_alphabet or any(c not in LETTERS for c in self.suffix_alphabet):
            raise ValueError("suffix_alphabet must be a non-empty string of uppercase letters")
        lo, hi = self.expiry_year_range
        if not 0 <= lo <= hi <= 99:
            raise ValueError(f"expiry_year_range must satisfy 0 <= lo <= hi <= 99, got {lo, hi}")

    @staticmethod
    def _check_weights(name: str, weights) -> None:
        weights = list(weights)
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(f"{name} must be non-negative with a positive sum")


# number ranges per digit count: 1..9, 10..99, 100..999, 1000..9999
_DIGIT_RANGES = [(1, 9), (10, 99), (100, 999), (1000, 9999)]


class PlateContentSampler:
    """Draws valid, seeded-deterministic PlateContent samples."""

    def __init__(self, config: ContentConfig | None = None, seed: int | None = None):
        self.config = config or ContentConfig()
        self._rng = random.Random(seed)
        self._region_codes = list(self.config.region_weights)
        self._region_weights = list(self.config.region_weights.values())

    def sample(self) -> PlateContent:
        cfg, rng = self.config, self._rng
        prefix = rng.choices(self._region_codes, weights=self._region_weights)[0]
        low, high = rng.choices(_DIGIT_RANGES, weights=cfg.digit_count_weights)[0]
        number = rng.randint(low, high)
        suffix_len = rng.choices((1, 2, 3), weights=cfg.suffix_length_weights)[0]
        suffix = "".join(rng.choice(cfg.suffix_alphabet) for _ in range(suffix_len))
        return PlateContent(
            prefix=prefix,
            number=number,
            suffix=suffix,
            expiry_month=rng.randint(1, 12),
            expiry_year=rng.randint(*cfg.expiry_year_range),
        )

    def sample_many(self, count: int) -> list[PlateContent]:
        return [self.sample() for _ in range(count)]
