"""
Reproducible random number generation utilities.
"""
import numpy as np
import random
from typing import Optional


class RNGManager:
    """Centralized random state management for reproducibility."""

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self._np_rng = np.random.RandomState(seed)
        self._py_rng = random.Random(seed)

    @property
    def np(self) -> np.random.RandomState:
        return self._np_rng

    @property
    def py(self) -> random.Random:
        return self._py_rng

    def fork(self, offset: int = 0) -> "RNGManager":
        """Create a deterministic fork of the RNG with offset."""
        if self.seed is not None:
            return RNGManager(self.seed + offset)
        return RNGManager()

    def choice_weighted(self, population, weights):
        """Weighted random choice using numpy."""
        idx = self.np.choice(len(population), p=weights/np.sum(weights))
        return population[idx]