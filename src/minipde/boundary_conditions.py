"""Boundary-condition data structures for one-dimensional diffusion."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class RobinCondition:
    h: float
    ambient_temperature: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.h) or self.h < 0:
            raise ValueError("h must be finite and non-negative")
        if not np.isfinite(self.ambient_temperature):
            raise ValueError("ambient_temperature must be finite")


@dataclass(frozen=True)
class DiffusionProblem:
    length: float
    conductivity: Callable[[np.ndarray], np.ndarray]
    source: Callable[[np.ndarray], np.ndarray]
    left_temperature: float
    robin: RobinCondition
    u_exact: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("length must be finite and positive")