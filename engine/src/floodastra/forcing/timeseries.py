"""Time series with linear interpolation (host side; scalar per series per step)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimeSeries:
    """Values at times (seconds from the simulation start).

    Linear interpolation inside the record; the first/last value is held outside it.
    """

    times_s: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        t = np.asarray(self.times_s, dtype=np.float64)
        v = np.asarray(self.values, dtype=np.float64)
        if t.ndim != 1 or v.shape != t.shape or t.size == 0:
            raise ValueError("times_s and values must be 1-D arrays of equal, non-zero length.")
        if np.any(np.diff(t) <= 0):
            raise ValueError("times_s must be strictly increasing.")
        if not np.all(np.isfinite(v)):
            raise ValueError("values must be finite.")
        object.__setattr__(self, "times_s", t)
        object.__setattr__(self, "values", v)

    @classmethod
    def constant(cls, value: float) -> TimeSeries:
        return cls(np.array([0.0]), np.array([float(value)]))

    def at(self, t_s: float) -> float:
        return float(np.interp(t_s, self.times_s, self.values))

    def integral(self, t0_s: float, t1_s: float) -> float:
        """Exact integral of the piecewise-linear series between t0 and t1."""
        if t1_s <= t0_s:
            return 0.0
        inner = self.times_s[(self.times_s > t0_s) & (self.times_s < t1_s)]
        t = np.concatenate([[t0_s], inner, [t1_s]])
        v = np.interp(t, self.times_s, self.values)
        return float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)))
