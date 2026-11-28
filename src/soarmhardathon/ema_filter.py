"""Exponential moving average filter for smoothing noisy signals (e.g. motor readings)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class EMAFilter:
    """Stateful EMA filter: y[t] = alpha * x[t] + (1 - alpha) * y[t-1].

    The first sample initializes the state directly. Works with scalars
    and numpy arrays of any shape.
    """

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self._state: float | NDArray[np.floating] | None = None

    @property
    def state(self) -> float | NDArray[np.floating] | None:
        return self._state

    def update(self, value: ArrayLike) -> float | NDArray[np.floating]:
        x = np.asarray(value, dtype=np.float64)
        if self._state is None:
            self._state = x
        else:
            self._state = self.alpha * x + (1.0 - self.alpha) * self._state
        if self._state.ndim == 0:
            return float(self._state)
        return self._state

    def reset(self) -> None:
        self._state = None


def ema_filter(values: ArrayLike, alpha: float) -> NDArray[np.floating]:
    """Apply an EMA filter along axis 0 of a sequence of samples."""
    x = np.asarray(values, dtype=np.float64)
    if x.shape[0] == 0:
        return x
    f = EMAFilter(alpha)
    out = np.empty_like(x)
    for i, sample in enumerate(x):
        out[i] = f.update(sample)
    return out
