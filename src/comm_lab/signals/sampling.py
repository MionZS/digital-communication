"""Sampling utilities and aliasing demonstrations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def ideal_sample(signal: NDArray, fs: float, ts: float) -> NDArray:
    """Return samples of *signal* at instants 0, ts, 2*ts, ... < len(signal)/fs.

    Parameters
    ----------
    signal:
        Continuous-time signal array sampled at rate *fs*.
    fs:
        Original sampling rate (Hz).
    ts:
        Desired sample period (s).

    Returns
    -------
    NDArray
        Sub-sampled signal.
    """
    step = max(1, int(round(ts * fs)))
    return signal[::step]


def time_axis(n_samples: int, fs: float) -> NDArray:
    """Return a time axis of length *n_samples* sampled at *fs* Hz."""
    return np.arange(n_samples) / fs


def freq_axis(n_samples: int, fs: float) -> NDArray:
    """Return the two-sided frequency axis corresponding to an N-point FFT."""
    return np.fft.fftshift(np.fft.fftfreq(n_samples, d=1.0 / fs))
