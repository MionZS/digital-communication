"""Simple timing recovery (v1 — coarse, correlation-based)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def coarse_timing_sync(signal: NDArray, pilot: NDArray) -> int:
    """Estimate timing offset by cross-correlating signal with a known pilot.

    Parameters
    ----------
    signal:
        Received complex signal.
    pilot:
        Known pilot/preamble sequence.

    Returns
    -------
    int
        Estimated timing offset (sample index of best correlation peak).
    """
    corr = np.abs(np.correlate(signal, pilot, mode="full"))
    return int(np.argmax(corr)) - (len(pilot) - 1)


def downsample(signal: NDArray, sps: int, timing_offset: int = 0) -> NDArray:
    """Downsample *signal* by *sps*, starting at *timing_offset*."""
    return signal[timing_offset::sps]
