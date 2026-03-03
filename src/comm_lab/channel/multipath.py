"""Multipath channel model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def multipath_channel(
    signal: NDArray,
    delays: list[int],
    gains: list[complex],
) -> NDArray:
    """Apply a static multipath channel (tapped delay line).

    Parameters
    ----------
    signal:
        Transmitted complex signal.
    delays:
        List of path delays in samples.
    gains:
        Complex gain for each path.

    Returns
    -------
    NDArray[complex]
        Received signal after multipath combining.
    """
    signal = np.asarray(signal, dtype=complex)
    out = np.zeros(len(signal), dtype=complex)
    if len(delays) != len(gains):
        msg = "delays and gains must have the same length."
        raise ValueError(msg)
    for d, g in zip(delays, gains, strict=True):
        out += g * np.roll(signal, d)
    return out
