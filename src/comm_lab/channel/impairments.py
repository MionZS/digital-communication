"""Channel impairments: carrier frequency offset (CFO), phase noise."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def apply_cfo(signal: NDArray, cfo_normalised: float) -> NDArray:
    """Apply a carrier frequency offset (CFO) to a baseband signal.

    Parameters
    ----------
    signal:
        Complex baseband signal.
    cfo_normalised:
        Normalised CFO = Δf / fs  (e.g., 0.01 = 1% of sample rate).

    Returns
    -------
    NDArray[complex]
        Signal with complex exponential rotation applied.
    """
    signal = np.asarray(signal, dtype=complex)
    n = np.arange(len(signal))
    return signal * np.exp(1j * 2 * np.pi * cfo_normalised * n)


def apply_phase_noise(signal: NDArray, phase_noise_std: float) -> NDArray:
    """Apply additive white phase noise to a complex signal.

    Parameters
    ----------
    signal:
        Complex baseband signal.
    phase_noise_std:
        Standard deviation of phase noise per sample (radians).

    Returns
    -------
    NDArray[complex]
        Signal with phase noise applied.
    """
    signal = np.asarray(signal, dtype=complex)
    phase = np.cumsum(np.random.randn(len(signal)) * phase_noise_std)
    return signal * np.exp(1j * phase)
