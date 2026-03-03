"""Simple carrier frequency offset estimation and correction (v1)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def estimate_cfo(signal: NDArray, sps: int = 1) -> float:
    """Estimate CFO using the non-data-aided M2M4 or simple angle-based method.

    This v1 implementation uses a simple autocorrelation approach:
    CFO ≈ angle(R(1)) / (2π * sps) where R(1) = Σ s[n]*conj(s[n-1]).

    Parameters
    ----------
    signal:
        Complex received signal.
    sps:
        Samples per symbol (used for normalisation).

    Returns
    -------
    float
        Estimated normalised CFO (Δf / fs).
    """
    signal = np.asarray(signal, dtype=complex)
    r = np.mean(signal[1:] * np.conj(signal[:-1]))
    return float(np.angle(r) / (2 * np.pi * sps))


def correct_cfo(signal: NDArray, cfo_normalised: float) -> NDArray:
    """Correct carrier frequency offset by multiplying with conjugate rotation."""
    signal = np.asarray(signal, dtype=complex)
    n = np.arange(len(signal))
    return signal * np.exp(-1j * 2 * np.pi * cfo_normalised * n)
