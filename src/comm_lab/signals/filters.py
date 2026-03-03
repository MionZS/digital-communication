"""Pulse-shaping filters: Raised Cosine (RC) and Root Raised Cosine (RRC)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from comm_lab.core.registry import exportable


@exportable("rrc_filter")
def rrc_filter(sps: int, beta: float, span: int) -> NDArray:
    """Design a Root Raised Cosine (RRC) FIR filter.

    Parameters
    ----------
    sps:
        Samples per symbol (oversampling factor).
    beta:
        Roll-off factor ∈ [0, 1].
    span:
        Filter span in symbols (total length = span * sps + 1).

    Returns
    -------
    NDArray
        Normalised RRC filter coefficients (unit energy).

    Notes
    -----
    Based on the standard closed-form expression for the RRC impulse response.
    """
    n_taps = span * sps + 1
    t = np.arange(-(span * sps) // 2, (span * sps) // 2 + 1) / sps

    h = np.zeros(n_taps)
    for i, ti in enumerate(t):
        if ti == 0.0:
            h[i] = 1.0 - beta + (4.0 * beta / np.pi)
        elif abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-10:
            h[i] = (beta / np.sqrt(2)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            numer = (
                np.sin(np.pi * ti * (1.0 - beta))
                + 4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            )
            denom = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[i] = numer / denom

    # Normalise to unit energy
    h /= np.sqrt(np.sum(h**2))
    return h


def rc_filter(sps: int, beta: float, span: int) -> NDArray:
    """Design a Raised Cosine (RC) FIR filter."""
    rrc = rrc_filter(sps, beta, span)
    rc = np.convolve(rrc, rrc)
    rc /= np.sqrt(np.sum(rc**2))
    return rc


def apply_filter(signal: NDArray, h: NDArray) -> NDArray:
    """Convolve *signal* with filter *h*, trimming delay to return same-length output."""
    delay = (len(h) - 1) // 2
    filtered = np.convolve(signal, h, mode="full")
    return filtered[delay : delay + len(signal)]
