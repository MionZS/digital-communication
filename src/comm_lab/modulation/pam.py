"""Pulse Amplitude Modulation (PAM)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from comm_lab.modulation.mapping import bits_to_symbols, symbols_to_bits


def pam_constellation(M: int) -> NDArray:
    """Return M-PAM constellation points (odd-integer spaced, normalised).

    Constellation: {-(M-1), -(M-3), ..., (M-1)} / normalisation.
    """
    points = np.arange(-(M - 1), M, 2, dtype=float)
    norm = np.sqrt(np.mean(points**2))
    return points / norm


def pam_modulate(bits: NDArray, M: int) -> NDArray:
    """Modulate *bits* using M-PAM with Gray-coded mapping.

    Returns
    -------
    NDArray[float]
        Real-valued symbol array.
    """
    k = int(np.log2(M))
    constellation = pam_constellation(M)
    # Gray-indexed constellation
    gray_map = np.array([constellation[i ^ (i >> 1)] for i in range(M)])
    symbols_idx = bits_to_symbols(bits, k)
    return gray_map[symbols_idx]


def pam_demodulate(received: NDArray, M: int) -> NDArray:
    """Hard-decision demodulate *received* M-PAM symbols.

    Returns
    -------
    NDArray[int]
        Detected bit array.
    """
    constellation = pam_constellation(M)
    k = int(np.log2(M))
    gray_map = np.array([constellation[i ^ (i >> 1)] for i in range(M)])
    # Nearest-neighbour decision
    rx = np.asarray(received).reshape(-1, 1)
    dist = np.abs(rx - gray_map[np.newaxis, :])
    idx = np.argmin(dist, axis=1)
    return symbols_to_bits(idx, k)
