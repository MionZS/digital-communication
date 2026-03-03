"""Quadrature Amplitude Modulation (QAM)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from comm_lab.modulation.mapping import bits_to_symbols, symbols_to_bits


def qam_constellation(M: int) -> NDArray:
    """Return square M-QAM constellation (M must be a perfect square).

    Normalised so that average symbol energy = 1.
    """
    m_sqrt = int(np.sqrt(M))
    if m_sqrt**2 != M:
        msg = "M must be a perfect square for square QAM."
        raise ValueError(msg)
    pts_1d = np.arange(-(m_sqrt - 1), m_sqrt, 2, dtype=float)
    i_grid, q_grid = np.meshgrid(pts_1d, pts_1d)
    points = (i_grid + 1j * q_grid).ravel()
    norm = np.sqrt(np.mean(np.abs(points) ** 2))
    return points / norm


def qam_modulate(bits: NDArray, M: int) -> NDArray:
    """Modulate *bits* using square M-QAM with Gray coding."""
    k = int(np.log2(M))
    constellation = qam_constellation(M)
    # Build Gray mapping for 2D grid
    gray_map = np.array([
        constellation[i ^ (i >> 1)] for i in range(M)
    ])
    sym_idx = bits_to_symbols(bits, k)
    return gray_map[sym_idx]


def qam_demodulate(received: NDArray, M: int) -> NDArray:
    """Hard-decision demodulate M-QAM symbols."""
    k = int(np.log2(M))
    constellation = qam_constellation(M)
    gray_map = np.array([constellation[i ^ (i >> 1)] for i in range(M)])
    rx = np.asarray(received).reshape(-1, 1)
    dist = np.abs(rx - gray_map[np.newaxis, :])
    idx = np.argmin(dist, axis=1)
    return symbols_to_bits(idx, k)
