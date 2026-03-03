"""Phase Shift Keying (PSK) modulation: BPSK, QPSK, M-PSK."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from comm_lab.core.registry import exportable
from comm_lab.modulation.mapping import bits_to_symbols, symbols_to_bits


def psk_constellation(M: int) -> NDArray:
    """Return M-PSK constellation on the unit circle.

    Points are rotated by π/M so that BPSK lies at ±1.
    """
    k = np.arange(M)
    return np.exp(1j * (2 * np.pi * k / M + np.pi / M))


@exportable("psk_modulate")
def psk_modulate(bits: NDArray, M: int) -> NDArray:
    """Modulate *bits* using M-PSK with Gray coding.

    Parameters
    ----------
    bits:
        1-D bit array; length must be divisible by log2(M).
    M:
        Modulation order (must be a power of 2).

    Returns
    -------
    NDArray[complex]
        Complex symbol array.
    """
    k = int(np.log2(M))
    constellation = psk_constellation(M)
    gray_map = np.array([constellation[i ^ (i >> 1)] for i in range(M)])
    sym_idx = bits_to_symbols(bits, k)
    return gray_map[sym_idx]


def psk_demodulate(received: NDArray, M: int) -> NDArray:
    """Hard-decision demodulate M-PSK received symbols.

    Returns
    -------
    NDArray[int]
        Demodulated bit array.
    """
    constellation = psk_constellation(M)
    k = int(np.log2(M))
    gray_map = np.array([constellation[i ^ (i >> 1)] for i in range(M)])
    rx = np.asarray(received).reshape(-1, 1)
    dist = np.abs(rx - gray_map[np.newaxis, :])
    idx = np.argmin(dist, axis=1)
    return symbols_to_bits(idx, k)
