"""Gray coding and symbol-to-bit mapping utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def gray_encode(n: int) -> int:
    """Return the Gray code for integer *n*."""
    return n ^ (n >> 1)


def gray_decode(g: int) -> int:
    """Decode Gray code *g* back to binary integer."""
    n = g
    mask = g >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n


def bits_to_symbols(bits: NDArray, bits_per_symbol: int) -> NDArray:
    """Pack groups of *bits_per_symbol* bits into integer symbol indices.

    Parameters
    ----------
    bits:
        1-D array of {0,1} values; length must be divisible by *bits_per_symbol*.
    bits_per_symbol:
        Number of bits per symbol.

    Returns
    -------
    NDArray[int]
        Symbol index array.
    """
    bits = np.asarray(bits, dtype=int).ravel()
    n_sym = len(bits) // bits_per_symbol
    bits = bits[: n_sym * bits_per_symbol]
    return bits.reshape(-1, bits_per_symbol).dot(1 << np.arange(bits_per_symbol - 1, -1, -1))


def symbols_to_bits(symbols: NDArray, bits_per_symbol: int) -> NDArray:
    """Unpack integer symbol indices to bit arrays."""
    symbols = np.asarray(symbols, dtype=int).ravel()
    bits = np.zeros(len(symbols) * bits_per_symbol, dtype=int)
    for i, sym in enumerate(symbols):
        for b in range(bits_per_symbol):
            bits[i * bits_per_symbol + (bits_per_symbol - 1 - b)] = (sym >> b) & 1
    return bits
