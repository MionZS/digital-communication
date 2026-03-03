"""Basic block codes: Hamming (7,4)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Hamming (7,4) generator matrix (systematic form)
_G = np.array([
    [1, 0, 0, 0, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 1],
    [0, 0, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
], dtype=int)

# Parity-check matrix
_H = np.array([
    [1, 1, 0, 1, 1, 0, 0],
    [1, 0, 1, 1, 0, 1, 0],
    [0, 1, 1, 1, 0, 0, 1],
], dtype=int)


def hamming_encode(bits: NDArray) -> NDArray:
    """Encode *bits* using Hamming (7,4) code.

    Parameters
    ----------
    bits:
        Bit array; length must be divisible by 4.

    Returns
    -------
    NDArray[int]
        Encoded codewords; length = 7 * (len(bits) // 4).
    """
    bits = np.asarray(bits, dtype=int).ravel()
    n_blocks = len(bits) // 4
    bits = bits[: n_blocks * 4].reshape(n_blocks, 4)
    return (bits @ _G % 2).ravel()


def hamming_decode(codewords: NDArray) -> NDArray:
    """Decode Hamming (7,4) codewords (single-bit error correction).

    Parameters
    ----------
    codewords:
        Received bit array; length must be divisible by 7.

    Returns
    -------
    NDArray[int]
        Decoded data bits; length = 4 * (len(codewords) // 7).
    """
    codewords = np.asarray(codewords, dtype=int).ravel()
    n_blocks = len(codewords) // 7
    codewords = codewords[: n_blocks * 7].reshape(n_blocks, 7)
    decoded = np.zeros((n_blocks, 4), dtype=int)
    for i, cw in enumerate(codewords):
        syndrome = cw @ _H.T % 2
        # Convert syndrome (binary vector) to error position index
        err_pos = int(syndrome.dot(1 << np.arange(len(syndrome)))) - 1
        corrected = cw.copy()
        if 0 <= err_pos < 7:
            corrected[err_pos] ^= 1
        decoded[i] = corrected[:4]
    return decoded.ravel()
