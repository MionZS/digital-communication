"""Basic convolutional code (stub for v1)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def conv_encode(bits: NDArray, constraint: int = 3, generators: tuple[int, ...] = (0b111, 0b101)) -> NDArray:
    """Rate-1/2 convolutional encoder.

    Parameters
    ----------
    bits:
        Input bit array.
    constraint:
        Constraint length K (shift register length).
    generators:
        Generator polynomials as integers.

    Returns
    -------
    NDArray[int]
        Encoded bits; length = 2 * (len(bits) + constraint - 1).
    """
    bits = np.asarray(bits, dtype=int).ravel()
    # Flush the shift register
    bits_padded = np.concatenate([bits, np.zeros(constraint - 1, dtype=int)])
    output = []
    register = np.zeros(constraint, dtype=int)
    for bit in bits_padded:
        register = np.roll(register, 1)
        register[0] = bit
        for gen in generators:
            mask = [(gen >> i) & 1 for i in range(constraint)]
            output.append(int(np.sum(register * mask) % 2))
    return np.array(output, dtype=int)
