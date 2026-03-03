"""Rayleigh fading channel model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from comm_lab.channel.awgn import awgn_ebn0


def rayleigh_fading(n_samples: int) -> NDArray:
    """Generate complex Rayleigh fading coefficients (Clarke's model — i.i.d. flat fading).

    Parameters
    ----------
    n_samples:
        Number of complex fading coefficients to generate.

    Returns
    -------
    NDArray[complex]
        Fading envelope; each coefficient is CN(0,1).
    """
    h = (np.random.randn(n_samples) + 1j * np.random.randn(n_samples)) / np.sqrt(2)
    return h


def rayleigh_channel(signal: NDArray, ebn0_db: float, bits_per_symbol: int) -> tuple[NDArray, NDArray]:
    """Apply flat Rayleigh fading + AWGN to *signal*.

    Parameters
    ----------
    signal:
        Complex transmitted symbol array (unit energy assumed).
    ebn0_db:
        Eb/N0 in dB.
    bits_per_symbol:
        k = log2(M).

    Returns
    -------
    (received, h)
        Noisy received signal and fading coefficients.
    """
    signal = np.asarray(signal, dtype=complex)
    h = rayleigh_fading(len(signal))
    faded = h * signal
    received = awgn_ebn0(faded, ebn0_db, bits_per_symbol)
    return received, h


def coherent_detect_rayleigh(received: NDArray, h: NDArray) -> NDArray:
    """Coherent detection: divide by channel estimate h.

    Assumes perfect channel knowledge.
    """
    return received / h
