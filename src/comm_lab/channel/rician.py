"""Rician fading channel model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from comm_lab.channel.awgn import awgn_ebn0


def rician_fading(n_samples: int, K_db: float = 0.0) -> NDArray:
    """Generate complex Rician fading coefficients.

    Parameters
    ----------
    n_samples:
        Number of samples.
    K_db:
        Rician K-factor in dB.  K=0 dB → Rayleigh; K→∞ → AWGN.

    Returns
    -------
    NDArray[complex]
        Complex fading envelope, normalised to unit average power.
    """
    K = 10 ** (K_db / 10.0)
    # LoS component magnitude
    nu = np.sqrt(K / (K + 1))
    sigma = np.sqrt(1.0 / (2.0 * (K + 1)))
    los = nu * np.ones(n_samples)  # LoS along real axis
    scatter = sigma * (np.random.randn(n_samples) + 1j * np.random.randn(n_samples))
    return los + scatter


def rician_channel(
    signal: NDArray,
    ebn0_db: float,
    bits_per_symbol: int,
    K_db: float = 0.0,
) -> tuple[NDArray, NDArray]:
    """Apply flat Rician fading + AWGN to *signal*."""
    signal = np.asarray(signal, dtype=complex)
    h = rician_fading(len(signal), K_db)
    faded = h * signal
    received = awgn_ebn0(faded, ebn0_db, bits_per_symbol)
    return received, h
