"""Additive White Gaussian Noise (AWGN) channel."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from comm_lab.core.registry import exportable


@exportable("awgn_channel")
def awgn(signal: NDArray, snr_db: float) -> NDArray:
    """Add complex AWGN to *signal* at the specified SNR.

    The noise power is calculated relative to the *actual* signal power.

    Parameters
    ----------
    signal:
        Transmitted symbol array (real or complex).
    snr_db:
        Signal-to-noise ratio per symbol in dB.

    Returns
    -------
    NDArray
        Noisy signal (same dtype structure — complex if input is complex).
    """
    signal = np.asarray(signal)
    sig_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = sig_power / snr_linear

    if np.iscomplexobj(signal):
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)
        )
    else:
        noise = np.sqrt(noise_power) * np.random.randn(*signal.shape)

    return signal + noise


def awgn_ebn0(signal: NDArray, ebn0_db: float, bits_per_symbol: int) -> NDArray:
    """Add complex AWGN at a specified Eb/N0.

    Parameters
    ----------
    signal:
        Complex baseband symbol array (unit energy assumed).
    ebn0_db:
        Eb/N0 in dB.
    bits_per_symbol:
        k = log2(M).

    Returns
    -------
    NDArray[complex]
        Noisy symbol array.
    """
    # σ² per real dimension: N0/2 = Es/(2*k*Eb/N0) = 1/(2*k*ebn0_lin) if Es=1
    ebn0_lin = 10 ** (ebn0_db / 10.0)
    sigma2 = 1.0 / (2.0 * bits_per_symbol * ebn0_lin)

    signal = np.asarray(signal, dtype=complex)
    noise = np.sqrt(sigma2) * (
        np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)
    )
    return signal + noise
