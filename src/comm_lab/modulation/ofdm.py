"""OFDM modulation (lite): IFFT/FFT chain with cyclic prefix."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def ofdm_modulate(symbols: NDArray, n_fft: int, cp_len: int) -> NDArray:
    """OFDM modulation via IFFT + cyclic prefix insertion.

    Parameters
    ----------
    symbols:
        Complex frequency-domain symbols; shape (n_ofdm_symbols, n_fft).
    n_fft:
        FFT size (number of sub-carriers).
    cp_len:
        Cyclic prefix length in samples.

    Returns
    -------
    NDArray[complex]
        Time-domain OFDM signal; shape (n_ofdm_symbols * (n_fft + cp_len),).
    """
    symbols = np.atleast_2d(symbols)
    time_domain = np.fft.ifft(symbols, n=n_fft, axis=1)
    cp = time_domain[:, -cp_len:]
    frames = np.concatenate([cp, time_domain], axis=1)
    return frames.ravel()


def ofdm_demodulate(signal: NDArray, n_fft: int, cp_len: int) -> NDArray:
    """OFDM demodulation: remove CP and apply FFT.

    Parameters
    ----------
    signal:
        Received time-domain signal; length must be a multiple of (n_fft + cp_len).
    n_fft:
        FFT size.
    cp_len:
        Cyclic prefix length.

    Returns
    -------
    NDArray[complex]
        Frequency-domain symbols; shape (n_ofdm_symbols, n_fft).
    """
    frame_len = n_fft + cp_len
    signal = np.asarray(signal)
    n_frames = len(signal) // frame_len
    signal = signal[: n_frames * frame_len].reshape(n_frames, frame_len)
    # Remove CP
    payload = signal[:, cp_len:]
    return np.fft.fft(payload, n=n_fft, axis=1)


def papr(signal: NDArray) -> float:
    """Compute Peak-to-Average Power Ratio (PAPR) in dB."""
    power = np.abs(signal) ** 2
    return float(10 * np.log10(np.max(power) / np.mean(power)))
