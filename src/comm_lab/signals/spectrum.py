"""Spectral analysis utilities: PSD, periodogram, Welch."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch


def psd_welch(
    signal: NDArray,
    fs: float = 1.0,
    nperseg: int = 256,
) -> tuple[NDArray, NDArray]:
    """Estimate one-sided PSD using Welch's method.

    Returns
    -------
    (frequencies, PSD)
        Both arrays have length ``nperseg // 2 + 1``.
    """
    f, pxx = welch(signal, fs=fs, nperseg=nperseg)
    return f, pxx


def periodogram(signal: NDArray, fs: float = 1.0) -> tuple[NDArray, NDArray]:
    """Simple periodogram (squared magnitude of FFT, normalised).

    Returns
    -------
    (frequencies, power)
        Two-sided, shifted to centre DC.
    """
    n = len(signal)
    spectrum = np.fft.fftshift(np.fft.fft(signal))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    power = (np.abs(spectrum) ** 2) / (n * fs)
    return freqs, power
