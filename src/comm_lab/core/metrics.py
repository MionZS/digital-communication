"""Performance metrics: BER, SER, EVM, SNR, Eb/N0 conversions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# ---------------------------------------------------------------------------
# Eb/N0 ↔ noise-power conversions
# ---------------------------------------------------------------------------

def ebn0_to_noise_power(ebn0_db: float, bits_per_symbol: int, symbol_rate: float = 1.0) -> float:
    """Convert Eb/N0 (dB) to noise variance σ² for complex AWGN.

    The noise variance is per real dimension (N0/2), so the complex noise
    variance is N0 = Eb / (Eb/N0).

    Parameters
    ----------
    ebn0_db:
        Eb/N0 in decibels.
    bits_per_symbol:
        Number of bits per transmitted symbol (k = log2(M)).
    symbol_rate:
        Normalised symbol rate (default 1 — unit-energy symbols assumed).

    Returns
    -------
    float
        Two-sided noise variance σ² (per complex sample).
    """
    ebn0_linear = 10 ** (ebn0_db / 10.0)
    # With unit-energy symbols, Es = bits_per_symbol * Eb
    # σ² = Es / (2 * bits_per_symbol * Eb/N0) = 1 / (2 * Eb/N0)  when Es=k*Eb
    # σ² = 1 / (2 * k * Eb/N0) per real dimension (derived from Es = k*Eb, N0 = Es/Eb/N0)
    # Note: symbol_rate factor allows scaling when fs ≠ symbol rate
    sigma2 = symbol_rate / (2.0 * bits_per_symbol * ebn0_linear)
    return float(sigma2)


def snr_to_noise_power(snr_db: float, signal_power: float = 1.0) -> float:
    """Convert SNR (dB) to noise variance.

    Parameters
    ----------
    snr_db:
        Signal-to-noise ratio in dB.
    signal_power:
        Signal power (default 1.0).

    Returns
    -------
    float
        Noise variance (per complex sample).
    """
    snr_linear = 10 ** (snr_db / 10.0)
    return float(signal_power / snr_linear)


# ---------------------------------------------------------------------------
# BER / SER
# ---------------------------------------------------------------------------

def ber(bits_tx: ArrayLike, bits_rx: ArrayLike) -> float:
    """Compute empirical Bit Error Rate."""
    tx = np.asarray(bits_tx).ravel()
    rx = np.asarray(bits_rx).ravel()
    if len(tx) == 0:
        return 0.0
    return float(np.sum(tx != rx) / len(tx))


def ser(symbols_tx: ArrayLike, symbols_rx: ArrayLike) -> float:
    """Compute empirical Symbol Error Rate."""
    tx = np.asarray(symbols_tx).ravel()
    rx = np.asarray(symbols_rx).ravel()
    if len(tx) == 0:
        return 0.0
    return float(np.sum(tx != rx) / len(tx))


# ---------------------------------------------------------------------------
# Theoretical BER curves
# ---------------------------------------------------------------------------

def bpsk_ber_awgn(ebn0_db: NDArray | ArrayLike) -> NDArray:
    """Theoretical BER for BPSK over AWGN: P_b = Q(√(2 Eb/N0))."""
    from scipy.special import erfc  # noqa: PLC0415

    ebn0 = np.asarray(ebn0_db, dtype=float)
    ebn0_lin = 10 ** (ebn0 / 10.0)
    return 0.5 * erfc(np.sqrt(ebn0_lin))


def qpsk_ber_awgn(ebn0_db: NDArray | ArrayLike) -> NDArray:
    """Theoretical BER for QPSK over AWGN (same as BPSK with Gray coding)."""
    return bpsk_ber_awgn(ebn0_db)


# ---------------------------------------------------------------------------
# EVM
# ---------------------------------------------------------------------------

def evm_rms(reference: ArrayLike, received: ArrayLike) -> float:
    """RMS Error Vector Magnitude (dimensionless, normalised to reference power).

    Returns
    -------
    float
        EVM_rms as a fraction (multiply by 100 for %).
    """
    ref = np.asarray(reference, dtype=complex).ravel()
    rx = np.asarray(received, dtype=complex).ravel()
    error_power = np.mean(np.abs(rx - ref) ** 2)
    ref_power = np.mean(np.abs(ref) ** 2)
    if ref_power == 0:
        return float("inf")
    return float(np.sqrt(error_power / ref_power))
