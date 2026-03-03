"""Tests: Eb/N0 ↔ noise power conversion."""

from __future__ import annotations

from comm_lab.core.metrics import ebn0_to_noise_power, snr_to_noise_power


class TestEbn0Conversion:
    """Validate Eb/N0 → noise variance conversions."""

    def test_ebn0_positive(self) -> None:
        """Noise variance must be positive for any valid Eb/N0."""
        sigma2 = ebn0_to_noise_power(ebn0_db=10.0, bits_per_symbol=1)
        assert sigma2 > 0

    def test_ebn0_zero_db(self) -> None:
        """At 0 dB Eb/N0 with BPSK (k=1) σ² = 0.5 (one real dimension)."""
        sigma2 = ebn0_to_noise_power(ebn0_db=0.0, bits_per_symbol=1)
        assert abs(sigma2 - 0.5) < 1e-10

    def test_ebn0_increases_with_decreasing_snr(self) -> None:
        """Lower Eb/N0 → higher noise."""
        low = ebn0_to_noise_power(ebn0_db=0.0, bits_per_symbol=2)
        high = ebn0_to_noise_power(ebn0_db=10.0, bits_per_symbol=2)
        assert low > high

    def test_higher_order_more_noise(self) -> None:
        """Higher k (bits/symbol) → less noise per bit at same Eb/N0."""
        bpsk = ebn0_to_noise_power(ebn0_db=5.0, bits_per_symbol=1)
        qpsk = ebn0_to_noise_power(ebn0_db=5.0, bits_per_symbol=2)
        assert bpsk > qpsk

    def test_snr_to_noise_power(self) -> None:
        """SNR = 10 dB → noise power = signal_power / 10."""
        sigma2 = snr_to_noise_power(snr_db=10.0, signal_power=1.0)
        assert abs(sigma2 - 0.1) < 1e-10

    def test_snr_zero_db(self) -> None:
        """0 dB SNR → noise power equals signal power."""
        sigma2 = snr_to_noise_power(snr_db=0.0, signal_power=2.0)
        assert abs(sigma2 - 2.0) < 1e-10
