"""Tests: BPSK AWGN BER baseline sanity check."""

from __future__ import annotations

import numpy as np
import pytest

from comm_lab.channel.awgn import awgn_ebn0
from comm_lab.core.metrics import ber as compute_ber
from comm_lab.core.metrics import bpsk_ber_awgn
from comm_lab.core.seeds import set_seed
from comm_lab.modulation.psk import psk_demodulate, psk_modulate


def simulate_bpsk_ber(ebn0_db: float, n_bits: int = 200_000, seed: int = 42) -> float:
    """Run a single BPSK AWGN BER simulation point."""
    set_seed(seed)
    bits_tx = np.random.randint(0, 2, n_bits)
    symbols = psk_modulate(bits_tx, M=2)
    received = awgn_ebn0(symbols, ebn0_db, bits_per_symbol=1)
    bits_rx = psk_demodulate(received, M=2)
    return compute_ber(bits_tx, bits_rx)


class TestBpskBerBaseline:
    """Validate that simulated BPSK BER matches the theoretical Q-function bound."""

    @pytest.mark.parametrize("ebn0_db", [0.0, 4.0, 8.0])
    def test_ber_close_to_theory(self, ebn0_db: float) -> None:
        """Simulated BER must be within 30% of the theoretical BER."""
        sim = simulate_bpsk_ber(ebn0_db)
        theory = float(bpsk_ber_awgn(np.array([ebn0_db]))[0])

        # Skip comparison when BER is very small (statistical noise dominates)
        if theory < 1e-5:
            pytest.skip("BER too small for reliable comparison.")

        rel_err = abs(sim - theory) / max(theory, 1e-10)
        assert rel_err < 0.30, (
            f"BPSK BER at {ebn0_db} dB: simulated={sim:.4e}, theory={theory:.4e}, "
            f"rel_err={rel_err:.2%}"
        )

    def test_ber_decreases_with_snr(self) -> None:
        """BER must decrease monotonically as Eb/N0 increases."""
        ber_0 = simulate_bpsk_ber(0.0)
        ber_4 = simulate_bpsk_ber(4.0)
        ber_8 = simulate_bpsk_ber(8.0)
        assert ber_0 > ber_4 > ber_8

    def test_ber_at_high_snr_small(self) -> None:
        """At 10 dB Eb/N0 BPSK BER must be below 1%."""
        ber = simulate_bpsk_ber(10.0, n_bits=300_000)
        assert ber < 0.01

    def test_theory_curve_shape(self) -> None:
        """Theoretical BER must be strictly decreasing."""
        ebn0_range = np.arange(0, 12, 1.0)
        ber_theory = bpsk_ber_awgn(ebn0_range)
        diffs = np.diff(ber_theory)
        assert np.all(diffs < 0), "Theoretical BER curve is not strictly decreasing."
