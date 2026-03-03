"""Tests: RRC filter energy / normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from comm_lab.signals.filters import apply_filter, rrc_filter


class TestRrcFilter:
    """Validate RRC filter properties."""

    @pytest.mark.parametrize("sps,beta,span", [
        (4, 0.35, 8),
        (8, 0.5, 10),
        (4, 0.1, 12),
    ])
    def test_unit_energy(self, sps: int, beta: float, span: int) -> None:
        """RRC filter must have unit energy (squared-sum ≈ 1)."""
        h = rrc_filter(sps, beta, span)
        energy = float(np.sum(h**2))
        assert abs(energy - 1.0) < 1e-6, f"RRC energy={energy}, expected 1.0"

    def test_length(self) -> None:
        """Filter length must be span * sps + 1."""
        h = rrc_filter(sps=4, beta=0.35, span=8)
        assert len(h) == 8 * 4 + 1

    def test_symmetry(self) -> None:
        """RRC filter must be symmetric (linear phase FIR)."""
        h = rrc_filter(sps=4, beta=0.35, span=8)
        assert np.allclose(h, h[::-1], atol=1e-8), "RRC filter is not symmetric."

    def test_apply_filter_length(self) -> None:
        """apply_filter must return output of same length as input."""
        signal = np.random.randn(100)
        h = rrc_filter(sps=4, beta=0.35, span=8)
        out = apply_filter(signal, h)
        assert len(out) == len(signal)

    def test_matched_filter_isi_free(self) -> None:
        """Cascaded RRC (TX + RX) should approximate ISI-free Nyquist condition.

        At sampling instants, the combined RC response should peak at t=0
        and be near-zero at t=±T, ±2T, ... (for β>0 this holds in theory).
        """
        sps = 8
        beta = 0.35
        span = 16
        h = rrc_filter(sps, beta, span)
        rc = np.convolve(h, h)  # RRC * RRC = RC (matched filter)

        # Find the peak
        peak_idx = np.argmax(np.abs(rc))

        # Check ISI at symbol multiples: should be small relative to peak (both sides)
        peak_val = rc[peak_idx]
        for k in range(1, 4):
            for offset in [peak_idx + k * sps, peak_idx - k * sps]:
                isi_val = abs(rc[offset])
                assert isi_val / abs(peak_val) < 0.05, (
                    f"ISI at t={k}T (idx={offset}) too large: {isi_val / abs(peak_val):.4f}"
                )
