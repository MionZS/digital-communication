"""Solver: BER of QPSK over Rayleigh fading with coherent detection."""

from __future__ import annotations

from typing import Any

import numpy as np

from comm_lab.channel.rayleigh import coherent_detect_rayleigh, rayleigh_channel
from comm_lab.core.metrics import ber as compute_ber
from comm_lab.core.seeds import set_seed
from comm_lab.modulation.psk import psk_demodulate, psk_modulate


def solve(config: dict[str, Any]) -> dict[str, Any]:
    """Run QPSK Rayleigh fading BER simulation."""
    seed = config.get("seed", 42)
    n_bits = config.get("n_bits", 200_000)
    r = config.get("ebn0_db_range", {})
    ebn0_range = np.arange(r.get("start", 0), r.get("stop", 20) + 1, r.get("step", 2))
    M = config.get("modulation_order", 4)
    k = int(np.log2(M))

    ber_values = []
    for ebn0_db in ebn0_range:
        set_seed(seed)
        bits_tx = np.random.randint(0, 2, n_bits)
        pad = (-len(bits_tx)) % k
        bits_tx = np.concatenate([bits_tx, np.zeros(pad, dtype=int)])

        symbols = psk_modulate(bits_tx, M)
        received, h = rayleigh_channel(symbols, float(ebn0_db), k)
        equalized = coherent_detect_rayleigh(received, h)
        bits_rx = psk_demodulate(equalized, M)

        ber_values.append(compute_ber(bits_tx, bits_rx))

    return {
        "ebn0_db": ebn0_range.tolist(),
        "ber": {"qpsk_rayleigh": ber_values},
    }
