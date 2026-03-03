"""Solver: BER of BPSK/QPSK over AWGN."""

from __future__ import annotations

from typing import Any

import numpy as np

from comm_lab.channel.awgn import awgn_ebn0
from comm_lab.core.metrics import ber as compute_ber
from comm_lab.core.metrics import bpsk_ber_awgn
from comm_lab.core.seeds import set_seed
from comm_lab.modulation.psk import psk_demodulate, psk_modulate


def solve(config: dict[str, Any]) -> dict[str, Any]:
    """Run the BPSK/QPSK AWGN BER simulation.

    Parameters
    ----------
    config:
        Loaded configuration dictionary.

    Returns
    -------
    dict
        Results: BER arrays per modulation order, Eb/N0 array, theory curve.
    """
    seed = config.get("seed", 42)
    n_bits = config.get("n_bits", 100_000)
    r = config.get("ebn0_db_range", {})
    ebn0_range = np.arange(r.get("start", 0), r.get("stop", 12) + 1, r.get("step", 1))
    modulations = [m["order"] for m in config.get("modulations", [{"order": 2}, {"order": 4}])]

    results: dict[str, Any] = {"ebn0_db": ebn0_range.tolist(), "ber": {}}

    for M in modulations:
        k = int(np.log2(M))
        ber_values = []
        for ebn0_db in ebn0_range:
            set_seed(seed)
            bits_tx = np.random.randint(0, 2, n_bits)
            # Pad to multiple of k
            pad = (-len(bits_tx)) % k
            bits_tx = np.concatenate([bits_tx, np.zeros(pad, dtype=int)])

            symbols = psk_modulate(bits_tx, M)
            received = awgn_ebn0(symbols, float(ebn0_db), k)
            bits_rx = psk_demodulate(received, M)

            ber_val = compute_ber(bits_tx, bits_rx)
            ber_values.append(ber_val)

        results["ber"][f"psk{M}"] = ber_values

    # Theoretical BPSK/QPSK curve (same expression)
    theory = bpsk_ber_awgn(ebn0_range).tolist()
    results["theory_bpsk_qpsk"] = theory

    return results
