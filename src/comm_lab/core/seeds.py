"""Deterministic random-seed management."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set global random seeds for reproducibility.

    Parameters
    ----------
    seed:
        Integer seed value.  Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
