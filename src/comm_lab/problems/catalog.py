"""Problem registry — maps problem names to metadata and solver paths."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ProblemMeta:
    name: str
    description: str
    tags: list[str] = field(default_factory=list)
    default_config: str = ""
    solver_module: str = ""


_CATALOG: dict[str, ProblemMeta] = {
    "qpsk_awgn": ProblemMeta(
        name="qpsk_awgn",
        description="BER of BPSK/QPSK over AWGN channel with theoretical comparison",
        tags=["AWGN", "PSK", "BER"],
        default_config="src/comm_lab/problems/qpsk_awgn/default.yaml",
        solver_module="comm_lab.problems.qpsk_awgn.solve",
    ),
    "qpsk_rayleigh": ProblemMeta(
        name="qpsk_rayleigh",
        description="BER of QPSK over Rayleigh fading channel with coherent detection",
        tags=["Rayleigh", "PSK", "BER", "Fading"],
        default_config="src/comm_lab/problems/qpsk_rayleigh/default.yaml",
        solver_module="comm_lab.problems.qpsk_rayleigh.solve",
    ),
}


def get_problem(name: str) -> ProblemMeta:
    """Return problem metadata by name."""
    if name not in _CATALOG:
        available = ", ".join(_CATALOG.keys())
        msg = f"Unknown problem '{name}'. Available: {available}"
        raise KeyError(msg)
    return _CATALOG[name]


def list_problems() -> list[ProblemMeta]:
    """Return all registered problems."""
    return list(_CATALOG.values())
