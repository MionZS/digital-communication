# Digital Communications Lab

A **reproducible, research-grade working environment** for Digital Communications using Python + Jupyter notebooks.

[![CI](https://github.com/MionZS/digital-communication/actions/workflows/ci.yml/badge.svg)](https://github.com/MionZS/digital-communication/actions/workflows/ci.yml)

---

## Quick Start

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Set up the environment
uv python install 3.12
uv venv --python 3.12
uv pip install -e ".[dev]"

# 3. Launch Jupyter Lab
uv run jupyter lab

# 4. Open notebooks/02_awgn_ber_bpsk_qpsk.ipynb and run all cells
```

---

## Repository Layout

```
digital-communication/
├── pyproject.toml              # uv/pip project config + dependencies
├── src/comm_lab/               # Main Python package
│   ├── core/                   # seeds, config, registry, export, metrics
│   ├── signals/                # sampling, filters (RRC), spectrum
│   ├── modulation/             # PAM, PSK, QAM, OFDM, Gray mapping
│   ├── channel/                # AWGN, Rayleigh, Rician, multipath, CFO
│   ├── sync/                   # timing recovery, carrier correction
│   ├── coding/                 # Hamming block code, conv encoder
│   ├── problems/               # registered problem solvers + configs
│   │   ├── catalog.py
│   │   ├── qpsk_awgn/
│   │   └── qpsk_rayleigh/
│   ├── cli.py                  # Typer CLI (comm-lab command)
│   └── run.py                  # headless runner module
├── notebooks/                  # Jupyter notebooks (orchestration layer)
│   ├── 00_index.ipynb
│   ├── 01_sampling_aliasing.ipynb
│   ├── 02_awgn_ber_bpsk_qpsk.ipynb
│   ├── 03_rrc_pulse_shaping.ipynb
│   ├── 04_rayleigh_fading_ber.ipynb
│   └── 05_ofdm_intro.ipynb
├── tests/                      # pytest tests
│   ├── test_awgn_ebn0.py
│   ├── test_bpsk_ber_baseline.py
│   └── test_rrc_energy.py
├── runs/                       # gitignored — generated run snapshots
└── exports/                    # gitignored — figures, snapshots, assets
```

---

## CLI Usage

```bash
# List available notebooks and problems
comm-lab list

# Run a problem headlessly (produces snapshot in runs/)
comm-lab run qpsk_awgn --seed 42

# Run with a custom config override
comm-lab run qpsk_awgn --config my_config.yaml --seed 123

# Execute a notebook headlessly
comm-lab run-notebook notebooks/02_awgn_ber_bpsk_qpsk.ipynb

# Execute notebook via Marimo (experimental — requires comm-lab[marimo])
comm-lab run-notebook notebooks/02_awgn_ber_bpsk_qpsk.ipynb --engine marimo

# Open a notebook interactively in Marimo
comm-lab open-notebook notebooks/02_awgn_ber_bpsk_qpsk.ipynb --engine marimo

# Reproduce a previous run
comm-lab reproduce 20260303-1200__qpsk_awgn__seed42__abc123

# Interactive TUI flow
comm-lab tui
```

---

## Running Tests

```bash
uv run pytest
```

### Test Coverage

| Test file | What it validates |
|-----------|-------------------|
| `test_awgn_ebn0.py` | Eb/N0 ↔ noise power conversion |
| `test_bpsk_ber_baseline.py` | BPSK AWGN BER vs theory curve |
| `test_rrc_energy.py` | RRC filter energy, symmetry, ISI-free condition |

---

## Optional: Marimo Support

```bash
# Install Marimo extra
uv pip install -e ".[marimo]"

# Then use --engine marimo
comm-lab run-notebook notebooks/02_awgn_ber_bpsk_qpsk.ipynb --engine marimo
```

---

## Adding a New Problem

1. Create `src/comm_lab/problems/<my_problem>/`
2. Add `__init__.py`, `problem.md`, `default.yaml`, `solve.py`
3. Register in `src/comm_lab/problems/catalog.py`
4. Run: `comm-lab run my_problem`

See `src/comm_lab/problems/qpsk_awgn/` as a template.

---

## Environment Details

- **Python**: 3.12 (required)
- **Package manager**: [uv](https://github.com/astral-sh/uv)
- **Key dependencies**: numpy, scipy, matplotlib, jupyterlab, typer, nbclient, pyyaml, rich
- **Dev dependencies**: pytest, ruff, mypy