"""Figure and problem-snapshot exporter."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import yaml

from comm_lab.core.registry import snapshot_registry

# ---------------------------------------------------------------------------
# Figure export
# ---------------------------------------------------------------------------

def export_figure(
    fig: plt.Figure,
    problem: str,
    plot_name: str,
    run_id: str,
    dest_dir: str | Path = "exports/figures",
    formats: tuple[str, ...] = ("svg", "png"),
    metadata: dict[str, Any] | None = None,
) -> list[Path]:
    """Save *fig* in one or more formats with a consistent naming scheme.

    Returns
    -------
    list[Path]
        Paths of all exported files (figures + metadata sidecar).
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    stem = f"fig__{problem}__{plot_name}__{run_id}"
    paths: list[Path] = []

    for fmt in formats:
        out = dest / f"{stem}.{fmt}"
        fig.savefig(out, bbox_inches="tight", dpi=150)
        paths.append(out)

    # Metadata sidecar
    meta = {
        "problem": problem,
        "plot_name": plot_name,
        "run_id": run_id,
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "formats": list(formats),
        **(metadata or {}),
    }
    meta_path = dest / f"{stem}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    paths.append(meta_path)

    return paths


# ---------------------------------------------------------------------------
# Problem snapshot
# ---------------------------------------------------------------------------

def export_snapshot(
    problem: str,
    run_id: str,
    config: dict[str, Any],
    results: dict[str, Any],
    figure_paths: list[Path] | None = None,
    dest_root: str | Path = "exports/snapshots",
) -> Path:
    """Write a complete run snapshot to ``dest_root/<run_id>/``.

    The snapshot contains:
    - ``problem.md``
    - ``config_used.yaml``
    - ``results.json``
    - ``figures/`` (copied from *figure_paths*)
    - ``code_snapshot/`` (exported registry sources)

    Returns
    -------
    Path
        Path of the snapshot directory.
    """
    snap_dir = Path(dest_root) / run_id
    snap_dir.mkdir(parents=True, exist_ok=True)

    # problem.md
    (snap_dir / "problem.md").write_text(
        f"# {problem}\n\n"
        f"**Run ID:** `{run_id}`  \n"
        f"**Generated:** {datetime.now(tz=UTC).isoformat()}\n\n"
        "## Configuration\n\n"
        f"See `config_used.yaml`.\n\n"
        "## Results\n\n"
        "See `results.json`.\n"
    )

    # config_used.yaml
    with (snap_dir / "config_used.yaml").open("w") as fh:
        yaml.dump(config, fh, default_flow_style=False)

    # results.json — convert numpy arrays to lists for serialisation
    def _jsonify(obj: Any) -> Any:
        try:
            import numpy as np  # noqa: PLC0415

            if isinstance(obj, np.ndarray):
                return obj.tolist()
        except ImportError:
            pass
        if isinstance(obj, dict):
            return {k: _jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonify(v) for v in obj]
        return obj

    (snap_dir / "results.json").write_text(json.dumps(_jsonify(results), indent=2))

    # figures/
    if figure_paths:
        fig_dir = snap_dir / "figures"
        fig_dir.mkdir(exist_ok=True)
        for fp in figure_paths:
            fp_path = Path(fp)
            if fp_path.exists():
                shutil.copy2(fp_path, fig_dir / fp_path.name)

    # code_snapshot/
    code_dir = snap_dir / "code_snapshot"
    code_dir.mkdir(exist_ok=True)
    for key, source in snapshot_registry().items():
        (code_dir / f"{key}.py").write_text(source)

    return snap_dir


# ---------------------------------------------------------------------------
# Run-ID generation
# ---------------------------------------------------------------------------

def make_run_id(problem: str, config: dict[str, Any], seed: int | None = None) -> str:
    """Generate a human-readable, reproducible run ID."""
    now = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M")
    seed_part = f"seed{seed}" if seed is not None else "noseed"
    config_hash = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:6]
    return f"{now}__{problem}__{seed_part}__{config_hash}"
