"""CLI runner: python -m comm_lab.run --problem <name> [--config <yaml>] [--seed <int>]."""

from __future__ import annotations

import importlib
from pathlib import Path

from comm_lab.core.config import load_config, merge_config
from comm_lab.core.export import export_snapshot, make_run_id
from comm_lab.problems.catalog import get_problem


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run a comm_lab problem headlessly and export a snapshot."
    )
    parser.add_argument("--problem", required=True, help="Problem name (see catalog).")
    parser.add_argument("--config", default=None, help="Path to override config YAML.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument("--output-dir", default="runs", help="Base directory for run outputs.")
    args = parser.parse_args(argv)

    meta = get_problem(args.problem)

    # Load default config then override
    config: dict = {}
    if meta.default_config and Path(meta.default_config).exists():
        config = load_config(meta.default_config)
    if args.config:
        config = merge_config(config, load_config(args.config))
    if args.seed is not None:
        config["seed"] = args.seed

    # Run solver
    solver_mod = importlib.import_module(meta.solver_module)
    results = solver_mod.solve(config)

    # Build run ID and export snapshot
    seed = config.get("seed")
    run_id = make_run_id(args.problem, config, seed)
    snap_dir = export_snapshot(
        problem=args.problem,
        run_id=run_id,
        config=config,
        results=results,
        dest_root=Path(args.output_dir),
    )
    print(f"Run complete. Snapshot: {snap_dir}")


if __name__ == "__main__":
    main()
