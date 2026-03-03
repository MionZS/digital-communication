"""comm-lab CLI — Typer-based TUI runner for the Digital Communications lab."""

from __future__ import annotations

import importlib
from pathlib import Path

import typer
from rich import print as rprint
from rich.console import Console
from rich.table import Table

from comm_lab.core.config import load_config, merge_config
from comm_lab.core.export import export_snapshot, make_run_id
from comm_lab.problems.catalog import get_problem, list_problems

app = typer.Typer(
    name="comm-lab",
    help="Digital Communications lab runner.",
    add_completion=False,
)
console = Console()

# ---------------------------------------------------------------------------
# list command
# ---------------------------------------------------------------------------


@app.command("list")
def cmd_list() -> None:
    """List available notebooks and registered problems."""
    table = Table(title="Registered Problems", show_lines=True)
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Tags", style="green")

    for p in list_problems():
        table.add_row(p.name, p.description, ", ".join(p.tags))

    console.print(table)

    # List notebooks
    nb_dir = Path("notebooks")
    if nb_dir.exists():
        nbs = sorted(nb_dir.glob("*.ipynb"))
        if nbs:
            console.print("\n[bold]Available Notebooks:[/bold]")
            for nb in nbs:
                console.print(f"  [cyan]{nb.name}[/cyan]")


# ---------------------------------------------------------------------------
# run-notebook command
# ---------------------------------------------------------------------------


@app.command("run-notebook")
def cmd_run_notebook(
    notebook: Path = typer.Argument(..., help="Path to the .ipynb notebook."),
    engine: str = typer.Option("nbclient", "--engine", "-e", help="Execution engine: nbclient | marimo"),
    fallback: bool = typer.Option(True, "--fallback/--no-fallback", help="Fall back to nbclient if marimo fails."),
    output_dir: Path = typer.Option(Path("exports"), "--output-dir", "-o", help="Export base directory."),
    timeout: int = typer.Option(300, "--timeout", "-t", help="Cell execution timeout (seconds)."),
) -> None:
    """Execute a notebook headlessly and export artifacts."""
    if not notebook.exists():
        rprint(f"[red]Notebook not found:[/red] {notebook}")
        raise typer.Exit(code=1)

    if engine == "marimo":
        _run_with_marimo(notebook, output_dir, fallback, timeout)
    else:
        _run_with_nbclient(notebook, output_dir, timeout)


def _run_with_nbclient(notebook: Path, output_dir: Path, timeout: int) -> None:
    try:
        import nbformat  # noqa: PLC0415
        from nbclient import NotebookClient  # noqa: PLC0415
    except ImportError as exc:
        rprint("[red]nbclient/nbformat not installed. Run: pip install nbclient nbformat[/red]")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold]Executing notebook:[/bold] {notebook} (engine=nbclient)")

    nb = nbformat.read(notebook, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3")
    client.execute()

    # Write executed notebook to exports
    out_dir = output_dir / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / notebook.name
    nbformat.write(nb, out_path)

    console.print(f"[green]Done.[/green] Executed notebook saved to {out_path}")


def _run_with_marimo(notebook: Path, output_dir: Path, fallback: bool, timeout: int) -> None:
    try:
        import marimo  # noqa: F401, PLC0415
    except ImportError as exc:
        msg = (
            "[yellow]Marimo is not installed.[/yellow] "
            "Install it with: [bold]pip install comm-lab[marimo][/bold]"
        )
        rprint(msg)
        if fallback:
            rprint("[dim]Falling back to nbclient...[/dim]")
            _run_with_nbclient(notebook, output_dir, timeout)
        else:
            raise typer.Exit(code=1) from exc
        return

    rprint("[yellow]Marimo execution is experimental.[/yellow]")
    rprint(f"Opening {notebook} in Marimo...")
    import subprocess  # noqa: PLC0415
    result = subprocess.run(
        ["marimo", "run", str(notebook)],
        check=False,
    )
    if result.returncode != 0:
        rprint("[red]Marimo execution failed.[/red]")
        if fallback:
            rprint("[dim]Falling back to nbclient...[/dim]")
            _run_with_nbclient(notebook, output_dir, timeout)
        else:
            raise typer.Exit(code=result.returncode)


# ---------------------------------------------------------------------------
# open-notebook command
# ---------------------------------------------------------------------------


@app.command("open-notebook")
def cmd_open_notebook(
    notebook: Path = typer.Argument(..., help="Path to the .ipynb notebook."),
    engine: str = typer.Option("jupyter", "--engine", "-e", help="Open with: jupyter | marimo"),
) -> None:
    """Open a notebook interactively."""
    import subprocess  # noqa: PLC0415

    if not notebook.exists():
        rprint(f"[red]Notebook not found:[/red] {notebook}")
        raise typer.Exit(code=1)

    if engine == "marimo":
        try:
            import marimo  # noqa: F401, PLC0415
        except ImportError as exc:
            rprint(
                "[yellow]Marimo is not installed.[/yellow] "
                "Install with: [bold]pip install comm-lab[marimo][/bold]"
            )
            raise typer.Exit(code=1) from exc
        subprocess.run(["marimo", "edit", str(notebook)], check=False)
    else:
        subprocess.run(["jupyter", "lab", str(notebook)], check=False)


# ---------------------------------------------------------------------------
# run command (problem solver)
# ---------------------------------------------------------------------------


@app.command("run")
def cmd_run(
    problem: str = typer.Argument(..., help="Problem name (see 'comm-lab list')."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Override config YAML."),
    seed: int | None = typer.Option(None, "--seed", "-s", help="Random seed."),
    output_dir: Path = typer.Option(Path("runs"), "--output-dir", "-o", help="Run output directory."),
) -> None:
    """Run a registered problem and export a full snapshot."""
    try:
        meta = get_problem(problem)
    except KeyError as exc:
        rprint(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    config: dict = {}
    if meta.default_config and Path(meta.default_config).exists():
        config = load_config(meta.default_config)
    if config_path:
        config = merge_config(config, load_config(config_path))
    if seed is not None:
        config["seed"] = seed

    console.print(f"[bold]Running problem:[/bold] {problem}")
    solver_mod = importlib.import_module(meta.solver_module)
    results = solver_mod.solve(config)

    run_id = make_run_id(problem, config, config.get("seed"))
    snap_dir = export_snapshot(
        problem=problem,
        run_id=run_id,
        config=config,
        results=results,
        dest_root=output_dir,
    )
    console.print(f"[green]Done.[/green] Snapshot: {snap_dir}")


# ---------------------------------------------------------------------------
# reproduce command
# ---------------------------------------------------------------------------


@app.command("reproduce")
def cmd_reproduce(
    run_id: str = typer.Argument(..., help="Run ID to reproduce (from runs/ directory)."),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Directory containing run snapshots."),
) -> None:
    """Re-run a previous experiment using its saved config."""
    snap_dir = runs_dir / run_id
    config_path = snap_dir / "config_used.yaml"
    if not config_path.exists():
        rprint(f"[red]Cannot find config at {config_path}[/red]")
        raise typer.Exit(code=1)

    config = load_config(config_path)
    problem = config.get("problem")
    if not problem:
        rprint("[red]config_used.yaml missing 'problem' key.[/red]")
        raise typer.Exit(code=1)

    rprint(f"Reproducing run [cyan]{run_id}[/cyan] (problem={problem})")
    meta = get_problem(problem)
    solver_mod = importlib.import_module(meta.solver_module)
    results = solver_mod.solve(config)

    new_run_id = make_run_id(problem, config, config.get("seed"))
    snap_dir_new = export_snapshot(
        problem=problem,
        run_id=new_run_id,
        config=config,
        results=results,
        dest_root=runs_dir,
    )
    console.print(f"[green]Reproduced snapshot:[/green] {snap_dir_new}")


# ---------------------------------------------------------------------------
# tui command
# ---------------------------------------------------------------------------


@app.command("tui")
def cmd_tui() -> None:
    """Interactive TUI flow: select problem, config, seed, run."""
    console.print("[bold cyan]comm-lab interactive runner[/bold cyan]\n")

    problems = list_problems()
    for i, p in enumerate(problems):
        console.print(f"  [{i}] {p.name} — {p.description}")

    idx = typer.prompt("\nSelect problem number", type=int, default=0)
    if idx < 0 or idx >= len(problems):
        rprint("[red]Invalid selection.[/red]")
        raise typer.Exit(code=1)

    meta = problems[idx]
    seed = typer.prompt("Random seed", type=int, default=42)
    config_override = typer.prompt("Config YAML path (leave blank for defaults)", default="")
    out_dir = typer.prompt("Output directory", default="runs")

    config: dict = {}
    if meta.default_config and Path(meta.default_config).exists():
        config = load_config(meta.default_config)
    if config_override:
        config = merge_config(config, load_config(config_override))
    config["seed"] = seed

    console.print(f"\n[bold]Running:[/bold] {meta.name} (seed={seed})")
    solver_mod = importlib.import_module(meta.solver_module)
    results = solver_mod.solve(config)

    run_id = make_run_id(meta.name, config, seed)
    snap_dir = export_snapshot(
        problem=meta.name,
        run_id=run_id,
        config=config,
        results=results,
        dest_root=Path(out_dir),
    )
    console.print(f"[green]Done.[/green] Snapshot: {snap_dir}")


if __name__ == "__main__":
    app()
