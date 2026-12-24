"""Local CLI. All services bind to loopback."""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .client import DreamMem
from .seed import seed as populate

app = typer.Typer(
    no_args_is_help=True,
    help="Scoped Markdown memory for agents.",
    pretty_exceptions_show_locals=False,
)
skills = typer.Typer(no_args_is_help=True)
heartbeat = typer.Typer(no_args_is_help=True)
app.add_typer(skills, name="skills")
app.add_typer(heartbeat, name="heartbeat")
out = Console(markup=False, highlight=False)
Workspace = Annotated[Path, typer.Option("--workspace", "-w", help="Workspace root")]
DEFAULT = Path(".dream-mem")


def scoped(workspace, scope):
    client = DreamMem(workspace, bound_scope=scope)
    client.sync_workspace(scope)
    return client


@app.command()
def init(
    workspace: Workspace = DEFAULT,
    trained: bool = typer.Option(
        False, "--trained", help="Use the bundled MiniLM encoder in a new workspace."
    ),
):
    """Create files without overwriting human edits."""
    if trained:
        import os

        from .config import ProviderConfig, WorkspaceConfig
        from .providers.minilm import MiniLMProvider
        from .storage.db import Database, safe_path

        if os.getenv("DREAM_MEM_PROVIDER", "minilm") != "minilm":
            raise typer.BadParameter("Unset DREAM_MEM_PROVIDER before selecting MiniLM")
        try:
            MiniLMProvider().embed(["ready"])
        except RuntimeError as exc:
            raise typer.BadParameter(str(exc)) from exc
        db = Database(workspace)
        with db.lock:
            path = safe_path(db.root, "dream_mem.yaml")
            if path.exists():
                if WorkspaceConfig.load(path).provider.name != "minilm":
                    raise typer.BadParameter(
                        "Existing workspace. Set provider.name to minilm in dream_mem.yaml to change the encoder."
                    )
            else:
                from .storage.markdown_store import atomic_write

                atomic_write(path, WorkspaceConfig(provider=ProviderConfig(name="minilm")).dump())
    client = scoped(workspace, "main")
    out.print(f"Ready at {client.workspace}", style="green")


@app.command()
def seed(workspace: Workspace = DEFAULT):
    """Add fourteen days of synthetic developer activity."""
    out.print_json(data=populate(DreamMem(workspace)))


@app.command()
def ingest(
    text_or_file: str,
    workspace: Workspace = DEFAULT,
    scope: str = "main",
    tags: str = "",
    target: str = "daily",
):
    """Write a literal or ingest the nonempty lines of a UTF-8 text file."""
    client = scoped(workspace, scope)
    path = Path(text_or_file)
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if is_file:
        resolved = path.resolve()
        if resolved.is_relative_to(client.workspace):
            guard = client.store(scope).guard
            if resolved not in {guard.path(n) for n in guard.files()}:
                raise typer.BadParameter(
                    "Cannot import a workspace file outside the selected scope"
                )
        if path.is_symlink() or path.stat().st_nlink != 1:
            raise typer.BadParameter("Input files must not be links")
        lines = path.read_text("utf-8").splitlines()
    else:
        lines = [text_or_file]
    results = client.store(scope).append_many(
        [s for s in lines if s.strip()], target, [t.strip() for t in tags.split(",") if t.strip()]
    )
    out.print_json(data=results)


@app.command()
def search(
    query: str,
    workspace: Workspace = DEFAULT,
    scope: str = "main",
    alpha: float | None = None,
    decay_days: float | None = None,
    mmr: float | None = None,
    top_k: int | None = None,
    explain: bool = False,
):
    """Inspect ranked Markdown lines and their score components."""
    hits = scoped(workspace, scope).search(query, scope, top_k, alpha, mmr, decay_days)
    table = Table(title=f"Hybrid search · {scope}", expand=True)
    table.add_column("#", width=3)
    table.add_column("Source", ratio=2)
    table.add_column("Memory", ratio=4)
    if explain:
        table.add_column("Scores", ratio=3)
    for h in hits:
        row = [
            str(h.final_rank),
            f"{h.source_file} L{h.line_range[0]}–{h.line_range[1]}",
            h.content,
        ]
        if explain:
            row.append(
                "\n".join(
                    f"{k} {v:.5f}" for k, v in h.model_dump().items() if isinstance(v, float)
                )
            )
        table.add_row(*(Text(v) for v in row), end_section=True)
    out.print(table)


def show_diff(report):
    for patch in report.markdown_diffs.values():
        for line in patch.splitlines():
            color = (
                "green"
                if line.startswith("+")
                else "red"
                if line.startswith("-")
                else "cyan"
                if line.startswith("@")
                else None
            )
            out.print(line, style=color)


@app.command()
def dream(
    workspace: Workspace = DEFAULT,
    scope: str = "main",
    dry_run: bool = False,
    lookback_days: int | None = None,
):
    """Run Light, Deep and REM once, optionally as a preview."""
    report = DreamMem(workspace, bound_scope=scope).dream(scope, dry_run, lookback_days)
    out.print("Preview" if dry_run else report.run_id, style="bold magenta")
    out.print("Light", report.light_stats.counts)
    out.print("Deep", len(report.pruned_items), "pruned")
    for item in report.deep_stats.get("needs_review", []):
        out.print("Review", item["reason"], item["new"], style="yellow")
    out.print("REM", report.rem_stats)
    show_diff(report)


@app.command()
def daemon(
    workspace: Workspace = DEFAULT,
    scope: str = "main",
    hour: int = typer.Option(2, min=0, max=23),
):
    """Run daily at the selected local hour, including after short system sleeps."""
    while True:
        current = datetime.now()
        wake = current.replace(hour=hour, minute=0, second=0, microsecond=0)
        if wake <= current:
            wake += timedelta(days=1)
        while datetime.now() < wake:
            time.sleep(min(60, max(0, (wake - datetime.now()).total_seconds())))
        dream(workspace, scope)


@app.command()
def diff(workspace: Workspace = DEFAULT, scope: str = "main"):
    """Print the latest committed dream diff."""
    reports = scoped(workspace, scope).history(scope, 1)
    if reports:
        show_diff(reports[0])
    else:
        out.print("No committed dream runs.")


@app.command("compact")
@app.command("flush")
def flush(
    session: Annotated[str, typer.Option()],
    workspace: Workspace = DEFAULT,
    scope: str = "main",
    force: bool = False,
):
    """Silently flush facts before compacting a branch."""
    out.print_json(data=scoped(workspace, scope).compact(session, scope, force))


@app.command()
def tree(
    session: Annotated[str, typer.Option()],
    workspace: Workspace = DEFAULT,
    scope: str = "main",
    rewind: str | None = None,
):
    """Show a session tree, optionally moving the active branch to an earlier node."""
    branch = scoped(workspace, scope).session(session, scope)
    if rewind:
        branch.rewind(rewind)
    active = {n.id for n in branch.lineage()}
    for node in branch.nodes().values():
        out.print(
            "*" if node.id in active else " ",
            node.id,
            "←",
            node.parent_id or "root",
            node.role,
            node.content[:80],
        )


@skills.command("list")
def list_skills(workspace: Workspace = DEFAULT):
    out.print_json(data=scoped(workspace, "main").skill_list())


@skills.command()
def view(name: str, workspace: Workspace = DEFAULT):
    out.print(scoped(workspace, "main").skill_view(name))


@skills.command()
def distill(
    session: Annotated[str, typer.Option()],
    workspace: Workspace = DEFAULT,
    min_tool_calls: int | None = None,
):
    out.print_json(data=scoped(workspace, "main").skill_distill_trace(session, min_tool_calls))


@heartbeat.command()
def check(
    events_file: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    workspace: Workspace = DEFAULT,
):
    out.print_json(
        data=scoped(workspace, "main").heartbeat_check(json.loads(events_file.read_text("utf-8")))
    )


@heartbeat.command()
def watch(
    inbox: Annotated[Path, typer.Option()], workspace: Workspace = DEFAULT, interval: float = 30
):
    from .heartbeat import poll_inbox

    poll_inbox(scoped(workspace, "main"), inbox, interval)


@app.command()
def mcp(
    workspace: Workspace = DEFAULT,
    transport: str = "stdio",
    port: int = 8765,
    scope: str = "main",
):
    """Start a scope-pinned MCP endpoint over stdio, streamable HTTP, or SSE."""
    if transport not in ("stdio", "http", "streamable-http", "sse"):
        raise typer.BadParameter("Choose stdio, http or sse")
    from .mcp_server import serve

    serve(scoped(workspace, scope), transport, port)


def launch(client, port, cdn):
    import uvicorn

    from .server.app import create_app

    out.print(f"Dream Observatory  http://127.0.0.1:{port}", style="bold cyan")
    uvicorn.run(create_app(client=client, cdn=cdn), host="127.0.0.1", port=port)


@app.command()
def serve(
    workspace: Workspace = DEFAULT, port: int = 8080, scope: str | None = None, cdn: bool = False
):
    """Start the owner dashboard, or a pinned agent API with --scope."""
    launch(DreamMem(workspace, bound_scope=scope), port, cdn)


@app.command()
def demo(workspace: Workspace = DEFAULT, port: int = 8080, seed: bool = False, cdn: bool = False):
    """Start the local dashboard and optionally populate demo data."""
    client = DreamMem(workspace)
    if seed:
        populate(client)
    launch(client, port, cdn)


@app.command()
def connect(
    host: str,
    workspace: Workspace = DEFAULT,
    scope: str = "main",
    home: Path | None = None,
    agent: str = "main",
    channel_key: str | None = None,
    mode: str = "skills",
    replace: bool = False,
):
    """Install pi, opencode, hermes, openclaw or tinyagent in a trusted single-scope profile."""
    from .adapters.install import manage

    try:
        result = manage(
            host,
            home,
            workspace=workspace,
            scope=scope,
            agent=agent,
            channel_key=channel_key,
            mode=mode,
            replace=replace,
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    out.print_json(data=result)


@app.command()
def disconnect(host: str, home: Path | None = None):
    """Restore the original profile if no installed file has been changed."""
    from .adapters.install import manage

    try:
        out.print_json(data=manage(host, home, remove=True))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


if __name__ == "__main__":
    app()
