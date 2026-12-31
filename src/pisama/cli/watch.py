"""pisama watch -- observe a running agent process for failures."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import click
from rich.console import Console

from pisama.cli.main import main

console = Console(stderr=True)


@main.command()
@click.argument("command", nargs=-1, required=True)
@click.option(
    "--min-severity",
    default=0,
    type=int,
    help="Only show issues at or above this severity (0-100).",
)
def watch(command: tuple[str, ...], min_severity: int) -> None:
    """Run a Python program and check its model calls when it ends.

    Records calls that the program makes with the synchronous anthropic and
    openai clients, and the tools the model asks for in them. Async clients
    are not recorded, nor are tool calls in a streamed reply. Nothing leaves
    this machine.

    Needs pisama[auto] in the environment that runs the program. If nothing
    was recorded, the summary says so.

    Usage:

      pisama watch python my_agent.py

      pisama watch -- python -m my_module --flag
    """
    import asyncio

    from pisama_core.traces import Trace

    from pisama._analyze import async_analyze
    from pisama.collector.local_collector import LocalCollector
    from pisama.output.terminal import WatchDisplay

    # Set up display
    display = WatchDisplay(min_severity=min_severity)

    def on_span(span: object) -> None:
        """Called for each span received by the collector."""
        display.add_span(
            span_name=getattr(span, "name", "?"),
            kind=str(getattr(span, "kind", "?")),
            status=str(getattr(span, "status", "?")),
            trace_id=getattr(span, "trace_id", "") or "",
        )

    def on_trace(trace: object) -> None:
        """Called when a trace gets a new span."""
        display.set_trace_count(len(collector.get_traces()))

    # Start local collector
    collector = LocalCollector(
        on_span=on_span,
        on_trace_complete=on_trace,
    )
    port = collector.start()

    console.print(f"[bold blue]Pisama Watch[/bold blue] collector listening on localhost:{port}")

    # Build subprocess environment
    env = os.environ.copy()
    env["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{port}"
    env["OTEL_EXPORTER_OTLP_PROTOCOL"] = "http/json"

    # Python imports sitecustomize.py from this folder when the program starts
    watch_site = str(Path(__file__).parent.parent / "collector" / "watch_site")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [watch_site, env.get("PYTHONPATH")]))
    env["PISAMA_WATCH_ENDPOINT"] = f"http://127.0.0.1:{port}/v1/traces"

    console.print(f"[dim]Running: {' '.join(command)}[/dim]")
    console.print()

    # Start live display
    display.start()

    # Launch user command
    try:
        proc = subprocess.Popen(
            list(command),
            env=env,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        proc.wait()
    except FileNotFoundError:
        display.stop()
        console.print(f"[red]Error:[/red] Command not found: {command[0]}")
        collector.stop()
        sys.exit(1)
    except KeyboardInterrupt:
        display.stop()
        console.print("\n[yellow]Interrupted[/yellow]")
        proc.terminate()
        proc.wait(timeout=5)
    finally:
        display.stop()

    # Run detection on all collected traces
    collector.stop()
    # Each call arrives as a trace of its own. One run is one trace, or a tool
    # called again and again would look like many single calls.
    spans = [span for trace in collector.get_traces() for span in trace.spans]
    spans.sort(key=lambda span: span.start_time)
    traces = [Trace(trace_id=spans[0].trace_id or "watch", spans=spans)] if spans else []

    detection_failed = False
    if traces:
        console.print(f"\n[dim]Checking {len(spans)} recorded call(s)...[/dim]")
        for trace in traces:
            try:
                result = asyncio.run(async_analyze(trace))
                detection_failed = detection_failed or result.has_detector_errors
                from pisama.output.terminal import display_analysis_result

                display_analysis_result(result)
                for issue in result.issues:
                    display.add_issue(issue)
            except Exception as exc:
                detection_failed = True
                console.print(
                    f"[yellow]Warning:[/yellow] Detection failed for "
                    f"trace {trace.trace_id[:12]}: {exc}"
                )

    # Show summary
    display.show_summary(detection_failed=detection_failed)

    # Exit with code from subprocess (or 1 if critical issues)
    exit_code = proc.returncode if proc.returncode else 0
    critical = [i for i in display._issues if i.severity >= 60]
    if (critical or detection_failed) and exit_code == 0:
        exit_code = 1
    sys.exit(exit_code)
