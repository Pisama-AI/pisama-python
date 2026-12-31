"""pisama detectors command."""

from __future__ import annotations

import click

from pisama.output.terminal import display_detector_list


@click.command("detectors")
def detectors_cmd() -> None:
    """List all registered failure detectors."""
    # Importing it triggers detector auto-registration
    from pisama._addons import HINT, detector_registry, suppliers

    registry = detector_registry()
    detectors = registry.get_all()

    if not detectors:
        click.echo("No detectors registered.")
        return

    display_detector_list(detectors, enabled={d.name for d in registry.get_enabled()})
    supplied = suppliers()
    for package, names in supplied.items():
        click.echo(f"From {package}: {', '.join(sorted(names))}")
    if not supplied:
        click.echo(HINT)
