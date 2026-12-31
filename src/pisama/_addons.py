"""Checks supplied by other installed packages.

A package can offer detectors through the entry point group ``pisama.detectors``:
a function that returns a list of detectors. Each one is used in place of the
built-in detector with the same name. The group is open to any package, and
``pisama`` runs the same without one.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from importlib.metadata import entry_points

from pisama_core.detection.base import BaseDetector
from pisama_core.detection.detectors import _BUILTIN_DETECTORS
from pisama_core.detection.registry import DetectorRegistry
from pisama_core.detection.registry import registry as global_registry

GROUP = "pisama.detectors"
HINT = (
    "Stronger injection, specification, workflow and persona checks (source-available): "
    'pip install "pisama-detectors[semantic]"'
)


@lru_cache(maxsize=1)
def _supplied() -> tuple[tuple[str, BaseDetector], ...]:
    """(supplier, detector) for every detector an installed package offers."""
    found: list[tuple[str, BaseDetector]] = []
    for entry in sorted(entry_points(group=GROUP), key=lambda e: e.name):
        try:
            found += [(entry.name, detector) for detector in entry.load()()]
        except Exception as exc:
            warnings.warn(
                f"Could not load the checks in {entry.name}, using the built-in ones: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    return tuple(found)


def detector_registry() -> DetectorRegistry:
    """The registered detectors, with the supplied ones in place of built-in ones.

    A copy, so the shared registry never changes. A supplied detector runs by
    default only if the built-in one does, and a detector the program registered
    itself is never replaced.
    """
    builtin = {id(detector) for detector in _BUILTIN_DETECTORS}
    supplied = {detector.name: detector for _, detector in _supplied()}
    registry = DetectorRegistry()
    for detector in global_registry.get_all():
        use = supplied.get(detector.name, detector) if id(detector) in builtin else detector
        registry.register(use, opt_in=not global_registry.is_enabled(detector.name))
    return registry


def suppliers() -> dict[str, list[str]]:
    """Installed package name to the names of the checks in use from it."""
    in_use = {id(detector) for detector in detector_registry().get_all()}
    names: dict[str, list[str]] = {}
    for supplier, detector in _supplied():
        if id(detector) in in_use:
            names.setdefault(supplier, []).append(detector.name)
    return names
