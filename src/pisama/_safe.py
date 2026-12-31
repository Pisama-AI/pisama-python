"""What keeps a recorder from breaking or holding up the program it records.

Everything of Pisama that a program's own framework calls (callbacks, hooks, patched
methods, exporters) goes through here. ``tests/test_recorders_are_safe.py`` makes each of
those places fail, and fails for a recorder that it does not know.
"""

from __future__ import annotations

import atexit
import functools
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger("pisama")

T = TypeVar("T")

# How long a program that ends waits, in seconds, for what is still being sent
EXIT_LIMIT = 3.0

_warned = False


def quietly(action: Callable[..., T], *args: Any, **kwargs: Any) -> T | None:
    """Call ``action``. If it fails, say so in the log and return None."""
    try:
        return action(*args, **kwargs)
    except Exception:
        _say()
        return None


def _say() -> None:
    """Log the error that is being handled: the first as a warning, the others for debugging."""
    global _warned
    level = logging.DEBUG if _warned else logging.WARNING
    _warned = True
    try:
        logger.log(level, "Pisama could not record a step. Your program goes on.", exc_info=True)
    except Exception:
        pass  # a log handler of the program that fails


def safe(callback: Callable[..., Any]) -> Callable[..., Any]:
    """For a method that a framework calls: an error in it never reaches the program."""

    @functools.wraps(callback)
    def call(*args: Any, **kwargs: Any) -> Any:
        return quietly(callback, *args, **kwargs)

    return call


def at_exit(finish: Callable[[], Any], limit: float = EXIT_LIMIT) -> None:
    """Call ``finish`` when the program ends, and wait for it for ``limit`` seconds at most."""

    def run() -> None:
        # Python does not wait for a daemon thread
        thread = threading.Thread(target=quietly, args=(finish,), daemon=True)
        thread.start()
        thread.join(limit)

    atexit.register(quietly, run)


def deadline(seconds: float) -> Callable[[], float]:
    """How many seconds are left, never less than 0."""
    end = time.monotonic() + seconds
    return lambda: max(0.0, end - time.monotonic())
