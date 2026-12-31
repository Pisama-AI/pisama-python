"""Records a watched program's model calls and sends them to `pisama watch`."""

from __future__ import annotations


def start(endpoint: str) -> None:
    """Record this process's calls and send them to the local collector.

    Runs before the user's code, so the libraries are patched when the program
    imports them rather than imported here.
    """
    import wrapt

    from pisama._safe import quietly
    from pisama.auto._tracer import setup_watch_tracer
    from pisama.auto.patches import _PATCHABLE, patch

    setup_watch_tracer(endpoint)
    for library in _PATCHABLE:
        wrapt.register_post_import_hook(
            lambda module: quietly(patch, module.__name__), library
        )
