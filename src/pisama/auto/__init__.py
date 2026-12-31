"""Pisama Auto-Instrumentation.

Zero-code instrumentation for LLM applications.
Automatically patches supported libraries to emit OTEL traces
that Pisama can analyze for failure detection.

This is the in-package home of the auto-instrumentation that used to ship
only as the standalone ``pisama-auto`` distribution. The public API
(``init()`` signature and behavior, the ``patches`` submodule) is
unchanged; only the import path moved. ``pisama-auto`` on PyPI stays
published and, in a later release, becomes a thin shim re-exporting this
module so ``import pisama_auto`` keeps working.

Usage:
    import pisama.auto
    pisama.auto.init(api_key="ps_...")

    # All subsequent LLM calls are automatically traced
    import anthropic
    client = anthropic.Anthropic()
    response = client.messages.create(...)  # <-- automatically traced

Each call is a trace of its own, and Pisama can't see why a loop around them
stopped. Put the run in ``run()``, and its calls are one trace that says how it
ended:

    with pisama.auto.run("order-agent") as run:
        for _ in range(10):
            ...
        else:
            run.stopped("step limit of 10 reached")

Nothing here is imported by ``import pisama`` or by ``import pisama.auto``
alone -- ``opentelemetry`` and ``wrapt`` (the ``pisama[auto]`` extra) are
only imported inside ``init()``, once a caller actually opts in.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional

logger = logging.getLogger("pisama.auto")

__version__ = "0.2.1"
_initialized = False


def init(
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    service_name: str = "pisama-auto",
    auto_patch: bool = True,
) -> None:
    """Initialize Pisama auto-instrumentation.

    Sets up OTEL tracing and patches supported LLM libraries to automatically
    emit traces that Pisama can analyze.

    Args:
        api_key: Pisama API key (ps_...). Also reads PISAMA_API_KEY env var.
        endpoint: Pisama OTEL ingestion endpoint. Also reads PISAMA_ENDPOINT env var.
            If not set, defaults to the Pisama platform ingest endpoint.
        service_name: Service name for OTEL resource.
        auto_patch: If True, automatically patch all detected libraries.
    """
    global _initialized
    if _initialized:
        logger.debug("Pisama auto-instrumentation already initialized")
        return

    import os
    if os.environ.get("PISAMA_WATCH_ENDPOINT"):
        logger.info("Running under pisama watch, which records the calls instead")
        _initialized = True
        return

    api_key = api_key or os.environ.get("PISAMA_API_KEY")
    endpoint = endpoint or os.environ.get("PISAMA_ENDPOINT")

    if not api_key:
        logger.warning(
            "No Pisama API key provided. Set PISAMA_API_KEY or pass api_key to init(). "
            "Traces will be generated but not exported."
        )

    # Set up OTEL tracer
    from pisama.auto._tracer import setup_tracer
    if endpoint:
        setup_tracer(api_key=api_key, endpoint=endpoint, service_name=service_name)
    else:
        setup_tracer(api_key=api_key, service_name=service_name)

    # Auto-patch detected libraries
    if auto_patch:
        from pisama.auto.patches import patch_all
        patched = patch_all()
        if patched:
            logger.info(f"Pisama: auto-instrumented {', '.join(patched)}")
        else:
            logger.info("Pisama: initialized (no patchable libraries detected yet)")

    _initialized = True


def is_initialized() -> bool:
    """Check if Pisama auto-instrumentation is initialized."""
    return _initialized


class Run:
    """One run of an agent, as ``run()`` gives it."""

    def __init__(self, span: Any) -> None:
        self._span = span

    def stopped(self, reason: str) -> None:
        """Say that the run ended before it was done, such as at a step limit."""
        from opentelemetry.trace import StatusCode

        self._span.set_attribute("error.message", reason[:500])
        self._span.set_status(StatusCode.ERROR, reason[:200])


@contextmanager
def run(agent_name: str) -> Iterator[Run]:
    """Record a whole run of an agent, so that Pisama can tell how it ended.

    The calls made inside belong to it. An exception that leaves the block is
    recorded as the reason why the run ended, a timeout or a cancelled task
    included, and goes on to the program as before.
    """
    from pisama.auto._tracer import get_tracer

    with get_tracer().start_as_current_span(
        f"invoke_agent {agent_name}",
        attributes={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent_name,
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        this = Run(span)
        try:
            yield this
        except BaseException as error:
            # Leaving a generator early and sys.exit() are ways to end well
            left = isinstance(error, GeneratorExit)
            if not left and not (isinstance(error, SystemExit) and error.code in (None, 0)):
                kind = type(error).__name__
                span.set_attribute("error.type", kind)
                this.stopped(f"{kind}: {error}" if str(error) else kind)
            raise
