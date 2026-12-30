"""Auto-instrumentation patch for the Anthropic Python SDK.

Records `messages.create()`, `.parse()` and `.stream()`, sync and async, also
under `client.beta`, as OTEL spans with gen_ai.* semantic conventions.
"""

from __future__ import annotations

import logging
from typing import Any

from pisama.auto.patches._recording import (
    Reply,
    recorded_call,
    recorded_manager,
    wrap_methods,
)

logger = logging.getLogger("pisama.auto")


def patch() -> None:
    """Patch the Anthropic SDK to emit OTEL spans."""
    from anthropic import resources

    classes = [resources.Messages, resources.AsyncMessages]
    try:
        from anthropic.resources.beta import messages as beta

        classes += [beta.Messages, beta.AsyncMessages]
    except ImportError:
        pass  # an SDK version without them

    call = recorded_call("anthropic", _read, _Reader)
    wrap_methods(classes, ("create", "parse"), call)
    wrap_methods(classes, ("stream",), recorded_manager("anthropic", _read_stream))
    logger.debug("Anthropic SDK patched")


def _stop(reason: str | None) -> tuple[str, str]:
    return "gen_ai.response.stop_reason", reason or ""


def _read(message: Any) -> Reply:
    usage = getattr(message, "usage", None)
    return Reply(
        model=getattr(message, "model", None),
        stop=_stop(getattr(message, "stop_reason", None)),
        input_tokens=getattr(usage, "input_tokens", None),
        output_tokens=getattr(usage, "output_tokens", None),
        tool_calls=[
            (block.name, block.input)
            for block in getattr(message, "content", None) or []
            if getattr(block, "type", "") == "tool_use"
        ],
    )


def _read_stream(stream: Any) -> Reply:
    reply = _read(stream.current_message_snapshot)
    if not reply.stop or not reply.stop[1]:
        reply.tool_calls = []  # the program left early, so the arguments are cut off
    return reply


class _Reader:
    """Reads the events of `create(stream=True)`."""

    def __init__(self) -> None:
        self.reply = Reply()
        self._open: dict[int, list[Any]] = {}

    def add(self, event: Any) -> None:
        if event.type == "message_start":
            self.reply.model = event.message.model
            self.reply.input_tokens = event.message.usage.input_tokens
        elif event.type == "content_block_start" and event.content_block.type == "tool_use":
            self._open[event.index] = [event.content_block.name, ""]
        elif event.type == "content_block_delta" and event.delta.type == "input_json_delta":
            if event.index in self._open:
                self._open[event.index][1] += event.delta.partial_json
        elif event.type == "content_block_stop" and event.index in self._open:
            name, arguments = self._open.pop(event.index)
            self.reply.tool_calls.append((name, arguments or "{}"))
        elif event.type == "message_delta":
            self.reply.stop = _stop(event.delta.stop_reason)
            self.reply.output_tokens = event.usage.output_tokens
