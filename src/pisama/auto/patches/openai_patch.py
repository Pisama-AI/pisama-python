"""Auto-instrumentation patch for the OpenAI Python SDK (v1 and later).

Records chat completions and the Responses API, sync, async and streamed, as
OTEL spans with gen_ai.* semantic conventions.
"""

from __future__ import annotations

import logging
from typing import Any

from pisama.auto.patches._recording import Reply, recorded_call, wrap_methods

logger = logging.getLogger("pisama.auto")


def patch() -> None:
    """Patch the OpenAI SDK to emit OTEL spans."""
    import openai

    if not hasattr(openai, "resources"):
        logger.warning("OpenAI SDK version not supported for auto-patching")
        return

    # `.stream()` calls `create(stream=True)` in both, so it needs no patch
    chat = openai.resources.chat
    call = recorded_call("openai", _read_chat, _ChatReader)
    wrap_methods([chat.Completions, chat.AsyncCompletions], ("create", "parse"), call)
    try:
        from openai.resources.responses import AsyncResponses, Responses
    except ImportError:
        pass  # an SDK version without the Responses API
    else:
        call = recorded_call("openai", _read_response, _ResponseReader)
        wrap_methods([Responses, AsyncResponses], ("create", "parse"), call)
    logger.debug("OpenAI SDK v1+ patched")


def _finish(reason: str | None) -> tuple[str, str]:
    return "gen_ai.response.finish_reason", reason or ""


def _read_chat(completion: Any) -> Reply:
    choices = getattr(completion, "choices", None) or []
    usage = getattr(completion, "usage", None)
    message = getattr(choices[0], "message", None) if choices else None
    functions = [
        getattr(call, "function", None) for call in getattr(message, "tool_calls", None) or []
    ]
    return Reply(
        model=getattr(completion, "model", None),
        stop=_finish(getattr(choices[0], "finish_reason", None)) if choices else None,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        tool_calls=[(function.name, function.arguments) for function in functions if function],
    )


class _ChatReader:
    """Reads the chunks of a streamed chat completion."""

    def __init__(self) -> None:
        self.reply = Reply()
        self._open: dict[int, list[str]] = {}

    def add(self, chunk: Any) -> None:
        self.reply.model = chunk.model or self.reply.model
        if getattr(chunk, "usage", None):
            self.reply.input_tokens = chunk.usage.prompt_tokens
            self.reply.output_tokens = chunk.usage.completion_tokens
        for choice in chunk.choices:
            if choice.index != 0:
                continue
            for call in choice.delta.tool_calls or [] if choice.delta else []:
                parts = self._open.setdefault(call.index, ["", ""])
                if call.function:
                    parts[0] = call.function.name or parts[0]
                    parts[1] += call.function.arguments or ""
            if choice.finish_reason:
                self.reply.stop = _finish(choice.finish_reason)
                self.reply.tool_calls += [
                    (name, arguments) for name, arguments in self._open.values() if name
                ]
                self._open.clear()


def _read_response(response: Any) -> Reply:
    usage = getattr(response, "usage", None)
    # "incomplete" and "failed" come without an exception, and the cause is in a field of its own
    cut_off = getattr(getattr(response, "incomplete_details", None), "reason", None)
    error = getattr(response, "error", None)
    return Reply(
        model=getattr(response, "model", None),
        stop=_finish(cut_off or getattr(response, "status", None)),
        error=f"{error.code}: {error.message}" if error else None,
        input_tokens=getattr(usage, "input_tokens", None),
        output_tokens=getattr(usage, "output_tokens", None),
        tool_calls=[
            (item.name, item.arguments)
            for item in getattr(response, "output", None) or []
            if getattr(item, "type", "") == "function_call"
        ],
    )


class _ResponseReader:
    """Reads a streamed response, whose last event holds all of it."""

    def __init__(self) -> None:
        self.reply = Reply()

    def add(self, event: Any) -> None:
        if event.type in ("response.completed", "response.incomplete", "response.failed"):
            self.reply = _read_response(event.response)
