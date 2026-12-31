"""Records one model call as a span, for plain, async and streamed calls.

Rules that keep the user's program safe: a program gets back the object its SDK
returned, or a proxy that behaves the same, and nothing that goes wrong while
recording reaches it.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import wrapt
from opentelemetry import context, trace
from opentelemetry.trace import StatusCode

from pisama._safe import quietly


@dataclass
class Reply:
    """What a model answered, in the shape both SDKs are read into."""

    model: str | None = None
    # The attribute that holds why the model stopped, and its value
    stop: tuple[str, str] | None = None
    # What the provider says went wrong, for a reply that came back as failed
    error: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: list[tuple[str, Any]] = field(default_factory=list)


class StreamReader(Protocol):
    """Collects a reply from the events of a stream."""

    reply: Reply

    def add(self, event: Any) -> None: ...


class CallSpan:
    """The span of one call. It ends once, whatever happens to the call."""

    def __init__(
        self, system: str, operation: str, kwargs: dict[str, Any], name: str = "gen_ai.chat"
    ) -> None:
        from pisama.auto._tracer import get_tracer

        self.model = kwargs.get("model", "unknown")
        self.span = get_tracer().start_span(f"{name} {self.model}")
        self._ended = False
        quietly(self._request, system, operation, kwargs)

    def _request(self, system: str, operation: str, kwargs: dict[str, Any]) -> None:
        self.span.set_attribute("gen_ai.system", system)
        self.span.set_attribute("gen_ai.request.model", self.model)
        self.span.set_attribute("gen_ai.operation.name", operation)
        if isinstance(kwargs.get("max_tokens"), int):
            self.span.set_attribute("gen_ai.request.max_tokens", kwargs["max_tokens"])
        if isinstance(kwargs.get("temperature"), (int, float)):
            self.span.set_attribute("gen_ai.request.temperature", kwargs["temperature"])
        messages = kwargs.get("messages", kwargs.get("input", []))
        if isinstance(messages, (list, tuple)):
            self.span.set_attribute("gen_ai.request.messages_count", len(messages))
        if kwargs.get("system"):
            self.span.set_attribute("gen_ai.request.has_system", True)

    def enter(self) -> Callable[[], None]:
        """Make the span current, so that spans of the HTTP client nest in it."""
        token = context.attach(trace.set_span_in_context(self.span))
        return lambda: context.detach(token)

    def finish(
        self, read: Callable[[], Reply] | None = None, error: BaseException | None = None
    ) -> None:
        """End the span. ``error``: what stopped the program from reading the whole reply."""
        if self._ended:
            return
        self._ended = True
        if read is not None:
            quietly(lambda: self._reply(read()))
        # A generator that is closed early, as web servers do with streams, is no error
        if error is not None and not isinstance(error, GeneratorExit):
            quietly(lambda: self._failed(type(error).__name__, str(error)))
        self.span.end()

    def _reply(self, reply: Reply) -> None:
        from pisama.auto._tracer import record_tool_call

        self.span.set_attribute("gen_ai.response.model", reply.model or self.model)
        if reply.stop:
            self.span.set_attribute(*reply.stop)
            if reply.stop[1]:
                # The name in the GenAI semantic conventions
                self.span.set_attribute("gen_ai.response.finish_reasons", [reply.stop[1]])
        if reply.error:
            self._failed("model_error", reply.error)
        if reply.input_tokens is not None or reply.output_tokens is not None:
            sent, received = reply.input_tokens or 0, reply.output_tokens or 0
            self.span.set_attribute("gen_ai.usage.input_tokens", sent)
            self.span.set_attribute("gen_ai.usage.output_tokens", received)
            self.span.set_attribute("gen_ai.usage.total_tokens", sent + received)
        for name, arguments in reply.tool_calls:
            record_tool_call(name, arguments)

    def fail(self, error: BaseException) -> None:
        self.finish(error=error)

    def _failed(self, kind: str, message: str) -> None:
        self.span.set_attribute("error.type", kind)
        self.span.set_attribute("error.message", message[:500])
        self.span.set_status(StatusCode.ERROR, message[:200] or kind)


class RecordedStream(wrapt.ObjectProxy):
    """A raw event stream that is read by the program and recorded on the way.

    Ends the span when the stream runs out, fails or is closed, and also when
    the program just stops reading and drops it.
    """

    def __init__(self, stream: Any, call: CallSpan, reader: StreamReader) -> None:
        super().__init__(stream)
        self._self_call = call
        self._self_reader = reader

    def _self_seen(self, event: Any) -> None:
        quietly(self._self_reader.add, event)

    def _self_done(self, error: BaseException | None = None) -> None:
        self._self_call.finish(lambda: self._self_reader.reply, error)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            event = next(self.__wrapped__)
        except StopIteration:
            quietly(self._self_done)
            raise
        except BaseException as error:
            quietly(self._self_done, error)
            raise
        quietly(self._self_seen, event)
        return event

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            event = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            quietly(self._self_done)
            raise
        except BaseException as error:  # also when the task is cancelled
            quietly(self._self_done, error)
            raise
        quietly(self._self_seen, event)
        return event

    def __enter__(self):
        self.__wrapped__.__enter__()
        return self

    def __exit__(self, kind, error, traceback):
        quietly(self._self_done, error)
        return self.__wrapped__.__exit__(kind, error, traceback)

    async def __aenter__(self):
        await self.__wrapped__.__aenter__()
        return self

    async def __aexit__(self, kind, error, traceback):
        quietly(self._self_done, error)
        return await self.__wrapped__.__aexit__(kind, error, traceback)

    def close(self):
        # Returns a coroutine for an async stream, which the program awaits
        quietly(self._self_done)
        return self.__wrapped__.close()

    def __del__(self):
        quietly(self._self_done)


class RecordedManager(wrapt.ObjectProxy):
    """What `with client.messages.stream(...)` enters.

    The program gets the SDK's own stream. The SDK keeps the reply it has put
    together so far, which is read when the program leaves the block.
    """

    def __init__(
        self, manager: Any, start: Callable[[], CallSpan], read: Callable[[Any], Reply]
    ) -> None:
        super().__init__(manager)
        self._self_start = start
        self._self_read = read
        self._self_call: CallSpan | None = None
        self._self_stream: Any = None

    def __enter__(self):
        self._self_call = quietly(self._self_start)
        try:
            self._self_stream = self.__wrapped__.__enter__()
        except BaseException as error:
            quietly(self._self_leave, error)
            raise
        return self._self_stream

    def __exit__(self, kind, error, traceback):
        quietly(self._self_leave, error)
        return self.__wrapped__.__exit__(kind, error, traceback)

    async def __aenter__(self):
        self._self_call = quietly(self._self_start)
        try:
            self._self_stream = await self.__wrapped__.__aenter__()
        except BaseException as error:
            quietly(self._self_leave, error)
            raise
        return self._self_stream

    async def __aexit__(self, kind, error, traceback):
        quietly(self._self_leave, error)
        return await self.__wrapped__.__aexit__(kind, error, traceback)

    def _self_leave(self, error: BaseException | None) -> None:
        if self._self_call is not None:
            stream = self._self_stream  # None if it never opened
            read = None if stream is None else lambda: self._self_read(stream)
            self._self_call.finish(read, error)


def _unread(response: Any) -> bool:
    """Whether the body is the program's to read, as `with_streaming_response` leaves it."""
    http = getattr(response, "http_response", None)
    return http is not None and (
        not http.is_closed or inspect.iscoroutinefunction(response.parse)
    )


def _body(response: Any) -> Any:
    """The reply itself. `with_raw_response` returns the HTTP response around it."""
    return response.parse() if hasattr(response, "http_response") else response


def recorded_call(
    system: str, read: Callable[[Any], Reply], reader: Callable[[], StreamReader]
) -> Callable[..., Any]:
    """A wrapper for a method that calls the model, async or not."""

    def start(kwargs: dict[str, Any]) -> tuple[CallSpan, Callable[[], None] | None]:
        streamed = kwargs.get("stream") is True
        call = CallSpan(system, "chat.stream" if streamed else "chat", kwargs)
        return call, quietly(call.enter)

    def finish(call: CallSpan, response: Any, kwargs: dict[str, Any]) -> Any:
        streamed = kwargs.get("stream") is True
        if streamed and not hasattr(response, "http_response"):
            return RecordedStream(response, call, reader())
        call.finish(None if streamed or _unread(response) else lambda: read(_body(response)))
        return response

    async def wait(wrapped: Any, args: tuple, kwargs: dict[str, Any]) -> Any:
        call, leave = quietly(start, kwargs) or (None, None)
        try:
            response = await wrapped(*args, **kwargs)
        except BaseException as error:
            if call:
                quietly(call.fail, error)
            raise
        finally:
            if leave:
                quietly(leave)
        recorded = quietly(finish, call, response, kwargs) if call else None
        return response if recorded is None else recorded

    def wrapper(wrapped: Any, _instance: Any, args: tuple, kwargs: dict[str, Any]) -> Any:
        if inspect.iscoroutinefunction(inspect.unwrap(wrapped)):
            return wait(wrapped, args, kwargs)
        call, leave = quietly(start, kwargs) or (None, None)
        try:
            response = wrapped(*args, **kwargs)
        except BaseException as error:
            if call:
                quietly(call.fail, error)
            raise
        finally:
            if leave:
                quietly(leave)
        recorded = quietly(finish, call, response, kwargs) if call else None
        return response if recorded is None else recorded

    return wrapper


def recorded_manager(system: str, read: Callable[[Any], Reply]) -> Callable[..., Any]:
    """A wrapper for a `.stream()` method that returns a context manager."""

    def wrapper(wrapped: Any, _instance: Any, args: tuple, kwargs: dict[str, Any]) -> Any:
        def start() -> CallSpan:
            return CallSpan(system, "chat.stream", kwargs, name="gen_ai.chat.stream")

        manager = wrapped(*args, **kwargs)
        recorded = quietly(RecordedManager, manager, start, read)
        return manager if recorded is None else recorded

    return wrapper


def wrap_methods(classes: Iterable[Any], names: Iterable[str], wrapper: Any) -> None:
    """Wrap each method that the installed SDK version has, and only once."""
    for cls in classes:
        for name in names:
            method = vars(cls).get(name)
            if method is not None and not isinstance(method, wrapt.FunctionWrapper):
                wrapt.wrap_function_wrapper(cls, name, wrapper)
