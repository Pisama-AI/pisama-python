"""LangGraph adapter — turn a LangGraph run into a Pisama trace.

Two entry points:

- ``build_trace_from_langgraph_events(events)`` — deterministic conversion of a
  list of event dicts you already hold (e.g. captured from ``graph.stream()``)
  into the OTEL ingest payload. Pure, no langchain dependency.
- ``LangGraphTracer(client)`` — a langchain ``BaseCallbackHandler`` you attach to
  a graph; it records the run and ingests it to Pisama when the run ends, also when it
  ends in an error such as the recursion limit. Needs langchain-core.

Each LangGraph node maps to one agent span tagged with ``gen_ai.agent.name`` so
the backend recognizes it (see pisama._otel for why that tag is required).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from pisama._otel import attr, make_span, new_trace_id, wrap_payload

try:
    from langchain_core.callbacks import BaseCallbackHandler

    _LANGCHAIN = True
except ImportError:
    BaseCallbackHandler = object  # type: ignore[assignment,misc]
    _LANGCHAIN = False


def _plain(value: Any) -> Any:
    return value.model_dump() if hasattr(value, "model_dump") else str(value)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=_plain)


def _error_text(error: BaseException) -> str:
    kind = type(error).__name__
    return f"{kind}: {error}" if str(error) else kind


def _node_name(event: dict) -> str:
    for key in ("node", "agent", "name", "langgraph_node"):
        if event.get(key):
            return str(event[key])
    return "node"


def build_trace_from_langgraph_events(
    events: list[dict],
    *,
    trace_id: Optional[str] = None,
) -> dict:
    """Build an OTEL ingest payload from a list of LangGraph event dicts.

    Each event is read leniently: the node name comes from any of
    ``node``/``agent``/``name``, the prompt from ``input``/``prompt``, the
    response from ``output``/``response``/``result``, and an optional ``tool``.
    ``error`` (a text or an exception) marks the step as failed. To say that the whole
    run failed, put it on the last event.
    Unknown keys are preserved as ``pisama.*`` span attributes.
    """
    tid = trace_id or new_trace_id()
    spans: list[dict] = []
    for event in events:
        known = {
            "node",
            "agent",
            "name",
            "langgraph_node",
            "input",
            "prompt",
            "output",
            "response",
            "result",
            "tool",
            "error",
        }
        error = event.get("error")
        failed = _error_text(error) if isinstance(error, BaseException) else _as_text(error)
        extra = [attr(f"pisama.{k}", _as_text(v)) for k, v in event.items() if k not in known]
        spans.append(
            make_span(
                tid,
                _node_name(event),
                prompt=_as_text(event.get("input") or event.get("prompt")),
                response=_as_text(
                    event.get("output") or event.get("response") or event.get("result")
                ),
                tool_name=event.get("tool"),
                span_status="error" if failed else None,
                error_message=failed or None,
                extra_attrs=[attr("langgraph.node.name", _node_name(event)), *extra],
            )
        )
    return _payload(spans)


@dataclass
class _Step:
    """A graph, node, model call or tool that has begun."""

    name: str
    run: str  # the outermost step around it
    prompt: str
    parent: Optional[str]
    model: str = ""
    tool: Optional[str] = None
    operation: str = ""  # its name in the GenAI semantic conventions
    recorded: bool = True
    span_id: str = field(default_factory=lambda: new_trace_id()[:16])
    start_ns: int = field(default_factory=time.time_ns)


class LangGraphTracer(BaseCallbackHandler):
    """langchain ``BaseCallbackHandler`` that ingests a LangGraph run to Pisama.

    Usage::

        from pisama import Client
        from pisama.adapters.langgraph import LangGraphTracer

        tracer = LangGraphTracer(Client())
        graph.invoke(state, config={"callbacks": [tracer]})
        result = tracer.flush()   # the detections of the run

    The handler records the graph, its nodes, model calls and tools, each with the error
    that ended it. A run is ingested when it ends, well or not. With
    ``auto_flush=False`` it waits for ``flush()``.
    """

    def __init__(self, client: Any, *, auto_flush: bool = True):
        if not _LANGCHAIN:
            raise ImportError(
                "LangGraphTracer requires langchain-core. Install with "
                "`pip install pisama[langgraph]` or `pip install langchain-core`."
            )
        super().__init__()
        self._client = client
        self._auto_flush = auto_flush
        self._open: dict[str, _Step] = {}
        self._spans: dict[str, list[dict]] = {}  # of the runs that go on, by their first step
        self._ended: list[list[dict]] = []
        self.last_result: Any = None

    # --- langchain callback surface ---

    def on_chain_start(self, serialized: Any, inputs: Any, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        node = (kwargs.get("metadata") or {}).get("langgraph_node")
        # LangGraph also reports its own helpers inside a node
        recorded = kwargs.get("parent_run_id") is None or name == node
        self._begin(name, inputs, kwargs, recorded=recorded)

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        # One list of messages for each reply, and a graph asks for one reply at a time
        self._model(messages[0] if len(messages) == 1 else messages, kwargs)

    def on_llm_start(self, serialized: Any, prompts: Any, **kwargs: Any) -> None:
        self._model(prompts, kwargs)

    def on_tool_start(self, serialized: Any, input_str: str, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        given = kwargs.get("inputs") or input_str
        self._begin(name, given, kwargs, tool=name, operation="execute_tool")

    def on_chain_end(self, outputs: Any, **kwargs: Any) -> None:
        self._end(kwargs, outputs)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        generations = getattr(response, "generations", None)
        reply = generations[0][0] if generations and generations[0] else response
        self._end(kwargs, getattr(reply, "message", None) or getattr(reply, "text", reply))

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        self._end(kwargs, output)

    def on_chain_error(self, error: BaseException, **kwargs: Any) -> None:
        self._end(kwargs, error=error)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        self._end(kwargs, error=error)

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        self._end(kwargs, error=error)

    # --- recording ---

    def _model(self, prompt: Any, kwargs: dict) -> None:
        said = kwargs.get("metadata") or {}
        name = said.get("langgraph_node") or kwargs.get("name") or "llm"
        model = said.get("ls_model_name") or ""
        self._begin(name, prompt, kwargs, model=model, operation="chat")

    def _begin(self, name: str, prompt: Any, kwargs: dict, **what: Any) -> None:
        run_id = str(kwargs["run_id"])
        parent = self._open.get(str(kwargs.get("parent_run_id")))
        inside = parent.span_id if parent and parent.recorded else parent and parent.parent
        run = parent.run if parent else run_id
        self._open[run_id] = _Step(str(name), run, _as_text(prompt), inside or None, **what)
        self._spans.setdefault(run, [])

    def _end(self, kwargs: dict, output: Any = None, error: Optional[BaseException] = None) -> None:
        run_id = str(kwargs["run_id"])
        step = self._open.pop(run_id, None)
        if step is None:
            return
        # What LangGraph raises to wait for a person or to hand over is no error
        failed = error is not None and not any(
            kind.__name__ == "GraphBubbleUp" for kind in type(error).__mro__
        )
        if step.recorded:
            extra = [attr("langgraph.node.name", step.name)]
            if step.operation:
                extra.append(attr("gen_ai.operation.name", step.operation))
            self._spans[step.run].append(
                make_span(
                    step.run.replace("-", ""),
                    step.name,
                    prompt=step.prompt,
                    response=_as_text(output),
                    tool_name=step.tool,
                    model=step.model,
                    extra_attrs=extra,
                    span_id=step.span_id,
                    parent_span_id=step.parent,
                    start_ns=step.start_ns,
                    duration_ms=(time.time_ns() - step.start_ns) // 1_000_000,
                    span_status="error" if failed else "ok",
                    error_message=_error_text(error) if failed and error is not None else None,
                )
            )
        if step.run == run_id:
            self._ended.append(self._spans.pop(run_id))
            if self._auto_flush:
                self.flush()

    # --- ingest ---

    def payload(self) -> dict:
        """The runs that have ended and were not ingested yet."""
        return _payload([span for run in self._ended for span in run])

    def flush(self, *, wait: bool = True) -> Any:
        """Ingest the runs that have ended. Returns the PlatformResult of the last one."""
        while self._ended:
            self.last_result = self._client.ingest(_payload(self._ended.pop(0)), wait=wait)
        return self.last_result


def _payload(spans: list[dict]) -> dict:
    return wrap_payload(spans, [attr("gen_ai.system", "langgraph")])
