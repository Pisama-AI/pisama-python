"""LangGraphTracer on real graphs: the graph runs as without it, and its end is recorded."""

from __future__ import annotations

import asyncio
from typing import Annotated, TypedDict

import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from pisama.adapters.langgraph import LangGraphTracer, build_trace_from_langgraph_events


class State(TypedDict):
    messages: Annotated[list, add_messages]


class Uploads:
    """In the place of ``pisama.Client``."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def ingest(self, payload: dict, *, wait: bool = True) -> str:
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.sent.append({span["name"].removeprefix("agent."): span for span in spans})
        return f"result {len(self.sent)}"


@tool
def lookup(item: str) -> str:
    """Look an item up."""
    if item == "broken":
        raise KeyError("no such item")
    return "nothing found"


def _graph(item: str = "a", again: bool = False, pause: bool = False):
    model = FakeListChatModel(responses=["I looked."])

    def think(state: State) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    async def athink(state: State) -> dict:
        await asyncio.sleep(5)
        return {}

    def use(state: State) -> dict:
        return {"messages": [("user", lookup.invoke({"item": item}))]}

    graph = StateGraph(State)
    graph.add_node("think", athink if pause else think)
    graph.add_node("use", use)
    graph.add_edge(START, "think")
    graph.add_edge("think", "use")
    graph.add_edge("use", "think" if again else END)
    return graph.compile()


ASK = {"messages": [("user", "Find it.")]}


def _status(span: dict) -> tuple[str, str]:
    said = span["status"]
    return said["code"].removeprefix("STATUS_CODE_"), said.get("message", "").split("\n")[0]


def test_a_graph_that_ends_well() -> None:
    uploads = Uploads()
    tracer = LangGraphTracer(uploads)
    result = _graph().invoke(ASK, {"callbacks": [tracer]})
    assert [m.content for m in result["messages"]] == ["Find it.", "I looked.", "nothing found"]

    assert tracer.flush() == "result 1"  # sent when the run ended, and not once more
    (run,) = uploads.sent
    assert set(run) == {"LangGraph", "think", "use", "lookup"}
    assert {_status(span) for span in run.values()} == {("OK", "")}
    assert run["use"]["parentSpanId"] == run["LangGraph"]["spanId"]
    assert run["lookup"]["parentSpanId"] == run["use"]["spanId"]
    assert "parentSpanId" not in run["LangGraph"]


def test_a_graph_that_reaches_its_limit() -> None:
    uploads = Uploads()
    tracer = LangGraphTracer(uploads)
    with pytest.raises(GraphRecursionError):
        _graph(again=True).invoke(ASK, {"callbacks": [tracer], "recursion_limit": 4})
    tracer.flush()
    (run,) = uploads.sent
    code, said = _status(run["LangGraph"])
    assert code == "ERROR"
    assert said.startswith("GraphRecursionError: Recursion limit of 4 reached")
    assert _status(run["use"]) == ("OK", "")


def test_a_graph_that_crashes_in_a_tool() -> None:
    uploads = Uploads()
    tracer = LangGraphTracer(uploads)
    with pytest.raises(KeyError):
        _graph(item="broken").invoke(ASK, {"callbacks": [tracer]})
    tracer.flush()
    (run,) = uploads.sent
    for step in ("LangGraph", "use", "lookup"):
        assert _status(run[step]) == ("ERROR", "KeyError: 'no such item'")
    assert _status(run["think"]) == ("OK", "")


async def test_a_graph_that_runs_out_of_time() -> None:
    uploads = Uploads()
    tracer = LangGraphTracer(uploads)
    graph = _graph(pause=True)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(graph.ainvoke(ASK, {"callbacks": [tracer]}), 0.3)
    tracer.flush()
    (run,) = uploads.sent
    assert _status(run["LangGraph"]) == ("ERROR", "CancelledError")


def test_runs_wait_for_flush_and_stay_apart() -> None:
    uploads = Uploads()
    tracer = LangGraphTracer(uploads, auto_flush=False)
    for _ in range(2):
        _graph().invoke(ASK, {"callbacks": [tracer]})
    assert not uploads.sent
    assert tracer.flush() == "result 2"
    first, second = (run["LangGraph"]["traceId"] for run in uploads.sent)
    assert first != second


def test_events_with_an_error_are_marked_as_failed() -> None:
    payload = build_trace_from_langgraph_events(
        [{"node": "a", "output": "fine"}, {"node": "b", "error": TimeoutError("too slow")}]
    )
    fine, failed = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert _status(fine) == ("UNSET", "")
    assert _status(failed) == ("ERROR", "TimeoutError: too slow")
