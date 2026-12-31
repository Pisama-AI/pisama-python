"""Small programs that Pisama records, for ``test_recorders_are_safe.py``.

Each must behave the same with and without its recorder, whatever fails in Pisama.
Without the recorder: an empty PISAMA_URL.

    python recorded_programs.py run NAME ENDING MODEL_URL PISAMA_URL
    python recorded_programs.py faults NAME ENDING MODEL_URL PISAMA_URL

``faults`` makes every function of Pisama fail that the recorder uses, one after the other,
each in a process of its own.
"""

import asyncio
import atexit
import json
import os
import runpy
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pisama
import pisama.auto
from pisama import _safe

PISAMA = str(Path(pisama.__file__).parent)
ASK = [{"role": "user", "content": "go"}]
MODEL = {"model": "m", "messages": ASK}


class OddError(Exception):
    """An error that can't even be printed."""

    def __str__(self) -> str:
        raise RuntimeError("no text")


def _end(ending: str) -> None:
    if ending == "crash":
        raise KeyError("no such item")
    if ending == "timeout":
        raise TimeoutError
    if ending == "odd":
        raise OddError


def auto(ending: str, model: str, server: str) -> Any:
    import anthropic
    import openai

    if server:
        pisama.auto.init(api_key="ps_x", endpoint=f"{server}/api/v1/traces/ingest")
        with pisama.auto.run("agent") as run:
            said = _calls(anthropic, openai, model)
            if ending == "limit":
                run.stopped("step limit reached")
            _end(ending)
            return said
    said = _calls(anthropic, openai, model)
    _end(ending)
    return said


def _calls(anthropic: Any, openai: Any, model: str) -> list:
    said: list = []
    claude = anthropic.Anthropic(api_key="x", base_url=model, max_retries=0)
    said.append(claude.messages.create(**MODEL, max_tokens=9).content[0].text)
    said.append([e.type for e in claude.messages.create(**MODEL, max_tokens=9, stream=True)])
    with claude.messages.stream(**MODEL, max_tokens=9) as stream:
        said.append([*stream.text_stream, stream.get_final_message().stop_reason])
    with claude.messages.create(**MODEL, max_tokens=9, stream=True) as events:
        said.append(next(iter(events)).type)
    raw = claude.messages.with_raw_response.create(**MODEL, max_tokens=9)
    said.append(raw.parse().content[0].text)
    try:
        claude.messages.create(**{**MODEL, "model": "fails"}, max_tokens=9)
    except anthropic.APIStatusError as error:
        said.append(str(error))
    try:
        with claude.messages.stream(**{**MODEL, "model": "fails"}, max_tokens=9):
            pass
    except anthropic.APIStatusError as error:
        said.append(type(error).__name__)

    async def wait() -> None:
        async with anthropic.AsyncAnthropic(api_key="x", base_url=model, max_retries=0) as claude:
            said.append((await claude.messages.create(**MODEL, max_tokens=9)).content[0].text)
            async for event in await claude.messages.create(**MODEL, max_tokens=9, stream=True):
                said.append(event.type)
            async with claude.messages.stream(**MODEL, max_tokens=9) as stream:
                said.append((await stream.get_final_message()).stop_reason)

    asyncio.run(wait())
    gpt = openai.OpenAI(api_key="x", base_url=f"{model}/v1", max_retries=0)
    said.append(gpt.chat.completions.create(**MODEL).choices[0].finish_reason)
    for chunk in gpt.chat.completions.create(**MODEL, stream=True):
        said.append(chunk.choices[0].finish_reason)
    said.append(gpt.responses.create(model="m", input="go").output[0].name)
    said.append([event.type for event in gpt.responses.create(model="m", input="go", stream=True)])
    said.append(gpt.responses.create(model="failed", input="go").error.message)
    return said


def watch(ending: str, model: str, server: str) -> Any:
    """What `pisama watch` puts into the program that it runs."""
    import anthropic
    import openai

    if server:
        os.environ["PISAMA_WATCH_ENDPOINT"] = f"{server}/v1/traces"
        site = Path(PISAMA) / "collector" / "watch_site" / "sitecustomize.py"
        try:
            runpy.run_path(str(site))
        except Exception as error:  # as Python does when it starts
            print(error, file=sys.stderr)
    said = _calls(anthropic, openai, model)
    _end(ending)
    return said


def langgraph(ending: str, model: str, server: str) -> Any:
    from langchain_core.language_models import FakeListChatModel
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages

    from pisama import Client
    from pisama.adapters.langgraph import LangGraphTracer

    class State(TypedDict):
        messages: Annotated[list, add_messages]
        odd: Any

    @tool
    def lookup(item: str) -> str:
        """Look an item up."""
        _end(ending)
        return "nothing"

    def think(state: State) -> dict:
        loop: list = []
        loop.append(loop)  # what can't be written as JSON
        reply = FakeListChatModel(responses=["I looked."]).invoke(state["messages"])
        return {"messages": [reply], "odd": loop}

    def use(state: State) -> dict:
        return {"messages": [("user", lookup.invoke({"item": "a"}))]}

    graph = StateGraph(State)
    graph.add_node("think", think)
    graph.add_node("use", use)
    graph.add_edge(START, "think")
    graph.add_edge("think", "use")
    graph.add_edge("use", "think" if ending == "limit" else END)
    app = graph.compile()
    config: dict = {"recursion_limit": 6}
    if server:
        tracer = LangGraphTracer(Client(api_key="ps_x", base_url=server))
        config["callbacks"] = [tracer]
    first = app.invoke({"messages": ASK}, config)
    second = asyncio.run(app.ainvoke({"messages": ASK}, config))
    return [[m.content for m in run["messages"]] for run in (first, second)]


def hooks(ending: str, model: str, server: str) -> Any:
    """Calls the hooks as the Claude Agent SDK does. Without them every answer is empty."""
    if not server:
        return [{}] * 18
    from pisama.agents import (
        PostToolUseHook,
        PreToolUseHook,
        post_tool_use_hook,
        pre_tool_use_hook,
    )
    from pisama.agents.hooks import ALL_TOOLS

    async def call() -> list:
        said = []
        before = PreToolUseHook(matcher=ALL_TOOLS)
        after = PostToolUseHook()
        for step in range(3):
            tool = {"session_id": "s", "tool_name": "Bash", "tool_input": {"command": f"ls {step}"}}
            done = {**tool, "tool_response": {"stdout": "a.txt"}}
            broke = {**tool, "error": "exit 1", "hook_event_name": "PostToolUseFailure"}
            for hook, given in (
                (pre_tool_use_hook, tool),
                (post_tool_use_hook, done),
                (post_tool_use_hook, broke),
                (before, tool),
                (after, done),
                (after, broke),
            ):
                said.append(await hook(given, f"t{step}", None))  # type: ignore[operator]
        return said

    return asyncio.run(call())


def openhands(ending: str, model: str, server: str) -> Any:
    if not server:
        return [None] * 4
    from pisama.agents import OpenHandsEventStreamAdapter

    adapter = OpenHandsEventStreamAdapter(api_url=server, mode="streaming")
    return [
        adapter.on_action({"action": "run", "args": {"command": "ls"}}),
        adapter.on_observation({"observation": "run", "content": "a.txt"}),
        adapter.on_action({"action": "run", "args": ["not", "a", "dict"], "command": {"x": 1}}),
        adapter.on_observation({"observation": "agent_state_changed", "extras": None}),
    ]


PROGRAMS = {
    "auto": auto,
    "watch": watch,
    "langgraph": langgraph,
    "hooks": hooks,
    "openhands": openhands,
}


def outcome(name: str, *how: str) -> str:
    """What the program returned or raised."""
    try:
        return json.dumps(PROGRAMS[name](*how))
    except BaseException as error:
        text = "no text" if isinstance(error, OddError) else str(error)[:200]
        return f"{type(error).__name__}: {text}"


# --- one fault at a time ---

AT_ONCE = 2 * (os.cpu_count() or 1)  # processes

# What a program or its framework calls itself. An error before its first line can't be
# caught, so these hold nothing but the guards, and the faults go into what they call.
GUARDS = {
    "quietly",
    "_say",
    "safe.<locals>.call",
    "init",
    "run",
    "Run.__init__",
    "Run.stopped",
    "recorded_call.<locals>.wrapper",
    "recorded_call.<locals>.wait",
    "recorded_manager.<locals>.wrapper",
    "pre_tool_use_hook",
    "post_tool_use_hook",
}
# The program makes these itself, before its run. A wrong setting may raise there, and what
# they do through a guard is tested like the rest.
SET_UP = {
    "LangGraphTracer.__init__",
    "Client.__init__",
    "OpenHandsEventStreamAdapter.__init__",
    "PreToolUseHook.__init__",
    "PostToolUseHook.__init__",
    "HookMatcher.__init__",
}


def _name(code: Any) -> str:
    return code.co_qualname  # new in Python 3.11


def _place(frame: Any) -> str | None:
    """The function of Pisama that begins here, if a fault in it can be caught."""
    code = frame.f_code
    if not code.co_filename.startswith(PISAMA) or code.co_name == "<module>":
        return None
    return f"{code.co_filename[len(PISAMA) + 1 :]}:{code.co_firstlineno}:{_name(code)}"


def _guarded(frame: Any) -> bool:
    """Whether a call of Pisama's own code led here, other than setting it up."""
    ours = threading.current_thread().daemon
    while frame := frame.f_back:
        if frame.f_code.co_filename.startswith(PISAMA):
            if _name(frame.f_code) in GUARDS:
                return True
            if _name(frame.f_code) in SET_UP:
                return False
            ours = True
    return ours


def _child(work: Any) -> Callable[[], str]:
    """Start ``work`` in a copy of this process. Call the result for what it wrote."""
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        with os.fdopen(write, "w") as out:
            out.write(work())
        os._exit(0)
    os.close(write)

    def result() -> str:
        with os.fdopen(read) as said:
            text = said.read()
        os.waitpid(pid, 0)
        return text

    return result


def faults(name: str, *how: str) -> None:
    def watched() -> str:
        seen: dict[str, int] = {}

        def trace(frame: Any, event: str, _arg: Any) -> None:
            place = _place(frame)
            if place and _guarded(frame):
                seen[place] = seen.get(place, 0) + 1
            elif place:
                seen.setdefault(place, 0)

        threading.settrace(trace)
        sys.settrace(trace)
        said = outcome(name, *how)
        atexit._run_exitfuncs()
        sys.settrace(None)
        return json.dumps([said, seen])

    def broken(place: str, turn: int) -> str:
        count = 0

        def trace(frame: Any, event: str, _arg: Any) -> None:
            nonlocal count
            if _place(frame) == place and _guarded(frame):
                count += 1
                if count == turn:
                    raise RuntimeError(f"Pisama broke in {place}")

        _safe.EXIT_LIMIT = 1
        threading.settrace(trace)
        sys.settrace(trace)
        said = outcome(name, *how)
        sys.settrace(None)
        return json.dumps([said, count >= turn])

    alone = _child(lambda: outcome(name, *how[:2], ""))()
    said, seen = json.loads(_child(watched)())
    print(json.dumps({"place": "no fault", "same": said == alone, "said": said, "hit": True}))
    todo = [
        (place, turn)
        for place, calls in seen.items()
        if place.split(":", 2)[2] not in GUARDS
        for turn in sorted({1, calls} - {0})
    ]
    for at in range(0, len(todo), AT_ONCE):
        group = todo[at : at + AT_ONCE]
        for (place, turn), child in [(t, _child(partial(broken, *t))) for t in group]:
            said, hit = json.loads(child())
            result = {"place": place, "turn": turn, "same": said == alone, "said": said}
            print(json.dumps({**result, "hit": hit}))


if __name__ == "__main__":
    job, program, *how = sys.argv[1:]
    # Imported before the clock starts and before the copies are made
    import anthropic  # noqa: F401
    import langgraph.graph  # noqa: F401
    import openai  # noqa: F401
    import openai.resources.responses  # noqa: F401

    import pisama.adapters.langgraph  # noqa: F401
    import pisama.agents  # noqa: F401

    if job == "faults":
        faults(program, *how)
    else:
        start = time.monotonic()
        result = outcome(program, *how)
        took = time.monotonic() - start
        print(json.dumps({"said": result, "took": took, "at": time.time()}), flush=True)
