"""Every way the real Anthropic and OpenAI clients make a call, against a local server.

Each program must get exactly what it gets without Pisama, and each call must
be recorded once, with the tool the model asked for.
"""

from __future__ import annotations

import gc
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import openai
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pisama.auto import _tracer
from pisama.auto.patches import anthropic_patch, openai_patch

ARGUMENTS = '{"path": "a.txt"}'
ASK = [{"role": "user", "content": "go"}]
ANTHROPIC = {"model": "m", "max_tokens": 9, "messages": ASK}
CHAT = {"model": "m", "messages": ASK}
RESPONSE = {"model": "m", "input": ASK}


class _Model(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if request["model"] == "fails":
            return self._json({"error": {"type": "server_error", "message": "no"}}, 500)
        kind = {"messages": "anthropic", "completions": "chat", "responses": "response"}[
            self.path.split("?")[0].rsplit("/", 1)[1]
        ]
        if not request.get("stream"):
            return self._json(getattr(self, kind)())
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in getattr(self, f"{kind}_events")():
            name = f"event: {event['type']}\n" if "type" in event else ""
            self.wfile.write(f"{name}data: {json.dumps(event)}\n\n".encode())
        if kind == "chat":
            self.wfile.write(b"data: [DONE]\n\n")

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def anthropic(self, **changes) -> dict:
        tool = {"type": "tool_use", "id": "t", "name": "read", "input": json.loads(ARGUMENTS)}
        return {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [{"type": "text", "text": "hi"}, tool],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 9, "output_tokens": 1},
            **changes,
        }

    def anthropic_events(self):
        yield {"type": "message_start", "message": self.anthropic(content=[], stop_reason=None)}
        text, tool = {"type": "text", "text": ""}, {**self.anthropic()["content"][1], "input": {}}
        parts = [{"type": "input_json_delta", "partial_json": p} for p in ('{"path"', ': "a.txt"}')]
        for index, block, deltas in (
            (0, text, [{"type": "text_delta", "text": "hi"}]),
            (1, tool, parts),
        ):
            yield {"type": "content_block_start", "index": index, "content_block": block}
            for delta in deltas:
                yield {"type": "content_block_delta", "index": index, "delta": delta}
            yield {"type": "content_block_stop", "index": index}
        stop = {"stop_reason": "tool_use", "stop_sequence": None}
        yield {"type": "message_delta", "delta": stop, "usage": {"output_tokens": 1}}
        yield {"type": "message_stop"}

    def chat(self) -> dict:
        call = {"name": "read", "arguments": ARGUMENTS}
        message = {
            "role": "assistant",
            "content": "hi",
            "tool_calls": [{"id": "t", "type": "function", "function": call}],
        }
        return {
            "id": "c",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
        }

    def chat_events(self):
        first = {"index": 0, "id": "t", "type": "function"}
        for delta, reason in (
            ({"role": "assistant", "content": "hi"}, None),
            ({"tool_calls": [{**first, "function": {"name": "read", "arguments": ""}}]}, None),
            ({"tool_calls": [{"index": 0, "function": {"arguments": '{"path"'}}]}, None),
            ({"tool_calls": [{"index": 0, "function": {"arguments": ': "a.txt"}'}}]}, None),
            ({}, "tool_calls"),
        ):
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            yield {
                "id": "c",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [choice],
            }

    def response(self) -> dict:
        call = {"type": "function_call", "id": "f", "call_id": "t", "name": "read"}
        return {
            "id": "r",
            "object": "response",
            "created_at": 1,
            "model": "m",
            "status": "completed",
            "output": [{**call, "arguments": ARGUMENTS, "status": "completed"}],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 9,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 1,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 10,
            },
        }

    def response_events(self):
        start = {**self.response(), "output": [], "status": "in_progress", "usage": None}
        yield {"type": "response.created", "sequence_number": 0, "response": start}
        yield {"type": "response.completed", "sequence_number": 1, "response": self.response()}


@pytest.fixture
def server():
    http = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_address[1]}"
    http.shutdown()


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(_tracer, "_tracer", provider.get_tracer("test"))
    monkeypatch.setattr(_tracer, "_record_tool_calls", True)
    anthropic_patch.patch()
    openai_patch.patch()
    return exporter


def _anthropic(url, cls=anthropic.Anthropic):
    return cls(api_key="x", base_url=url, max_retries=0)


def _openai(url, cls=openai.OpenAI):
    return cls(api_key="x", base_url=f"{url}/v1", max_retries=0)


def anthropic_create(url):
    return _anthropic(url).messages.create(**ANTHROPIC).content[0].text


def anthropic_beta(url):
    return _anthropic(url).beta.messages.create(**ANTHROPIC).content[0].text


def anthropic_raw(url):
    return _anthropic(url).messages.with_raw_response.create(**ANTHROPIC).parse().content[0].text


def anthropic_events(url):
    stream = _anthropic(url).messages.create(**ANTHROPIC, stream=True)
    assert hasattr(stream, "response")
    return "".join(getattr(getattr(e, "delta", None), "text", "") for e in stream)


def anthropic_text_stream(url):
    with _anthropic(url).messages.stream(**ANTHROPIC) as stream:
        text = "".join(stream.text_stream)
        assert stream.get_final_message().content[1].input == {"path": "a.txt"}
    return text


async def anthropic_async(url):
    client = _anthropic(url, anthropic.AsyncAnthropic)
    return (await client.messages.create(**ANTHROPIC)).content[0].text


async def anthropic_async_events(url):
    client = _anthropic(url, anthropic.AsyncAnthropic)
    text = ""
    async with await client.messages.create(**ANTHROPIC, stream=True) as stream:
        async for event in stream:
            text += getattr(getattr(event, "delta", None), "text", "")
    return text


async def anthropic_async_text_stream(url):
    client = _anthropic(url, anthropic.AsyncAnthropic)
    async with client.messages.stream(**ANTHROPIC) as stream:
        return "".join([text async for text in stream.text_stream])


def chat_create(url):
    return _openai(url).chat.completions.create(**CHAT).choices[0].message.content


def chat_raw(url):
    raw = _openai(url).chat.completions.with_raw_response.create(**CHAT)
    return raw.parse().choices[0].message.content


def chat_events(url):
    stream = _openai(url).chat.completions.create(**CHAT, stream=True)
    assert hasattr(stream, "response")
    return "".join(chunk.choices[0].delta.content or "" for chunk in stream)


def chat_stream(url):
    with _openai(url).chat.completions.stream(**CHAT) as stream:
        return "".join(event.delta for event in stream if event.type == "content.delta")


async def chat_async(url):
    client = _openai(url, openai.AsyncOpenAI)
    return (await client.chat.completions.create(**CHAT)).choices[0].message.content


async def chat_async_raw(url):
    client = _openai(url, openai.AsyncOpenAI)
    raw = await client.chat.completions.with_raw_response.create(**CHAT)
    return raw.parse().choices[0].message.content


async def chat_async_events(url):
    client = _openai(url, openai.AsyncOpenAI)
    stream = await client.chat.completions.create(**CHAT, stream=True)
    return "".join([chunk.choices[0].delta.content or "" async for chunk in stream])


async def chat_async_stream(url):
    client = _openai(url, openai.AsyncOpenAI)
    async with client.chat.completions.stream(**CHAT) as stream:
        return "".join([e.delta async for e in stream if e.type == "content.delta"])


def response_create(url):
    return _openai(url).responses.create(**RESPONSE).output[0].name


def response_events(url):
    stream = _openai(url).responses.create(**RESPONSE, stream=True)
    return [event.type for event in stream][-1]


def response_stream(url):
    with _openai(url).responses.stream(**RESPONSE) as stream:
        return [event.type for event in stream][-1]


async def response_async(url):
    client = _openai(url, openai.AsyncOpenAI)
    return (await client.responses.create(**RESPONSE)).output[0].name


async def response_async_events(url):
    client = _openai(url, openai.AsyncOpenAI)
    stream = await client.responses.create(**RESPONSE, stream=True)
    return [event.type async for event in stream][-1]


# OpenAI leaves the usage out of a chat stream unless the program asks for it
CHAT_STREAMS = [chat_events, chat_stream, chat_async_events, chat_async_stream]
PROGRAMS = {
    **dict.fromkeys(
        [
            anthropic_create,
            anthropic_beta,
            anthropic_raw,
            anthropic_events,
            anthropic_text_stream,
            anthropic_async,
            anthropic_async_events,
            anthropic_async_text_stream,
            chat_create,
            chat_raw,
            chat_async,
            chat_async_raw,
            *CHAT_STREAMS,
        ],
        "hi",
    ),
    **dict.fromkeys([response_create, response_async], "read"),
    **dict.fromkeys(
        [response_events, response_stream, response_async_events], "response.completed"
    ),
}


@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.__name__)
async def test_call_works_and_is_recorded_once(program, server, spans) -> None:
    result = program(server)
    if hasattr(result, "__await__"):
        result = await result
    assert result == PROGRAMS[program]

    gc.collect()
    recorded = spans.get_finished_spans()
    [call] = [span for span in recorded if span.name.startswith("gen_ai.chat")]
    [tool] = [span for span in recorded if span.name.startswith("execute_tool")]
    assert tool.attributes["gen_ai.tool.name"] == "read"
    assert json.loads(tool.attributes["gen_ai.tool.call.arguments"]) == {"path": "a.txt"}
    tokens = None if program in CHAT_STREAMS else 10
    assert call.attributes.get("gen_ai.usage.total_tokens") == tokens


async def test_leaving_a_stream_early_records_the_call_without_its_tools(server, spans) -> None:
    for event in _anthropic(server).messages.create(**ANTHROPIC, stream=True):
        break
    with _anthropic(server).messages.stream(**ANTHROPIC) as stream:
        next(stream)
    client = _openai(server, openai.AsyncOpenAI)
    chunks = await client.chat.completions.create(**CHAT, stream=True)
    await chunks.__anext__()
    await chunks.close()
    with _openai(server).chat.completions.create(**CHAT, stream=True) as chunks:
        next(chunks)

    del event, chunks, stream
    gc.collect()
    names = [span.name for span in spans.get_finished_spans()]
    assert len(names) == 4 and not [n for n in names if n.startswith("execute_tool")]


async def test_errors_reach_the_program_and_are_recorded(server, spans) -> None:
    fails = {"model": "fails"}
    with pytest.raises(anthropic.InternalServerError):
        with _anthropic(server).messages.stream(**{**ANTHROPIC, **fails}):
            pass
    with pytest.raises(anthropic.InternalServerError):
        client = _anthropic(server, anthropic.AsyncAnthropic)
        async with client.messages.stream(**{**ANTHROPIC, **fails}):
            pass
    with pytest.raises(openai.InternalServerError):
        await _openai(server, openai.AsyncOpenAI).responses.create(**{**RESPONSE, **fails})

    recorded = spans.get_finished_spans()
    assert [s.attributes["error.type"] for s in recorded] == ["InternalServerError"] * 3


def test_a_recording_problem_never_reaches_the_program(server, spans, monkeypatch) -> None:
    def broken(*_args):
        raise RuntimeError("recording broke")

    monkeypatch.setattr(_tracer, "record_tool_call", broken)
    monkeypatch.setattr(anthropic_patch._Reader, "add", broken)
    assert anthropic_create(server) == "hi"
    assert anthropic_events(server) == "hi"
    assert len(spans.get_finished_spans()) == 2


async def test_a_body_the_program_reads_itself_is_left_alone(server, spans) -> None:
    with _anthropic(server).messages.with_streaming_response.create(**ANTHROPIC) as reply:
        assert json.loads(b"".join(reply.http_response.iter_raw()))["id"] == "m"
    completions = _openai(server, openai.AsyncOpenAI).chat.completions
    async with completions.with_streaming_response.create(**CHAT) as reply:
        body = b"".join([part async for part in reply.http_response.aiter_raw()])
        assert json.loads(body)["id"] == "c"
    assert [s.name for s in spans.get_finished_spans()] == ["gen_ai.chat m"] * 2


def test_patching_twice_records_once(server, spans) -> None:
    anthropic_patch.patch()
    assert anthropic_create(server) == "hi"
    names = sorted(span.name for span in spans.get_finished_spans())
    assert names == ["execute_tool read", "gen_ai.chat m"]
