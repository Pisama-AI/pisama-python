"""`pisama watch` on real programs, with a local server in place of the model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest


class _Model(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls += 1  # type: ignore[attr-defined]
        path = "a.txt" if request["model"] == "loops" else f"{self.server.calls}.txt"  # type: ignore[attr-defined]
        if self.path.endswith("/messages"):
            reply = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": request["model"],
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": path}}
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 1},
            }
        else:
            function = {"name": "read_file", "arguments": json.dumps({"path": path})}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "t1", "type": "function", "function": function}],
            }
            reply = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": request["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            }
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def model_url():
    server = HTTPServer(("127.0.0.1", 0), _Model)
    server.calls = 0  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


ANTHROPIC = """
import anthropic
client = anthropic.Anthropic(api_key="not-a-key", base_url={url!r}, max_retries=0)
for _ in range(8):
    client.messages.create(
        model={model!r}, max_tokens=5, messages=[{{"role": "user", "content": "go"}}])
print("program finished")
"""
OPENAI = """
import openai
client = openai.OpenAI(api_key="not-a-key", base_url={url!r} + "/v1", max_retries=0)
for _ in range(8):
    client.chat.completions.create(
        model={model!r}, messages=[{{"role": "user", "content": "go"}}])
print("program finished")
"""


ASYNC = """
import anthropic, asyncio
async def main():
    client = anthropic.AsyncAnthropic(api_key="not-a-key", base_url={url!r}, max_retries=0)
    for _ in range(8):
        await client.messages.create(
            model={model!r}, max_tokens=5, messages=[{{"role": "user", "content": "go"}}])
asyncio.run(main())
print("program finished")
"""


def _watch(tmp_path: Path, source: str, *flags: str, python: tuple[str, ...] = (), **env: str):
    program = tmp_path / "program.py"
    program.write_text(source)
    cli = "from pisama.cli.main import main; main()"
    command = [sys.executable, "-c", cli, "watch", *flags, "--"]
    command += [*(python or (sys.executable,)), str(program)]
    result = subprocess.run(
        command,
        env={**os.environ, "NO_PROXY": "127.0.0.1", "COLUMNS": "200", **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result, " ".join(result.stdout.split())


@pytest.mark.parametrize(
    "source", [ANTHROPIC, OPENAI, ASYNC], ids=["anthropic", "openai", "async"]
)
def test_watch_finds_a_loop(tmp_path, model_url, source) -> None:
    result, output = _watch(tmp_path, source.format(url=model_url, model="loops"))
    assert "program finished" in output
    assert "Tool 'read_file' repeated 8x consecutively" in output, result.stderr
    assert result.returncode == 1


@pytest.mark.parametrize(
    "source", [ANTHROPIC, OPENAI, ASYNC], ids=["anthropic", "openai", "async"]
)
def test_watch_passes_a_healthy_run(tmp_path, model_url, source) -> None:
    result, output = _watch(tmp_path, source.format(url=model_url, model="works"))
    assert "No issues detected in 16 recorded calls" in output, result.stderr
    assert result.returncode == 0


def test_watch_ignores_the_proxy_for_its_own_collector(tmp_path, model_url) -> None:
    source = "import os; os.environ['NO_PROXY'] = '127.0.0.1'\n" + ANTHROPIC
    _, output = _watch(
        tmp_path,
        source.format(url=model_url, model="works"),
        HTTP_PROXY="http://127.0.0.1:9",
        NO_PROXY="",
    )
    assert "No issues detected in 16 recorded calls" in output


def test_watch_leaves_anthropic_streams_working(tmp_path) -> None:
    class Stream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            message = {"id": "m", "type": "message", "role": "assistant", "model": "m"}
            message |= {"content": [], "usage": {"input_tokens": 1, "output_tokens": 1}}
            for event in (
                {"type": "message_start", "message": message},
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "streamed reply"},
                },
                {"type": "content_block_stop", "index": 0},
                {"type": "message_stop"},
            ):
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

    server = HTTPServer(("127.0.0.1", 0), Stream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    source = f"""
import anthropic
url = "http://127.0.0.1:{server.server_address[1]}"
messages = [{{"role": "user", "content": "go"}}]
client = anthropic.Anthropic(api_key="not-a-key", base_url=url)
with client.messages.stream(model="m", max_tokens=5, messages=messages) as stream:
    print(*stream.text_stream)
"""
    result, output = _watch(tmp_path, source)
    server.shutdown()
    assert result.returncode == 0, result.stderr
    assert "streamed reply" in output


def test_watch_says_when_nothing_was_recorded(tmp_path) -> None:
    result, output = _watch(tmp_path, "print('hello')")
    assert "hello" in output
    assert "Nothing was recorded, so this run was not checked" in output
    assert "sitecustomize" not in result.stderr
    assert "No issues detected" not in output
    assert result.returncode == 0


def test_watch_says_when_the_program_cannot_be_recorded(tmp_path) -> None:
    # -S leaves out site-packages, like an environment without pisama[auto]
    source = "import sitecustomize\nprint('still runs')"
    result, output = _watch(tmp_path, source, python=(sys.executable, "-S"))
    assert "still runs" in output
    assert "can't record this program" in result.stderr
    assert "Nothing was recorded" in output


def test_watch_keeps_the_programs_exit_code_and_sitecustomize(tmp_path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import builtins; builtins.OWN_SITE = 'kept'")
    result, output = _watch(
        tmp_path, "import sys; print(OWN_SITE); sys.exit(3)", PYTHONPATH=str(site)
    )
    assert "kept" in output
    assert result.returncode == 3


def test_watch_says_that_the_program_failed(tmp_path, model_url) -> None:
    crash = ANTHROPIC.format(url=model_url, model="works") + "raise KeyError('item')\n"
    _, output = _watch(tmp_path, crash)
    assert "The program ended with exit code 1." in output
    killed = "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"
    _, output = _watch(tmp_path, killed)
    assert "The program was stopped by SIGTERM." in output
