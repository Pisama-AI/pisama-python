"""The live hooks inside the real Claude Agent SDK.

The SDK and the Claude Code program it starts are real, and so are the commands.
Only the model is scripted: a local server answers in its place, so no run costs
anything or leaves the machine.
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pisama.agents import (
    configure_bridge,
    create_check_tool,
    get_bridge,
    post_tool_use_hook,
    pre_tool_use_hook,
)

sdk = pytest.importorskip("claude_agent_sdk")


class _ScriptedModel(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        self._json({})

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if "count_tokens" in self.path:
            return self._json({"input_tokens": 10})
        script, seen = self.server.script, self.server.seen  # type: ignore[attr-defined]
        seen.append(body)
        block = script.pop(0) if script and body.get("tools") else {"type": "text", "text": "ok"}
        block = dict(block)
        is_tool = block["type"] == "tool_use"
        if is_tool:
            block["id"] = f"toolu_{len(seen)}"
        stop = "tool_use" if is_tool else "end_turn"
        message = {
            "id": f"msg_{len(seen)}",
            "type": "message",
            "role": "assistant",
            "model": body.get("model"),
            "content": [block],
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        if not body.get("stream"):
            return self._json(message)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self._event("message_start", message={**message, "content": [], "stop_reason": None})
        if is_tool:
            start, delta = {**block, "input": {}}, {
                "type": "input_json_delta",
                "partial_json": json.dumps(block["input"]),
            }
        else:
            start, delta = {"type": "text", "text": ""}, {
                "type": "text_delta",
                "text": block["text"],
            }
        self._event("content_block_start", index=0, content_block=start)
        self._event("content_block_delta", index=0, delta=delta)
        self._event("content_block_stop", index=0)
        self._event(
            "message_delta",
            delta={"stop_reason": stop, "stop_sequence": None},
            usage={"output_tokens": 5},
        )
        self._event("message_stop")

    def _event(self, kind: str, **data) -> None:
        self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())

    def _json(self, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _bash(command: str) -> dict:
    return {
        "type": "tool_use",
        "name": "Bash",
        "input": {"command": command, "description": "test"},
    }


@pytest.fixture
def run_agent(tmp_path: Path, monkeypatch):
    for name in list(os.environ):
        if name.startswith(("CLAUDE", "ANTHROPIC", "PISAMA")):
            monkeypatch.delenv(name)
    home = tmp_path / "home"
    home.mkdir()

    async def run(script: list[dict], **options) -> str:
        """Run the agent and return everything the model was sent, as text."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ScriptedModel)
        server.script, server.seen = list(script), []  # type: ignore[attr-defined]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        errors: list[str] = []
        try:
            settings = {
                "cwd": str(tmp_path),
                "allowed_tools": ["Bash"],
                "setting_sources": [],
                "stderr": errors.append,
                "env": {
                    "HOME": str(home),
                    "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_address[1]}",
                    "ANTHROPIC_API_KEY": "not-a-key",
                    "NO_PROXY": "127.0.0.1",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                },
                "hooks": {
                    "PreToolUse": [sdk.HookMatcher(hooks=[pre_tool_use_hook])],
                    "PostToolUse": [sdk.HookMatcher(hooks=[post_tool_use_hook])],
                },
                **options,
            }
            async for _ in sdk.query(prompt="go", options=sdk.ClaudeAgentOptions(**settings)):
                pass
        finally:
            server.shutdown()
        assert not [e for e in errors if "hook" in e.lower()], errors
        assert not server.script, "the agent stopped before the script ended"  # type: ignore[attr-defined]
        return json.dumps(server.seen[-1]["messages"])  # type: ignore[attr-defined]

    yield run
    configure_bridge()


async def test_repeated_call_is_stopped_and_the_agent_carries_on(run_agent, tmp_path) -> None:
    configure_bridge(timeout_ms=5000)
    log = tmp_path / "log.txt"
    again = _bash(f"echo again >> {log}")

    seen = await run_agent([again] * 6 + [_bash(f"echo other >> {log}")])

    assert log.read_text().split() == ["again"] * 4 + ["other"]
    assert "Pisama stopped this call: Tool 'Bash' repeated 5x consecutively" in seen


async def test_different_calls_are_left_alone(run_agent, tmp_path) -> None:
    configure_bridge(timeout_ms=5000)
    log = tmp_path / "log.txt"

    seen = await run_agent([_bash(f"echo {i} >> {log}") for i in range(8)])

    assert log.read_text().split() == [str(i) for i in range(8)]
    assert "Pisama" not in seen


async def test_warning_reaches_the_model_when_blocking_is_off(run_agent, tmp_path) -> None:
    configure_bridge(timeout_ms=5000, enable_blocking=False)
    log = tmp_path / "log.txt"

    seen = await run_agent([_bash(f"echo again >> {log}")] * 6)

    assert log.read_text().split() == ["again"] * 6
    assert "[Pisama: Warning]" in seen
    assert "[Pisama: Recovery Guidance]" in seen


async def test_check_tool_runs_in_the_sdk(run_agent) -> None:
    server = sdk.create_sdk_mcp_server("pisama", tools=[sdk.SdkMcpTool(**create_check_tool())])
    name = "mcp__pisama__pisama_check"
    call = {"type": "tool_use", "name": name, "input": {"output": "Paris"}}

    seen = await run_agent([call], mcp_servers={"pisama": server}, allowed_tools=[name], hooks=None)

    assert "detectors_run" in seen


async def test_a_failed_tool_is_seen_as_failed(run_agent) -> None:
    configure_bridge(timeout_ms=5000)
    hooks = {
        "PostToolUse": [sdk.HookMatcher(hooks=[post_tool_use_hook])],
        "PostToolUseFailure": [sdk.HookMatcher(hooks=[post_tool_use_hook])],
    }

    await run_agent([_bash("echo fine"), _bash("echo broken >&2; exit 3")], hooks=hooks)

    *_, session = get_bridge().sessions._sessions.values()
    broken, fine = session.recent_spans  # newest first
    assert fine.status.value == "ok"
    assert broken.status.value == "error"
    assert "broken" in broken.error_message
