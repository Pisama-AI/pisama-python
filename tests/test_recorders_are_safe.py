"""No recorder may break or hold up the program that it records.

``recorded_programs.py`` has a small program for each recorder. Here every function of
Pisama that runs inside such a program fails once, and the server fails in every way it can.
The program must return or raise the same as without Pisama, and take no longer.

A new recorder needs a line in ``COVERED_BY`` and with it a program.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import pisama
from pisama._safe import EXIT_LIMIT
from pisama.auto.patches import _PATCHABLE

from .recorded_programs import PROGRAMS
from .test_auto_recording import _Model

PROGRAM = str(Path(__file__).with_name("recorded_programs.py"))

# Every recorder, and the program that uses it
COVERED_BY = {
    "patched anthropic": "auto",
    "patched openai": "auto",
    "pisama.auto.init": "auto",
    "pisama.auto.run": "auto",
    "pisama.auto._tracer.PisamaPlatformExporter": "auto",
    "pisama.auto._tracer._LocalCollectorExporter": "watch",
    "pisama.adapters.langgraph.LangGraphTracer": "langgraph",
    "pisama.agents.hooks.pre_tool_use.PreToolUseHook": "hooks",
    "pisama.agents.hooks.pre_tool_use.pre_tool_use_hook": "hooks",
    "pisama.agents.hooks.post_tool_use.PostToolUseHook": "hooks",
    "pisama.agents.hooks.post_tool_use.post_tool_use_hook": "hooks",
    "pisama.agents.openhands_adapter.OpenHandsEventStreamAdapter": "openhands",
}
# Found by _recorders(), but they record nothing
NO_RECORDERS = {
    "pisama.auto.is_initialized",
    "pisama.agents.indication.on_indication",  # registers a callback of the program itself
}


def _recorders() -> set[str]:
    """What looks like something that a program or its framework calls while it runs."""
    found = {f"patched {library}" for library in _PATCHABLE}
    for module in pkgutil.walk_packages(pisama.__path__, "pisama."):
        if "watch_site" in module.name or module.name.endswith("__main__"):
            continue
        for name, thing in vars(importlib.import_module(module.name)).items():
            if getattr(thing, "__module__", None) != module.name:
                continue
            if inspect.isclass(thing):
                bases = {base.__name__ for base in thing.__mro__[1:]}
                calls = [m for m in dir(thing) if m.startswith("on_")]
                ours = (
                    calls
                    or name.endswith(("Hook", "Tracer", "Exporter", "Processor", "Callback"))
                    or bases & {"SpanExporter", "SpanProcessor", "BaseCallbackHandler"}
                )
            else:
                ours = inspect.isroutine(thing) and name.startswith("on_") or name.endswith("_hook")
            if ours:
                found.add(f"{module.name}.{name}")
    auto = importlib.import_module("pisama.auto")
    found |= {
        f"pisama.auto.{name}"
        for name, thing in vars(auto).items()
        if inspect.isroutine(thing) and thing.__module__ == "pisama.auto" and name[0] != "_"
    }
    return found


def test_every_recorder_has_a_program() -> None:
    new = _recorders() - set(COVERED_BY) - NO_RECORDERS
    assert not new, f"Add {new} to COVERED_BY, and a program that uses it to recorded_programs.py"
    assert set(COVERED_BY.values()) == set(PROGRAMS)


class _Server(BaseHTTPRequestHandler):
    """Pisama's server, which fails as the first part of the path says."""

    def log_message(self, *_args: object) -> None:
        pass

    def do_POST(self) -> None:
        kind = self.path.split("/")[1]
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        status, headers, body = 200, {}, b'{"access_token": "t", "expires_in": 600}'
        if kind == "hangs":
            time.sleep(60)
        elif kind == "slow":
            time.sleep(0.5)
        elif kind == "refuses":
            status, body = 401, b'{"detail": "Invalid API key"}'
        elif kind == "busy":
            status, headers, body = 429, {"Retry-After": "3600"}, b"{}"
        elif kind == "broken":
            status, body = 500, b"Internal Server Error"
        elif kind == "rubbish":
            body = b"<html>\xff\xfe not what you asked for"
        elif kind == "odd":
            body = b'["a list", 7, null]'
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.do_POST()


def _serve(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    server.handle_error = lambda *_: None  # type: ignore[method-assign]  # a client that left
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture(scope="module")
def model() -> Iterator[str]:
    yield from _serve(_Model)


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    yield from _serve(_Server)


def _python(job: str, *how: str) -> tuple[list[dict], str, float]:
    command = [sys.executable, PROGRAM, job, *how]
    ran = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert ran.returncode == 0, ran.stderr[-3000:]
    return [json.loads(line) for line in ran.stdout.splitlines()], ran.stderr, time.time()


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Python 3.10 does not give a function's full name"
)
@pytest.mark.parametrize(
    ("program", "ending"),
    [
        ("auto", "odd"),
        ("watch", "crash"),
        ("langgraph", "ok"),
        ("langgraph", "crash"),
        ("langgraph", "limit"),
        ("hooks", "ok"),
        ("openhands", "ok"),
    ],
)
def test_a_fault_anywhere_in_pisama_changes_nothing(
    program: str, ending: str, model: str, server: str
) -> None:
    results, _, _ = _python("faults", program, ending, model, f"{server}/works")
    changed = [f"{r['place']} call {r.get('turn')}: {r['said']}" for r in results if not r["same"]]
    assert not changed, "\n".join(changed)
    # The faults did happen
    assert sum(r["hit"] for r in results) > {"openhands": 5}.get(program, 25)


@pytest.mark.parametrize("program", ["auto", "watch", "langgraph"])
@pytest.mark.parametrize(
    "fault", ["down", "hangs", "slow", "refuses", "busy", "broken", "rubbish", "odd"]
)
def test_a_failing_server_changes_nothing(
    program: str, fault: str, model: str, server: str
) -> None:
    if fault == "down":
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            address = f"http://127.0.0.1:{free.getsockname()[1]}"
    else:
        address = f"{server}/{fault}"
    (alone,), _, _ = _python("run", program, "ok", model, "")
    (ours,), errors, ended = _python("run", program, "ok", model, address)
    assert ours["said"] == alone["said"]
    assert "Traceback" not in errors.split("Your program goes on.")[0]
    assert ours["took"] < alone["took"] + 1
    # Only a server that doesn't answer may hold up the end of the program, and not for long
    assert ended - ours["at"] < {"hangs": EXIT_LIMIT, "slow": EXIT_LIMIT}.get(fault, 0) + 1.5
