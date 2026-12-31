"""Checks supplied by another installed package replace the built-in ones."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_SUPPLIER = """
from pisama_core.detection.base import BaseDetector
from pisama_core.detection.result import DetectionResult, FixType


class _Always(BaseDetector):
    description = "finds something in every trace"
    platforms = []

    def __init__(self, name):
        self.name = name
        super().__init__()

    async def detect(self, trace):
        return DetectionResult.issue_found(
            detector_name=self.name,
            severity=50,
            summary="from the supplier",
            fix_type=FixType.ESCALATE,
            fix_instruction="none",
        )


def detectors():
    return [_Always("injection"), _Always("persona_drift")]
"""
_BROKEN = "def detectors():\n    raise RuntimeError('wrong version')\n"
_TRACE = {
    "trace_id": "t",
    "spans": [
        {
            "span_id": "s",
            "name": "search",
            "kind": "tool",
            "start_time": "2026-01-01T00:00:00+00:00",
            "input_data": {"query": "weather in Helsinki"},
            "output_data": {"content": "sunny"},
        }
    ],
}


def _run(tmp_path: Path, supplier: str | None, code: str) -> subprocess.CompletedProcess[str]:
    """Run code with a really installed supplier package, or with none."""
    if supplier is not None:
        (tmp_path / "check_supplier.py").write_text(supplier)
        info = tmp_path / "check_supplier-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: check-supplier\nVersion: 1.0\n"
        )
        (info / "entry_points.txt").write_text(
            "[pisama.detectors]\ncheck-supplier = check_supplier:detectors\n"
        )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        check=True,
    )


_ANALYZE = f"""
import json
from pisama import analyze
trace = {_TRACE!r}
default = [(i.type, i.summary) for i in analyze(trace).issues]
named = [(i.type, i.summary) for i in analyze(trace, detectors=["persona_drift"]).issues]
from pisama_core.detection.registry import registry
print(json.dumps([default, named, type(registry.get("injection")).__module__]))
"""


def test_supplied_check_replaces_the_built_in_one(tmp_path: Path) -> None:
    default, named, shared = json.loads(_run(tmp_path, _SUPPLIER, _ANALYZE).stdout)
    # persona_drift is opt-in, so a supplied one is too.
    assert default == [["injection", "from the supplier"]]
    assert named == [["persona_drift", "from the supplier"]]
    assert shared.startswith("pisama_core.")  # the shared registry is untouched


def test_a_supplier_that_fails_leaves_the_built_in_checks(tmp_path: Path) -> None:
    done = _run(tmp_path, _BROKEN, _ANALYZE)
    assert json.loads(done.stdout)[0] == []
    assert "Could not load the checks in check-supplier" in done.stderr


def test_a_detector_the_program_registered_is_not_replaced(tmp_path: Path) -> None:
    code = """
from pisama_core.detection.detectors.injection import InjectionDetector
from pisama_core.detection.registry import registry
from pisama import analyze
own = InjectionDetector()
registry.register(own)
from pisama._addons import detector_registry
print(detector_registry().get("injection") is own)
"""
    assert _run(tmp_path, _SUPPLIER, code).stdout.strip() == "True"


@pytest.mark.parametrize(
    ("supplier", "expected"),
    [
        (_SUPPLIER, "From check-supplier: injection, persona_drift"),
        (None, 'pip install "pisama-detectors[semantic]"'),
    ],
)
def test_detectors_command_names_the_supplier_or_the_add_on(
    tmp_path: Path, supplier: str | None, expected: str
) -> None:
    code = (
        "import sys; sys.argv = ['pisama', 'detectors']\nfrom pisama.cli.main import main\nmain()"
    )
    if supplier is None and _add_on_installed():
        pytest.skip("pisama-detectors is installed here")
    assert expected in _run(tmp_path, supplier, code).stdout


def test_piped_analyze_output_has_no_hint(tmp_path: Path) -> None:
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(_TRACE))
    code = (
        f"import sys; sys.argv = ['pisama', 'analyze', {str(trace)!r}]\n"
        "from pisama.cli.main import main\nmain()"
    )
    done = _run(tmp_path, None, code)
    assert "Pisama Analysis" in done.stdout + done.stderr
    assert "pisama-detectors" not in done.stdout + done.stderr


def _add_on_installed() -> bool:
    from importlib.metadata import entry_points

    return bool(entry_points(group="pisama.detectors"))
