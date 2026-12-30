"""Starts recording in the Python program that `pisama watch` runs.

`pisama watch` puts this folder first on PYTHONPATH, and Python imports
`sitecustomize` by itself at startup. It must never stop the user's program.
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _here]

# Run the sitecustomize this one hides, if the environment has its own.
_this = sys.modules.pop("sitecustomize", None)
try:
    import sitecustomize  # noqa: F401
except ImportError:
    # Python needs an entry here once this file has run.
    if _this is not None:
        sys.modules["sitecustomize"] = _this

if os.environ.get("PISAMA_WATCH_ENDPOINT"):
    try:
        from pisama.collector._bootstrap import start

        start(os.environ["PISAMA_WATCH_ENDPOINT"])
    except Exception as exc:
        # Child processes inherit the environment, so say this once.
        if not os.environ.get("PISAMA_WATCH_WARNED"):
            os.environ["PISAMA_WATCH_WARNED"] = "1"
            print(
                f"Pisama Watch can't record this program: {exc}. "
                'Run: pip install "pisama[auto]" in the environment that runs it.',
                file=sys.stderr,
            )
