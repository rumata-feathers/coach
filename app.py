"""Vercel entrypoint: exposes the Career Coach FastAPI ``app``.

Vercel's Python runtime looks for a top-level ``app`` in ``app.py``. The code
lives in a ``src/`` layout, so put ``src`` on the import path first; the
package resolves its prompts, config and frontend relative to this checkout.
Railway and local runs keep using ``career_coach.api.main:app`` directly.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from career_coach.api.main import app  # noqa: E402

__all__ = ["app"]
