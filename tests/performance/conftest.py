"""Bootstrap for the repository-root performance test suite.

The backend package lives in ``backend/``; add it to ``sys.path`` so the
benchmarks can import ``app.*`` without installing the package.
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
