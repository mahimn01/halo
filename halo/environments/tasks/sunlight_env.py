"""Registers the `sunlight` environment (SUNLIGHT, projects/sunlight). Imported at the end of registry.py."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3] / "projects" / "sunlight"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import sunlight.halo_env  # noqa: E402,F401  (calls register_environment)
