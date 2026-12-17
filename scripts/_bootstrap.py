"""Puts src/ on sys.path, so `python scripts/<name>.py` works without installing anything."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
