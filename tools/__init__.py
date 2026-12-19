"""Command-line tools. Importing this package (``python -m tools.<name>``) puts ``src/`` on the path."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
