"""Make ``experiments/`` importable so tests can exercise the CLI entry point."""
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_GPU_SIM", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
