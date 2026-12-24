"""Run the full DeepfakeLens demo: synthetic labelled clips -> validation
threshold tuning -> test evaluation -> outputs/ (measured.json, charts,
report)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepfakelens.cli import run_demo

if __name__ == "__main__":
    run_demo()
