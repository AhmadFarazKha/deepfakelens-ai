"""DeepfakeLens AI — multimodal media-authenticity triage with transparent
per-signal evidence (synthetic-data evaluation; see README)."""
from .detector import WEIGHTS, analyse, fuse
from .signals import all_signals

__version__ = "1.0.0"
__all__ = ["WEIGHTS", "analyse", "fuse", "all_signals", "__version__"]
