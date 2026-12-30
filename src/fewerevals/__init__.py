"""FewerEvals. High-level run() defaults to exact threshold decisions."""

from .core import Row, Record, Report, paired, repeated, audit, replay
from .data import load, pair, demo
from .runtime import run
from .metrics import compare

__version__ = "2.0.0rc2"
__all__ = [
    "load",
    "pair",
    "demo",
    "run",
    "compare",
    "Row",
    "Record",
    "Report",
    "paired",
    "repeated",
    "audit",
    "replay",
]
