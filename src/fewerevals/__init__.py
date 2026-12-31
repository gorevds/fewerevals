"""FewerEvals. High-level run() defaults to exact threshold decisions."""

from .core import (
    DEPENDENCE,
    PREFIX_RULES,
    Row,
    Record,
    Report,
    paired,
    repeated,
    audit,
    replay,
)
from .calibration import effective_level
from .data import load, pair, demo
from .runtime import run
from .metrics import compare

__version__ = "2.0.0rc3"
__all__ = [
    "DEPENDENCE",
    "PREFIX_RULES",
    "effective_level",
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
