"""radstack — layered data-quality anomaly detection.

Layer 1: deterministic gates as rules with user-set thresholds (no
statistical guarantee). Layer 2: split-conformal slice monitoring with
rolling calibration (the only layer with an alpha guarantee).
See SPEC.md for the design and its pre-committed evaluation criteria.
"""
from .detector import LayeredDetector
from .types import Finding, ScoreReport

__version__ = "2.22.0"
__all__ = ["LayeredDetector", "Finding", "ScoreReport"]
