"""Split-conformal p-values and Benjamini-Hochberg correction.

This machinery serves Layer 2 only (SPEC.md §9-A1): it is the one place
in the package where a statistical guarantee is claimed. Layer 1 rules
never touch these functions.
"""
from __future__ import annotations

import numpy as np


def conformal_p_two_sided(cal_values: np.ndarray, value: float) -> float:
    """Two-sided split-conformal p-value: deviation from the calibration
    median, as in the PART-AD pilots. NaN value or empty calibration
    returns NaN (no evidence — never a flag)."""
    cal = cal_values[np.isfinite(cal_values)]
    if not np.isfinite(value) or len(cal) == 0:
        return float("nan")
    med = np.median(cal)
    dev = abs(value - med)
    cal_dev = np.abs(cal - med)
    return float((1.0 + np.sum(cal_dev >= dev)) / (len(cal) + 1.0))


def benjamini_hochberg(p_values: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """BH at level q. Returns (rejected, adjusted_p) aligned with input.
    NaN p-values are never rejected and keep adjusted p = NaN."""
    p = np.asarray(p_values, dtype=float)
    rejected = np.zeros(len(p), dtype=bool)
    adjusted = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return rejected, adjusted
    order = np.argsort(pv)
    ranked = pv[order]
    adj_ranked = ranked * m / (np.arange(m) + 1)
    adj_ranked = np.minimum.accumulate(adj_ranked[::-1])[::-1]
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)
    adj = np.empty(m)
    adj[order] = adj_ranked
    adjusted[valid] = adj
    rejected[valid] = adj <= q
    return rejected, adjusted
