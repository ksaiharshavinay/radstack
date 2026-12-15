"""Frame representation and the statistic functions shared by calibration
and scoring. Every statistic is a pure function of a frame's arrays plus
the frozen column metadata (PSI bins / reference proportions) built at
fit time, so calibration windows and scored frames are measured with
exactly the same yardstick.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PSI_FLOOR = 1e-4


@dataclass
class ColumnMeta:
    """Frozen per-column reference information (built once, at fit)."""

    name: str
    kind: str  # "numeric" | "categorical"
    # numeric: quantile bin edges (len = n_bins + 1); categorical: category labels
    bin_edges: np.ndarray | None = None
    categories: list[str] | None = None
    # reference proportions over bins (numeric) or categories + 1 "other" bin:
    # global, and per slice (a slice is compared against its OWN reference
    # distribution — against the global one, every clean slice of a
    # heterogeneous column would "shift")
    ref_props: np.ndarray | None = None
    ref_props_by_slice: dict[str, np.ndarray] | None = None


@dataclass
class FrameData:
    slices: np.ndarray  # str, partition values
    numeric: dict[str, np.ndarray] = field(default_factory=dict)
    categorical: dict[str, np.ndarray] = field(default_factory=dict)
    row_hash: np.ndarray | None = None  # uint64 per row, over ALL columns

    def __len__(self) -> int:
        return len(self.slices)

    def take(self, idx: np.ndarray) -> "FrameData":
        return FrameData(
            slices=self.slices[idx],
            numeric={k: v[idx] for k, v in self.numeric.items()},
            categorical={k: v[idx] for k, v in self.categorical.items()},
            row_hash=self.row_hash[idx] if self.row_hash is not None else None,
        )


def frame_from_df(df: pd.DataFrame, partition_col: str,
                  skip_cols: tuple[str, ...] = (),
                  duplicate_keys: tuple[str, ...] | None = None) -> FrameData:
    """Split a dataframe into slices / numeric / categorical arrays and
    hash every row for duplicate detection.

    Duplicate identity (SPEC.md §9-A3): if ``duplicate_keys`` is given, the
    hash covers exactly those columns (a row duplicates another when they
    share key values); otherwise it covers all non-partition columns
    (exact-row identity).
    """
    if partition_col not in df.columns:
        raise ValueError(f"partition column {partition_col!r} not in dataframe")
    slices = df[partition_col].astype(str).to_numpy()
    numeric: dict[str, np.ndarray] = {}
    categorical: dict[str, np.ndarray] = {}
    for col in df.columns:
        if col == partition_col or col in skip_cols:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            numeric[str(col)] = s.to_numpy(dtype=float)
        else:
            categorical[str(col)] = s.astype(str).to_numpy()
    if duplicate_keys is not None:
        missing = [c for c in duplicate_keys if c not in df.columns]
        if missing:
            raise ValueError(f"duplicate_keys not in dataframe: {missing}")
        hash_cols = list(duplicate_keys)
    else:
        hash_cols = [c for c in df.columns
                     if c != partition_col and c not in skip_cols]
    row_hash = pd.util.hash_pandas_object(df[hash_cols], index=False).to_numpy()
    return FrameData(slices=slices, numeric=numeric, categorical=categorical,
                     row_hash=row_hash)


def _props(idx: np.ndarray, n_bins: int) -> np.ndarray:
    valid = idx[idx >= 0]
    if len(valid) == 0:
        return np.full(n_bins, np.nan)
    props = np.bincount(valid, minlength=n_bins).astype(float)
    return props / props.sum()


def build_meta(frame: FrameData, slice_labels: list[str],
               n_bins: int = 10) -> dict[str, ColumnMeta]:
    """Build frozen column metadata from the reference frame: binning plus
    global and per-slice reference proportions for PSI."""
    meta: dict[str, ColumnMeta] = {}
    for name, values in frame.numeric.items():
        valid = values[np.isfinite(values)]
        if len(valid) == 0:
            meta[name] = ColumnMeta(
                name=name, kind="numeric",
                bin_edges=np.array([-np.inf, np.inf]),
                ref_props=np.array([1.0]),
                ref_props_by_slice={s: np.array([1.0]) for s in slice_labels})
            continue
        qs = np.quantile(valid, np.linspace(0, 1, n_bins + 1))
        edges = np.unique(qs)
        edges[0], edges[-1] = -np.inf, np.inf
        if len(edges) < 3:  # (near-)constant column: two bins suffice
            edges = np.array([-np.inf, np.inf])
        m = ColumnMeta(name=name, kind="numeric", bin_edges=edges)
        idx = _bin_index(values, m)
        nb = len(edges) - 1
        m.ref_props = _props(idx, nb)
        m.ref_props_by_slice = {
            s: _props(idx[frame.slices == s], nb) for s in slice_labels}
        meta[name] = m
    for name, values in frame.categorical.items():
        cats, counts = np.unique(values, return_counts=True)
        order = np.argsort(-counts)
        cat_list = [str(c) for c in cats[order][:50]]
        m = ColumnMeta(name=name, kind="categorical", categories=cat_list)
        idx = _bin_index(values, m)
        nb = len(cat_list) + 1  # + "other/unseen"
        m.ref_props = _props(idx, nb)
        m.ref_props_by_slice = {
            s: _props(idx[frame.slices == s], nb) for s in slice_labels}
        meta[name] = m
    return meta


def _bin_index(values: np.ndarray, m: ColumnMeta) -> np.ndarray:
    """Bin index per value; -1 for NaN (numeric) — excluded from proportions."""
    if m.kind == "numeric":
        idx = np.searchsorted(m.bin_edges, values, side="right") - 1
        idx = np.where(np.isfinite(values), idx, -1)
        return idx
    lut = {c: i for i, c in enumerate(m.categories)}
    other = len(m.categories)
    return np.array([lut.get(v, other) for v in values], dtype=int)


def _psi(frame_props: np.ndarray, ref_props: np.ndarray) -> float:
    p = np.maximum(frame_props, PSI_FLOOR)
    r = np.maximum(ref_props, PSI_FLOOR)
    return float(np.sum((p - r) * np.log(p / r)))


def _monitored_set(target_col) -> set:
    if target_col is None:
        return set()
    if isinstance(target_col, str):
        return {target_col}
    return set(target_col)


def _clip_for(slice_mean_clip, name):
    if isinstance(slice_mean_clip, dict):
        return slice_mean_clip.get(name)
    return slice_mean_clip


def compute_stats(frame: FrameData, meta: dict[str, ColumnMeta],
                  slice_labels: list[str], target_col,
                  min_slice_rows: int = 10,
                  psi_min_slice_rows: int = 10,
                  median_min_slice_rows: int = 10,
                  dup_min_slice_rows: int = 0,
                  slice_mean_clip=None
                  ) -> dict[tuple, float]:
    """All layer statistics for one frame.

    Keys: (statistic, slice|None, column|None) as in SPEC.md §2.
    Statistics that cannot be computed (slice too small, no valid values)
    are NaN — callers treat NaN as "no evidence", never as a flag.

    Per-statistic support floors (SPEC §9-A8): a per-slice Layer-1
    statistic is only computed when the slice has at least the floor's
    rows in this frame — PSI needs enough rows to fill its bins,
    medians and duplicate rates need enough rows to be stable. The
    Layer-2 slice mean keeps the generic ``min_slice_rows``.
    """
    out: dict[tuple, float] = {}
    n = len(frame)
    if n == 0:
        return out
    slices = frame.slices

    # --- duplicate rate (global + per slice) ---
    if frame.row_hash is not None:
        _, inverse, cnts = np.unique(frame.row_hash, return_inverse=True,
                                     return_counts=True)
        is_dup_row = cnts[inverse] >= 2
        out[("duplicate_rate", None, None)] = float(is_dup_row.mean())
    else:
        is_dup_row = np.zeros(n, dtype=bool)
        out[("duplicate_rate", None, None)] = float("nan")

    # --- per-slice volume (share of rows) ---
    # Per-slice duplicate rate is duplication WITHIN the slice (SPEC
    # §9-A9): a slice's finding answers "is this slice's own data
    # duplicated", which is what within-slice duplication defects
    # inject. The global finding above keeps the whole-frame identity.
    for s in slice_labels:
        mask = slices == s
        k = int(mask.sum())
        out[("slice_volume", s, None)] = k / n
        if k < dup_min_slice_rows or k == 0:
            out[("duplicate_rate", s, None)] = float("nan")
            continue
        if frame.row_hash is not None:
            _, inv_s, cnts_s = np.unique(frame.row_hash[mask],
                                         return_inverse=True,
                                         return_counts=True)
            out[("duplicate_rate", s, None)] = float((cnts_s[inv_s] >= 2).mean())
        else:
            out[("duplicate_rate", s, None)] = float("nan")

    # --- G3 PSI (global + per slice, every column) ---
    columns: list[tuple[str, np.ndarray]] = (
        [(name, vals) for name, vals in frame.numeric.items()]
        + [(name, vals) for name, vals in frame.categorical.items()]
    )
    for name, values in columns:
        m = meta[name]
        idx = _bin_index(values, m)
        n_bins = len(m.ref_props)
        valid = idx >= 0
        if valid.sum() == 0:
            out[("psi", None, name)] = float("nan")
        else:
            props = np.bincount(idx[valid], minlength=n_bins).astype(float)
            props /= props.sum()
            out[("psi", None, name)] = _psi(props, m.ref_props)
        for s in slice_labels:
            mask = (slices == s) & valid
            ref_s = (m.ref_props_by_slice or {}).get(s)
            if mask.sum() < psi_min_slice_rows or ref_s is None \
                    or not np.isfinite(ref_s).all():
                out[("psi", s, name)] = float("nan")
                continue
            props = np.bincount(idx[mask], minlength=n_bins).astype(float)
            props /= props.sum()
            out[("psi", s, name)] = _psi(props, ref_s)

    # --- G4 slice medians (numeric columns) + Layer-2 slice target mean ---
    for name, values in frame.numeric.items():
        for s in slice_labels:
            mask = slices == s
            v = values[mask]
            v = v[np.isfinite(v)]
            # The Layer-2 slice mean is governed by min_slice_rows
            # alone (SPEC §9-A13): it must be set independently of the
            # median floor below — calibration (slice_mean_volume)
            # computes it at this support, and scoring must measure
            # the same yardstick.
            if name in _monitored_set(target_col):
                # v1.6 (SPEC §9-A26): the Layer-2 slice mean is
                # the mean of the reference-winsorised values
                # when clip bounds are supplied. The clipped
                # copy is used ONLY here — v itself stays raw
                # for the slice_median below (round-2 Opus
                # review F1: the first implementation clipped
                # v in place and silently winsorised the
                # target column's median at score time, whose
                # baseline and thresholds are calibrated raw).
                _clip = _clip_for(slice_mean_clip, name)
                vm = np.clip(v, _clip[0], _clip[1]) \
                    if _clip is not None else v
                out[("slice_mean", s, name)] = (
                    float(np.mean(vm)) if len(vm) >= min_slice_rows
                    else float("nan"))
            if len(v) < median_min_slice_rows:
                out[("slice_median", s, name)] = float("nan")
                continue
            out[("slice_median", s, name)] = float(np.median(v))
    return out


def slice_mean_volume(frame: FrameData, slice_labels: list[str],
                      target_col,
                      min_slice_rows: int = 10,
                      clip=None
                      ) -> dict[tuple, float]:
    """The Layer-2 statistics only — the cheap path used for the
    hundreds of calibration windows, where the full Layer-1 statistic set
    would be wasted work.

    Keys: ("slice_mean", slice, column) for each monitored column
    (target_col may be a name, a sequence of names, or None/empty),
    ("slice_volume", slice, None). clip may be one (lo, hi) tuple
    or a {column: tuple|None} mapping.
    """
    out: dict[tuple, float] = {}
    n = len(frame)
    if n == 0:
        return out
    cols = [target_col] if isinstance(target_col, str) else \
        list(target_col or [])
    for s in slice_labels:
        mask = frame.slices == s
        k = int(mask.sum())
        out[("slice_volume", s, None)] = k / n
        for col in cols:
            target = frame.numeric.get(col)
            if target is None or k < min_slice_rows:
                out[("slice_mean", s, col)] = float("nan")
                continue
            v = target[mask]
            v = v[np.isfinite(v)]
            c = _clip_for(clip, col)
            if c is not None:
                v = np.clip(v, c[0], c[1])
            out[("slice_mean", s, col)] = (
                float(np.mean(v)) if len(v) >= min_slice_rows
                else float("nan"))
    return out


def robust_baselines(frame: FrameData, slice_labels: list[str],
                     min_slice_rows: int = 10) -> dict[tuple, tuple[float, float]]:
    """Per (slice, numeric column) reference (median, robust scale) for the
    Layer-1 unit/range rule (SPEC.md §9-A3).

    scale = max(1.4826 * MAD, IQR / 1.349). Both terms are 0 for
    zero-inflated or discrete columns whose slice values are (near-)
    constant; scale == 0 is returned as-is and the rule treats it as the
    constant-column case rather than dividing by it.
    """
    out: dict[tuple, tuple[float, float]] = {}
    for name, values in frame.numeric.items():
        for s in slice_labels:
            v = values[frame.slices == s]
            v = v[np.isfinite(v)]
            if len(v) < min_slice_rows:
                out[(s, name)] = (float("nan"), float("nan"))
                continue
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            q1, q3 = np.quantile(v, [0.25, 0.75])
            scale = max(1.4826 * mad, float(q3 - q1) / 1.349)
            out[(s, name)] = (med, scale)
    return out
