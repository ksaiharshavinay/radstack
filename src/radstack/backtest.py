"""Backtest replay: run radstack and two incumbent-style baselines over
a historical dataset, batch by batch, and compare alert behaviour.

The replay protocol (the honest version of "try it on your own data"):

* The first ``calibration_batches`` batches are the reference. radstack
  is fit on them and on nothing else; a scored batch's rows never enter
  fit, and enter calibration only *after* that batch was scored, under
  the configured admission policy: ``clean_only`` (the v0.2/v0.3 rule —
  ``update()`` iff the batch scored clean and was not defect-injected)
  or ``screened`` (v0.4, SPEC §9-A12 — the detector's ``admit()``
  policy decides for every scored batch, injected ones included:
  production has no ground-truth labels, so the screens, not the
  harness, keep defect batches out; every decision is recorded).
  With ``temporal`` set, radstack is additionally fit with the batch
  column so its Layer 2 uses the temporal trend null (SPEC §9-A12).
* Every scored batch is first reduced to the frame all three detectors
  see: the defect (if any) is injected into the full batch, then the
  batch is subsampled, seeded, to ``window_size`` rows — the deployment
  unit radstack is built for. Baselines see the identical frame.
* The batch column is used for splitting only and is removed before
  scoring: a delivery-date column "shifts" trivially every batch and
  is not data.

The two baselines are *styles*, re-implemented here, not the tools
themselves:

* ``SliceMeanZBaseline`` — Elementary-style: per-slice mean of the
  target, z-scored against a trailing window of the last
  ``trailing_window`` batch means **including the batch being scored**
  (Elementary trains on the detection period by default). Including
  the current batch bounds a lone outlier's |z| at ~(n-1)/sqrt(n) of
  the window — the masking this design inherits is part of what the
  backtest measures, and a unit test pins the inclusion.
* ``GlobalMarginalBaseline`` — the global-config style of the
  marginal monitors: whole-frame target mean z-scored against its
  trailing window (current batch included, same convention), plus a
  PSI of the target against the pooled trailing window. No slices:
  by construction it cannot see a marginal-preserving swap.

Baselines absorb every scored batch into their trailing windows,
defected or not — again, that is how trailing-window tools behave in
production, and the contamination is disclosed wherever it matters.

Guarantee language (SPEC.md §9-A1) carries over unchanged: radstack's
Layer 2 α covers its own family only; every clean rate reported here
is an empirical measurement over the replay's clean period, decomposed
per layer, never a guarantee. The configured budget the headline
quotes is the detector's ``clean_budget``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .detector import LayeredDetector
from .types import ScoreReport

DEFECTS = ("D-A", "D-B", "D-C", "D-D", "D-E")

# v1.8 (SPEC §9-A28 revision): per-defect support floors
# for the displacement classification — the slice rows a
# scored batch must hold for the detector to compute the
# defect's matched statistic at all. The floors are read
# from the replay's detector (its min_slice_rows /
# median_min_slice_rows / dup_min_slice_rows) at replay
# time; these are the fallbacks for a detector double
# that does not carry them, equal to the LayeredDetector
# defaults.
_SUPPORT_FLOOR = {"D-A": 10, "D-B": 10, "D-C": 10,
                  "D-D": 50, "D-E": 50}


# ------------------------------------------------------------------ config

@dataclass
class BacktestConfig:
    partition_col: str
    target_col: str
    secondary_col: str | None = None       # needed only for D-E injection
    batch_col: str | None = None
    calibration_batches: int = 10
    alpha: float = 0.01                    # radstack Layer 2 level
    clean_budget: float = 0.02             # radstack configured budget
    window_size: int = 10_000              # scored-frame size
    max_reference_rows: int = 200_000      # fit-time cap on the reference
    duplicate_keys: tuple[str, ...] | None = None
    keys_monitored: bool = True
    seed: int = 0
    # v0.4 (SPEC §9-A12): temporal Layer-2 fit + admission policy.
    temporal: bool = False
    admission: str = "clean_only"          # "clean_only" | "screened"
    # Baselines:
    trailing_window: int = 14
    z_threshold: float = 3.0
    psi_threshold: float = 0.25
    # Extra LayeredDetector kwargs (n_windows, recalibrate_every, ...):
    detector_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.partition_col or not self.target_col:
            raise ValueError(
                "backtest requires partition_col and a named "
                "target_col (monitored column); auto-monitor "
                "mode is not supported in backtest/CLI")


# ------------------------------------------------------------------ batching

def split_batches(df: pd.DataFrame, batch_col: str | None,
                  batch_size: int | None) -> list[tuple[str, pd.DataFrame]]:
    """Ordered (label, frame) batches. With ``batch_col``: one batch per
    distinct value, in sorted order. With ``batch_size``: sequential
    chunks of the frame in file order. Exactly one must be given."""
    if (batch_col is None) == (batch_size is None):
        raise ValueError("give exactly one of batch_col / batch_size")
    if batch_col is not None:
        labels = sorted(df[batch_col].astype(str).unique())
        return [(label, df[df[batch_col].astype(str) == label]
                 .reset_index(drop=True)) for label in labels]
    return [(f"chunk-{i // batch_size}",
             df.iloc[i:i + batch_size].reset_index(drop=True))
            for i in range(0, len(df), batch_size)]


# ------------------------------------------------------------------ injectors
# DataFrame mirrors of the pilot battery (eval/common.py `inject`, same
# severities), operating on arbitrary user frames. The vendored
# injectors work on the pilot's array representation and cannot run on
# a user's file; these keep the battery's invariants, which the tests
# pin (D-B marginal preserved exactly, D-E target bit-identical, ...).

def inject_defect(df: pd.DataFrame, defect: str, target_slice: str,
                  target_col: str, partition_col: str,
                  secondary_col: str | None,
                  seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (defected frame, changed-row mask over the *input* rows;
    for D-D the mask covers input rows and appended copies are extra)."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    changed = np.zeros(len(out), dtype=bool)
    in_slice = (out[partition_col].astype(str) == str(target_slice)).to_numpy()

    if defect == "D-A":
        idx = np.nonzero(in_slice)[0]
        k = int(round(0.10 * len(idx)))
        chosen = rng.choice(idx, size=k, replace=False)
        out.iloc[chosen, out.columns.get_loc(target_col)] *= 5.0
        changed[chosen] = True
    elif defect == "D-B":
        others = out.loc[~in_slice, partition_col].astype(str).value_counts()
        largest_other = str(others.index[0])
        pool = np.nonzero(in_slice
                          | (out[partition_col].astype(str)
                             == largest_other).to_numpy())[0]
        vals = out[target_col].to_numpy()[pool]
        permuted = vals[rng.permutation(len(pool))]
        changed[pool] = permuted != vals
        out.iloc[pool, out.columns.get_loc(target_col)] = permuted
    elif defect == "D-C":
        out.loc[in_slice, target_col] = out.loc[in_slice, target_col] * 100.0
        changed[in_slice] = True
    elif defect == "D-D":
        idx = np.nonzero(in_slice)[0]
        k = int(round(0.05 * len(idx)))
        chosen = rng.choice(idx, size=k, replace=False)
        out = pd.concat([out, out.iloc[chosen]], ignore_index=True)
        changed = np.concatenate([changed, np.ones(k, dtype=bool)])
        return out, changed
    elif defect == "D-E":
        if secondary_col is None:
            raise ValueError("D-E injection needs a secondary column")
        out.loc[in_slice, secondary_col] = \
            out.loc[in_slice, secondary_col] * 2.0
        changed[in_slice] = True
    else:
        raise ValueError(f"unknown defect {defect!r}; expected one of {DEFECTS}")
    return out, changed


# ------------------------------------------------------------------ baselines

@dataclass
class SliceDiag:
    slice: str
    slice_mean: float
    window: list[float]          # trailing batch means, current last
    window_includes_current: bool
    z: float

    @property
    def window_size(self) -> int:
        return len(self.window)


@dataclass
class BaselineResult:
    fired: bool
    fired_slices: set[str] = field(default_factory=set)
    per_slice: dict[str, SliceDiag] = field(default_factory=dict)
    z: float | None = None       # global baseline: mean z
    psi: float | None = None     # global baseline: target PSI


class SliceMeanZBaseline:
    """Elementary-style trailing-window z-score on per-slice means.

    The window for scoring a batch is the last ``trailing_window``
    batch means *including that batch* — Elementary trains on the
    detection period by default, and this baseline keeps that
    behaviour deliberately (see module docstring).
    """

    def __init__(self, trailing_window: int = 14, z_threshold: float = 3.0,
                 min_window: int = 3, min_slice_rows: int = 10):
        self.trailing_window = trailing_window
        self.z_threshold = z_threshold
        self.min_window = min_window
        self.min_slice_rows = min_slice_rows
        self._means: dict[str, list[float]] = {}

    def score(self, frame: pd.DataFrame, partition_col: str,
              target_col: str) -> BaselineResult:
        result = BaselineResult(fired=False)
        keys = frame[partition_col].astype(str)
        for slice_label, group in frame.groupby(keys):
            if len(group) < self.min_slice_rows:
                continue
            current = float(group[target_col].mean())
            history = self._means.setdefault(str(slice_label), [])
            window = (history + [current])[-self.trailing_window:]
            history.append(current)
            z = 0.0
            if len(window) >= self.min_window:
                w = np.asarray(window, dtype=float)
                sd = w.std(ddof=1)
                if sd > 0:
                    z = float((current - w.mean()) / sd)
                elif current != w.mean():
                    z = float("inf")
            diag = SliceDiag(slice=str(slice_label), slice_mean=current,
                             window=[float(v) for v in window],
                             window_includes_current=True, z=z)
            result.per_slice[str(slice_label)] = diag
            if abs(z) > self.z_threshold:
                result.fired = True
                result.fired_slices.add(str(slice_label))
        return result


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI of ``current`` against ``reference`` decile bins (the same
    effect-size statistic radstack's gates use, folklore threshold and
    all — this is a baseline, it plays by the baseline's rules)."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_p = np.histogram(current, bins=edges)[0] / len(current)
    eps = 1e-6
    ref_p = np.clip(ref_p, eps, None)
    cur_p = np.clip(cur_p, eps, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


class GlobalMarginalBaseline:
    """Whole-frame marginal check, no slices: target-mean z against
    the trailing window (current batch included, the same convention
    as the slice baseline) + target PSI against the pooled trailing
    window (prior batches only — a distribution needs a reference
    sample, and the current batch is the sample being judged)."""

    def __init__(self, trailing_window: int = 14, z_threshold: float = 3.0,
                 psi_threshold: float = 0.25, min_window: int = 3):
        self.trailing_window = trailing_window
        self.z_threshold = z_threshold
        self.psi_threshold = psi_threshold
        self.min_window = min_window
        self._means: list[float] = []
        self._frames: list[np.ndarray] = []

    def score(self, frame: pd.DataFrame, partition_col: str,
              target_col: str) -> BaselineResult:
        values = frame[target_col].to_numpy(dtype=float)
        current_mean = float(values.mean())
        window = (self._means + [current_mean])[-self.trailing_window:]
        z = 0.0
        if len(window) >= self.min_window:
            w = np.asarray(window, dtype=float)
            sd = w.std(ddof=1)
            if sd > 0:
                z = float((current_mean - w.mean()) / sd)
            elif current_mean != w.mean():
                z = float("inf")
        psi = 0.0
        if self._frames:
            reference = np.concatenate(self._frames[-self.trailing_window:])
            psi = _psi(reference, values)
        self._means.append(current_mean)
        self._frames.append(values)
        fired = abs(z) > self.z_threshold or psi > self.psi_threshold
        return BaselineResult(fired=fired, z=z, psi=psi)


# ------------------------------------------------------------------ results

@dataclass
class DetectorSummary:
    total_alerts: int = 0            # batches with >= 1 flag, all scored
    clean_batches: int = 0
    clean_alerts: int = 0
    clean_any_rate: float | None = None
    clean_gates_rate: float | None = None        # radstack only
    clean_statistical_rate: float | None = None  # radstack only


@dataclass
class Catch:
    defect: str
    batch_label: str
    radstack_any: bool
    radstack_target_slice: bool
    baseline_a_any: bool
    baseline_a_target_slice: bool
    baseline_b_any: bool
    # v1.8 (SPEC §9-A28): the injection's displacement in
    # units of the stream's own clean-period per-batch sd
    # of the defect's primary statistic, and whether it
    # sits below the protocol's noise floor (< 2 sd).
    # displacement_sd is the reportable figure: it is
    # None whenever the cell is not a plain measurement,
    # with displacement_note naming the case (A28
    # revision, 2026-12-04): "no_op_injection" (the
    # injection changed 0 rows), "unsupported_support"
    # (the slice sits below the matched statistic's
    # support floor; the raw paired value is kept in
    # displacement_measured_sd), "constant_statistic"
    # (clean sd 0 — sub_floor is then False iff the
    # displacement itself is nonzero),
    # "insufficient_clean_history" (< 2 clean-period
    # values), "unmeasurable" (statistic NaN on either
    # frame). sub_floor is None whenever no sd claim is
    # made.
    displacement_sd: float | None = None
    displacement_measured_sd: float | None = None
    displacement_note: str | None = None
    sub_floor: bool | None = None
    # v1.8 (SPEC §9-A28): the target slice's rows in the
    # injected scored frame — the support the report's
    # statistics had to work with; and the rows the
    # injection actually changed or added.
    target_slice_rows: int | None = None
    n_changed: int | None = None
    # v2.0 (SPEC §9-A31): the injected batch's admission
    # outcome under the run's admission policy —
    # "admitted" / "forced" (admitted by the anti-freeze
    # rule over failing screens) / "rejected" (a screen
    # decision) / "excluded" (kept out by the clean_only
    # policy, no screen ran) / None — and the screens
    # that failed for it (the detector log's
    # rejection_screens, or overridden_screens when
    # forced). A screen rejection is not a detection
    # event; surfacing it keeps the accounting from
    # calling a batch that never entered calibration a
    # plain miss.
    admission: str | None = None
    admission_screens: list | None = None
    # Whether the injected batch was subsampled to the
    # scored frame (n_changed is counted on the batch,
    # before subsampling — the guard that makes the
    # caveat checkable per cell).
    frame_subsampled: bool | None = None


@dataclass
class BatchRecord:
    index: int
    label: str
    n_rows: int
    injected: str | None
    radstack_any: bool
    radstack_gates: bool
    radstack_statistical: bool
    radstack_flagged_slices: list[str]
    radstack_findings: list[dict]
    baseline_a_fired: bool
    baseline_a_slices: list[str]
    baseline_b_fired: bool
    baseline_b_z: float | None
    baseline_b_psi: float | None
    admitted: bool | None = None   # radstack calibration admission (v0.4)
    # v2.0 (SPEC §9-A31): the admission outcome string
    # (same vocabulary as Catch.admission) and, under
    # screened admission, the screens that failed for
    # this batch: rejection_screens when rejected,
    # overridden_screens when force-admitted over
    # them, otherwise None.
    admission: str | None = None
    admission_screens: list | None = None
    # v1.3 (SPEC §9-A22): slice pairs named by flagged swap_pair
    # findings on this batch, as [slice_a, slice_b] lists.
    radstack_flagged_pairs: list = field(default_factory=list)


@dataclass
class BacktestResult:
    config: BacktestConfig
    records: list[BatchRecord]
    radstack: DetectorSummary
    baseline_a: DetectorSummary
    baseline_b: DetectorSummary
    catches: dict[str, Catch]
    n_batches: int
    n_scored: int
    clean_batches: int
    target_slice: str | None
    headline: str

    def to_dict(self) -> dict:
        def summ(s: DetectorSummary) -> dict:
            return {"total_alerts": s.total_alerts,
                    "clean_batches": s.clean_batches,
                    "clean_alerts": s.clean_alerts,
                    "clean_any_rate": s.clean_any_rate,
                    "clean_gates_rate": s.clean_gates_rate,
                    "clean_statistical_rate": s.clean_statistical_rate}
        return {
            "config": {
                "partition_col": self.config.partition_col,
                "target_col": self.config.target_col,
                "secondary_col": self.config.secondary_col,
                "batch_col": self.config.batch_col,
                "calibration_batches": self.config.calibration_batches,
                "alpha": self.config.alpha,
                "clean_budget": self.config.clean_budget,
                "window_size": self.config.window_size,
                "duplicate_keys": self.config.duplicate_keys,
                "keys_monitored": self.config.keys_monitored,
                "temporal": self.config.temporal,
                "admission": self.config.admission,
                "trailing_window": self.config.trailing_window,
                "z_threshold": self.config.z_threshold,
                "psi_threshold": self.config.psi_threshold,
                "seed": self.config.seed,
            },
            "n_batches": self.n_batches,
            "n_scored": self.n_scored,
            "clean_batches": self.clean_batches,
            "target_slice": self.target_slice,
            "headline": self.headline,
            "radstack": summ(self.radstack),
            "baseline_a_elementary_style": summ(self.baseline_a),
            "baseline_b_global_marginal": summ(self.baseline_b),
            "catches": {k: vars(v) for k, v in self.catches.items()},
            "batches": [vars(r) for r in self.records],
        }


# ------------------------------------------------------------------ replay

def _subsample(frame: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    if len(frame) <= size:
        return frame
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(frame), size=size, replace=False))
    return frame.iloc[keep].reset_index(drop=True)


def _make_detector(config: BacktestConfig) -> LayeredDetector:
    kwargs = dict(partition_col=config.partition_col,
                  target_col=config.target_col,
                  alpha=config.alpha,
                  window_size=config.window_size,
                  seed=config.seed,
                  clean_budget=config.clean_budget,
                  duplicate_keys=config.duplicate_keys,
                  keys_monitored=config.keys_monitored)
    kwargs.update(config.detector_kwargs)
    return LayeredDetector(**kwargs)


def replay(batches: list[tuple[str, pd.DataFrame]], config: BacktestConfig,
           detector=None, injections: dict[int, str] | None = None,
           target_slice: str | None = None) -> BacktestResult:
    """Replay ordered (label, frame) batches.

    ``detector`` may be a pre-built LayeredDetector (or a test double
    with fit/score/update, plus admit under the screened admission
    policy); by default one is constructed from the config.
    ``injections`` maps a batch *index* (position in
    ``batches``, calibration batches included) to a defect code; the
    defect is applied to that batch before scoring, the batch is never
    used for ``update()``, and batches before the first injected index
    form the clean period. ``target_slice`` is required when injecting.
    """
    injections = dict(injections or {})
    if injections and target_slice is None:
        raise ValueError("target_slice is required when injecting defects")
    if injections and min(injections) < config.calibration_batches:
        raise ValueError("cannot inject into a calibration batch")
    for defect in injections.values():
        if defect not in DEFECTS:
            raise ValueError(f"unknown defect {defect!r}")
    if config.admission not in ("clean_only", "screened"):
        raise ValueError(f"unknown admission policy {config.admission!r}")
    if config.temporal and not config.batch_col:
        raise ValueError("temporal replay requires batch_col batching")

    drop_cols = [config.batch_col] if config.batch_col else []
    frames = [(label, f.drop(columns=[c for c in drop_cols if c in f.columns])
               .reset_index(drop=True)) for label, f in batches]

    cal = pd.concat([f for _, f in frames[:config.calibration_batches]],
                    ignore_index=True)
    cal = _subsample(cal, config.max_reference_rows, config.seed)
    det = detector if detector is not None else _make_detector(config)
    # A28 revision: support floors from the detector's own
    # configuration (fallbacks in _SUPPORT_FLOOR).
    support_floor = {
        "D-A": getattr(det, "min_slice_rows",
                       _SUPPORT_FLOOR["D-A"]),
        "D-B": getattr(det, "min_slice_rows",
                       _SUPPORT_FLOOR["D-B"]),
        "D-C": getattr(det, "min_slice_rows",
                       _SUPPORT_FLOOR["D-C"]),
        "D-D": getattr(det, "dup_min_slice_rows",
                       _SUPPORT_FLOOR["D-D"]),
        "D-E": getattr(det, "median_min_slice_rows",
                       _SUPPORT_FLOOR["D-E"]),
    }
    if config.temporal:
        # Fit with the batch column intact (same rows, same subsample
        # seed as the plain fit — the detector drops the column from
        # the monitored frame itself, SPEC §9-A12).
        cal_raw = pd.concat(
            [f for _, f in batches[:config.calibration_batches]],
            ignore_index=True)
        cal_raw = _subsample(cal_raw, config.max_reference_rows,
                             config.seed)
        det.fit(cal_raw, batch_col=config.batch_col)
    else:
        det.fit(cal)

    base_a = SliceMeanZBaseline(trailing_window=config.trailing_window,
                                z_threshold=config.z_threshold)
    base_b = GlobalMarginalBaseline(trailing_window=config.trailing_window,
                                    z_threshold=config.z_threshold,
                                    psi_threshold=config.psi_threshold)
    # Prime both baselines with the calibration batches: their trailing
    # windows start from the same history radstack was fit on.
    for _, f in frames[:config.calibration_batches]:
        prime = _subsample(f, config.window_size, config.seed)
        base_a.score(prime, config.partition_col, config.target_col)
        base_b.score(prime, config.partition_col, config.target_col)

    first_injected = min(injections) if injections else None
    records: list[BatchRecord] = []
    catches: dict[str, Catch] = {}

    # v1.8 (SPEC §9-A28): per-defect primary statistics of
    # the clean-period scored frames, for displacement
    # denominators.
    def _primary_stat(fr: pd.DataFrame, dfn: str) -> float:
        rows = fr[fr[config.partition_col].astype(str)
                  == str(target_slice)]
        if len(rows) == 0:
            return float("nan")
        if dfn == "D-E":
            return float(rows[config.secondary_col].median())
        if dfn == "D-D":
            # A28 revision (c): the duplicate rate over the
            # monitored row tuple when keys are configured,
            # else the full-row rate — counted as the
            # detector's own duplicate_rate counts it
            # (stats.compute_stats): every row belonging
            # to a duplicate group, not only later copies.
            if config.duplicate_keys:
                return float(rows.duplicated(
                    subset=list(config.duplicate_keys),
                    keep=False).mean())
            return float(rows.duplicated(keep=False).mean())
        return float(rows[config.target_col].mean())

    clean_stats: dict[str, list[float]] = {
        d: [] for d in ("D-A", "D-B", "D-C", "D-D", "D-E")}

    for i in range(config.calibration_batches, len(frames)):
        label, raw = frames[i]
        defect = injections.get(i)
        batch = raw
        n_changed = None
        if defect is not None:
            batch, changed_mask = inject_defect(
                batch, defect, target_slice,
                config.target_col, config.partition_col,
                config.secondary_col,
                seed=config.seed + 1000 * i)
            # A28 revision (a): rows the injection actually
            # changed or added — an injection can round to
            # a no-op on a small slice.
            n_changed = int(np.asarray(changed_mask).sum())
        frame = _subsample(batch, config.window_size, config.seed + i)
        if defect is None and (first_injected is None
                               or i < first_injected):
            for dfn in clean_stats:
                v = _primary_stat(frame, dfn)
                if np.isfinite(v):
                    clean_stats[dfn].append(v)

        report: ScoreReport = det.score(frame)
        res_a = base_a.score(frame, config.partition_col, config.target_col)
        res_b = base_b.score(frame, config.partition_col, config.target_col)

        gates_any = any(f.layer == "gates" and f.flagged
                        for f in report.findings)
        stat_any = any(f.layer == "statistical" and f.flagged
                       for f in report.findings)
        rec = BatchRecord(
            index=i, label=label, n_rows=len(frame), injected=defect,
            radstack_any=report.any_flag,
            radstack_gates=gates_any, radstack_statistical=stat_any,
            radstack_flagged_slices=sorted(report.flagged_slices),
            radstack_findings=[
                {"layer": f.layer, "statistic": f.statistic,
                 "slice": f.slice, "column": f.column, "value": f.value,
                 "p_value": f.p_value, "threshold": f.threshold,
                 "pair": list(f.pair) if f.pair is not None else None}
                for f in report.flagged_findings()],
            radstack_flagged_pairs=[list(p) for p in
                                    sorted(report.flagged_pairs)],
            baseline_a_fired=res_a.fired,
            baseline_a_slices=sorted(res_a.fired_slices),
            baseline_b_fired=res_b.fired,
            baseline_b_z=res_b.z, baseline_b_psi=res_b.psi)
        records.append(rec)

        if defect is not None:
            # v1.8 (SPEC §9-A28 + revision): displacement of
            # the defect's primary statistic between the clean
            # and injected scored frames, in clean-period sd
            # units, classified in a fixed order — the first
            # matching class wins: no-op injection ->
            # unmeasurable -> unsupported support ->
            # insufficient clean history -> constant
            # statistic -> plain measurement.
            clean_frame = _subsample(raw, config.window_size,
                                     config.seed + i)
            d_clean = _primary_stat(clean_frame, defect)
            if defect == "D-D":
                # Revision (d): the pair must share rows by
                # construction — D-D changes the row count,
                # so subsample(inject(batch)) selects
                # different positions than subsample(batch).
                # Inject into the clean subsampled frame.
                inj_frame, _ = inject_defect(
                    clean_frame, defect, target_slice,
                    config.target_col, config.partition_col,
                    config.secondary_col,
                    seed=config.seed + 1000 * i)
                d_inj = _primary_stat(inj_frame, defect)
            else:
                d_inj = _primary_stat(frame, defect)
            n_hist = len(clean_stats[defect])
            sd = float(np.std(clean_stats[defect], ddof=1)) \
                if n_hist >= 2 else 0.0
            slice_rows = int((frame[config.partition_col].astype(str)
                              == str(target_slice)).sum())
            measurable = bool(np.isfinite(d_clean)
                              and np.isfinite(d_inj))
            measured = (abs(d_inj - d_clean) / sd
                        if measurable and sd > 0 else None)
            # Class order (A28 revision, as corrected by
            # the round's EGM review): structural classes
            # before data-dependent ones — a starved cell
            # records its starvation even when its clean
            # statistic is also constant.
            if n_changed == 0:
                note, displacement_sd, sub_floor = \
                    "no_op_injection", None, None
            elif not measurable:
                note, displacement_sd, sub_floor = \
                    "unmeasurable", None, None
            elif slice_rows < support_floor[defect]:
                note, displacement_sd, sub_floor = \
                    "unsupported_support", None, None
            elif n_hist < 2:
                note, displacement_sd, sub_floor = \
                    "insufficient_clean_history", None, None
            elif sd == 0:
                note = "constant_statistic"
                displacement_sd = None
                sub_floor = bool(abs(d_inj - d_clean) == 0)
            else:
                note, displacement_sd = None, measured
                sub_floor = bool(measured < 2.0)
            catches[defect] = Catch(
                defect=defect, batch_label=label,
                radstack_any=report.any_flag,
                radstack_target_slice=bool(target_slice is not None
                                           and str(target_slice)
                                           in report.flagged_slices),
                baseline_a_any=res_a.fired,
                baseline_a_target_slice=bool(target_slice is not None
                                             and str(target_slice)
                                             in res_a.fired_slices),
                baseline_b_any=res_b.fired,
                displacement_sd=displacement_sd,
                displacement_measured_sd=measured,
                displacement_note=note,
                sub_floor=sub_floor,
                target_slice_rows=slice_rows,
                n_changed=n_changed,
                frame_subsampled=bool(len(batch)
                                      > config.window_size))

        # Rolling calibration, after scoring, under the configured
        # admission policy. "clean_only" (v0.2/v0.3): only accepted
        # (clean, non-injected) batches enter the buffer.
        # "screened" (v0.4, SPEC §9-A12): the detector's admit()
        # policy decides for every scored batch, injected included.
        if config.admission == "screened":
            rec.admitted = bool(det.admit(frame, report))
            log = getattr(det, "admission_log_", None)
            entry = log[-1] if log else {}
            if not rec.admitted:
                rec.admission = "rejected"
                rec.admission_screens = entry.get(
                    "rejection_screens")
            elif entry.get("forced") and entry.get(
                    "overridden_screens"):
                # "forced" in the report means the
                # anti-freeze rule actually overrode a
                # failing screen; the log's forced flag
                # alone only says the counter was at the
                # gap (the batch may have passed every
                # screen and been admitted on its merits).
                rec.admission = "forced"
                rec.admission_screens = entry.get(
                    "overridden_screens")
            else:
                rec.admission = "admitted"
        elif defect is None and report.clean:
            det.update(frame)
            rec.admitted = True
            rec.admission = "admitted"
        else:
            rec.admitted = False
            rec.admission = "excluded"
        if defect is not None and defect in catches:
            # v2.0 (SPEC §9-A31): surface the admission
            # outcome on the injection's Catch record.
            c = catches[defect]
            c.admission = rec.admission
            c.admission_screens = rec.admission_screens

    clean_records = [r for r in records
                     if first_injected is None or r.index < first_injected]

    def summarise(any_of, gates_of=None, stat_of=None) -> DetectorSummary:
        s = DetectorSummary(
            total_alerts=sum(1 for r in records if any_of(r)),
            clean_batches=len(clean_records),
            clean_alerts=sum(1 for r in clean_records if any_of(r)))
        if clean_records:
            s.clean_any_rate = s.clean_alerts / len(clean_records)
            if gates_of is not None:
                s.clean_gates_rate = (sum(1 for r in clean_records
                                          if gates_of(r))
                                      / len(clean_records))
            if stat_of is not None:
                s.clean_statistical_rate = (sum(1 for r in clean_records
                                                if stat_of(r))
                                            / len(clean_records))
        return s

    rad = summarise(lambda r: r.radstack_any,
                    gates_of=lambda r: r.radstack_gates,
                    stat_of=lambda r: r.radstack_statistical)
    sum_a = summarise(lambda r: r.baseline_a_fired)
    sum_b = summarise(lambda r: r.baseline_b_fired)

    headline = (
        f"On this history: Elementary-style z-score fired "
        f"{sum_a.total_alerts} times, global marginal check fired "
        f"{sum_b.total_alerts} times, radstack fired "
        f"{rad.total_alerts} times at a configured budget of "
        f"{config.clean_budget:g}.")

    return BacktestResult(config=config, records=records, radstack=rad,
                          baseline_a=sum_a, baseline_b=sum_b,
                          catches=catches, n_batches=len(frames),
                          n_scored=len(records),
                          clean_batches=len(clean_records),
                          target_slice=target_slice, headline=headline)
