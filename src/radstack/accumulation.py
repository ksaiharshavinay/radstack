"""Multi-batch accumulation monitor (opt-in).

One batch can miss a moderate, persistent deviation in one
segment (Fisher combines two-sided p-values, so direction
need not be consistent to alarm).
This monitor combines each segment's Layer-2 ``slice_mean``
p-values over consecutive batches by Fisher's method and alarms
when the combined evidence passes a strict threshold. The
default Fisher rule ships exactly the rule measured in
INSURANCE-MULTIBATCH-ACCUMULATION-2026-12-15.md: alarm from
batch 2 onward when a segment's Fisher-combined p-value over
batches 1..t is <= 0.001, over a 10-batch horizon. On fresh
splits of one public French motor portfolio (big segment,
10,000-policy batches, guards on, winsorisation off for counts)
a sustained +40% claim-frequency jump was detected naming the
right segment in 79.6% of sequences by batch 3 and 93.0% by
batch 5, with 0/201 clean sequences false-alarming. That is the
claim ceiling: other portfolios, small segments, swap,
duplicates and horizons beyond the measured one are unproven. Clean meant
same-period random splits of one pool (exchangeable reference
and deliveries); false-alarm rate on a real delivery stream
with seasonality or mix drift is unmeasured, and frozen
calibration accumulates any persistent reference offset. The
0.001 threshold is unchanged in auto-monitor mode: p-values fed to
Fisher are already max-T adjusted over the whole slice x
column family, so to first order the family-level false-alarm
rate does not grow with the number of monitored statistics
(batches assumed independent); realised rates are measured,
not assumed. Auto mode was measured on the same portfolio
(2026-12-15, fresh splits): clean sequences 0/201 alarmed and
doubling named the right (segment, column) by batch 2 in
201/201, but a sustained +40% jump was detected in only 48.3%
by batch 3 and 70.2% by batch 5, below the pre-registered bars
and the single-column numbers above. Auto mode is discovery;
name the column for sharper sustained monitoring.
Only conformal (non-temporal) mode was measured; temporal
mode p-values and e-detector stacking are unmeasured here.
One monitor per stream; not thread-safe.

Opt-in p-CUSUM (rule="p_cusum", v2.26):
measured on one French motor portfolio, Area E, and on
NYC yellow taxi January 2024, payment_type group "1",
2,500-row batches, +6% tip_amount onset pooled batch 4+7
caught 283/320 named and 242/320 auto against cumulative
Fisher 222/320 and 122/320, clean 0/160 and 2/160; taxi
named sustained shift missed its pre-set non-inferiority
bar by batch 5 (137/160 vs 153/160, tied by batch 10).
Insurance geometry:
10,000-policy batches, horizon 10, +40% onset pooled batch
4+7, against calibrated cumulative Fisher (a cumulative
Fisher rule whose threshold tau was calibrated on the same
clean sequences), not shipped Fisher 0.001; no claim about
speed versus the shipped Fisher default. Clean alarms were
point estimates, not demonstrated rates; held-out clean
rates in calibration were insurance named 7/600 and auto
5/600, taxi named 4/384 and auto 3/384, at or above the
1% budget in named mode. Taxi verdict by pre-set bars:
helps auto mode only; named mode failed the sustained
non-inferiority bar, verdict no help in that mode. An
earlier insurance round (200 calibration sequences) also
failed its clean bar (15/288) with verdict no help; the
passing insurance round used 600 sequences, taxi 384.
The 100-sequence code minimum is not a validated size.
No default threshold; calibration on user clean sequences
required, or an own-validated threshold with provenance.
Other portfolios, small segments, swap, duplicates,
severity, temporal mode and horizons beyond 10 unproven.
Failure modes: a persistently absent/NaN segment freezes
its score silently (named in missing_segments) and stale
evidence can alarm on return; two-sided p-values can alarm
on direction flips; the alarm budget is any-key over the
calibrated key family, so a key-count/family change from
calibration invalidates h; a persistent mild shift with
typical p above about 0.37 loses evidence each batch
(k=1) and may never alarm.

Opt-in only: constructing a monitor changes nothing in
``LayeredDetector.score()``; shipped defaults are unchanged.
Frozen vs rolling calibration is the caller's choice: score
each batch through the monitor, and call ``detector.admit()``
or ``detector.update()`` between batches only if rolling
calibration is wanted. Note the deployment caveat measured
with the rule: Layer-2 calibration redraws only every
``recalibrate_every`` (default 25) admitted batches, so within
a 10-batch horizon a sustained shift is not absorbed; absorption
beyond 25 admitted batches is unmeasured.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import numbers
from dataclasses import dataclass, field

from .types import ScoreReport

# p-values are clipped away from 0 so log(p) stays finite. The
# detector's own floor is 1/(n_windows+1), far above this clip,
# so clipping never binds on real detector output.
_P_CLIP = 1e-300
_CUSUM_K = 1.0
_CUSUM_P_FLOOR = 1e-12  # exactly as measured harness
_SENTINEL = object()
# Schema tag inside the calibration content digest. Bump only
# if the digested field set changes; stored calibrations from
# an older schema then fail verification instead of silently
# running with unchecked fields.
_CAL_SCHEMA = "pcusum-calibration-v1"


@dataclass(frozen=True)
class CusumCalibration:
    """Clean-sequence calibration for opt-in p-CUSUM.

    No universal threshold exists: threshold is valid only for
    clean sequences from same detector fit/config/batch size/
    horizon/key family as deployment. Calibration on different
    geometry does not transfer. ``exchangeable_bound`` is the
    out-of-sample any-alarm bound (a+1)/(n+1) for a new clean
    sequence exchangeable with the calibration set; it sits
    above ``clean_budget`` (about 2x at the minimum n), so the
    budget is not a guaranteed rate. The content digest guards
    against accidental edits (e.g. dataclasses.replace with a
    changed horizon/threshold leaves a stale digest and the
    monitor rejects it); it is not a defence against a caller
    who deliberately recomputes it. Legitimate deepcopy and
    pickle round-trips verify fine. Diagnostics are limited:
    no per-fit alarm counts and no recorded key family, so
    fit heterogeneity and family-size mismatch are not
    detected here.
    """
    threshold: float
    clean_budget: float
    horizon: int
    k: float = _CUSUM_K
    min_batches: int = 2
    key_kind: str = "slice"
    n_sequences: int = 0
    calibration_alarms: int = 0
    provenance: str = "calibrate_cusum_threshold(clean sequences)"
    exchangeable_bound: float = 0.0
    _digest: str = field(default="", repr=False, compare=False)


def _cal_digest(*, threshold, clean_budget, horizon, k,
                min_batches, key_kind, n_sequences,
                calibration_alarms, provenance,
                exchangeable_bound) -> str:
    parts = [
        _CAL_SCHEMA,
        float(threshold).hex(), float(clean_budget).hex(),
        str(int(horizon)), float(k).hex(), str(int(min_batches)),
        str(key_kind), str(int(n_sequences)),
        str(int(calibration_alarms)), str(provenance),
        float(exchangeable_bound).hex(),
    ]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def _calibration_digest_ok(cal) -> bool:
    try:
        want = _cal_digest(
            threshold=cal.threshold, clean_budget=cal.clean_budget,
            horizon=cal.horizon, k=cal.k,
            min_batches=cal.min_batches, key_kind=cal.key_kind,
            n_sequences=cal.n_sequences,
            calibration_alarms=cal.calibration_alarms,
            provenance=cal.provenance,
            exchangeable_bound=cal.exchangeable_bound)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(cal._digest) and hmac.compare_digest(cal._digest, want)


def _is_missing_p(p) -> bool:
    # None / NaN p = missing, exactly as observe_report treats
    # the detector's absent-slice findings. Calibration and
    # deployment must agree or calibrating on real detector
    # reports crashes where the monitor would not. Numpy scalar
    # NaN counts too (numbers.Real, not float).
    if p is None:
        return True
    return (isinstance(p, numbers.Real) and not isinstance(p, bool)
            and math.isnan(float(p)))


def _valid_p(p) -> bool:
    # Real numbers only: strings like "0.001" are rejected, not
    # silently coerced, in calibration and monitoring alike.
    return (isinstance(p, numbers.Real)
            and not isinstance(p, bool)
            and math.isfinite(float(p))
            and 0.0 <= float(p) <= 1.0)


def _cusum_extreme(sequence, horizon, min_batches, key_kind):
    scores, counts, extreme = {}, {}, 0.0
    if len(sequence) != horizon:
        raise ValueError("clean sequence must have exactly horizon batches")
    for batch in sequence:
        if isinstance(batch, ScoreReport):
            seen = {}
            for f in batch.findings:
                if (f.layer == "statistical" and f.statistic == "slice_mean"
                        and f.slice is not None and f.p_value is not None
                        and not _is_missing_p(f.p_value)):
                    key = (f.slice, f.column) if key_kind == "slice_column" else f.slice
                    if key in seen:
                        raise ValueError(f"duplicate slice_mean finding for {key!r}")
                    seen[key] = f.p_value
            batch = seen
        if not isinstance(batch, dict):
            raise TypeError("clean sequences must contain dicts or ScoreReports")
        for key, p in batch.items():
            if _is_missing_p(p):
                continue  # NaN = missing: score frozen, not counted
            if not _valid_p(p):
                raise ValueError(f"invalid p-value: {p!r}")
            scores[key] = max(0.0, scores.get(key, 0.0)
                              - math.log(max(float(p), _CUSUM_P_FLOOR)) - _CUSUM_K)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] >= min_batches:
                extreme = max(extreme, scores[key])
    return extreme


def calibrate_cusum_threshold(clean_p_sequences, *, clean_budget=0.01,
                              horizon=10, k=1.0, min_batches=2,
                              key_kind=None):
    """Calibrate p-CUSUM h on clean p-value sequences only.

    Signature: calibrate_cusum_threshold(clean_p_sequences, *,
    clean_budget=0.01, horizon=10, k=1.0, min_batches=2,
    key_kind=None) -> CusumCalibration. Pass the result as
    cusum_calibration=cal to AccumulationMonitor(rule=
    "p_cusum"); k is accepted only at its fixed value 1.0.

    Pure function, no detector fitting. It cannot enforce
    that supplied sequences are clean; shifted sequences
    invalidate budget. With a=floor(clean_budget*(n+1)), h is
    the midpoint of the a-th and (a+1)-th largest clean
    extremes (just above the a-th on a tie), so in-sample
    alarms are about a. This is not a conformal rule and
    clean_budget is not a guaranteed out-of-sample rate: for
    a new clean sequence exchangeable with the calibration
    set, P(any alarm) is at most (a+1)/(n+1), stored as
    exchangeable_bound. At the minimum n that bound is about
    twice the budget (budget 0.01, n=100: 2/101); supply many
    more sequences to bring it close to budget (n=600:
    7/601). Correlated same-fit sequences weaken it further.
    Sequences must be clean, full horizon, same fit/config/
    batch size/key family as deployment; family-size change
    invalidates h and is not detected (no key family or
    per-fit diagnostics are recorded). NaN p-values are
    missing, exactly as in the monitor: score frozen, batch
    not counted for that key. Refuses fewer than
    ceil(1/clean_budget) sequences (100 at budget 0.01).
    """
    if isinstance(k, bool) or k != _CUSUM_K:
        raise ValueError("k is fixed at 1.0 in this version")
    if isinstance(clean_budget, bool) or isinstance(clean_budget, (str, bytes)) \
            or not 0.0 < float(clean_budget) < 1.0:
        raise ValueError("clean_budget must be in (0, 1)")
    for name, v in (("horizon", horizon), ("min_batches", min_batches)):
        if isinstance(v, bool) or not isinstance(v, numbers.Integral):
            raise ValueError(f"{name} must be an integer")
    horizon, min_batches = int(horizon), int(min_batches)
    if horizon < 2 or min_batches < 2 or min_batches > horizon:
        raise ValueError("require 2 <= min_batches <= horizon")
    seqs = list(clean_p_sequences)
    n = len(seqs)
    minimum = math.ceil(1 / float(clean_budget))
    # +1e-9 guards the float floor (int(0.29*100) is 28).
    a = math.floor(float(clean_budget) * (n + 1) + 1e-9)
    if n < minimum or a < 1 or a >= n:
        raise ValueError(
            f"too few clean sequences ({n}) to resolve clean_budget "
            f"{clean_budget} granularity; supply at least "
            f"{minimum} sequences")
    if key_kind is None:
        key_kind = "slice"
        for seq in seqs:
            for batch in seq:
                if isinstance(batch, dict) and any(isinstance(kk, tuple) for kk in batch):
                    key_kind = "slice_column"
                if isinstance(batch, ScoreReport):
                    cols = {}
                    for f in batch.findings:
                        if f.statistic == "slice_mean" and f.slice is not None:
                            cols.setdefault(f.slice, set()).add(f.column)
                    if any(len(v) > 1 for v in cols.values()):
                        key_kind = "slice_column"
    if key_kind not in ("slice", "slice_column"):
        raise ValueError("key_kind must be 'slice' or 'slice_column'")
    extremes = [_cusum_extreme(s, horizon, min_batches, key_kind) for s in seqs]
    ys = sorted(extremes, reverse=True)
    y_a, y_next = ys[a - 1], ys[a]
    h = (y_a + y_next) / 2 if y_a > y_next else y_a * (1 + 1e-9) + 1e-12
    if h <= 1e-9:
        raise ValueError("degenerate clean calibration: extremes near zero, threshold unresolvable")
    alarms = sum(1 for x in extremes if x >= h)
    bound = (a + 1) / (n + 1)
    provenance = "calibrate_cusum_threshold(clean sequences)"
    return CusumCalibration(
        threshold=float(h), clean_budget=float(clean_budget),
        horizon=horizon, k=_CUSUM_K, min_batches=min_batches,
        key_kind=key_kind, n_sequences=n, calibration_alarms=alarms,
        provenance=provenance, exchangeable_bound=bound,
        _digest=_cal_digest(
            threshold=float(h), clean_budget=float(clean_budget),
            horizon=horizon, k=_CUSUM_K, min_batches=min_batches,
            key_kind=key_kind, n_sequences=n,
            calibration_alarms=alarms, provenance=provenance,
            exchangeable_bound=bound))


def fisher_combined_p(p_values) -> float:
    """Fisher-combined p-value for a sequence of p-values.

    Exact chi-square(2t) survival function, computed in log
    space so very small combined p-values do not underflow to
    a spurious exact 0 until they underflow float64. Exactness
    of the null assumes independent uniform p-values; radstack
    p-values are max-T adjusted and share a calibration fit, so
    realised false-alarm rates are measured, not assumed.
    """
    if isinstance(p_values, (str, bytes)):
        raise TypeError("p_values must be an iterable of numbers, "
                        "not a string")
    try:
        items = list(p_values)
    except TypeError:
        raise TypeError(
            "p_values must be an iterable of numbers") from None
    if any(isinstance(p, bool) for p in items):
        raise TypeError("p-values must be numbers, not booleans")
    ps = [float(p) for p in items]
    if not ps:
        raise ValueError("fisher_combined_p needs at least one p-value")
    for p in ps:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"invalid p-value: {p!r}")
    x = -sum(math.log(max(p, _P_CLIP)) for p in ps)  # chi2 / 2
    if x == 0.0:
        return 1.0
    # sf = exp(-x) * sum_{j=0}^{t-1} x^j / j!, via log-sum-exp
    terms = [j * math.log(x) - math.lgamma(j + 1)
             for j in range(len(ps))]
    m = max(terms)
    log_sf = -x + m + math.log(sum(math.exp(t - m) for t in terms))
    return min(1.0, math.exp(log_sf)) if log_sf > -745 else 0.0


@dataclass
class AccumulationReport:
    """State of an accumulation sequence after one batch."""

    batches_seen: int
    combined_p: dict
    alarmed: bool = False
    # segments crossing the threshold on THIS batch (not
    # latched; use first_alarmed_segments for the alarm)
    crossing_segments: list = field(default_factory=list)
    # latched first alarm (batch number and segments), if any
    alarm_batch: int | None = None
    first_alarmed_segments: list = field(default_factory=list)
    # known segments with no slice_mean p-value on this batch
    # (e.g. excluded by the thin-slice guards); never invented
    missing_segments: list = field(default_factory=list)
    # underlying per-batch report, when scored through observe()
    report: ScoreReport | None = None
    key_kind: str = "slice"
    rule: str = "fisher"
    cusum_scores: dict = field(default_factory=dict)
    # p-CUSUM provenance on every report (None for Fisher;
    # bound is None on the own-threshold route, where no
    # calibration bound exists)
    cusum_threshold: float | None = None
    cusum_provenance: str | None = None
    cusum_exchangeable_bound: float | None = None


class AccumulationMonitor:
    """Accumulate per-segment evidence over consecutive batches.

    Parameters mirror the measured rule: ``threshold=0.001``,
    ``horizon=10`` batches, ``min_batches=2`` (a segment needs
    at least that many observed p-values of its own to alarm,
    so one batch never alarms). Changing threshold or horizon
    changes the false-alarm control and is unmeasured unless
    revalidated. After ``horizon`` batches the monitor refuses
    further batches until ``reset()``: silently extending or
    rolling the window would change the measured rule.
    """

    def __init__(self, detector=None, *, threshold=_SENTINEL,
                 horizon: int = 10, min_batches: int = 2,
                 key_kind: str | None = None, rule: str = "fisher",
                 cusum_calibration=None, cusum_threshold=None,
                 cusum_provenance: str | None = None):
        """Fisher default unchanged. rule="p_cusum" is opt-in,
        requires cusum_calibration from calibrate_cusum_threshold
        (pass the CusumCalibration there, never as
        cusum_threshold) or cusum_threshold plus
        cusum_provenance from own validation; no shipped
        threshold. p-CUSUM helps mid-stream onset in measured
        geometry (taxi: auto mode only by pre-set bars; named
        mode verdict no help), trails early (sustained +40% by batch 2:
        213/288 named, 171/288 auto, vs calibrated cumulative
        Fisher 253/288 named, 226/288 auto; by batch 5, 287/288 and 280/288), no
        batch-1 alarm, and a persistent mild shift with
        typical p above about 0.37 may never alarm. Held-out
        clean rate was 7/600, above the 1% budget; the
        calibration exchangeable_bound, threshold and
        provenance ride on every report. Non-default
        horizon/min_batches unmeasured. Do not run both rules
        and report first alarm without joint calibration.
        Reset is new sequence, not continuation.
        """
        if rule not in ("fisher", "p_cusum"):
            raise ValueError("rule must be 'fisher' or 'p_cusum'")
        for name, v in (("horizon", horizon), ("min_batches", min_batches)):
            if isinstance(v, bool) or not isinstance(v, numbers.Integral):
                raise ValueError(f"{name} must be an integer")
        horizon, min_batches = int(horizon), int(min_batches)
        if rule == "fisher":
            if cusum_calibration is not None or cusum_threshold is not None or cusum_provenance is not None:
                raise ValueError("cusum arguments require rule='p_cusum'")
            if threshold is _SENTINEL:
                threshold = 0.001
            if isinstance(threshold, (bool, str, bytes, CusumCalibration)) \
                    or not 0.0 < float(threshold) < 1.0:
                raise ValueError("threshold must be in (0, 1)")
            self.cusum_threshold = None
            self.cusum_calibration = None
            self.cusum_provenance = None
            self.cusum_exchangeable_bound = None
        else:
            if threshold is not _SENTINEL:
                raise ValueError("threshold is Fisher-only; use cusum_calibration/cusum_threshold")
            if cusum_calibration is not None and cusum_threshold is not None:
                raise ValueError("supply cusum_calibration or cusum_threshold, not both")
            bound = None
            if cusum_calibration is not None:
                if (not isinstance(cusum_calibration, CusumCalibration)
                        or not _calibration_digest_ok(cusum_calibration)):
                    raise ValueError(
                        "cusum_calibration must come from "
                        "calibrate_cusum_threshold (content digest "
                        "mismatch: calibration was edited or forged)")
                if cusum_calibration.horizon != horizon or cusum_calibration.min_batches != min_batches:
                    raise ValueError("cusum calibration horizon/min_batches must match monitor")
                if key_kind is not None and key_kind != cusum_calibration.key_kind:
                    raise ValueError("key_kind must match cusum calibration")
                key_kind = cusum_calibration.key_kind
                h = cusum_calibration.threshold
                if (cusum_provenance
                        and cusum_provenance != cusum_calibration.provenance):
                    raise ValueError(
                        "cusum_provenance must not relabel a "
                        "calibrated threshold's provenance")
                provenance = cusum_calibration.provenance
                bound = cusum_calibration.exchangeable_bound
            elif cusum_threshold is not None:
                if isinstance(cusum_threshold, CusumCalibration):
                    raise ValueError(
                        "pass a CusumCalibration as cusum_calibration=, "
                        "not cusum_threshold= (that would drop its "
                        "horizon/min_batches/key_kind checks)")
                if not cusum_provenance:
                    raise ValueError("cusum_threshold requires cusum_provenance from own validation")
                h = cusum_threshold
                provenance = cusum_provenance
            else:
                raise ValueError(
                    "rule='p_cusum' requires cusum_calibration from "
                    "calibrate_cusum_threshold(clean sequences) or "
                    "cusum_threshold with cusum_provenance; no default "
                    "threshold is shipped, use Fisher default if "
                    "calibration data is unavailable")
            if isinstance(h, (bool, str, bytes)) \
                    or not math.isfinite(float(h)) or float(h) <= 0:
                raise ValueError("cusum threshold must be finite and > 0")
            threshold = None
            self.cusum_threshold = float(h)
            self.cusum_calibration = cusum_calibration
            self.cusum_provenance = provenance
            self.cusum_exchangeable_bound = bound
        if horizon < 2:
            raise ValueError("horizon must be at least 2 batches")
        if min_batches < 2:
            raise ValueError(
                "min_batches must be at least 2: one batch of "
                "evidence never alarms under the measured rule")
        if min_batches > horizon:
            raise ValueError("min_batches must not exceed horizon")
        if key_kind is None:
            key_kind = ("slice_column"
                        if detector is not None
                        and getattr(detector, "target_col", "x") is None
                        else "slice")
        if key_kind not in ("slice", "slice_column"):
            raise ValueError(
                "key_kind must be 'slice' or 'slice_column'")
        self.rule = rule
        self.key_kind = key_kind
        self.detector = detector
        self.threshold = None if threshold is None else float(threshold)
        self.horizon = int(horizon)
        self.min_batches = int(min_batches)
        self._known: set = set()
        self._seed_known()
        self.reset()

    @property
    def batches_seen(self) -> int:
        return self._batches_seen

    @property
    def remaining(self) -> int:
        """Batches left in this sequence's horizon."""
        return self.horizon - self._batches_seen

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def _check_horizon(self) -> None:
        if self.exhausted:
            raise RuntimeError(
                f"accumulation horizon of {self.horizon} batches "
                "reached; call reset() to start a new sequence "
                "(extending the horizon changes the measured "
                "false-alarm control)")

    def _seed_known(self) -> None:
        labels = getattr(self.detector, "_slice_labels", None) or []
        if self.key_kind == "slice_column":
            cols = getattr(self.detector, "monitored_columns_", None) or []
            self._known |= {(s, c) for s in labels for c in cols}
        else:
            self._known |= set(labels)

    def _key(self, finding):
        if self.key_kind == "slice_column":
            return (finding.slice, finding.column)
        return finding.slice

    def reset(self) -> None:
        """Start a fresh sequence (same detector and config)."""
        self._batches_seen = 0
        self._p_history: dict = {}
        self._cusum: dict = {}
        self._cusum_run: dict = {}
        self._alarm_batch: int | None = None
        self._first_alarmed: list = []

    def segment_state(self) -> dict:
        """Per-segment accumulated state, for inspection/demo."""
        if self.rule == "p_cusum":
            return {
                seg: {
                    "n_observed": len(ps),
                    "p_values": tuple(ps),
                    "cusum_score": self._cusum.get(seg, 0.0),
                    "run_length": self._cusum_run.get(seg, 0),
                    "alarmed": (
                        len(ps) >= self.min_batches
                        and self._cusum.get(seg, 0.0) >= self.cusum_threshold),
                }
                for seg, ps in sorted(self._p_history.items(), key=lambda kv: str(kv[0]))
            }
        return {
            seg: {
                "n_observed": len(ps),
                "p_values": tuple(ps),
                "combined_p": fisher_combined_p(ps),
                "alarmed": (
                    len(ps) >= self.min_batches
                    and fisher_combined_p(ps) <= self.threshold),
            }
            for seg, ps in sorted(self._p_history.items())
        }

    def observe(self, df) -> AccumulationReport:
        """Score one batch through the detector and accumulate it.

        Does not call admit()/update(): frozen calibration is
        the default, rolling is the caller's explicit choice
        between batches (see module docstring caveat).
        """
        self._check_horizon()  # before scoring: score() can
        # mutate detector state in temporal configurations
        if self.detector is None:
            raise RuntimeError(
                "observe() needs a detector; use observe_report() "
                "to accumulate an existing ScoreReport")
        return self.observe_report(self.detector.score(df))

    def observe_report(self, report: ScoreReport) -> AccumulationReport:
        """Accumulate one already-scored batch."""
        self._check_horizon()
        if self.key_kind == "slice":
            cols_by_slice: dict = {}
            for f in report.findings:
                if (f.layer == "statistical"
                        and f.statistic == "slice_mean"
                        and f.slice is not None):
                    cols_by_slice.setdefault(f.slice, set()).add(f.column)
            multi = {k: v for k, v in cols_by_slice.items()
                     if len(v) > 1}
            if multi:
                raise ValueError(
                    "report has slice_mean findings for several "
                    "columns per slice; construct the monitor "
                    "with key_kind='slice_column' (or pass the "
                    "auto-mode detector) to accumulate per "
                    f"(slice, column): {multi}")
        seen: dict = {}
        for f in report.findings:
            if (f.layer == "statistical"
                    and f.statistic == "slice_mean"
                    and f.slice is not None
                    and f.p_value is not None
                    and not _is_missing_p(f.p_value)):
                key = self._key(f)
                if key in seen:
                    raise ValueError(
                        f"duplicate slice_mean finding for segment "
                        f"{key!r} in one batch")
                if not _valid_p(f.p_value):
                    raise ValueError(
                        f"invalid p-value for segment "
                        f"{key!r}: {f.p_value!r}")
                seen[key] = float(f.p_value)
        self._seed_known()
        self._known |= set(seen)
        self._batches_seen += 1
        for seg, p in seen.items():
            self._p_history.setdefault(seg, []).append(p)
        if self.rule == "p_cusum":
            for seg, p in seen.items():
                score = max(0.0, self._cusum.get(seg, 0.0)
                            - math.log(max(p, _CUSUM_P_FLOOR)) - _CUSUM_K)
                self._cusum[seg] = score
                self._cusum_run[seg] = self._cusum_run.get(seg, 0) + 1 if score > 0 else 0
            cusum_scores = {seg: self._cusum[seg]
                            for seg in sorted(self._cusum, key=str)}
            crossing = sorted(
                (seg for seg, ps in self._p_history.items()
                 if len(ps) >= self.min_batches
                 and self._cusum.get(seg, 0.0) >= self.cusum_threshold),
                key=lambda seg: (-self._cusum[seg], str(seg)))
            if crossing and self._alarm_batch is None:
                self._alarm_batch = self._batches_seen
                self._first_alarmed = list(crossing)
            return AccumulationReport(
                batches_seen=self._batches_seen,
                combined_p={},
                alarmed=self._alarm_batch is not None,
                crossing_segments=list(crossing),
                alarm_batch=self._alarm_batch,
                first_alarmed_segments=list(self._first_alarmed),
                missing_segments=sorted(self._known - set(seen), key=str),
                key_kind=self.key_kind,
                report=report,
                rule=self.rule,
                cusum_scores=cusum_scores,
                cusum_threshold=self.cusum_threshold,
                cusum_provenance=self.cusum_provenance,
                cusum_exchangeable_bound=self.cusum_exchangeable_bound,
            )
        combined = {seg: fisher_combined_p(ps)
                    for seg, ps in sorted(self._p_history.items())}
        crossing = sorted(
            seg for seg, ps in self._p_history.items()
            if len(ps) >= self.min_batches
            and combined[seg] <= self.threshold)
        if crossing and self._alarm_batch is None:
            self._alarm_batch = self._batches_seen
            self._first_alarmed = sorted(
                crossing, key=lambda s: (combined[s], str(s)))
        return AccumulationReport(
            batches_seen=self._batches_seen,
            combined_p=combined,
            alarmed=self._alarm_batch is not None,
            crossing_segments=sorted(
                crossing, key=lambda s: (combined[s], str(s))),
            alarm_batch=self._alarm_batch,
            first_alarmed_segments=list(self._first_alarmed),
            missing_segments=sorted(self._known - set(seen), key=str),
            key_kind=self.key_kind,
            report=report,
            rule=self.rule,
            cusum_scores={},
        )
