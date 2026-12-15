"""Multi-batch accumulation monitor (opt-in).

One batch can miss a moderate, persistent deviation in one
segment (Fisher combines two-sided p-values, so direction
need not be consistent to alarm).
This monitor combines each segment's Layer-2 ``slice_mean``
p-values over consecutive batches by Fisher's method and alarms
when the combined evidence passes a strict threshold. It ships
exactly the rule measured in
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
0.001 threshold's union-bound justification assumed at most
6 segments x 9 looks; many more segments need revalidation.
Only conformal (non-temporal) mode was measured; temporal
mode p-values and e-detector stacking are unmeasured here.
One monitor per stream; not thread-safe.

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

import math
from dataclasses import dataclass, field

from .types import ScoreReport

# p-values are clipped away from 0 so log(p) stays finite. The
# detector's own floor is 1/(n_windows+1), far above this clip,
# so clipping never binds on real detector output.
_P_CLIP = 1e-300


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
    combined_p: dict[str, float]
    alarmed: bool = False
    # segments crossing the threshold on THIS batch (not
    # latched; use first_alarmed_segments for the alarm)
    crossing_segments: list[str] = field(default_factory=list)
    # latched first alarm (batch number and segments), if any
    alarm_batch: int | None = None
    first_alarmed_segments: list[str] = field(default_factory=list)
    # known segments with no slice_mean p-value on this batch
    # (e.g. excluded by the thin-slice guards); never invented
    missing_segments: list[str] = field(default_factory=list)
    # underlying per-batch report, when scored through observe()
    report: ScoreReport | None = None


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

    def __init__(self, detector=None, *, threshold: float = 0.001,
                 horizon: int = 10, min_batches: int = 2):
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        if horizon < 2:
            raise ValueError("horizon must be at least 2 batches")
        if min_batches < 2:
            raise ValueError(
                "min_batches must be at least 2: one batch of "
                "evidence never alarms under the measured rule")
        if min_batches > horizon:
            raise ValueError("min_batches must not exceed horizon")
        self.detector = detector
        self.threshold = float(threshold)
        self.horizon = int(horizon)
        self.min_batches = int(min_batches)
        self._known: set[str] = set(
            getattr(detector, "_slice_labels", None) or [])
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

    def reset(self) -> None:
        """Start a fresh sequence (same detector and config)."""
        self._batches_seen = 0
        self._p_history: dict[str, list[float]] = {}
        self._alarm_batch: int | None = None
        self._first_alarmed: list[str] = []

    def segment_state(self) -> dict[str, dict]:
        """Per-segment accumulated state, for inspection/demo."""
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
        seen: dict[str, float] = {}
        for f in report.findings:
            if (f.layer == "statistical"
                    and f.statistic == "slice_mean"
                    and f.slice is not None
                    and f.p_value is not None
                    and math.isfinite(f.p_value)):
                if f.slice in seen:
                    raise ValueError(
                        f"duplicate slice_mean finding for segment "
                        f"{f.slice!r} in one batch")
                if not 0.0 <= float(f.p_value) <= 1.0:
                    raise ValueError(
                        f"invalid p-value for segment "
                        f"{f.slice!r}: {f.p_value!r}")
                seen[f.slice] = float(f.p_value)
        self._known |= set(
            getattr(self.detector, "_slice_labels", None) or [])
        self._known |= set(seen)
        self._batches_seen += 1
        for seg, p in seen.items():
            self._p_history.setdefault(seg, []).append(p)
        combined = {seg: fisher_combined_p(ps)
                    for seg, ps in sorted(self._p_history.items())}
        crossing = sorted(
            seg for seg, ps in self._p_history.items()
            if len(ps) >= self.min_batches
            and combined[seg] <= self.threshold)
        if crossing and self._alarm_batch is None:
            self._alarm_batch = self._batches_seen
            # measured rule names the smallest combined p; ties
            # and multiple crossings are all reported, sorted
            # by combined p then name for determinism
            self._first_alarmed = sorted(
                crossing, key=lambda s: (combined[s], s))
        return AccumulationReport(
            batches_seen=self._batches_seen,
            combined_p=combined,
            alarmed=self._alarm_batch is not None,
            crossing_segments=sorted(
                crossing, key=lambda s: (combined[s], s)),
            alarm_batch=self._alarm_batch,
            first_alarmed_segments=list(self._first_alarmed),
            missing_segments=sorted(self._known - set(seen)),
            report=report,
        )
