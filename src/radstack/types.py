"""Public result types for radstack.

The two layers report differently, by design (SPEC.md §9-A1):

* Layer 1 ("gates") findings are *rules*: an effect size compared against
  a user-set threshold. They carry ``value`` and ``threshold`` and have
  ``p_value is None``. No statistical guarantee attaches to them.
* Layer 2 ("statistical") findings are split-conformal tests: they carry
  a ``p_value`` (max-T adjusted against the layer's family null,
  SPEC.md §9-A11) and have ``threshold is None``. Only this layer
  carries the alpha guarantee. In temporal mode (SPEC.md §9-A12) the
  p_value is instead max-T adjusted against a *simulated* trend null
  — model-based, not conformal; A12's guarantee language governs,
  as extended by §9-A14 (seasonal centres, priced offset
  uncertainty, under-determination warnings).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Finding:
    """One check, scored on one frame.

    layer:     "gates" (Layer 1 rule) or "statistical" (Layer 2 conformal).
    statistic: "duplicate_rate" | "psi" | "slice_median"      (gates)
               "slice_mean" | "slice_volume"                  (statistical)
    slice:     partition value the finding is about; None = whole frame.
    column:    column the statistic monitors; None where not applicable.
    value:     observed effect size / statistic on the scored frame.
    p_value:   Layer 2 only: max-T adjusted p-value (single-step,
               against the family-max null; conformal in window mode,
               §9-A11; simulated trend null in temporal mode, §9-A12).
    threshold: Layer 1 only: the user-set threshold the value was
               compared against (for slice_median, in robust-scale units;
               for duplicate_rate, the excess over the reference baseline).
    baseline:  Layer 1 only, where applicable: the descriptive reference
               baseline the value was compared against.
    flagged:   True if the check fired.
    pair:      v1.3 (SPEC §9-A22): for a "swap_pair" finding, the
               two slices the finding names as a swap pair; None
               otherwise. Pair findings come in two tiers. Tier 1
               (layer "statistical") is emitted only when a
               slice_mean finding already flags, names that slice
               plus its conservation-consistent opposite-signed
               partner, and carries the anchor finding's p_value.
               Tier 2 (layer "gates") covers the case the budgeted
               gates layer detected but the statistical layer did
               not name: it is emitted only when a slice's
               target-column PSI finding already flags, has
               p_value None, and its value is that smaller PSI.
               Either way a swap_pair finding is a localisation
               annotation, not a test: it never changes any_flag
               or flagged_slices — it adds localisation, never
               flags — and has slice=None.
    """

    layer: str
    statistic: str
    slice: str | None
    column: str | None
    value: float
    p_value: float | None = None
    threshold: float | None = None
    baseline: float | None = None
    flagged: bool = False
    pair: tuple[str, str] | None = None


@dataclass
class ScoreReport:
    """Result of scoring one frame."""

    findings: list[Finding]
    n_rows_input: int
    n_rows_scored: int
    subsampled: bool = False
    warnings: list[str] = field(default_factory=list)
    # v2.1 (SPEC §9-A32): the drift ledger — per-column
    # frozen-reference PSI with its level, reported in
    # temporal mode while the trailing reference gates.
    # Ledger entries never flag.
    drift_ledger: list[dict] = field(default_factory=list)

    def flagged_by(self, layer: str) -> set[str]:
        """Slices flagged by one layer ("gates" or "statistical")."""
        return {f.slice for f in self.findings
                if f.layer == layer and f.flagged and f.slice is not None}

    @property
    def flagged_pairs(self) -> set[tuple[str, str]]:
        """Slice pairs named by flagged swap_pair findings (v1.3,
        SPEC §9-A22)."""
        return {f.pair for f in self.findings
                if f.flagged and f.pair is not None}

    @property
    def flagged_slice_columns(self) -> set[tuple[str, str]]:
        """(slice, column) pairs flagged by Layer-2 slice_mean."""
        return {(f.slice, f.column) for f in self.findings
                if f.layer == "statistical"
                and f.statistic == "slice_mean" and f.flagged
                and f.slice is not None and f.column is not None}

    @property
    def flagged_slices(self) -> set[str]:
        """Slices flagged by any layer."""
        return self.flagged_by("gates") | self.flagged_by("statistical")

    @property
    def any_flag(self) -> bool:
        return any(f.flagged for f in self.findings)

    @property
    def clean(self) -> bool:
        return not self.any_flag

    def flagged_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.flagged]
