"""Shared data structures.

The package deliberately carries no geometry, no dates, and no notion of what a
"unit" is. A unit is anything for which you can supply a raw detected quantity
and a validation sample: a department, a grid cell, a utility service area.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["UnitRecord", "BetaPrior", "CorrectionResult", "AuditFlag"]


@dataclass(frozen=True)
class BetaPrior:
    """Beta prior on a rate (precision or recall).

    ``JEFFREYS`` is the uninformative baseline. An empirical-Bayes prior is
    obtained from :func:`bayesian_pv_census.correction.fit_empirical_bayes_prior`, which
    fits one across a batch of units.
    """

    alpha: float
    beta: float

    @property
    def kappa(self) -> float:
        """Prior strength, in units of virtual observations."""
        return self.alpha + self.beta

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


JEFFREYS = BetaPrior(0.5, 0.5)


@dataclass
class UnitRecord:
    """One geographical (or otherwise defined) reporting unit.

    Parameters
    ----------
    unit_id
        Any hashable label. Also seeds the per-unit random draw, so results are
        reproducible unit by unit regardless of the order units are processed in.
    raw
        The detector's uncorrected total for this unit, in any consistent unit.
    precision_tp, precision_fp
        Counts from the precision sample: detections checked by hand, split into
        true and false positives.
    recall_tp, recall_fn
        Counts from the recall sample: real objects located independently of the
        detector, split into those it found and those it missed.
    reported_value
        The value under audit, if any. Must already be aligned in time and scope
        with ``raw`` -- the package does no temporal matching.
    precision_weighted, recall_weighted
        Optional size-weighted rates, used by specification B. These are point
        estimates (a mean of the 0/1 hit indicator weighted by each annotated
        object's size), not posterior distributions -- see
        :func:`bayesian_pv_census.correction.correct_unit` for what that implies.
    n_recall_weighted
        Size of the subsample the weighted recall was computed on. Specification
        B falls back to the count-based recall below ``min_weighted_n``. This is
        usually much smaller than the recall sample itself: a missed object has
        no detected polygon, so its size can only come from the ground truth,
        and only part of the ground truth carries one.
    """

    unit_id: str
    raw: float
    precision_tp: float
    precision_fp: float
    recall_tp: float
    recall_fn: float
    reported_value: float | None = None
    precision_weighted: float | None = None
    recall_weighted: float | None = None
    n_recall_weighted: int | None = None

    def __post_init__(self) -> None:
        for name in ("precision_tp", "precision_fp", "recall_tp", "recall_fn"):
            if getattr(self, name) < 0:
                raise ValueError(f"{self.unit_id}: {name} must be non-negative")
        if self.precision_tp + self.precision_fp == 0:
            raise ValueError(f"{self.unit_id}: empty precision sample")
        if self.recall_tp + self.recall_fn == 0:
            raise ValueError(f"{self.unit_id}: empty recall sample")
        if self.raw < 0:
            raise ValueError(f"{self.unit_id}: raw must be non-negative")

    @property
    def has_weighted(self) -> bool:
        return self.precision_weighted is not None and self.recall_weighted is not None


@dataclass
class CorrectionResult:
    """Posterior over a unit's corrected quantity."""

    unit_id: str
    raw: float
    draws: np.ndarray
    alpha_precision: float
    beta_precision: float
    alpha_recall: float
    beta_recall: float
    scale: float = 1.0
    spec: str = "A"

    @property
    def precision_mean(self) -> float:
        return self.alpha_precision / (self.alpha_precision + self.beta_precision)

    @property
    def recall_mean(self) -> float:
        return self.alpha_recall / (self.alpha_recall + self.beta_recall)

    @property
    def mean(self) -> float:
        return float(np.nanmean(self.draws))

    def ci(self, level: float = 0.99) -> tuple[float, float]:
        lo, hi = np.nanquantile(self.draws, [(1 - level) / 2, 1 - (1 - level) / 2])
        return float(lo), float(hi)

    def half_width_pct(self, level: float = 0.99) -> float:
        """Half-width of the credible interval, as a share of the mean."""
        lo, hi = self.ci(level)
        return (hi - lo) / 2 / self.mean


@dataclass
class AuditFlag:
    """Verdict for one unit against one reference value."""

    unit_id: str
    status: str  # "below" | "within" | "above"
    reported_value: float
    corrected_mean: float
    ci: tuple[float, float]
    level: float

    @property
    def gap(self) -> float:
        """Corrected minus reported. Positive means capacity missing from the reference."""
        return self.corrected_mean - self.reported_value

    @property
    def gap_pct(self) -> float:
        return self.gap / self.corrected_mean

    def __bool__(self) -> bool:
        return self.status != "within"
