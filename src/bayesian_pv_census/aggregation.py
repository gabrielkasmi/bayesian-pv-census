"""What forming the correction factor at a coarser scale costs.

Correcting each unit and summing is not the same as pooling the units' rates
and correcting once. The gap is exact and signed, and it has a closed second-
order form -- see :func:`pooling_penalty`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .correction import (
    DEFAULT_N_DRAWS,
    DEFAULT_SEED,
    _seed_for,
    _resolve_priors,
    fit_empirical_bayes_prior,
)
from .datatypes import UnitRecord

__all__ = ["pooled_factor_draws", "compare_aggregation_scales", "pooling_penalty",
           "AggregationComparison"]


@dataclass
class AggregationComparison:
    totals: pd.DataFrame
    draws: dict[str, np.ndarray] = field(repr=False, default_factory=dict)


def pooled_factor_draws(
    units: list[UnitRecord],
    weights: np.ndarray,
    prior,
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
    key: str = "pooled",
) -> np.ndarray:
    """One correction factor for a whole group: mean of drawn P over mean of drawn R.

    Weights are the units' raw quantities, normalised. Weighting by annotation
    sample size instead would be a different and much worse estimator: how many
    points were annotated in a unit has nothing to do with that unit's share of
    the quantity being corrected.
    """
    prior_p, prior_r = _resolve_priors(prior, None)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()

    a_p = np.array([prior_p.alpha + u.precision_tp for u in units])
    b_p = np.array([prior_p.beta + u.precision_fp for u in units])
    a_r = np.array([prior_r.alpha + u.recall_tp for u in units])
    b_r = np.array([prior_r.beta + u.recall_fn for u in units])

    rng = np.random.default_rng(_seed_for(key, seed))
    p = rng.beta(a_p, b_p, size=(n_draws, len(units))) @ w
    r = rng.beta(a_r, b_r, size=(n_draws, len(units))) @ w
    return np.divide(p, r, out=np.full(n_draws, np.nan), where=r > 0)


def pooling_penalty(units: list[UnitRecord], weights: np.ndarray | None = None) -> dict:
    """Second-order estimate of the relative cost of pooling a group.

        (F_pooled / f_unit) - 1  ~=  -[ CV(R)^2 - rho * CV(P) * CV(R) ]

    where the coefficients of variation and the correlation are taken across the
    units being merged, weighted by their raw quantities. They describe the
    heterogeneity of the population, not the sampling uncertainty of the rates.

    The first term is the cost of recall heterogeneity and is always a penalty,
    because 1/R is convex: pooling always yields a smaller factor and therefore
    a smaller corrected total. The second offsets it when the units that are
    well detected are well detected on both metrics. If every unit shares the
    same recall, the penalty is exactly zero however dispersed precision is.
    """
    p = np.array(
        [u.precision_tp / (u.precision_tp + u.precision_fp) for u in units]
    )
    r = np.array([u.recall_tp / (u.recall_tp + u.recall_fn) for u in units])
    w = np.asarray(
        [u.raw for u in units] if weights is None else weights, dtype=float
    )
    w = w / w.sum()

    mp, mr = float(w @ p), float(w @ r)
    sp = float(np.sqrt(w @ (p - mp) ** 2))
    sr = float(np.sqrt(w @ (r - mr) ** 2))
    cov = float(w @ ((p - mp) * (r - mr)))
    rho = cov / (sp * sr) if sp > 0 and sr > 0 else 0.0
    cv_p, cv_r = sp / mp, sr / mr

    return {
        "cv_precision": cv_p,
        "cv_recall": cv_r,
        "rho": rho,
        "penalty": -(cv_r**2 - rho * cv_p * cv_r),
        "penalty_recall_only": -(cv_r**2),
    }


def compare_aggregation_scales(
    units: list[UnitRecord],
    groups: dict[str, list[str]] | None = None,
    *,
    prior="jeffreys",
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
) -> AggregationComparison:
    """Total under three ways of forming the correction factor.

    Unit level (one factor per unit, then sum) is the reference and, by
    linearity of expectation, reproduces the sum of per-unit means exactly.
    Group level pools within each group. Full pool uses a single factor.

    ``groups`` maps a group label to a list of unit ids. Omit it to compare only
    unit level against the full pool.
    """
    from .correction import correct_unit

    if prior == "empirical_bayes":
        pp, pr, _ = fit_empirical_bayes_prior(units)
        prior = (pp, pr)

    by_id = {u.unit_id: u for u in units}
    draws: dict[str, np.ndarray] = {}

    unit_total = np.zeros(n_draws)
    for u in units:
        unit_total += correct_unit(
            u, prior=prior, n_draws=n_draws, seed=seed
        ).draws
    draws["unit"] = unit_total

    if groups:
        group_total = np.zeros(n_draws)
        for gname, ids in groups.items():
            members = [by_id[i] for i in ids if i in by_id]
            if not members:
                continue
            w = np.array([m.raw for m in members])
            factor = pooled_factor_draws(
                members, w, prior, n_draws=n_draws, seed=seed, key=gname
            )
            group_total += w.sum() * factor
        draws["group"] = group_total

    w_all = np.array([u.raw for u in units])
    draws["pooled"] = w_all.sum() * pooled_factor_draws(
        units, w_all, prior, n_draws=n_draws, seed=seed, key="__all__"
    )

    ref = float(np.nanmean(draws["unit"]))
    rows = []
    for level, d in draws.items():
        lo, hi = np.nanquantile(d, [0.025, 0.975])
        rows.append(
            {
                "level": level,
                "mean": float(np.nanmean(d)),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "gap_vs_unit": float(np.nanmean(d)) / ref - 1,
            }
        )
    return AggregationComparison(totals=pd.DataFrame(rows), draws=draws)
