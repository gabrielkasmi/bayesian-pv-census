"""Turn a raw detected quantity into a posterior over the true quantity.

The correction factor is precision over recall. Both are unknown, both are
estimated from a finite validation sample, so both carry a Beta posterior. The
corrected quantity is the raw total pushed through draws of that ratio.

This is a faithful port of the implementation behind Kasmi et al. (2026): same
conjugate update, same empirical-Bayes moment fit, same per-unit deterministic
seeding. Where the paper's approach is statistically debatable -- notably
specification B, which has no posterior of its own -- the package reproduces it
rather than improving on it, and says so in the docstring.
"""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd

from .datatypes import JEFFREYS, BetaPrior, CorrectionResult, UnitRecord

__all__ = [
    "correct_unit",
    "correct_batch",
    "fit_empirical_bayes_prior",
    "JEFFREYS",
]

DEFAULT_N_DRAWS = 10_000
DEFAULT_SEED = 42
DEFAULT_MIN_WEIGHTED_N = 40


def _seed_for(key, seed: int) -> int:
    """Deterministic seed from a unit key and a global seed.

    Hashing the key rather than using a running counter means a unit draws the
    same numbers whether it is processed alone or inside a batch, and whatever
    the order. Correcting a subset reproduces the full-run values exactly.
    """
    return int(hashlib.md5(f"{seed}_{key}".encode()).hexdigest()[:8], 16)


def fit_empirical_bayes_prior(
    units: list[UnitRecord],
) -> tuple[BetaPrior, BetaPrior, dict]:
    """Fit one Beta prior for precision and one for recall, across a batch.

    Method of moments on the observed per-unit rates, weighted by sample size,
    with the expected binomial sampling noise subtracted from the observed
    variance -- so only genuine between-unit variation ends up in the prior.
    The resulting posterior for a unit is Beta(alpha + tp, beta + fail): the
    prior acts as ``kappa = alpha + beta`` virtual observations at the batch
    mean, pulling small samples toward it and leaving large ones alone. Jeffreys
    is the ``kappa -> 0`` limit.

    ``kappa`` is clipped to [2, 1000] to keep the prior from collapsing when the
    between-unit variance estimate is degenerate.

    Returns the two priors plus a diagnostics dict (batch mean, between-unit
    standard deviation, kappa, number of units).
    """
    if len(units) < 2:
        raise ValueError("empirical Bayes needs at least two units")

    def _fit(success: np.ndarray, fail: np.ndarray) -> tuple[BetaPrior, dict]:
        n = success + fail
        rate = success / n
        mean = float(np.average(rate, weights=n))
        var_obs = float(np.average((rate - mean) ** 2, weights=n))
        noise = float(np.average(rate * (1 - rate) / n, weights=n))
        var_true = max(var_obs - noise, 1e-6)
        kappa = float(np.clip(mean * (1 - mean) / var_true - 1, 2.0, 1000.0))
        diag = {
            "mean": mean,
            "sd_between_units": float(np.sqrt(var_true)),
            "kappa": kappa,
            "n_units": int(len(n)),
        }
        return BetaPrior(mean * kappa, (1 - mean) * kappa), diag

    p_tp = np.array([u.precision_tp for u in units], dtype=float)
    p_fp = np.array([u.precision_fp for u in units], dtype=float)
    r_tp = np.array([u.recall_tp for u in units], dtype=float)
    r_fn = np.array([u.recall_fn for u in units], dtype=float)

    prior_p, diag_p = _fit(p_tp, p_fp)
    prior_r, diag_r = _fit(r_tp, r_fn)
    return prior_p, prior_r, {"precision": diag_p, "recall": diag_r}


def _resolve_priors(prior, prior_params) -> tuple[BetaPrior, BetaPrior]:
    if isinstance(prior, str):
        if prior == "jeffreys":
            return JEFFREYS, JEFFREYS
        if prior == "empirical_bayes":
            raise ValueError(
                "prior='empirical_bayes' is a batch-level object; call "
                "fit_empirical_bayes_prior() and pass the result, or use correct_batch()"
            )
        raise ValueError(f"unknown prior: {prior!r}")
    if isinstance(prior, BetaPrior):
        return prior, prior
    if isinstance(prior, (tuple, list)) and len(prior) == 2:
        return prior[0], prior[1]
    raise TypeError("prior must be 'jeffreys', a BetaPrior, or a (precision, recall) pair")


def correct_unit(
    unit: UnitRecord | None = None,
    *,
    raw: float | None = None,
    precision_tp: float | None = None,
    precision_fp: float | None = None,
    recall_tp: float | None = None,
    recall_fn: float | None = None,
    unit_id: str = "unit",
    reported_value: float | None = None,
    precision_weighted: float | None = None,
    recall_weighted: float | None = None,
    n_recall_weighted: int | None = None,
    prior="jeffreys",
    prior_params=None,
    weighted: bool = False,
    min_weighted_n: int | None = DEFAULT_MIN_WEIGHTED_N,
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
) -> CorrectionResult:
    """Correct one unit's raw quantity for detection error.

    Accepts either a :class:`UnitRecord` or the individual fields.

    Specifications
    --------------
    ``weighted=False`` is specification A: precision and recall are counted over
    annotated objects, each Beta-posterior is drawn independently, and the raw
    quantity is multiplied by the ratio.

    ``weighted=True`` is specification B, exactly as in the paper. The weighted
    rates are point estimates -- a mean of the hit indicator weighted by each
    object's size -- with no distribution of their own. B is therefore applied
    as a deterministic rescaling of A's posterior by ``(P_w / R_w) / (P / R)``.
    B's interval is A's interval, shifted. This is a known limitation of the
    published method, reproduced here on purpose; a genuinely weighted posterior
    would need an effective sample size, which the paper does not compute.

    Below ``min_weighted_n`` annotated recall points with a known size, B falls
    back to the count-based recall, as in the paper. Pass ``None`` to disable,
    but read what that costs first: a weighted recall computed on a handful of
    points is not merely noisy, it can be near zero when the few sized points
    happen to be missed, and the correction factor then diverges. On the shipped
    French data the fallback fires on 59 of the 93 units -- the median unit has
    27 sized recall points -- so it is load-bearing rather than a contingency.
    Where it fires, B differs from A through the weighting of precision only.
    """
    if unit is None:
        unit = UnitRecord(
            unit_id=unit_id,
            raw=raw,
            precision_tp=precision_tp,
            precision_fp=precision_fp,
            recall_tp=recall_tp,
            recall_fn=recall_fn,
            reported_value=reported_value,
            precision_weighted=precision_weighted,
            recall_weighted=recall_weighted,
            n_recall_weighted=n_recall_weighted,
        )

    prior_p, prior_r = _resolve_priors(prior, prior_params)

    a_p = prior_p.alpha + unit.precision_tp
    b_p = prior_p.beta + unit.precision_fp
    a_r = prior_r.alpha + unit.recall_tp
    b_r = prior_r.beta + unit.recall_fn

    rng = np.random.default_rng(_seed_for(unit.unit_id, seed))
    p = rng.beta(a_p, b_p, size=n_draws)
    r = rng.beta(a_r, b_r, size=n_draws)
    factor = np.divide(p, r, out=np.full(n_draws, np.nan), where=r > 0)

    scale, spec = 1.0, "A"
    if weighted and not unit.has_weighted:
        # Faithful to the paper: a unit with no weighted rates keeps scale 1, so
        # specification B reduces to A for that unit rather than dropping it.
        warnings.warn(
            f"{unit.unit_id}: no weighted rates, specification B falls back to A",
            stacklevel=2,
        )
        spec = "B"
    elif weighted:
        p_count = unit.precision_tp / (unit.precision_tp + unit.precision_fp)
        r_count = unit.recall_tp / (unit.recall_tp + unit.recall_fn)
        r_w = unit.recall_weighted
        if (
            min_weighted_n is not None
            and unit.n_recall_weighted is not None
            and unit.n_recall_weighted < min_weighted_n
        ):
            r_w = r_count  # fallback: weighted recall too noisy on this unit
        scale = float((unit.precision_weighted / r_w) / (p_count / r_count))
        spec = "B"

    return CorrectionResult(
        unit_id=unit.unit_id,
        raw=unit.raw,
        draws=unit.raw * factor * scale,
        alpha_precision=a_p,
        beta_precision=b_p,
        alpha_recall=a_r,
        beta_recall=b_r,
        scale=scale,
        spec=spec,
    )


def correct_batch(
    units: list[UnitRecord],
    *,
    prior="jeffreys",
    weighted: bool = False,
    min_weighted_n: int | None = DEFAULT_MIN_WEIGHTED_N,
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
    return_results: bool = False,
):
    """Correct a batch of units.

    ``prior='empirical_bayes'`` is a batch-level object: the prior is fitted by
    pooling every unit's validation counts, then applied to each. This is why
    the batch is a first-class function rather than a loop.

    Returns a DataFrame with one row per unit, or ``(DataFrame, results)`` if
    ``return_results=True``.
    """
    if prior == "empirical_bayes":
        prior_p, prior_r, _ = fit_empirical_bayes_prior(units)
        prior = (prior_p, prior_r)

    results = [
        correct_unit(
            u,
            prior=prior,
            weighted=weighted,
            min_weighted_n=min_weighted_n,
            n_draws=n_draws,
            seed=seed,
        )
        for u in units
    ]

    rows = []
    for u, res in zip(units, results):
        lo95, hi95 = res.ci(0.95)
        lo99, hi99 = res.ci(0.99)
        rows.append(
            {
                "unit_id": res.unit_id,
                "raw": res.raw,
                "corrected_mean": res.mean,
                "ci95_low": lo95,
                "ci95_high": hi95,
                "ci99_low": lo99,
                "ci99_high": hi99,
                "half_width_pct_99": res.half_width_pct(0.99),
                "precision": res.precision_mean,
                "recall": res.recall_mean,
                "scale": res.scale,
                "spec": res.spec,
                "reported_value": u.reported_value,
            }
        )
    df = pd.DataFrame(rows)
    return (df, results) if return_results else df
