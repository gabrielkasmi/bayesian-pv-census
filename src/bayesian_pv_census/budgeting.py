"""How many annotations does a target precision buy, and vice versa.

The delta method on ``log(P/R)`` gives a closed form for the credible interval's
half-width, which inverts into a sample-size rule. Planning the annotation
effort therefore needs no simulation, only a guess at the detector's precision
and recall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

__all__ = ["half_width_closed_form", "required_sample_size", "Budget"]


@dataclass
class Budget:
    n_precision: int
    n_recall: int
    achieved_half_width: float

    @property
    def total(self) -> int:
        return self.n_precision + self.n_recall


def half_width_closed_form(
    precision: float,
    recall: float,
    n_precision: float,
    n_recall: float,
    level: float = 0.99,
) -> float:
    """Relative half-width of the credible interval on the correction factor.

        h = z * sqrt( (1-P)/(P*n_P) + (1-R)/(R*n_R) )

    The two terms are the sampling variance of ``log P`` and of ``log R``. They
    add because precision and recall are estimated on independent samples. The
    expression is a first-order approximation; it agrees with the bootstrap to
    a correlation above 0.999 over the range of rates seen in practice.
    """
    for name, v in (("precision", precision), ("recall", recall)):
        if not 0 < v < 1:
            raise ValueError(f"{name} must be strictly between 0 and 1")
    z = norm.ppf(1 - (1 - level) / 2)
    var = (1 - precision) / (precision * n_precision) + (1 - recall) / (recall * n_recall)
    return float(z * math.sqrt(var))


def required_sample_size(
    target_half_width: float,
    expected_precision: float,
    expected_recall: float,
    level: float = 0.99,
    allocation: str = "equal_variance",
) -> Budget:
    """Annotations needed per unit to reach a target half-width.

    ``allocation='equal_variance'`` splits the variance budget evenly between
    the two terms, which is what the asymmetric floors in the paper approximate:
    recall is the noisier of the two, so it gets the larger share of the budget
    for a given target. ``allocation='equal_n'`` solves for a single sample size
    used on both sides, which is simpler to explain but wastes annotations on
    whichever rate is already well estimated.

    The result is a floor, not a recommendation: it assumes the guessed rates
    are right and ignores stratification.
    """
    if not 0 < target_half_width < 1:
        raise ValueError("target_half_width must be a fraction strictly between 0 and 1")
    z = norm.ppf(1 - (1 - level) / 2)
    budget = (target_half_width / z) ** 2  # total allowed variance

    vp = (1 - expected_precision) / expected_precision
    vr = (1 - expected_recall) / expected_recall

    if allocation == "equal_variance":
        n_p = math.ceil(2 * vp / budget)
        n_r = math.ceil(2 * vr / budget)
    elif allocation == "equal_n":
        n = math.ceil((vp + vr) / budget)
        n_p = n_r = n
    else:
        raise ValueError("allocation must be 'equal_variance' or 'equal_n'")

    achieved = half_width_closed_form(
        expected_precision, expected_recall, n_p, n_r, level=level
    )
    return Budget(n_precision=n_p, n_recall=n_r, achieved_half_width=achieved)
