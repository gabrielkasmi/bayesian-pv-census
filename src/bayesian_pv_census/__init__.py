"""bayesian_pv_census -- turn a detector's output into a census, then audit a register against it.

A detector's raw count is not a measurement: it misses objects and invents
others, at rates that vary from place to place. Given a validation sample,
this package turns that raw count into a posterior over the true quantity, and
turns the posterior into a verdict on whatever register claims to record it.

Nothing here knows about photovoltaics, France, or geometry. A "unit" is
anything with a raw total and a validation sample, and ``raw`` is whatever
quantity you chose to count -- installed capacity, number of installations,
roof area. The package ships the paper's French data as a demo; see
:func:`load_demo`.

Reference implementation of the statistical core of:
    Kasmi, G. et al. (2026). Joule.
"""

from .datatypes import JEFFREYS, AuditFlag, BetaPrior, CorrectionResult, UnitRecord
from .correction import correct_batch, correct_unit, fit_empirical_bayes_prior
from .audit import (
    BatteryResult,
    compare_reference_variants,
    conversion_threshold,
    evaluate,
    evaluate_batch,
    run_battery,
)
from .budgeting import Budget, half_width_closed_form, required_sample_size
from .aggregation import compare_aggregation_scales, pooling_penalty
from .io import (
    has_reported_values,
    load_demo,
    read_units_csv,
    units_from_dataframe,
    units_to_dataframe,
)

__version__ = "0.2.0"

__all__ = [
    "UnitRecord", "BetaPrior", "CorrectionResult", "AuditFlag", "JEFFREYS",
    "correct_unit", "correct_batch", "fit_empirical_bayes_prior",
    "evaluate", "evaluate_batch", "run_battery", "BatteryResult",
    "conversion_threshold", "compare_reference_variants",
    "required_sample_size", "half_width_closed_form", "Budget",
    "compare_aggregation_scales", "pooling_penalty",
    "read_units_csv", "units_from_dataframe", "units_to_dataframe",
    "load_demo", "has_reported_values",
    "__version__",
]
