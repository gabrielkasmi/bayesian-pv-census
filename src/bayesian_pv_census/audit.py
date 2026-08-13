"""Compare a reference value against the corrected posterior, and across specifications."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .correction import DEFAULT_MIN_WEIGHTED_N, DEFAULT_N_DRAWS, DEFAULT_SEED, correct_batch
from .datatypes import AuditFlag, CorrectionResult, UnitRecord

__all__ = ["evaluate", "evaluate_batch", "run_battery", "BatteryResult",
           "conversion_threshold", "compare_reference_variants"]


def evaluate(
    result: CorrectionResult,
    reported_value: float | None = None,
    level: float = 0.99,
) -> AuditFlag:
    """Where does the reported value fall relative to the corrected posterior?

    ``below`` means the reference is under the lower bound: capacity is missing
    from it. ``above`` means the reference exceeds the upper bound. ``within``
    means the two are compatible at this credible level.

    The interval is the only thing that decides. A large gap inside a wide
    interval is not a finding; a small gap outside a tight one is.
    """
    if reported_value is None:
        raise ValueError(f"{result.unit_id}: no registry value to evaluate against")
    lo, hi = result.ci(level)
    if reported_value < lo:
        status = "below"
    elif reported_value > hi:
        status = "above"
    else:
        status = "within"
    return AuditFlag(
        unit_id=result.unit_id,
        status=status,
        reported_value=float(reported_value),
        corrected_mean=result.mean,
        ci=(lo, hi),
        level=level,
    )


def evaluate_batch(
    results: list[CorrectionResult],
    units: list[UnitRecord],
    level: float = 0.99,
) -> pd.DataFrame:
    """Evaluate every unit that carries a reference value."""
    rows = []
    for res, u in zip(results, units):
        if u.reported_value is None:
            continue
        f = evaluate(res, u.reported_value, level=level)
        rows.append(
            {
                "unit_id": f.unit_id,
                "status": f.status,
                "reported_value": f.reported_value,
                "corrected_mean": f.corrected_mean,
                "ci_low": f.ci[0],
                "ci_high": f.ci[1],
                "gap": f.gap,
                "gap_pct": f.gap_pct,
            }
        )
    return pd.DataFrame(rows)


def conversion_threshold(
    result: CorrectionResult,
    reported_value: float,
    direction: str,
    level: float = 0.99,
    retained_scale: float = 1.0,
) -> float:
    """Scale factor at which this unit's flag would flip, in closed form.

    Rescaling every detected quantity by a constant (a different surface-to-power
    coefficient, a different filtering threshold) multiplies the posterior and
    both its bounds, while the reference value stays put. The status is therefore
    monotone in that constant and flips at a single point, with no numerical
    sweep needed.

    The two directions are mirror images. A unit flagged ``below`` loses its flag
    when the scale *falls* to ``retained_scale * registry / CI_low``; a unit
    flagged ``above`` loses it when the scale *rises* to
    ``retained_scale * registry / CI_high``.
    """
    lo, hi = result.ci(level)
    if direction == "below":
        return float(retained_scale * reported_value / lo)
    if direction == "above":
        return float(retained_scale * reported_value / hi)
    raise ValueError("direction must be 'below' or 'above'")


class BatteryResult:
    """Flags for every unit under every specification."""

    def __init__(self, flags: pd.DataFrame, tables: dict[str, pd.DataFrame]):
        self.flags = flags          # unit_id x spec -> status
        self.tables = tables        # spec -> full correction table

    def concordance_table(self, spec_a: str = "A", spec_b: str = "B") -> pd.DataFrame:
        """Crosstab of two specifications' verdicts.

        The diagonal cells define the hard core. The two off-diagonal corners
        (below/above and above/below) are the substantive check: if they are
        empty, no unit changes sign between specifications, and the disagreement
        is only ever about the boundary with ``within``.
        """
        order = ["below", "within", "above"]
        out = pd.crosstab(self.flags[spec_a], self.flags[spec_b])
        return out.reindex(index=order, columns=order, fill_value=0)

    def hard_core(self, status: str = "below") -> list[str]:
        """Units flagged ``status`` by every specification in the battery."""
        cols = [c for c in self.flags.columns if c != "unit_id"]
        mask = np.logical_and.reduce([self.flags[c] == status for c in cols])
        return self.flags.loc[mask, "unit_id"].tolist()

    def negative_control(self) -> list[str]:
        """Units unanimously flagged in the opposite direction.

        A method that manufactured discrepancies would produce these in numbers
        comparable to the hard core. They are the control group.
        """
        return self.hard_core(status="above")

    def summary(self) -> pd.DataFrame:
        cols = [c for c in self.flags.columns if c != "unit_id"]
        return pd.DataFrame(
            {c: self.flags[c].value_counts() for c in cols}
        ).reindex(["below", "within", "above"]).fillna(0).astype(int)


def run_battery(
    units: list[UnitRecord],
    specs: dict[str, dict] | None = None,
    *,
    prior="jeffreys",
    level: float = 0.99,
    min_weighted_n: int | None = DEFAULT_MIN_WEIGHTED_N,
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
) -> BatteryResult:
    """Run the audit under several specifications and cross-tabulate the verdicts.

    ``specs`` maps a label to a keyword dict. Two keys are understood:
    ``weighted`` (bool, specification B) and ``scale`` (float, a multiplicative
    rescaling of every raw quantity -- the paper's specification C, expressed
    generically rather than as a surface-to-power coefficient).

    The default battery is the paper's: A on counts, B capacity-weighted.
    """
    if specs is None:
        specs = {"A": {"weighted": False}, "B": {"weighted": True}}

    flags = pd.DataFrame({"unit_id": [u.unit_id for u in units]})
    tables: dict[str, pd.DataFrame] = {}

    for label, cfg in specs.items():
        scale = cfg.get("scale", 1.0)
        scaled = units
        if scale != 1.0:
            scaled = [
                UnitRecord(**{**u.__dict__, "raw": u.raw * scale})
                for u in units
            ]
        df, results = correct_batch(
            scaled,
            prior=prior,
            weighted=cfg.get("weighted", False),
            min_weighted_n=min_weighted_n,
            n_draws=n_draws,
            seed=seed,
            return_results=True,
        )
        tables[label] = df
        status = []
        for res, u in zip(results, units):
            status.append(
                evaluate(res, u.reported_value, level=level).status
                if u.reported_value is not None
                else None
            )
        flags[label] = status

    return BatteryResult(flags=flags, tables=tables)


def compare_reference_variants(
    results: list[CorrectionResult],
    units: list[UnitRecord],
    variant_a: dict[str, float],
    variant_b: dict[str, float],
    level: float = 0.99,
    names: tuple[str, str] = ("a", "b"),
) -> pd.DataFrame:
    """Audit the same corrected estimate against two versions of a reference.

    Useful whenever a register is published in more than one form -- truncated
    and complete, provisional and consolidated -- to separate what the reference
    does from what the audit does. The corrected estimate is held fixed, so any
    change in verdict belongs to the reference.
    """
    na, nb = names
    rows = []
    for res, u in zip(results, units):
        va, vb = variant_a.get(u.unit_id), variant_b.get(u.unit_id)
        if va is None or vb is None:
            continue
        sa = evaluate(res, va, level=level).status
        sb = evaluate(res, vb, level=level).status
        rows.append(
            {
                "unit_id": u.unit_id,
                f"value_{na}": va,
                f"value_{nb}": vb,
                f"status_{na}": sa,
                f"status_{nb}": sb,
                "changed": sa != sb,
            }
        )
    return pd.DataFrame(rows)
