"""Two plotting primitives, deliberately minimal.

Everything else in the paper's figure set is composition on top of these, and
composition is better done in the notebook than behind a keyword argument. Both
functions accept an existing ``ax`` so they can be dropped into any layout.
"""

from __future__ import annotations

import numpy as np

from .datatypes import CorrectionResult

__all__ = ["plot_posterior", "plot_totals"]

_BLUE = "#0072B2"
_ORANGE = "#E69F00"
_GREY = "#333333"


def _require_mpl():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "figures need matplotlib: pip install 'bayesian_pv_census[figures]'"
        ) from exc
    return plt


def plot_posterior(
    result: CorrectionResult,
    reported_value: float | None = None,
    levels: tuple[float, ...] = (0.95, 0.99),
    ax=None,
    bins: int = 80,
    color: str = _BLUE,
):
    """Posterior of one unit's corrected quantity.

    Shades one band per credible level, marks the raw detected value and, if
    given, the reference under audit. Whether the reference falls inside the
    outermost band is the audit verdict, read directly off the plot.
    """
    plt = _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 3.0), layout="constrained")

    draws = result.draws[~np.isnan(result.draws)]
    ax.hist(draws, bins=bins, color=color, alpha=0.75, edgecolor="white", linewidth=0.2)

    for i, lv in enumerate(sorted(levels, reverse=True)):
        lo, hi = result.ci(lv)
        ax.axvspan(lo, hi, color=_ORANGE, alpha=0.10 + 0.08 * i, lw=0,
                   label=f"{lv:.0%} CI", zorder=0)

    ax.axvline(result.raw, color=_GREY, ls="--", lw=1.0, label="raw")
    ax.axvline(result.mean, color=_ORANGE, lw=1.4, label="corrected mean")
    if reported_value is not None:
        ax.axvline(reported_value, color=_GREY, lw=1.4, label="reported")

    ax.set_xlabel("Corrected quantity")
    ax.set_ylabel("Posterior draws")
    ax.set_title(str(result.unit_id), loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize="small")
    return ax.figure


def plot_totals(
    table,
    value_col: str = "corrected_mean",
    low_col: str = "ci99_low",
    high_col: str = "ci99_high",
    reference_col: str | None = "reported_value",
    sort: bool = True,
    ax=None,
    max_units: int | None = 60,
):
    """Corrected quantities with their intervals, one row per unit.

    A ranked interval plot rather than a map: the package holds no geometry.
    Sorting by the corrected value puts the units whose interval excludes the
    reference at the ends, which is usually what the reader is looking for.
    """
    plt = _require_mpl()
    df = table.copy()
    if sort:
        df = df.sort_values(value_col)
    if max_units is not None and len(df) > max_units:
        raise ValueError(
            f"{len(df)} units is too many to label; pass max_units=None to force, "
            "or subset the table first"
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(5.0, max(2.5, 0.18 * len(df))), layout="constrained")

    y = np.arange(len(df))
    ax.hlines(y, df[low_col], df[high_col], color=_BLUE, lw=2.0)
    ax.plot(df[value_col], y, "o", ms=4, color=_BLUE, label="corrected")
    if reference_col and reference_col in df.columns:
        ax.plot(df[reference_col], y, "|", ms=9, mew=1.6, color=_GREY, label="reported")

    ax.set_yticks(y)
    ax.set_yticklabels(df["unit_id"])
    ax.set_xlabel("Quantity")
    ax.legend(frameon=False, fontsize="small")
    return ax.figure
