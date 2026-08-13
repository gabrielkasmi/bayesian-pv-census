"""Tabular input and output. No geometry, no file formats beyond CSV/DataFrame."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from .datatypes import UnitRecord

__all__ = ["read_units_csv", "units_from_dataframe", "units_to_dataframe",
           "load_demo", "has_reported_values", "DEMO_PATH", "REPORTED_PATH"]

REQUIRED = ["unit_id", "raw", "precision_tp", "precision_fp",
            "recall_tp", "recall_fn"]
OPTIONAL = ["reported_value", "precision_weighted", "recall_weighted",
            "n_recall_weighted"]

#: Column names accepted in place of the canonical ones. The field names stay
#: generic on purpose -- ``p_inst_raw`` and ``kWp_rte`` carry the French
#: nomenclature and the name of one particular system operator -- but a table
#: written for the paper should load without being rewritten first.
ALIASES: dict[str, tuple[str, ...]] = {
    "unit_id": ("dpt", "unit", "code", "id"),
    "raw": ("raw_capacity", "p_inst_raw", "n_inst_raw", "detected"),
    "precision_tp": ("tp_precision",),
    "precision_fp": ("fp_precision",),
    "recall_tp": ("tp_recall",),
    "recall_fn": ("fn_recall",),
    "reported_value": ("registry_value", "kWp_rte", "reported", "registry"),
    "precision_weighted": ("precision_kwp", "precision_w"),
    "recall_weighted": ("recall_kwp", "recall_w"),
    "n_recall_weighted": ("n_recall_kwp", "n_recall_w"),
}

DEMO_PATH = Path(__file__).parent / "data" / "france_2024.csv"

#: The reference values audited in the paper come from the French transmission
#: system operator's grid-connection registry, whose redistribution is not the
#: authors' to grant. They live in a sidecar file that is picked up
#: automatically when present and simply absent otherwise, so the package can
#: be released before that clearance arrives without shipping placeholder
#: numbers that would look like data.
REPORTED_PATH = Path(__file__).parent / "data" / "france_2024_reported.csv"


def _canonicalise(df: pd.DataFrame) -> pd.DataFrame:
    """Rename recognised aliases to the canonical field names.

    A canonical column already present always wins; an alias is only consulted
    when the canonical name is absent, so a table carrying both is not silently
    reinterpreted.
    """
    rename: dict[str, str] = {}
    for canon, alts in ALIASES.items():
        if canon in df.columns:
            continue
        for alt in alts:
            if alt in df.columns:
                rename[alt] = canon
                break
    return df.rename(columns=rename) if rename else df


def units_from_dataframe(df: pd.DataFrame) -> list[UnitRecord]:
    """Build unit records from a DataFrame, one row per unit.

    Column names may be canonical or any alias listed in :data:`ALIASES`.

    Rows missing a required field are skipped rather than silently defaulted:
    a unit without a validation sample cannot be corrected, and pretending
    otherwise would fabricate an interval.
    """
    df = _canonicalise(df)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing required columns: {missing}. Canonical names are "
            f"{REQUIRED}; recognised aliases are listed in bayesian_pv_census.io.ALIASES"
        )

    usable = df.dropna(subset=REQUIRED)
    skipped = len(df) - len(usable)
    if skipped:
        warnings.warn(
            f"{skipped} row(s) skipped for missing validation counts", stacklevel=2
        )

    units = []
    for _, row in usable.iterrows():
        kwargs = {c: row[c] for c in REQUIRED}
        kwargs["unit_id"] = str(kwargs["unit_id"])
        for c in OPTIONAL:
            if c in usable.columns and pd.notna(row[c]):
                kwargs[c] = row[c]
        units.append(UnitRecord(**kwargs))
    return units


def read_units_csv(path: str | Path, **read_csv_kwargs) -> list[UnitRecord]:
    """Read a unit table from CSV, accepting the aliases of :data:`ALIASES`."""
    dtype = read_csv_kwargs.pop("dtype", {})
    for c in ("unit_id", *ALIASES["unit_id"]):
        dtype.setdefault(c, str)
    df = pd.read_csv(path, dtype=dtype, **read_csv_kwargs)
    return units_from_dataframe(df)


def units_to_dataframe(units: list[UnitRecord]) -> pd.DataFrame:
    return pd.DataFrame([u.__dict__ for u in units])


def has_reported_values() -> bool:
    """Whether the audited reference values are available in this installation.

    They ship only once their source has cleared redistribution. Without them
    every estimation function still works; only :func:`evaluate` and the audit
    built on it have nothing to compare against.
    """
    return REPORTED_PATH.exists()


def load_demo(as_dataframe: bool = False, warn_if_incomplete: bool = True):
    """The paper's French dataset: 93 reporting units, capacity in kWp.

    One row per continental department, with Paris and the three inner-ring
    departments merged into a single unit (they share an annotation campaign).
    ``raw`` is the detected rooftop capacity below 36 kWp, converted from
    detected surface at 5.5 m2/kWp. The four count columns are the manual
    validation samples, 31,853 annotations in total.

    ``recall_fn`` is fractional on purpose. False negatives that were not
    re-reviewed carry a weight of one minus the measured false-FN rate, true
    positives a weight of one, so a unit can have 32.62 missed installations
    rather than 35. Beta posteriors take fractional pseudo-counts without
    complaint, and rounding them to integers moves the national total by 0.4%.

    Installation counts are deliberately absent: the audit in the paper is about
    capacity, and shipping a count column would imply a quantity that was never
    audited.

    ``reported_value`` is present only when the sidecar file of :data:`REPORTED_PATH`
    is installed; see :func:`has_reported_values`. Nothing is substituted for it
    when it is missing, because a column of plausible-looking placeholders is
    worse than an absent one.

    Returns the unit records, or the table with ``as_dataframe=True``.
    """
    df = pd.read_csv(DEMO_PATH, dtype={"unit_id": str})

    if has_reported_values():
        reported = pd.read_csv(REPORTED_PATH, dtype={"unit_id": str})
        df = df.merge(reported, on="unit_id", how="left")
    elif warn_if_incomplete:
        warnings.warn(
            "the audited reference values are not installed, so this dataset "
            "supports estimation but not the audit. See load_demo.__doc__.",
            stacklevel=2,
        )

    return df if as_dataframe else units_from_dataframe(df)
