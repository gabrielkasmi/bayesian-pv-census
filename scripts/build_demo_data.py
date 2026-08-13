"""Rebuild the shipped demo dataset from the paper's source tables.

Run from inside the paper's repository. It reads the per-unit validation counts
from ``0_data/eval/detection/table.csv`` and the raw and reference totals from
``1_analysis/comparison_ecarts_departements.csv``, writes
``src/bayesian_pv_census/data/france_2024.csv``, and then checks that the result
still reproduces the published flags.

This exists so the demo data has a stated provenance rather than being a frozen
artefact nobody can regenerate. The regression tests themselves live in
``tests/`` and run against the shipped file, with no dependency on this script.

    python scripts/build_demo_data.py [--check-only]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayesian_pv_census import correct_batch, read_units_csv, run_battery  # noqa: E402

OUT = ROOT / "src" / "bayesian_pv_census" / "data" / "france_2024.csv"

EXPECTED = {
    "n_units": 93,
    "A_below": 25,
    "A_above": 8,
    "core_below": 18,
    "core_above": 7,
    "national_kwp": 4_033_003,
}


def find_paper_root(start: Path) -> Path:
    for parent in [start, *start.parents]:
        if (parent / "1_analysis").is_dir() and (parent / "0_data").is_dir():
            return parent
    raise FileNotFoundError("paper repository not found above this script")


def build(paper_root: Path) -> pd.DataFrame:
    calib = pd.read_csv(paper_root / "0_data/eval/detection/table.csv", dtype={"dpt": str})
    comp = pd.read_csv(
        paper_root / "1_analysis/comparison_ecarts_departements.csv", dtype={"dpt": str}
    )

    df = comp.merge(
        calib[
            ["dpt", "tp_precision", "fp_precision", "tp_recall", "fn_recall",
             "precision_kwp", "recall_kwp", "n_recall_kwp"]
        ],
        on="dpt",
        how="inner",
    ).dropna(
        subset=["tp_precision", "fp_precision", "tp_recall", "fn_recall",
                "p_inst_raw", "kWp_rte"]
    )

    # The four validation counts are NOT cast to integers, and must not be.
    # False negatives that were not re-reviewed carry a weight of one minus the
    # measured false-FN rate (0.932), true positives a weight of one, so
    # ``recall_fn`` is a fractional pseudo-count -- 32.62 rather than 35. Beta
    # posteriors take fractional pseudo-counts without complaint; rounding them
    # to integers silently discards the ground-truth validity correction and
    # moves the national total by 0.4%.
    out = pd.DataFrame(
        {
            "unit_id": df["dpt"],
            "unit_name": df["nom"],
            "raw": df["p_inst_raw"].round(3),
            "precision_tp": df["tp_precision"].round(6),
            "precision_fp": df["fp_precision"].round(6),
            "recall_tp": df["tp_recall"].round(6),
            "recall_fn": df["fn_recall"].round(6),
            "precision_weighted": df["precision_kwp"].round(9),
            "recall_weighted": df["recall_kwp"].round(9),
            "n_recall_weighted": df["n_recall_kwp"].astype("Int64"),
            "reported_value": df["kWp_rte"].round(3),
        }
    ).sort_values("unit_id").reset_index(drop=True)

    # Installation counts are deliberately left out: the paper audits capacity,
    # and a count column would imply a quantity that was never audited.
    return out


def check() -> int:
    units = read_units_csv(OUT)
    battery = run_battery(units, prior="empirical_bayes", level=0.99)
    total = correct_batch(units, prior="empirical_bayes")["corrected_mean"].sum()

    got = {
        "n_units": len(units),
        "A_below": int((battery.flags["A"] == "below").sum()),
        "A_above": int((battery.flags["A"] == "above").sum()),
        "core_below": len(battery.hard_core("below")),
        "core_above": len(battery.negative_control()),
        "national_kwp": round(total),
    }

    print(battery.summary().to_string())
    print("\nconcordance A x B")
    print(battery.concordance_table().to_string())

    print("\n{:<14} {:>12} {:>12}".format("check", "expected", "got"))
    ok = True
    for k, v in EXPECTED.items():
        hit = abs(got[k] - v) <= (2000 if k == "national_kwp" else 0)
        ok &= hit
        print(f"{k:<14} {v:>12,} {got[k]:>12,}   {'OK' if hit else 'MISMATCH'}")

    if not ok:
        print(
            "\nMismatch. Most likely causes, in order: the specification-B fallback "
            "threshold, the credible level, or a change in the frozen input tables."
        )
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true",
                    help="verify the shipped file without rebuilding it")
    args = ap.parse_args()

    if not args.check_only:
        paper_root = find_paper_root(Path(__file__).resolve())
        out = build(paper_root)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(OUT, index=False)
        print(f"wrote {len(out)} units to {OUT.relative_to(ROOT)}\n")

    return check()


if __name__ == "__main__":
    raise SystemExit(main())
