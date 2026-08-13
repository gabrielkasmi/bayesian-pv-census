"""Test suite.

Two kinds of test, deliberately kept apart. The synthetic ones validate the
mathematics and would still hold in a country nobody has surveyed. The ones at
the bottom pin the package to the published French numbers, using the demo data
that ships with it, so a regression in the engine cannot pass silently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bayesian_pv_census import (
    JEFFREYS,
    UnitRecord,
    compare_aggregation_scales,
    correct_batch,
    correct_unit,
    evaluate,
    fit_empirical_bayes_prior,
    half_width_closed_form,
    has_reported_values,
    load_demo,
    pooling_penalty,
    required_sample_size,
    run_battery,
    units_from_dataframe,
)
from bayesian_pv_census.audit import conversion_threshold


def make_unit(uid="u", raw=1000.0, p=(120, 20), r=(80, 40), registry=None, **kw):
    return UnitRecord(
        unit_id=uid, raw=raw,
        precision_tp=p[0], precision_fp=p[1],
        recall_tp=r[0], recall_fn=r[1],
        reported_value=registry, **kw
    )


def synthetic_batch(n=30, seed=0):
    rng = np.random.default_rng(seed)
    units = []
    for i in range(n):
        p_true = rng.uniform(0.7, 0.95)
        r_true = rng.uniform(0.45, 0.80)
        n_p, n_r = 120, 90
        tp_p = rng.binomial(n_p, p_true)
        tp_r = rng.binomial(n_r, r_true)
        raw = float(rng.uniform(500, 5000))
        units.append(
            UnitRecord(
                unit_id=f"u{i:02d}", raw=raw,
                precision_tp=tp_p, precision_fp=n_p - tp_p,
                recall_tp=tp_r, recall_fn=n_r - tp_r,
                reported_value=raw * p_true / r_true * rng.uniform(0.75, 1.1),
            )
        )
    return units


# --------------------------------------------------------------------- correction
def test_correction_recovers_the_ratio():
    """With a large sample the posterior mean sits on raw * P/R."""
    u = make_unit(raw=1000.0, p=(9000, 1000), r=(6000, 4000))  # P=0.9, R=0.6
    res = correct_unit(u, n_draws=20000)
    assert res.mean == pytest.approx(1000 * 0.9 / 0.6, rel=0.01)


def test_seeding_is_order_independent():
    """A unit draws the same numbers alone or inside a batch."""
    units = synthetic_batch(5)
    solo = correct_unit(units[3]).draws
    batch = correct_batch(units, return_results=True)[1][3].draws
    np.testing.assert_allclose(solo, batch)


def test_same_draws_across_quantities():
    """Correcting two quantities for one unit reuses the same factor draws.

    The seed is derived from the unit id, not from the payload, so a capacity
    correction and a count correction for the same unit are mutually consistent
    draw by draw. Their ratio is then exactly the ratio of the raw totals, with
    no Monte-Carlo noise of its own.
    """
    capacity = make_unit("dept_86", raw=26_800.0)
    counts = make_unit("dept_86", raw=5_120.0)
    ratio = correct_unit(counts).draws / correct_unit(capacity).draws
    np.testing.assert_allclose(ratio, 5_120.0 / 26_800.0)


def test_more_data_narrows_the_interval():
    wide = correct_unit(make_unit(p=(12, 2), r=(8, 4)))
    tight = correct_unit(make_unit(p=(1200, 200), r=(800, 400)))
    assert tight.half_width_pct(0.99) < wide.half_width_pct(0.99)


def test_empirical_bayes_shrinks_small_samples():
    """A small unit moves toward the batch mean; a large one barely moves."""
    units = synthetic_batch(40)
    small = UnitRecord("small", 1000, 4, 6, 3, 7)      # P=0.4, R=0.3, far below
    big = UnitRecord("big", 1000, 4000, 6000, 3000, 7000)  # same rates, huge n
    batch = units + [small, big]
    pp, pr, diag = fit_empirical_bayes_prior(batch)

    def prec(u, prior):
        r = correct_unit(u, prior=prior)
        return r.precision_mean

    shift_small = abs(prec(small, (pp, pr)) - prec(small, "jeffreys"))
    shift_big = abs(prec(big, (pp, pr)) - prec(big, "jeffreys"))
    assert shift_small > 10 * shift_big
    assert diag["precision"]["kappa"] >= 2.0


def test_empirical_bayes_needs_a_batch():
    with pytest.raises(ValueError):
        correct_unit(make_unit(), prior="empirical_bayes")


# ------------------------------------------------------------------ specification B
def test_spec_b_is_a_deterministic_rescale():
    """B shifts A's posterior; it adds no uncertainty of its own."""
    u = make_unit(precision_weighted=0.95, recall_weighted=0.55, n_recall_weighted=100)
    a = correct_unit(u)
    b = correct_unit(u, weighted=True)
    ratio = b.draws / a.draws
    assert np.allclose(ratio, ratio[0])
    assert b.half_width_pct(0.99) == pytest.approx(a.half_width_pct(0.99), rel=1e-9)


def test_spec_b_falls_back_below_threshold():
    """Too few sized recall points and B reverts to the counted recall."""
    kw = dict(precision_weighted=0.95, recall_weighted=0.30)
    few = correct_unit(make_unit(n_recall_weighted=5, **kw), weighted=True)
    many = correct_unit(make_unit(n_recall_weighted=500, **kw), weighted=True)
    assert few.scale != pytest.approx(many.scale)


def test_spec_b_without_weighted_rates_falls_back_to_a():
    """As in the paper: a unit with no weighted rates keeps scale 1 rather than
    dropping out of specification B."""
    with pytest.warns(UserWarning):
        b = correct_unit(make_unit(), weighted=True)
    assert b.scale == 1.0
    np.testing.assert_allclose(b.draws, correct_unit(make_unit()).draws)


# ------------------------------------------------------------------------- audit
def test_evaluate_three_way():
    res = correct_unit(make_unit(raw=1000.0, p=(9000, 1000), r=(6000, 4000)))
    lo, hi = res.ci(0.99)
    assert evaluate(res, lo * 0.5).status == "below"
    assert evaluate(res, hi * 1.5).status == "above"
    assert evaluate(res, res.mean).status == "within"


def test_wider_level_is_more_conservative():
    """A 99% interval can only turn flags off relative to a 95% one."""
    units = synthetic_batch(40)
    _, results = correct_batch(units, return_results=True)
    flagged95 = {r.unit_id for r, u in zip(results, units)
                 if evaluate(r, u.reported_value, 0.95).status != "within"}
    flagged99 = {r.unit_id for r, u in zip(results, units)
                 if evaluate(r, u.reported_value, 0.99).status != "within"}
    assert flagged99 <= flagged95


def test_hard_core_is_subset_of_every_spec():
    """Structural invariant, independent of the data."""
    units = [
        make_unit(f"u{i}", raw=1000 + 50 * i, registry=700 + 40 * i,
                  precision_weighted=0.9 + 0.001 * i,
                  recall_weighted=0.6 + 0.002 * i, n_recall_weighted=100)
        for i in range(25)
    ]
    battery = run_battery(units)
    core = set(battery.hard_core("below"))
    for spec in ("A", "B"):
        flagged = set(battery.flags.loc[battery.flags[spec] == "below", "unit_id"])
        assert core <= flagged


def test_conversion_threshold_flips_the_flag():
    """Rescaling past c* changes the verdict, and not before."""
    u = make_unit(raw=1000.0, p=(900, 100), r=(600, 400), registry=1000.0)
    res = correct_unit(u)
    flag = evaluate(res, u.reported_value)
    assert flag.status == "below"
    c_star = conversion_threshold(res, u.reported_value, "below")

    scaled = UnitRecord(**{**u.__dict__, "raw": u.raw * c_star * 0.99})
    assert evaluate(correct_unit(scaled), u.reported_value).status == "within"
    still = UnitRecord(**{**u.__dict__, "raw": u.raw * c_star * 1.01})
    assert evaluate(correct_unit(still), u.reported_value).status == "below"


# ----------------------------------------------------------------------- budgeting
def test_closed_form_matches_bootstrap():
    """Delta method against the Monte-Carlo interval, across a grid of rates."""
    rows = []
    for p in (0.70, 0.80, 0.90):
        for r in (0.50, 0.65, 0.80):
            n_p, n_r = 120, 92  # the paper's median annotation counts
            tp_p, tp_r = round(p * n_p), round(r * n_r)
            res = correct_unit(
                make_unit(p=(tp_p, n_p - tp_p), r=(tp_r, n_r - tp_r)), n_draws=40000
            )
            rows.append((res.half_width_pct(0.99),
                         half_width_closed_form(p, r, n_p, n_r, 0.99)))
    boot, closed = np.array(rows).T
    assert np.corrcoef(boot, closed)[0, 1] > 0.999
    assert np.max(np.abs(boot - closed) / closed) < 0.15


def test_budget_monotonicity():
    base = required_sample_size(0.15, 0.85, 0.65)
    assert required_sample_size(0.10, 0.85, 0.65).total > base.total   # tighter target
    assert required_sample_size(0.15, 0.60, 0.65).total > base.total   # worse precision
    assert required_sample_size(0.15, 0.85, 0.40).total > base.total   # worse recall


def test_budget_achieves_its_target():
    for target in (0.05, 0.10, 0.20):
        b = required_sample_size(target, 0.85, 0.65)
        assert b.achieved_half_width <= target * 1.001


# --------------------------------------------------------------------- aggregation
def test_unit_level_reproduces_sum_of_means():
    """Linearity of expectation: the reference total is the sum of unit means."""
    units = synthetic_batch(20)
    comp = compare_aggregation_scales(units)
    per_unit = sum(correct_unit(u).mean for u in units)
    unit_level = comp.totals.loc[comp.totals.level == "unit", "mean"].iloc[0]
    assert unit_level == pytest.approx(per_unit, rel=1e-12)


def test_pooling_is_always_a_penalty():
    units = synthetic_batch(40, seed=3)
    comp = compare_aggregation_scales(units)
    pooled = comp.totals.loc[comp.totals.level == "pooled", "gap_vs_unit"].iloc[0]
    assert pooled < 0


def test_penalty_vanishes_without_recall_dispersion():
    """Exact result: identical recall across units means no pooling cost."""
    units = [
        UnitRecord(f"u{i}", 1000.0 * (i + 1), 100 + 10 * i, 20 - i, 60, 40)
        for i in range(6)
    ]
    pen = pooling_penalty(units)
    assert pen["cv_recall"] == pytest.approx(0.0, abs=1e-12)
    assert pen["penalty"] == pytest.approx(0.0, abs=1e-12)

    # The bootstrap comparison does not go to exactly zero, and that is not a
    # bug in either. The closed form is about dispersion of the *posterior
    # means*, which is nil here by construction. The bootstrap draws each unit's
    # recall independently, so within any single draw the units differ anyway,
    # and pooling averages that away. What survives is second order in the
    # posterior width, hence small rather than absent.
    comp = compare_aggregation_scales(units)
    pooled = comp.totals.loc[comp.totals.level == "pooled", "gap_vs_unit"].iloc[0]
    assert abs(pooled) < 0.01


def test_precision_dispersion_alone_costs_nothing():
    varied = [UnitRecord(f"u{i}", 1000.0, 90 + 20 * i, 30 - 5 * i, 60, 40) for i in range(5)]
    assert pooling_penalty(varied)["penalty"] == pytest.approx(0.0, abs=1e-12)


# ----------------------------------------------------------------------- validation
def test_rejects_empty_samples():
    with pytest.raises(ValueError):
        UnitRecord("u", 100.0, 0, 0, 10, 5)
    with pytest.raises(ValueError):
        UnitRecord("u", 100.0, 10, 5, 0, 0)
    with pytest.raises(ValueError):
        UnitRecord("u", -1.0, 10, 5, 10, 5)


# ------------------------------------------------------------------------------ io
def test_paper_column_names_load_unchanged():
    """A table written with the paper's own headers needs no rewriting."""
    paper = pd.DataFrame(
        {
            "dpt": ["01", "02"],
            "p_inst_raw": [47_193.74, 14_665.55],
            "tp_precision": [116, 322],
            "fp_precision": [4, 115],
            "tp_recall": [68, 39],
            "fn_recall": [32, 39],
            "kWp_rte": [69_021.11, 18_987.83],
            "precision_kwp": [0.968414, 0.667744],
            "recall_kwp": [0.038505, 0.662555],
            "n_recall_kwp": [6, 11],
        }
    )
    units = units_from_dataframe(paper)
    assert [u.unit_id for u in units] == ["01", "02"]
    assert units[0].raw == pytest.approx(47_193.74)
    assert units[0].reported_value == pytest.approx(69_021.11)
    assert units[0].n_recall_weighted == 6


def test_canonical_column_wins_over_alias():
    """A table carrying both names is not silently reinterpreted."""
    df = pd.DataFrame(
        {
            "unit_id": ["a"], "dpt": ["b"],
            "raw": [100.0], "p_inst_raw": [999.0],
            "precision_tp": [10], "precision_fp": [2],
            "recall_tp": [8], "recall_fn": [4],
        }
    )
    u = units_from_dataframe(df)[0]
    assert u.unit_id == "a"
    assert u.raw == 100.0


# --------------------------------------------------------------- paper reproduction
#
# The published audit, at the 99% level under the empirical-Bayes prior. These
# are regression tests: if the engine drifts, they fail here rather than in a
# reader's replication attempt.

EXPECTED_CONCORDANCE = [[18, 7, 0], [4, 49, 7], [0, 1, 7]]

# The audited reference values are the transmission system operator's, and ship
# only once their redistribution has cleared. Everything that does not depend on
# them is tested unconditionally; the audit itself is skipped rather than
# weakened, so a release without the sidecar cannot quietly lose its regression
# cover -- the skip count says so out loud.
needs_reported = pytest.mark.skipif(
    not has_reported_values(),
    reason="audited reference values not installed; estimation is still covered",
)


@pytest.fixture(scope="module")
def demo_battery():
    return run_battery(
        load_demo(warn_if_incomplete=False), prior="empirical_bayes", level=0.99
    )


def test_demo_has_the_published_shape():
    units = load_demo(warn_if_incomplete=False)
    assert len(units) == 93
    # Installation counts are deliberately not shipped.
    df = load_demo(as_dataframe=True, warn_if_incomplete=False)
    assert "n_inst" not in df.columns
    assert has_reported_values() == ("reported_value" in df.columns)


@needs_reported
def test_demo_carries_every_reference_value():
    assert all(
        u.reported_value is not None for u in load_demo(warn_if_incomplete=False)
    )


@needs_reported
def test_demo_reproduces_specification_a(demo_battery):
    flags = demo_battery.flags["A"]
    assert int((flags == "below").sum()) == 25
    assert int((flags == "above").sum()) == 8


@needs_reported
def test_demo_reproduces_the_hard_core(demo_battery):
    assert len(demo_battery.hard_core("below")) == 18
    assert len(demo_battery.negative_control()) == 7


@needs_reported
def test_demo_reproduces_the_concordance_table(demo_battery):
    got = demo_battery.concordance_table().to_numpy().tolist()
    assert got == EXPECTED_CONCORDANCE
    # The substantive check: no unit changes sign between specifications.
    assert got[0][2] == 0 and got[2][0] == 0


def test_demo_reproduces_the_national_total():
    """4,033,003 kWp, formed at unit level and summed.

    Independent of the audited reference, so this one runs everywhere: the
    paper's headline number is covered even in a release without the sidecar.
    """
    units = load_demo(warn_if_incomplete=False)
    df = correct_batch(units, prior="empirical_bayes")
    assert df["corrected_mean"].sum() == pytest.approx(4_033_003, rel=5e-4)


def test_demo_specification_b_fallback_is_load_bearing():
    """59 of the 93 units do not get a usable size-weighted recall.

    Fifty-eight have fewer than 40 sized ground-truth points and fall back to
    the counted recall; one has no weighted rate at all and keeps scale 1. Worth
    pinning, because the fallback is not a rarely exercised contingency: where
    it fires, specification B differs from A through the weighting of precision
    alone, which is what the A-B comparison actually bounds on those units.
    """
    units = load_demo(warn_if_incomplete=False)
    n_fallback = sum(
        1 for u in units
        if u.n_recall_weighted is None or u.n_recall_weighted < 40
    )
    assert n_fallback == 59
