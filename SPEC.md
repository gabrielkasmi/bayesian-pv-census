# Specification — v0.1.0

Design record, updated to match what was built. Section 8 lists what changed
between the design and the implementation, and why.

---

## 1. Identity

| | |
|---|---|
| Distribution | `bayesian-pv-census` |
| Module | `bayesian_pv_census` |
| Repository folder | `pv-audit/` |
| Version | `0.1.0` |
| Licence | MIT |
| Python | ≥ 3.10 |
| Base dependencies | `numpy`, `scipy`, `pandas` |
| Optional | `[figures]` → `matplotlib` |

**Pitch.** A detector that finds objects in imagery misses some and invents
others, at rates that vary from place to place. Its raw total is therefore not a
measurement. Given a validation sample, this package turns the raw total into a
posterior over the true quantity, and turns that posterior into a verdict on the
register that claims to record it.

Nothing in the package knows about photovoltaics, France, or geometry.

---

## 2. What it computes, and how

### 2.1 Correction (`correction.py`)

    C_adj = (P / R) · C_raw

`P` and `R` are unknown and estimated from finite samples, so each carries a Beta
posterior. `C_adj` is the raw total pushed through independent draws of the two.

- **Posterior**: conjugate update, `Beta(α_prior + tp, β_prior + fail)`.
- **Priors**: Jeffreys `Beta(0.5, 0.5)` by default; empirical Bayes fitted across
  a batch by method of moments on the per-unit rates, weighted by sample size,
  with the expected binomial noise subtracted from the observed variance so only
  genuine between-unit variation enters. `κ` clipped to `[2, 1000]`. Jeffreys is
  the `κ → 0` limit. Reproduces `helpers.fit_beta_prior` exactly.
- **Seeding**: `md5(f"{seed}_{unit_id}")`. A unit therefore draws the same
  numbers alone or inside a batch, whatever the order. Consequence worth
  documenting: correcting a **second quantity** for the same unit (installation
  counts rather than capacity) with the same seed reuses the same factor draws,
  so the two corrections are mutually consistent without any extra API.
- **Default draws**: 10 000.

### 2.2 Specifications

**A** — counts. Precision and recall counted over annotated objects.

**B** — capacity-weighted. Reproduced **exactly as published**: the weighted
rates are point estimates (a mean of the 0/1 hit indicator weighted by each
annotated object's capacity), with no posterior of their own, applied as a
deterministic rescaling of A's posterior by `(P_w/R_w) / (P/R)`. B's interval is
A's interval, shifted. A properly weighted posterior would need an effective
sample size, which the paper does not compute; the package reproduces the paper
rather than improving on it, and the docstring says so.

Fallback: below `min_weighted_n = 40` surface-bearing recall points, B reverts to
the count-based recall. This fires on **58 of the 93 French units**, and one more
has no weighted rate at all and keeps `scale = 1` with a warning (department 90),
for 59 in total — the figure the paper's own notebook prints. It is load-bearing,
not a contingency: the median unit has 27 sized recall points, and without the
fallback a unit whose handful of sized points were all missed sends the
correction factor to infinity (department 01: 6 points, weighted recall 0.039).
Where the fallback fires, B differs from A through the weighting of precision
only. The manuscript states the opposite at line 387 of `joule_main.tex`; see §8.

**C** — not a specification in the package. Varying the surface-to-capacity
coefficient is exactly a multiplicative rescaling of `raw`, so it is expressed
generically as `{"scale": 5.5/5.0}`. The coefficient itself stays outside the
engine: `raw` arrives already converted, and a `conversion_coefficient` parameter
would import photovoltaics into a core that knows nothing about it, while
trapping any user who passes an already-converted quantity.

### 2.3 Decision rule (`audit.py`)

`evaluate(result, reported_value, level=0.99)` → `below` | `within` | `above`.
The interval decides, not the gap: a large discrepancy inside a wide interval is
not a finding, a small one outside a tight interval is.

`run_battery` runs the audit under several specifications and cross-tabulates.
`hard_core()` is unanimous agreement, `negative_control()` the unanimous opposite
direction, `concordance_table()` the 3×3 crosstab whose empty off-diagonal
corners mean no unit changes sign between specifications.

`conversion_threshold` gives, in closed form, the scale at which a unit's flag
flips. Rescaling multiplies the posterior and both bounds while the reported
value stays put, so the status is monotone in the scale and flips once. The two
directions are mirror images: `below` uses the lower bound, `above` the upper.
No numerical sweep.

### 2.4 Aggregation (`aggregation.py`)

Correcting each unit and summing is not the same as pooling the units' rates and
correcting once, because `1/R` is convex. Pooling always yields a smaller factor
and a smaller total. `pooling_penalty` returns the second-order estimate

    (F_pooled / f_unit) − 1  ≈  −[ CV(R)² − ρ · CV(P) · CV(R) ]

with moments taken across the units being merged, weighted by their raw
quantities. Exact corollary: identical recall across units means zero penalty,
whatever the dispersion of precision. `compare_aggregation_scales` gives the
bootstrap comparison at unit, group and full-pool level.

### 2.5 Budgeting (`budgeting.py`)

    h = z · sqrt[ (1−P)/(P·n_P) + (1−R)/(R·n_R) ]

inverted into `required_sample_size`. Two allocations: `equal_variance`
(default; splits the variance budget evenly, which is what the paper's asymmetric
floors approximate) and `equal_n`.

### 2.6 Figures (`figures.py`, optional)

Two primitives only, both accepting an existing `ax`:
`plot_posterior(result, reported_value=None)` and `plot_totals(table)`.
Everything else in the paper's figure set is composition, better done in the
notebook than behind a keyword argument.

---

## 3. Assumptions carried in the documentation

Verbatim from the manuscript, with what the package can and cannot check.

| | Assumption | Package |
|---|---|---|
| **H1** | Detection status is independent of installation capacity: true positives, false positives and false negatives have the same mean capacity. | Visible in the A↔B gap. Specification B does not require it. |
| **H2** | The detector is run over the entire reporting unit; no sub-region is excluded. | Cannot check. Upstream. |
| **H3** | The samples estimating `P` and `R` are drawn representatively from, respectively, the raw detections and the true population. | Cannot check. Upstream. |
| **H4** | For a correctly detected installation, its estimated capacity is unbiased for its true capacity. | Sensitivity via `scale`. |

The manuscript notes that **H4 is not required when the quantity of interest is
an installation count rather than a capacity**. That is the argument for naming
the field `raw` rather than `raw_capacity`: which assumptions bind depends on
what the user chose to correct.

---

## 4. Inputs

### 4.1 `UnitRecord`

| Field | Type | Required | Meaning |
|---|---|---|---|
| `unit_id` | str | yes | Label; also seeds the draws |
| `raw` | float | yes | Uncorrected detector total, any consistent quantity |
| `precision_tp`, `precision_fp` | float | yes | Precision sample counts |
| `recall_tp`, `recall_fn` | float | yes | Recall sample counts |
| `reported_value` | float | no | Value under audit, already aligned in time and scope |
| `precision_weighted`, `recall_weighted` | float | no | Specification B point estimates |
| `n_recall_weighted` | int | no | Size of the surface-bearing recall subsample |

Renamed from the previous draft: `raw_capacity` → `raw`, `registry_value` →
`reported_value`.

Rejects empty validation samples and negative quantities. A unit without a
validation sample cannot be corrected, and defaulting one would fabricate an
interval.

### 4.2 CSV contract, with aliases

Canonical names are the field names above. The reader also accepts the paper's
column names, so `table.csv` loads unchanged:

| Field | Aliases accepted |
|---|---|
| `unit_id` | `dpt`, `unit`, `code`, `id` |
| `raw` | `raw_capacity`, `p_inst_raw`, `n_inst_raw` |
| `precision_tp` | `tp_precision` |
| `precision_fp` | `fp_precision` |
| `recall_tp` | `tp_recall` |
| `recall_fn` | `fn_recall` |
| `reported_value` | `registry_value`, `kWp_rte`, `reported` |
| `precision_weighted` | `precision_kwp` |
| `recall_weighted` | `recall_kwp` |
| `n_recall_weighted` | `n_recall_kwp` |

Field names stay generic. `p_inst_raw` and `kWp_rte` carry RTE and the French
nomenclature; a German user should not have to name a column `kWp_rte`.

---

## 5. Outputs

`CorrectionResult` — `draws`, `mean`, `ci(level)`, `half_width_pct(level)`,
posterior parameters, `scale`, `spec`.

`correct_batch` → DataFrame: `unit_id`, `raw`, `corrected_mean`, `ci95_low/high`,
`ci99_low/high`, `half_width_pct_99`, `precision`, `recall`, `scale`, `spec`,
`reported_value`.

`AuditFlag` — `status`, `gap`, `gap_pct`, `ci`, `level`.

`BatteryResult` — `flags` (unit × spec), `concordance_table()`, `hard_core()`,
`negative_control()`, `summary()`, `tables` (one correction table per spec).

`AggregationComparison` — `totals` (mean, CI, gap vs unit level per scale) and
the raw draws.

---

## 6. Demo data

`src/bayesian_pv_census/data/france_2024.csv`, 93 reporting units, shipped in the
wheel. Canonical column names throughout, so the file is self-documenting:
`unit_id`, `unit_name`, `raw` (detected capacity, kWp, converted at 5.5 m²/kWp),
`precision_tp`, `precision_fp`, `recall_tp`, `recall_fn`, `precision_weighted`,
`recall_weighted`, `n_recall_weighted`, `reported_value` (TSO connection data,
date-matched). The alias mechanism is exercised by its own test instead.

No installation counts: the audit is about capacity, and shipping counts would
imply a quantity the paper does not audit.

**`recall_fn` is fractional, and must stay that way.** False negatives that were
not re-reviewed carry a weight of one minus the measured false-FN rate (0.932),
true positives a weight of one, so a unit has 32.62 missed installations rather
than 35. This is the ground-truth validity correction from the kappa re-review.
Beta posteriors take fractional pseudo-counts without complaint. Rounding them to
integers — which the first build of this file did — moves the national total by
0.4% and drops a unit from the hard core.

Loaded by `load_demo()`, which returns the unit list directly, so the README
example runs on the paper's real data rather than on synthetic input.
Regenerated by `scripts/build_demo_data.py`, which rebuilds the file from the
paper's source tables and then verifies the published flags, so the demo has a
stated provenance rather than being a frozen artefact nobody can reproduce.

---

## 7. Tests

**Shipped, synthetic** — validate the mathematics, not a replication of France.

| Test | Checks |
|---|---|
| `correction_recovers_the_ratio` | Large samples → posterior mean on `raw · P/R` |
| `seeding_is_order_independent` | Same draws alone or in batch |
| `same_draws_across_quantities` | Two quantities, same unit, same factor draws |
| `more_data_narrows_the_interval` | Monotonicity in sample size |
| `empirical_bayes_shrinks_small_samples` | Small unit moves, large one does not |
| `empirical_bayes_needs_a_batch` | Rejects a single-unit EB call |
| `spec_b_is_a_deterministic_rescale` | Constant ratio to A, identical relative width |
| `spec_b_falls_back_below_threshold` | `min_weighted_n` behaviour |
| `spec_b_without_weighted_rates_falls_back_to_a` | Warns, `scale = 1` |
| `evaluate_three_way` | below / within / above |
| `wider_level_is_more_conservative` | 99% flags ⊆ 95% flags |
| `hard_core_is_subset_of_every_spec` | Structural invariant |
| `conversion_threshold_flips_the_flag` | Flip at `c*`, not before |
| `closed_form_matches_bootstrap` | Correlation > 0.999 at the paper's median counts (120/92) |
| `budget_monotonicity` | `n` rises as the target tightens or the rates worsen |
| `budget_achieves_its_target` | Achieved half-width ≤ target |
| `unit_level_reproduces_sum_of_means` | Linearity of expectation, exact |
| `pooling_is_always_a_penalty` | Sign of the Jensen gap |
| `penalty_vanishes_without_recall_dispersion` | Exact on the closed form; small but non-zero on the bootstrap, since units draw recall independently within each replicate |
| `precision_dispersion_alone_costs_nothing` | Exact |
| `rejects_empty_samples` | Input validation |
| `paper_column_names_load_unchanged` | `dpt`, `p_inst_raw`, `kWp_rte`… resolve |
| `canonical_column_wins_over_alias` | A table carrying both is not reinterpreted |

**Shipped, against the demo data** — regression on the published result.

| Test | Expected |
|---|---|
| `demo_has_the_published_shape` | 93 units, all with a reference, no counts column |
| `demo_reproduces_specification_a` | 25 below, 8 above |
| `demo_reproduces_the_hard_core` | 18 below, 7 above |
| `demo_reproduces_the_concordance_table` | `[[18,7,0],[4,49,7],[0,1,7]]`, corners zero |
| `demo_reproduces_the_national_total` | 4 033 003 kWp at unit level |
| `demo_specification_b_fallback_is_load_bearing` | 59 of 93 units fall back |

29 tests, all passing. `scripts/check_paper_reproduction.py` is gone: the
regression it performed now runs in the suite against shipped data, and the
script's remaining job — rebuilding that data from the paper's tables — is what
`scripts/build_demo_data.py` does.

---

## 8. What changed during implementation

1. **Name settled** on `bayesian-pv-census` / `bayesian_pv_census`.
2. **`correct_capacity` → `correct_unit`**, `plot_capacities` → `plot_totals`.
   Keeping "capacity" in a function name after renaming the field to `raw` would
   have reintroduced exactly the assumption the rename removes.
3. **The demo carries fractional recall counts** (§6). The first build rounded
   them to integers and reproduced 24/8 and 16 hard-core rather than 25/8 and 18.
   Caught by the regression check, which is what it is for.
4. **The specification-B fallback is not rare** (§2.2), contradicting
   `joule_main.tex` line 387. The manuscript sentence needs correcting.

Nothing else departed from the design.
