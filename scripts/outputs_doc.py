"""Generate `docs/OUTPUTS.md`: what each model writes into its output column.

The *field lists* and their *dtypes* come from `rp.spec.output_index` on a
canonical spec per model, `MINIMAL` in `tests/test_model_registry.py`, so they
cannot drift from the code. The *meanings* and the rules for where a field is
null are written here, once per field stem, and reviewed like any other
prose: `ALSO_NULL` was measured on each model's plainest spec (review
2026-10-06, DA14). `FAMILIES` groups the models as the README's model table
and `docs/MODELS.md` do: the document's contents table and its section order follow it, and the
generator refuses to run while it leaves out a model of `MINIMAL` or names one
that is not there. `tests/test_outputs_doc.py` regenerates the document and
fails when it differs, so a new field cannot ship undocumented and a removed
one cannot linger.

Run: `uv run python scripts/outputs_doc.py > docs/OUTPUTS.md`
"""

from __future__ import annotations

import contextlib
import io
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))


from rheon import polars as rp  # noqa: E402
from rheon._times import post_target  # noqa: E402
from test_model_registry import MINIMAL, _build  # noqa: E402

#: The keywords `_build` gives every model before `MINIMAL`'s own.
BASE_KWARGS: dict[str, object] = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}

#: The README's model table, family by family and in its order. The family's
#: name is also its heading in `docs/MODELS.md`, so the anchor is derived from it.
FAMILIES: dict[str, tuple[str, ...]] = {
    "Regression models": (
        "ewridge",
        "rls",
        "lasso",
        "kalman",
        "huber",
        "quantile",
        "expectile",
        "sgd",
        "fm",
        "pa",
        "ftrl",
        "glm",
        "tobit",
        "isotonic",
    ),
    "Forecasting, kernels, and trees": (
        "holt",
        "ar",
        "sarima",
        "vector_ar",
        "krls",
        "knn_regressor",
        "hoeffding_tree_regressor",
        "amf_regressor",
        "hat_regressor",
        "sgt_regressor",
        "amrules",
        "arf_regressor",
        "dynamic_factor",
        "online_bagging_regressor",
    ),
    "Covariance, moments, and dependence": (
        "ew_cov",
        "pca",
        "ewm_moments",
        "marginal",
        "deco",
        "rcov",
        "audit",
        "spectral",
        "dependence",
    ),
    "Volatility, distributions, and sketches": (
        "garch",
        "dcc",
        "realized",
        "power_variation",
        "dist_fit",
        "tdigest",
        "ddsketch",
    ),
    "Clustering and classification": (
        "kmeans",
        "gmm",
        "micro",
        "ew_class",
        "hoeffding_tree_classifier",
        "amf_classifier",
        "hat_classifier",
        "sgt_classifier",
        "arf_classifier",
        "online_bagging_classifier",
        "online_boosting_classifier",
        "knn_classifier",
        "multinomial",
        "ordinal",
    ),
    "Sequential tests and regimes": ("seqtest", "corrchange", "bocpd", "hmm", "hawkes"),
    "Bandits and anomaly detection": ("bandit", "half_space_trees", "random_cut_forest"),
}

#: Family page filename stem under `docs/models/` for each family in `FAMILIES`.
FAMILY_SLUGS: dict[str, str] = {
    "Regression models": "regression",
    "Forecasting, kernels, and trees": "forecasting-and-trees",
    "Covariance, moments, and dependence": "covariance-and-moments",
    "Volatility, distributions, and sketches": "volatility-and-distributions",
    "Clustering and classification": "clustering",
    "Sequential tests and regimes": "regimes",
    "Bandits and anomaly detection": "bandits-anomalies",
}

#: Where the four fields most models write are defined in full.
SHARED = "([shared field](#fields-most-models-write))"

#: One line per field *stem*. `<t>` is a target, `<f>` a feature, `<a>`/`<b>` a
#: pair of columns, `<j>` an index, `<label>` a class label.
MEANING: dict[str, str] = {
    "spot_cov_<a>_<b>": (
        "the covariance per unit of clock of the returns of `<a>` and `<b>` at this row, over the "
        "rows before it, each weighted by the exponential kernel of `spot_bandwidth`; `<a>` with "
        "itself is a variance. The upper triangle, row by row"
    ),
    "spot_psd_repaired": (
        "whether the matrix had a negative eigenvalue, set to 0 here and in every `spot_cov` "
        'field of the row (`spot_kind="lag1"` under `psd=True` only)'
    ),
    "loc_<t>": "the location of the distribution fitted to `<t>`, from the rows before this one",
    "scale_<t>": (
        "the scale of that fit: the normal's standard deviation, the t's scale as "
        "`scipy.stats.t` has it, the skewed t's standard deviation, or scipy's scale "
        "for the generalized error distribution, Johnson's SU, the normal inverse Gaussian, "
        "lognormal (`exp(μ)`), gamma (`mean / a`) and Weibull"
    ),
    "df_<t>": (
        'the degrees of freedom of the t or skewed t fitted to `<t>` (`family="t"` or '
        '`"skewt"` only)'
    ),
    "lambda_<t>": 'the skew of the skewed t fitted to `<t>` (`family="skewt"` only)',
    "nu_<t>": (
        'the shape of the generalized error distribution fitted to `<t>` (`family="ged"` only)'
    ),
    "gamma_<t>": 'the skew of Johnson\'s SU fitted to `<t>` (`family="johnsonsu"` only)',
    "delta_<t>": 'the tail of Johnson\'s SU fitted to `<t>` (`family="johnsonsu"` only)',
    "a_<t>": (
        'the tail of the normal inverse Gaussian (`family="nig"`) or the gamma shape '
        '(`family="gamma"`) fitted to `<t>`'
    ),
    "b_<t>": 'the skew of the normal inverse Gaussian fitted to `<t>` (`family="nig"` only)',
    "s_<t>": (
        "the shape `s` (standard deviation of `ln(y - floc)`) of the lognormal fitted to `<t>` "
        '(`family="lognormal"` only)'
    ),
    "c_<t>": 'the shape `c` of the Weibull distribution fitted to `<t>` (`family="weibull"` only)',
    "pit_<t>": (
        "the fit's distribution function at the row's own `<t>`, or mid-PIT "
        "`½(F(y - h/2) + F(y + h/2))` when `resolution` is set"
    ),
    "log_score_<t>": (
        "the log of the fit's density at the row's own `<t>`, or the interval "
        "log-probability `ln(F(y + h/2) - F(y - h/2))` when `resolution` is set "
        "(not comparable with continuous density `log_score_<t>`)"
    ),
    "withheld_reason_<t>": (
        "why `<t>`'s fit reports nothing on this row: `no_weight`, `min_weight` or "
        "`degenerate_variance` (a scale of 0); under every likelihood-fitted configuration "
        '(`"t"`, `"skewt"`, `"ged"`, `"johnsonsu"`, `"nig"`, `"weibull"`, or any family with '
        "`resolution`), `not_converged`, and under the tail/skew families `shape_unidentified`, "
        "which leaves `loc_<t>` and `scale_<t>`, then the normal's fit (the mean and standard "
        "deviation); and `infinite` where the fit reports but a value of it is past the float "
        "range (the t's shortfall at `df_<t>` 1, where its tail has no mean; a quantile at a "
        "level so near 0 or 1 that it overflows; a log score so far out on a thin tail or "
        "zero-weight score outside positive support that it is below the most negative double), "
        'which nulls that value alone; and under `family="nig"`, `level_not_converged` where a '
        "quantile level's solve did not meet its tolerance, which nulls that level's quantile "
        "and shortfall alone"
    ),
    "smoothed_coef": (
        "on the row that completes `smooth_lag` observations of a target after an earlier one, "
        "the coefficients at that earlier observation estimated from every row up to this one, "
        "laid out like `coef`; null in a target's place where the row completed no lag of it, "
        "where `min_weight` withheld the described row, and for a coefficient not yet sized; "
        "`list[list[f64]]` under `embargo` or a formula target, one inner list per emitting "
        "release. Under `smooth_span`, each target `<t>` instead gets its own `smoothed_coef_<t>` "
        "(`list[list[f64]]` on every row): one inner list of `<t>`'s `k` coefficients per "
        "observation whose span this row closes, given every row learned before the clock was "
        "`smooth_span` past it, read before this row (with no padding for other targets, null "
        "where withheld or unsized)"
    ),
    "smoothed_coef_<t>": (
        "under `smooth_span`, `list[list[f64]]` on every row: one inner list of `<t>`'s `k` "
        "smoothed coefficients per observation of `<t>` whose span this row closes, given every "
        "row learned before the clock was `smooth_span` past it, read before this row (null "
        "entries where withheld or unsized)"
    ),
    "smoothed_se_coef": (
        "the standard errors of `smoothed_coef`, laid out like it "
        "(`list[list[f64]]` under `embargo` or a formula target; under `smooth_span`, per-target "
        "`smoothed_se_coef_<t>`)"
    ),
    "smoothed_se_coef_<t>": (
        "under `smooth_span` and `emit_smoothed_se`, the standard errors of `smoothed_coef_<t>`, "
        "laid out like it"
    ),
    "smoothed_for_<t>": (
        "the clock of the row `<t>`'s smoothed value describes, in the clock column's own type; "
        "with no clock, the row's index in its group; `list[clock]` parallel to `smoothed_coef` "
        "under `embargo` or a formula target (null in an element of another target's value), or "
        "parallel to `smoothed_coef_<t>` under `smooth_span` (holding only `<t>`'s own closed "
        "observations)"
    ),
    "pred_<t>": "the prediction for `<t>`, computed from the state **before** this row",
    "pred_std_<t>": (
        "the predictive standard deviation for `<t>` from empirical-Bayes evidence maximization, "
        "computed from the state **before** this row"
    ),
    "se_eta_<t>": (
        "the standard error of `<t>`'s prediction on the link's scale that `glm`'s gate reads "
        "at the "
        "row, on the link's scale, computed from the state **before** this row"
    ),
    "pred_<f>": "the predictive mean for feature `<f>` under the fitted model",
    "resid_<t>": "`y - pred` for `<t>`",
    "weight_sum": (
        f"accumulated weight before the model learns this row, and before its own decay {SHARED}"
    ),
    "coef": f"the numbers behind the fit as one list {SHARED}",
    "settled_frac": (
        f"how far the model had come toward its steady state under decay before this row {SHARED}"
    ),
    "withheld_reason": f"why the row's predictions are null {SHARED}",
    "<term>": (
        "a term of `terms`, under the name it is given there, in the order `terms` gives them: "
        "the central, raw or standardized moment or the cumulant `kind` names, of the rows "
        "before this one"
    ),
    "se_<term>": (
        "the term's delta-method standard error at Kish's effective number of rows, for rows "
        "drawn independently (on a serially dependent stream it is too small: by "
        "`sqrt((1 + φ)/(1 − φ))` for an AR(1)'s mean), after every term and in the same order"
    ),
    "support_coef": (
        "on `coef`'s rows, each coefficient's data share `1 - ridge * (S^-1)_jj`, with `S` "
        "the system the solve inverts (on `huber` and `quantile` at the default ridge, whose "
        "solve is refined, `1 - ridge^2 * (S^-2)_jj`), laid out like `coef` (omitted on bounded "
        "or fixed-sum `ewridge`)"
    ),
    "penalty_selected_<t>": (
        "the penalty of the grid point in force for `<t>` before this row, the one with the "
        "lowest EW out-of-sample error of the predictions served (under a delay, each row is "
        "scored with those when its label is learned)"
    ),
    "mean_<f>": "EW mean of `<f>`",
    "var_<f>": "EW variance of `<f>`, corrected for the unequal weights as Polars' `ewm_var` "
    "is, unless `bias`",
    "std_<f>": "EW standard deviation of `<f>`, the square root of its EW variance",
    "approx_n_unique_<f>": (
        "estimated number of distinct usable values of `<f>` before this row, rounded (over the "
        "`W` rows before it under `distinct_window_rows = W`, or the rows less than `W` clock "
        "units before it on the clock column's own values under `distinct_window_size = W`), "
        "from its HyperLogLog++ sketch"
    ),
    "cov_<a>_<b>": "EW covariance of the pair, corrected as `var_<f>` is",
    "corr_<a>_<b>": "EW correlation of the pair",
    "partial_corr_<a>_<b>": "the pair's correlation controlling for every other column",
    "mahal": "Mahalanobis distance of the row from the running mean, in standard deviations",
    "cluster": "the nearest cluster's label, read before the row is learned from",
    "dist": (
        "distance from the row to the center `cluster` was read from, in EW standard "
        "deviations under `standardize` and in the features' own units otherwise"
    ),
    "dist_second": "distance to the second-nearest center, so `dist_second - dist` is the margin",
    "dist_<j>": (
        "distance from the row to center `<j>`, in EW standard deviations under `standardize` "
        "and in the features' own units otherwise"
    ),
    "inertia": (
        "exponentially weighted sum of squared distances to the nearest center accumulated "
        "before this row"
    ),
    "radius": (
        "the radius of `cluster`'s cluster before this row: the root of its EW mean squared "
        "distance from its center, in the units of `dist`"
    ),
    "cluster_weight": (
        "the EW weight of the rows `cluster`'s cluster was learned from, before this row and "
        "before its decay, as `weight_sum` is for the model"
    ),
    "dist_scaled": (
        "`dist / radius`, the row's distance in its own cluster's radii; for a round Gaussian "
        "cluster its square is near an `F(p, p·m)` draw, `p` features and `m` the cluster's "
        "effective number of rows"
    ),
    "far": (
        "true when the row is beyond the cut that keeps a row out of its cluster: its squared "
        "distance above `1 + 4·sqrt(2/p)` times the clusters' typical squared radius"
    ),
    "micro_id": "id of the summary the row joins, or the one it opens when none can take it",
    "outlier": "true when no established summary takes the row",
    "n_clusters": "clusters currently linked",
    "n_micro": "live summaries",
    "class": "the most likely class label",
    "p_<label>": "posterior probability of class `<label>`",
    "arm": "the recommended arm, read before this row is learned",
    "score": "the score of the recommended arm under the active policy",
    "score_<arm>": (
        "arm `<arm>`'s score under the active policy (UCB, Thompson sample, or greedy mean reward)"
    ),
    "p_arm": (
        "the probability this row's own draw gave the recommended arm under "
        '`policy="epsilon_greedy"`: `1 - epsilon + epsilon / K` for the greedy arm, '
        "`epsilon / K` for a non-greedy arm; every row of positive weight draws afresh, and a "
        "zero-weight row shares the next row's draw"
    ),
    "log_e_pos_<t>": (
        "log of the e-process betting the sign of `<t>` is positive: 0 is no evidence, and "
        "`log(20)`, about 3.0, is evidence at level 0.05"
    ),
    "log_e_neg_<t>": "log of the e-process betting it is negative",
    "n_pos_<t>": "learned rows whose `<t>` was positive",
    "n_neg_<t>": "learned rows whose `<t>` was negative",
    "intensity_<t>": (
        "node `<t>`'s intensity, its expected events per unit of the clock, just before this "
        "row's events, from the fit on the rows before"
    ),
    "var_<t>": (
        "the variance of `<t>` on this row given the rows before it, read before the row is learned"
    ),
    "zscore_<t>": "`<t>` over the square root of its variance on this row",
    "power_p<k>_<t>": (
        "the power of `<t>` at the `k`-th period, scipy's periodogram of the rows before this "
        "one with the decay's amplitudes as the window"
    ),
    "causality<i>_stat": (
        "the `i`-th Granger test's statistic, of `causality_kind`, from the fit at the last solve "
        "before this row"
    ),
    "causality<i>_p": "the `i`-th Granger test's p-value, its law's upper tail at the statistic",
    "order": "the lag order `select` chose at the last solve before this row",
    "rv_<t>": "the realized variance of `<t>`'s returns before this row, the sum of their squares",
    "bv_<t>": "the bipower variation of `<t>`'s returns before this row, which leaves jumps out",
    "tv_<t>": "the tripower variation of `<t>`'s returns before this row, which leaves jumps out",
    "tq_<t>": "the tripower quarticity of `<t>`'s returns before this row",
    "bns_<t>": (
        "Barndorff-Nielsen and Shephard's adjusted ratio test of `<t>`'s returns before this "
        "row: a standard normal without jumps, large and positive with them"
    ),
    "lm_<t>": (
        "Lee and Mykland's statistic of this row's `<t>`: the return over the volatility of the "
        "returns before it; `sqrt(2/π)` times it is a standard normal without a jump"
    ),
    "lm_jump_<t>": (
        "whether `lm_<t>` is a jump at significance `lm_alpha`, by Lee and Mykland's test, "
        "read against Student's t of the products behind the volatility"
    ),
    "lrv_<t>": (
        "a term named `lrv`, here a Parzen kernel sum of `<t>`'s returns before this row at a "
        "bandwidth of 3: each term's field is named `<term>_<t>`"
    ),
    "n_kish_<t>": (
        "the count of `<t>`'s returns the terms are of: the returns a window holds, or Kish's "
        "effective count of their decayed weights"
    ),
    "q<level>_<t>": (
        "the quantile of `<t>` at `<level>` over the rows before this one (a window's, under a "
        "window), read from its sketch before the row is added"
    ),
    "es<level>_<t>": (
        "the mean of `<t>` past `q<level>_<t>` (expected shortfall) over the same rows, from the "
        "same sketch: the lower tail at a level below 0.5, the upper at or above it (the "
        "median's, by that convention)"
    ),
    "var_<h>_<t>": (
        "the variance of `<t>` `h - 1` rows past this one, horizon `h` of `forecast_rows`, from "
        "the same rows, each input past the row held at its weighted mean over the rows learned; "
        "horizon 1 is `var_<t>`"
    ),
    "var_sum_<h>_<t>": (
        "the sum of the variances of `<t>` over the `h` rows from this one, this row's included: "
        "the variance of the `h`-row return"
    ),
    "forecast_<h>_<t>": (
        "the prediction of `<t>` a span `Δ` of the clock past this row, horizon `<h>` of "
        "`forecast_spans`, from the rows before it, a regression's at this row's features held; at "
        "`Δ = 0` it is `pred_<t>`"
    ),
    "forecast_sum_<h>_<t>": "the integral of that prediction over the span from this row",
    "forecast_var_<h>_<t>": (
        "the variance of that prediction, as the filter would read it for a row at that clock "
        "with no row between"
    ),
    "u": (
        "the equicorrelation this row alone implies"
        " (Engle and Kelly's eq. 20, from the standardized row; biased toward 0)"
    ),
    "rho": (
        "the block's equicorrelation level: the ratio of the weighted means of `u`'s numerator"
        " and denominator"
    ),
    "stat": (
        "the test statistic, this row included, for the span, the pair of windows or the "
        "monitored row"
    ),
    "crit": "the critical value `stat` is compared against",
    "flag": "true on the row where `stat` crossed `crit`",
    "since_flag": "learned rows since the last flag",
    "since_change": (
        "on a flag, the rows since the change it dates, through the flag's row from the first "
        "changed one"
    ),
    "n_flagged": "count of pairs flagged at the adjusted level on the report",
    "p_change": (
        "`P(run length <= 1)` once this row's evidence is in: the mass sitting on a change at "
        "or just before this row, the one `bocpd` field read after the row"
    ),
    "run_mode": (
        "most likely run length *before* this row, so the current run began `run_mode` rows "
        "before this one"
    ),
    "run_mean": "posterior mean run length",
    "loglik": "log predictive density of the row, under the model as it stood before the row",
    "loglik_<t>": (
        "out-of-sample Gaussian innovation log-likelihood of `<t>`, read before this row's update"
    ),
    "mahal_<t>": (
        "out-of-sample innovation Mahalanobis distance `abs(nu) / sqrt(S)` of `<t>`, read before "
        "this row's update"
    ),
    "filtered_state<j>": "posterior probability of state `<j>` before this row",
    "predicted_state<j>": "one-step-ahead probability of state `<j>`",
    "smoothed_state<j>": (
        "fixed-lag smoothed probability of state `<j>` at `smooth_lag` learned rows earlier, "
        "conditioned on every observation up to this row; `list[f64]` under `embargo`, one "
        "element per emitting release. Under `smooth_span`, `list[f64]` on every row: one "
        "element per learned row whose span this row closes, its probability given every row "
        "learned before the clock was `smooth_span` past it, read before this row"
    ),
    "smoothed_for": (
        "the clock of the row `smoothed_state<j>` describes, in the clock column's own type; "
        "with no clock, the row's index in its group; `list[clock]` parallel to "
        "`smoothed_state<j>` under `embargo` or `smooth_span`"
    ),
    "state": "the most likely state for this row: the one with the largest `predicted_state<j>`",
    "factor<j>": (
        "the post-target filtered value of common factor `<j>` after observing the row's target "
        "columns (including in `ModelBank.predict(df)` without mutating state when target columns "
        "are present), or the one-step-ahead pre-target factor when target columns are omitted in "
        "`ModelBank.predict(df)` or all targets on the row are null; an estimated factor is "
        "measured from its own weighted mean over the learned rows, which moves a little each row"
    ),
    "smoothed_factor<j>": (
        "the fixed-lag smoothed value of common factor `<j>` at `smooth_lag` learned rows earlier, "
        "given every row up to this one"
    ),
    "huber_scale_<t>": "the scale the row's cut for `<t>` is drawn in",
    "latent_mean_<t>": (
        "the mean of the latent `<t>` before its limits, `x'beta` and the offset, of which "
        "`pred_<t>` is the mean as recorded, computed from the state **before** this row"
    ),
    "p_censored_<t>": (
        "the probability that `<t>` is recorded at a limit, at or below the lower or at or "
        "above the upper, computed from the state **before** this row"
    ),
    "n_atoms": (
        "number of dictionary atoms (or window rows, under a window) in the fit before this row"
    ),
    "n_replaced": (
        "the trees (`arf_classifier`), subtrees replaced by their alternates "
        "(`hat_classifier`, `hoeffding_tree_classifier`) or members (the online bagging "
        "and boosting wrappers) replaced on a drift before this row"
    ),
    "n_replaced_<t>": (
        "`<t>`'s trees (`arf_regressor`) or subtrees replaced by their alternates "
        "(`hat_regressor`, `hoeffding_tree_regressor`) on a drift before this row"
    ),
    "n_dropped_<t>": (
        "`<t>`'s rules dropped on a drift before this row, the default rule among them"
    ),
    "pc<j>_var": (
        "the variance along component `<j>`, from 0: its eigenvalue, times Bessel's correction at "
        "Kish's effective size"
    ),
    "pc<j>_share": (
        "component `<j>`'s share of the total variance, the sum of the columns' variances"
    ),
    "pc<j>_loading_<f>": "component `<j>`'s unit loading on feature `<f>`",
    "pc<j>_score": (
        "the row's coordinate along component `<j>`, `e_j . (x - m)`, on the mean and the "
        "component before this row"
    ),
    "mi_<f>_<t>": (
        "plug-in binned mutual information in nats between `<f>` and `<t>`, read before this row"
    ),
    "mi_mm_<f>_<t>": (
        "Miller-Madow bias-corrected mutual information in nats between `<f>` and `<t>`, "
        "read before this row (unclamped; a negative value means no dependence found)"
    ),
    "spearman_<f>_<t>": (
        "Spearman rank correlation between `<f>` and `<t>` over the active window before this row"
    ),
    "kendall_<f>_<t>": (
        "Kendall's tau-b rank correlation between `<f>` and `<t>` over the active window before "
        "this row"
    ),
    "xi_<f>_<t>": (
        "Chatterjee's xi dependence coefficient of `<t>` on `<f>` over the active window before "
        "this row"
    ),
}

#: Where a field is null besides a skipped row, which nulls every field (see
#: *When a field is null* below): one line per field stem, measured on each
#: model's plainest spec with a null feature, a null target, a null weight and
#: a weight of 0 in its stream (review 2026-10-06, DA14).
WITHHELD = "while withheld"
UNTIL_SEEDED = (
    "while withheld, which includes the `warm_rows` learned rows (by default 1,000, or "
    "`n_components` where that is more) that seed the states"
)
EW_CLASS_NULL = (
    "while withheld, before any row has carried a class, and on a row whose class "
    "covariance cannot be factorized"
)
# A dist_fit field that reads the family's shape: null wherever the
# target's reason withholds anything but a value past the float range.
DIST_SHAPE_NULL = (
    "while withheld, and where `withheld_reason_<t>` names a reason other than `infinite`"
)
ALSO_NULL: dict[str, str] = {
    "loc_<t>": (
        "while withheld, and where `withheld_reason_<t>` names a reason other than "
        "`shape_unidentified` or `infinite`"
    ),
    "scale_<t>": "where `loc_<t>` is",
    "df_<t>": DIST_SHAPE_NULL,
    "lambda_<t>": DIST_SHAPE_NULL,
    "nu_<t>": DIST_SHAPE_NULL,
    "gamma_<t>": DIST_SHAPE_NULL,
    "delta_<t>": DIST_SHAPE_NULL,
    "a_<t>": DIST_SHAPE_NULL,
    "b_<t>": DIST_SHAPE_NULL,
    "s_<t>": DIST_SHAPE_NULL,
    "c_<t>": DIST_SHAPE_NULL,
    "pit_<t>": f"{DIST_SHAPE_NULL}, and where `<t>` is",
    "log_score_<t>": (
        "where `pit_<t>` is, and where it is past the float range "
        "(`withheld_reason_<t>` is `infinite`)"
    ),
    "withheld_reason_<t>": "where `<t>`'s fit reports every value, and while withheld",
    "smoothed_coef": (
        "on every row that completes no target's lag, or under `smooth_span` closes no span"
    ),
    "smoothed_se_coef": "where `smoothed_coef` is",
    "smoothed_for_<t>": "on every row that completes no lag of `<t>`",
    "pred_<t>": WITHHELD,
    "pred_std_<t>": "where `pred_<t>` is",
    "se_eta_<t>": "where `pred_<t>` is, and while the target's level waits",
    "latent_mean_<t>": "where `pred_<t>` is",
    "p_censored_<t>": (
        "where `pred_<t>` is, and on a row whose lower limit is at or above its upper"
    ),
    "pred_<f>": WITHHELD,
    "resid_<t>": (
        "while withheld; where the target is null; on every row of a target that is a "
        "formula target, whose value is not known at its row; and on a row of a `tobit` "
        "bracket whose ends, held to the limits, do not meet"
    ),
    "weight_sum": "never",
    "coef": (
        "on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each "
        "group's last row not skipped in each chunk), and before the model has anything "
        "to report"
    ),
    "settled_frac": "where nothing decays",
    "<term>": (
        "while withheld; where the term is not defined: no weight or no lagged pair yet, a "
        "standardized term of a leg with no spread, an unbiased form whose denominator keeps no "
        "digit (one row carrying all the weight), or a value past a double's range"
    ),
    "se_<term>": "where its term is null, and where the error keeps no digit",
    "withheld_reason": "where nothing was withheld",
    "support_coef": "where `coef` is, and in the intercept's place, which is not a share",
    "penalty_selected_<t>": "never: it is written while the predictions are withheld too",
    "mean_<f>": WITHHELD,
    "var_<f>": WITHHELD,
    "std_<f>": WITHHELD,
    "approx_n_unique_<f>": "never: 0 before the first usable value",
    "cov_<a>_<b>": WITHHELD,
    "corr_<a>_<b>": "while withheld, and where either column's EW variance is 0",
    "partial_corr_<a>_<b>": WITHHELD,
    "spot_cov_<a>_<b>": (
        "while withheld, which includes the rows whose returns do not identify the matrix "
        "(`not_identified`): before a second learned row, and while too few of them carry the "
        "kernel's weight, at the start or after a long gap"
    ),
    "spot_psd_repaired": (
        "where the fields it describes are, and where the repair could not run: on a matrix with "
        "an entry that is not finite"
    ),
    "mahal": WITHHELD,
    "dist": "where `cluster` is",
    "dist_second": "where `cluster` is",
    "dist_<j>": "where `cluster` is",
    "inertia": "where `cluster` is",
    "radius": "where `cluster` is",
    "cluster_weight": "where `cluster` is",
    "dist_scaled": "where `cluster` is, and where `radius` is 0 (a cluster with no spread)",
    "far": (
        "where `cluster` is, and while there is no cut: until a cluster has learned 10 rows "
        "with a spread, and throughout under `split_merge=0`, which holds no row out"
    ),
    "micro_id": WITHHELD,
    "outlier": WITHHELD,
    "n_clusters": WITHHELD,
    "n_micro": WITHHELD,
    "class": EW_CLASS_NULL,
    "p_<label>": EW_CLASS_NULL,
    "arm": WITHHELD,
    "score": WITHHELD,
    "score_<arm>": WITHHELD,
    "p_arm": WITHHELD,
    "log_e_pos_<t>": WITHHELD,
    "log_e_neg_<t>": WITHHELD,
    "n_pos_<t>": WITHHELD,
    "n_neg_<t>": WITHHELD,
    "intensity_<t>": (
        "while withheld, and while the events do not identify the fit (`not_identified`): "
        "before every node has had an event, under a window while it holds no event of a node "
        "before the row, and while two of its terms cannot be told apart"
    ),
    "var_<t>": "while withheld, and before the target's start is fitted",
    "zscore_<t>": "where the variance is null, and where `<t>` is",
    "rv_<t>": WITHHELD,
    "bv_<t>": WITHHELD,
    "tv_<t>": WITHHELD,
    "tq_<t>": WITHHELD,
    "bns_<t>": "while withheld, and where `rv_<t>` or `bv_<t>` is 0",
    "lm_<t>": (
        "while withheld, where the row has no `<t>`, and where the volatility of the returns "
        "before it is 0"
    ),
    "lm_jump_<t>": "where `lm_<t>` is, and where the count of returns is 1 or less",
    "lrv_<t>": WITHHELD,
    "n_kish_<t>": WITHHELD,
    "q<level>_<t>": (
        "while withheld, while the rows before it do not identify the level "
        "(`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the "
        "sketch collapsed at `max_state_bytes` (`level_collapsed`)"
    ),
    "es<level>_<t>": (
        "while withheld, while the rows before it do not identify the level "
        "(`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the "
        "sketch collapsed at `max_state_bytes` (`level_collapsed`)"
    ),
    "power_p<k>_<t>": "while withheld, and before the target's first row",
    "var_<h>_<t>": "where the variance is null",
    "var_sum_<h>_<t>": "where the variance is null",
    "forecast_<h>_<t>": "where `pred_<t>` is",
    "forecast_sum_<h>_<t>": "where `pred_<t>` is",
    "forecast_var_<h>_<t>": "where `pred_<t>` is, and before there is a noise",
    "causality<i>_stat": (
        "while withheld, while the fit is not identified (`not_identified`), and while its "
        "residual degrees of freedom are not above 0"
    ),
    "causality<i>_p": "where `causality<i>_stat` is",
    "order": "while withheld, and while the fit is not identified (`not_identified`)",
    "u": (
        "while withheld, where fewer than two of the block's columns have a positive variance "
        "before the row, and where every standardized value is 0"
    ),
    "rho": "while withheld, and until the row after the first one the standardizer is warm for",
    "stat": "while withheld, and on every row but those a test is due on",
    "crit": "where `stat` is",
    "flag": (
        'where `stat` is; and on a `"monitor"` span past `crit` whose two columns\' scale ratio '
        "moved inside it (`withheld_reason` `scale_ratio_moved`)"
    ),
    "since_flag": "where `stat` is",
    "since_change": (
        'on every row but a flag\'s; and on a `"sequential"` flag of the test between pairs '
        "(without `scalar`) where either column of the flagged pair is constant over the "
        "monitored rows before it"
    ),
    "n_flagged": "where `flag` is",
    "p_change": WITHHELD,
    "run_mode": WITHHELD,
    "run_mean": WITHHELD,
    "loglik": WITHHELD,
    "loglik_<t>": (
        "while withheld; on a zero-weight row; where `<t>` is null or a formula target; on a "
        "diffuse intercept's first observation; while `P` is unsized; and before `<t>` has a "
        "positive pre-row noise variance (without `obs_var`)"
    ),
    "mahal_<t>": "where `loglik_<t>` is",
    "filtered_state<j>": UNTIL_SEEDED,
    "predicted_state<j>": UNTIL_SEEDED,
    "smoothed_state<j>": (
        "while withheld, before `smooth_lag` learned rows have arrived after seeding, on rows of "
        "weight 0, and during `predict`; under `smooth_span`, on every row that closes no span"
    ),
    "smoothed_for": "where `smoothed_state<j>` is",
    "state": UNTIL_SEEDED,
    "factor<j>": "while withheld",
    "smoothed_factor<j>": (
        "while withheld, until `smooth_lag` learned rows have followed the start or a break, "
        "on rows of weight 0, and during `predict`"
    ),
    "huber_scale_<t>": "until the target has a scale above 0",
    "n_atoms": "never",
    "n_replaced": "never",
    "n_replaced_<t>": "never",
    "n_dropped_<t>": "never",
    **{
        f"pc<j>_{s}": (
            "while withheld, until Kish's effective size passes `<j> + 1`, and under `oja` while "
            "its rate has not found the component (`not_separated`)"
        )
        for s in ("var", "share")
    },
    **{
        f"pc<j>_{s}": (
            "while `pc<j>_var` is, and while the component is not told apart from the one above "
            "it or below it (`not_separated`)"
        )
        for s in ("loading_<f>", "score")
    },
    "mi_mm_<f>_<t>": (
        "while withheld (which includes the rows held to learn bin edges under `bin_warm_rows` "
        "or `bin_warm_span`), before `<t>` has any positive-weight row, and while either "
        "column's weight in the table sits in one bin, where MI is 0 by construction"
    ),
    "mi_<f>_<t>": ("where `mi_mm_<f>_<t>` is"),
    "spearman_<f>_<t>": (
        "while withheld, while the window holds fewer than 2 rows of `<t>`, and when `<f>` or "
        "`<t>` is constant inside the window"
    ),
    "kendall_<f>_<t>": (
        "while withheld, while the window holds fewer than 2 rows of `<t>`, and when `<f>` or "
        "`<t>` is constant inside the window"
    ),
    "xi_<f>_<t>": (
        "while withheld, while the window holds fewer than 2 rows of `<t>`, and when `<t>` is "
        "constant inside the window"
    ),
}

#: `bocpd`'s fields, null while its first rows set a prior left out (task 195).
BOCPD_STEMS = ("p_change", "run_mode", "run_mean", "pred_<f>", "loglik")
BOCPD_WARM = (
    "while withheld, which includes the learned rows held to set a prior that `mean_prior` or "
    "`covariance_prior` leaves out: by default until Kish's effective size of their weights "
    'reaches 9 (and, under `covariance_type="full"`, more rows than the feature count plus 1), '
    "or the feature count plus 2 rows where they set only the mean; and on a row whose "
    "predictive cannot be evaluated (counted by `ModelBank.solve_failures()`)"
)

#: A model whose meaning for a stem differs from `MEANING`'s.
MEANING_BY_MODEL: dict[tuple[str, str], str] = {
    ("dynamic_factor", "smoothed_for"): (
        "the clock of the row `smoothed_factor<j>` describes, in the clock column's own type; "
        "with no clock, the row's index in its group"
    ),
    ("ordinal", "p_<label>"): (
        "probability of class `<label>` under the fitted cumulative link, `F(θ_c − η) − "
        "F(θ_{c−1} − η)`"
    ),
    ("ordinal", "coef"): (
        "the slopes, one per feature, then the thresholds between neighboring classes, "
        "statsmodels' `OrderedModel` order"
    ),
    ("hmm", "pred_<t>"): (
        "with `targets`, the prediction for `<t>` before this row: each regime's regression "
        "mean, weighted by `predicted_state<j>`"
    ),
    ("tdigest", "q<level>_<t>"): (
        "the quantile of `<t>` at `<level>` over the rows before this one, read from its digest "
        "before the row is added"
    ),
    ("dcc", "corr_<a>_<b>"): (
        "the pair's correlation given the rows before this one, from the DCC recursion, read "
        "before the row is learned"
    ),
    ("dcc", "loglik"): (
        "the Gaussian log-density of the row's standardized residuals under that correlation"
    ),
    ("kalman", "pred_<t>"): (
        "the prediction for `<t>`, computed from the state **before** this row (on the target's "
        "scale under EKF or UKF)"
    ),
    ("tobit", "pred_<t>"): (
        "the mean of `<t>` as recorded, held at its limits: the latent mean with the mass past "
        "each limit moved onto the limit, computed from the state **before** this row"
    ),
    ("half_space_trees", "score"): (
        "normalized anomaly score in `[0, 1]` from the previous tumbling reference window: "
        "values near 1 denote sparse (anomalous) regions, values near 0 dense regions"
    ),
    ("half_space_trees", "weight_sum"): (
        "the weight of the reference window the row is scored against, which `min_weight` reads "
        "(in the first window, the weight learned so far), before the model learns this row "
        f"{SHARED}"
    ),
    ("random_cut_forest", "score"): (
        "mean collusive displacement (CoDisp) across the forest, non-negative and at most "
        "`tree_size` (larger values denote stronger anomalies; 0 before any point is inserted)"
    ),
    ("gmm", "cluster"): (
        "the most responsible component, from 0, read before the row is learned from"
    ),
    ("gmm", "dist"): "the row's Mahalanobis distance to `cluster`'s component",
    ("gmm", "loglik"): "the row's log-density under the mixture, `log f(x)`",
    ("gmm", "withheld_reason"): (
        "why the row's fields are null, as for every model; two of a `gmm` start's own: "
        "`not_converged`, a start whose fit still "
        "moves between tries of its buffer, and `above_max_state_bytes`, a buffer at its "
        "`max_state_bytes` with no start, which is never forced. Before the start, "
        "`below_warm_rows` until the start is first tried, then `not_identified` or "
        "`not_separated` for the condition that failed"
    ),
    ("sarima", "withheld_reason"): (
        "why the row's predictions are null, as for every model; a `sarima` start's own: "
        "`not_converged` (a start whose fit "
        "did not reach its optimum), `above_max_state_bytes` (a buffer at its share of "
        "`max_state_bytes` below the count a start needs) and `on_bound` (a start on a "
        "stationarity or invertibility bound, or a factor of one coefficient within two "
        "standard errors of it, a unit root: difference the series, or add a constant feature "
        "for its mean). "
        "`below_warm_rows` while buffering or with a lag not in hand, `not_identified` for a "
        "standard error past `max_se`, features the rows cannot tell apart, or a factor pair "
        "the rows do not support. A start is tried on the rows its buffer holds, at most its "
        "share of `max_state_bytes`, and under a `half_life` Kish's count stays near `2.9` "
        "half-lives: a fit those rows cannot place to `max_se` stays `not_identified` however "
        "long the stream, so leave out one of two near-equal features, or increase `max_se` "
        "or `max_state_bytes`"
    ),
    ("tobit", "withheld_reason"): (
        "why the row's predictions are null, as for every model; a `tobit` start's own: "
        "`below_warm_rows` while a target's buffer has fewer learned rows than unknowns, "
        "`not_identified` while its rows do not identify the likelihood (its information "
        "matrix has no Cholesky factor at the fit, as for rows all at one fixed limit), "
        "`not_converged` while its Newton passes do not reach the optimum (as for exact rows "
        "on a line, whose noise goes to 0), and `above_max_state_bytes` for a buffer at its "
        "`max_state_bytes` with no start; then `above_max_error_inflation` while the fit's "
        "estimation error inflates the row's past `max_error_inflation`, and "
        "`outside_link_range` on a row whose lower limit is at or above its upper, which has "
        "no censored mean"
    ),
    ("gmm", "p_<j>"): ("component `<j>`'s responsibility for the row, from 0; they sum to 1"),
    ("garch", "withheld_reason"): (
        "why the row's predictions are null, as for every model; a start's own: "
        "`not_converged`, a start whose fit is not at its optimum by its Newton decrement, "
        "so it buffers more rows"
    ),
    ("dcc", "withheld_reason"): (
        "why the row's predictions are null, as for every model; a margin's start's own: "
        "`not_converged`, a margin's start whose fit is not at its optimum by its Newton "
        "decrement, so it buffers more rows"
    ),
}

#: A model whose rule for a stem differs from `ALSO_NULL`'s.
ALSO_NULL_BY_MODEL: dict[tuple[str, str], str] = {
    ("dynamic_factor", "smoothed_for"): "where `smoothed_factor<j>` is",
    ("hmm", "pred_<t>"): (
        "while withheld, which includes the `warm_rows` learned rows that fit the regimes and "
        "the rows before the target's `order` lags are in hand"
    ),
    ("dcc", "var_<t>"): "while withheld, and before the target's margin's start is fitted",
    ("dcc", "corr_<a>_<b>"): (
        "while withheld, before the correlation's start is fitted, and while a learned start's "
        "rows do not identify its recursion (`not_identified`)"
    ),
    ("dcc", "loglik"): (
        "while withheld, before the correlation's start is fitted, and where any target is"
    ),
    ("kmeans", "cluster"): (
        "while withheld, which includes the rows before seeding: seeding waits for `warm_rows` "
        "learned rows (at least `n_clusters`; by default 500, or `n_clusters` where that is "
        'more), and under `init="first"` past them until `n_clusters` distinct rows have '
        "come, holding at most `max(warm_rows, 1000)` rows"
    ),
    ("ewridge", "coef"): (
        "on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each "
        "group's last row not skipped in each chunk), on an `ill_conditioned` row, and "
        "before the model has anything to report"
    ),
    ("kmeans", "dist_second"): "where `cluster` is, and throughout when `n_clusters` is 1",
    ("kalman", "pred_<t>"): (
        "while withheld, on a target's first row (which has nothing to predict from), and under "
        '`"inverse"` or `"power"` link where the prior index is not positive'
    ),
    ("holt", "pred_<t>"): "while withheld, and on a target's first observation, which has "
    "nothing to predict from",
    ("deco", "loglik"): (
        "while withheld, where any column has no positive variance before the row, and where "
        "the levels hold no correlation matrix the density can be solved for"
    ),
    ("micro", "cluster"): "while withheld, and while no summary is established",
    ("krls", "pred_<t>"): (
        "while withheld, while opening feature scales warm up when `gamma` is unset, before the "
        "first learned row, and under `window_size` when every learned row has aged out of the "
        "window (`not_identified`), and where the solve keeps no digit (`ill_conditioned`)"
    ),
    **{
        ("gmm", s): (
            "while withheld, which includes every row before the start: the start waits until "
            "its buffer identifies its components, tells them from one fewer and stops moving"
        )
        for s in ("cluster", "loglik", "dist", "p_<j>")
    },
    ("hmm", "loglik"): UNTIL_SEEDED,
    ("half_space_trees", "score"): (
        "while withheld, including the first tumbling window of `window_rows` learned rows "
        "(`below_warm_rows`)"
    ),
    ("random_cut_forest", "score"): (
        "while withheld, including the rows before `shingle_size` consecutive rows fill the "
        "shingle buffer (`below_warm_rows`)"
    ),
    **{("bocpd", stem): BOCPD_WARM for stem in BOCPD_STEMS},
    **{
        ("hoeffding_tree_classifier", s): (
            "while withheld, before any row has carried a class, and on a row whose leaf holds "
            "no weight or whose naive Bayes scores cannot be normalized"
        )
        for s in ("class", "p_<label>")
    },
    **{
        ("amf_classifier", s): "while withheld, before any row has carried a class"
        for s in ("class", "p_<label>")
    },
    **{
        ("hat_classifier", s): "while withheld, before any row has carried a class"
        for s in ("class", "p_<label>")
    },
    **{
        ("sgt_classifier", s): "while withheld, before any row has carried a class"
        for s in ("class", "p_<label>")
    },
    **{
        ("arf_classifier", s): "while withheld, before any row has carried a class"
        for s in ("class", "p_<label>")
    },
    **{
        ("knn_classifier", s): (
            "while withheld, as while the window holds fewer than `n_neighbors` labeled rows "
            "(`below_warm_rows`)"
        )
        for s in ("class", "p_<label>")
    },
    **{
        (kind, s): (
            "while withheld, as before the start's first batch fit, and at a row where the "
            "probabilities' expected excess log loss is above `max_se² / 8` nats "
            "(`not_identified`)"
        )
        for kind in ("multinomial", "ordinal")
        for s in ("class", "p_<label>")
    },
    ("multinomial", "coef"): (
        "on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each "
        "group's last row not skipped in each chunk), before the start's first batch fit, and "
        "while the learned rows do not place every "
        "class's share to `max_se` on the log-odds scale; a row can carry probabilities and no "
        "`coef`, or the reverse"
    ),
    ("ordinal", "coef"): (
        "on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each "
        "group's last row not skipped in each chunk), before the start's first batch fit, and "
        "while the learned rows do not place every "
        "class's share and threshold's level to `max_se` on the log-odds scale; a row can carry "
        "probabilities and no `coef`, or the reverse"
    ),
}

#: The fields a model's own switch adds, shown under its table: the model, the
#: switch, and the spec keywords that turn it on.
SWITCHED: dict[str, tuple[str, dict[str, object]]] = {
    "ewridge": ("evidence=True", {"evidence": True}),
    "audit": ("distinct_precision=12", {"distinct_precision": 12}),
    "corrchange": ("emit_n_flagged=True", {"emit_n_flagged": True}),
    "huber": ("emit_huber_scale=True", {"emit_huber_scale": True}),
    "kmeans": (
        "emit_distances=True, emit_inertia=True, emit_radius=True",
        {"emit_distances": True, "emit_inertia": True, "emit_radius": True},
    ),
    "dcc": ('margins="garch"', {"margins": "garch"}),
    "rcov": ("spot_bandwidth=100", {"spot_bandwidth": 100.0}),
    "ewm_moments": ("emit_se=True", {"emit_se": True}),
    "kalman": (
        "smooth_lag=5, emit_smoothed_se=True, emit_loglik=True, emit_mahal=True",
        {"smooth_lag": 5, "emit_smoothed_se": True, "emit_loglik": True, "emit_mahal": True},
    ),
    "krls": ("emit_n_atoms=True", {"emit_n_atoms": True}),
    "hoeffding_tree_classifier": (
        "alternate_share=0.25, emit_n_replaced=True",
        {"alternate_share": 0.25, "emit_n_replaced": True},
    ),
    "hoeffding_tree_regressor": (
        "alternate_share=0.25, emit_n_replaced=True",
        {"alternate_share": 0.25, "emit_n_replaced": True},
    ),
    "hat_classifier": ("emit_n_replaced=True", {"emit_n_replaced": True}),
    "hat_regressor": ("emit_n_replaced=True", {"emit_n_replaced": True}),
    "arf_classifier": ("emit_n_replaced=True", {"emit_n_replaced": True}),
    "arf_regressor": ("emit_n_replaced=True", {"emit_n_replaced": True}),
    "online_bagging_classifier": ("emit_n_replaced=True", {"emit_n_replaced": True}),
    "online_bagging_regressor": ("emit_n_replaced=True", {"emit_n_replaced": True}),
    "online_boosting_classifier": ("emit_n_replaced=True", {"emit_n_replaced": True}),
    "amrules": ("emit_n_dropped=True", {"emit_n_dropped": True}),
    "glm": ("emit_se_eta=True", {"emit_se_eta": True}),
    "dependence": (
        'measures=["mi", "mi_mm", "spearman", "kendall", "xi"], window_rows=50',
        {
            "measures": ["mi", "mi_mm", "spearman", "kendall", "xi"],
            "window_rows": 50,
            "half_life": None,
        },
    ),
    "bandit": ('policy="epsilon_greedy"', {"policy": "epsilon_greedy"}),
    "vector_ar": ('lags=2, select="bic"', {"lags": 2, "select": "bic"}),
    "holt": ("forecast_spans=[5.0]", {"forecast_spans": [5.0]}),
    "hmm": ('targets=["y"], smooth_lag=5', {"targets": ["y"], "smooth_lag": 5}),
    "dynamic_factor": ("smooth_lag=5", {"smooth_lag": 5}),
}

#: What a model writes when it writes nothing per row.
STATE_ONLY = {
    "audit": (
        "`audit` writes nothing per row by default but `weight_sum`, the rows before this one "
        "(setting `distinct_precision` adds one `approx_n_unique_<col>` field per audited column). "
        "Its main product is the state, and `ModelBank.audit()` reads what it counted from it."
    ),
    "marginal": (
        "`marginal` writes nothing per row but `weight_sum`. Its product is the state, and "
        "`ModelBank.marginal()` reads the pairs from it."
    ),
    "rcov": (
        "`rcov` writes nothing per row but `weight_sum`, unless `spot_bandwidth` asks for a "
        "covariance at each row. A block's estimate is in the "
        "row `ModelBank.closed_groups()` gives when a group closes (`group_close`). That row's "
        "`rcov_psd_repaired` is null where the repair could not run: on an estimate with an entry "
        "that is not finite, or where its eigendecomposition failed."
    ),
}

INTRO = """\
This reference page lists the fields each model writes into its output column,
one section per model, for a reader who wants to know what a field holds, its
type, and when it is null. Every spec adds one column to the output, named after
the spec, and its value in each row is a record of these fields. The tables are
generated from the code, and a test fails when they differ from it.
`rp.spec.output_fields(spec)` answers the same question at runtime, for the
exact spec you built.
"""

#: Where the page comes from, for a contributor, as an HTML comment under the
#: kind line: a reader of the rendered page does not see it.
GENERATED = """\
<!--
scripts/outputs_doc.py writes this page from each model's plainest spec, the
one tests/test_model_registry.py builds. tests/test_outputs_doc.py regenerates
it and fails on any difference, so a new field cannot ship undocumented and a
removed one cannot linger. Do not edit this page by hand: change the
generator, then run `uv run python scripts/outputs_doc.py > docs/OUTPUTS.md`.
-->"""

#: The parts of a field's name, for the *Field names* table: the part, what it
#: stands for, and how it reads in this page's own tables.
NAME_PARTS: list[tuple[str, str, str]] = [
    ("`<t>`", "a target: its column, its `name`, or a formula target's alias", "`y`"),
    ("`<f>`", "a feature", "`x0`, `x1`"),
    ("`<a>`, `<b>`", "the two columns of a pair", "`x0`, `x1`"),
    ("`<j>`", "a state's index", "`0`, `1`"),
    ("`<label>`", "a class label", "`a`, `b`"),
    ("`<arm>`", "an arm name", "`a`, `b`"),
    ("`__r<ridge>`", "one value of a `ridge` grid", ""),
    ("`__<set>`", "one of the `feature_sets`, with one ridge value", ""),
    ("`__<set>_r<ridge>`", "one of the `feature_sets`, with one value of a `ridge` grid", ""),
    ("`__p<penalty>`", "one value of `penalties`", "`__p0.1`, `__p0`"),
    (
        "`@h<half_life>`",
        "one half-life of a grid, at the end of every field's name: `weight_sum@h500`, or "
        "`weight_sum@h10m` for a duration",
        "",
    ),
]

#: The four fields most models write, in full: the field, what it holds, and
#: where else it is null. The dtype is read from `output_index`.
SHARED_FIELDS: list[tuple[str, str, str]] = [
    (
        "weight_sum",
        "the accumulated weight before the model learns this row, and before the row's own decay; "
        "under `outlier_threshold`, of the weights the rows were learned at",
        "never",
    ),
    (
        "settled_frac",
        "how far the model had come toward its steady state under decay before this row: "
        "`1 - 2^(-T/half_life)`, with `T` the decay time seen so far, so 0.5 at one half-life "
        "and 0.75 at two. `min_settled_frac` gates on it",
        "where nothing decays",
    ),
    (
        "withheld_reason",
        "why the row's predictions are null: {reasons}. The first three are the bank's own "
        "gates, in their precedence, and the first that applies is named; the rest are the "
        "model's own reason for its null, named where no gate withheld the row. "
        "`below_warm_rows` is the "
        "model's own warm-up, the rows "
        "`kmeans`, `hmm` and `bocpd` hold to seed themselves from, the rows `garch` buffers for "
        "a target's start before its first try, the rows a `holt` heuristic start holds, in a "
        "`kalman` fit "
        "standardized with no intercept, the rows before "
        "any of a target's coefficients is sized, and the rows before `deco`'s standardizer "
        "holds more than five effective rows, while it has no level, and a `knn_regressor` or "
        "`knn_classifier` window holding fewer rows with the target than `n_neighbors`. "
        "`ill_conditioned` is an "
        "`ewridge` "
        "fit whose normal equations are too nearly singular to solve as given, and either stay "
        "so with a thousandth of each column's variance added or show the fit so made to be "
        "over a tenth of a standard error from least squares, which columns with an exact "
        "dependence do not, or a "
        "`krls` prediction whose kernel system is past the same limit: kernel values that dwarf "
        "the ridge over nearly dependent rows, as a linear or polynomial kernel on unscaled "
        "features gives. It is also a `gmm` whose covariance with `reg_covar` no longer "
        "factorizes, so no row can be scored: it starts over from that row. "
        "`unstable_rate` is an `sgd` target whose learning rate is past its stability bound: its "
        "recent steps' gains have a mean square above twice their mean, so each step grows its "
        "own row's residual and the fit diverges. `above_max_error_inflation` on an `ewridge` "
        "row under `window_size` also names a row its fit's rows do not identify: off the span "
        "they leave open, which its own leverage reads, however much weight came before it: the "
        "gate reads that leverage at `max_error_inflation`, at or below the limit at which the "
        "model itself withholds the row, so the gate's reason is the one named. "
        "`not_identified` is a `krls` stream while opening feature scales warm up (when `gamma` "
        "is unset), before the first learned row, or on an empty clock window, a "
        "`knn_regressor` radial basis system through neighbors at one point with no "
        "smoothing, which has no single solution, a `multinomial` or `ordinal` fit before its "
        "start's first batch fit, or at a row where its probabilities' expected excess log loss "
        "is above `max_se² / 8` nats, a `garch` start "
        "whose rows "
        "do not yet tell its variance process from a constant variance, or do not yet localize "
        "its parameters inside their ranges, so it buffers more, or a `garch` fit under a decay "
        "whose decayed evidence no longer localizes its parameters (its steps go on), a "
        "`hawkes` fit its events do "
        "not identify, a `tobit` start whose rows do not identify its likelihood, as rows all at "
        "one fixed limit, which do not tell the intercept from the limit, "
        "a `dynamic_factor` start whose rows are too few to span the series, or whose fit is on "
        "trial: its predictions of the rows after it have not yet beaten each series' own mean "
        "and variance, as on independent series they never do, "
        "a `kalman` under the `inverse` or `power` "
        "link whose fit gives no mean "
        "at the row's features, its index there 0 or below (the row still teaches it), or a "
        "`glm` under the log or logit link beside an intercept whose target's level its rows "
        "do not yet identify: the targets' mean, on the log scale (the log-odds for the "
        "binomial), has a standard error above `max_se` while a refit is pending (or above "
        "1/4 with no refit or after a given-up refit), as while every target so far is 0; or "
        "a row immediately after a step cut by the waiting recursion's step cap of 1 while a "
        "refit is pending; or a standardized `glm` under the log or logit link before any "
        "positive target weight is seen or at a row where the error of its prediction on the "
        "link's scale, read as `φ s²` "
        "with `s² = u (ρ "
        "x̃'A x̃ + (1 − ρ) x̃'APA x̃)` (`A = (G + P)⁻¹`, the penalty's prior whole under decay; "
        "`u` the weights' own mean, `Σw²/Σw` with each decay squared, 1 at weights of 1, so a "
        "factor on every weight moves no reading; `φ` "
        "1 for the Poisson and the binomial; for the Gamma and the Tweedie the family's estimate "
        "from the rows' unit deviances at its upper bound, over a floor of Pearson's), "
        "exceeds `max_se` squared, or that moves a "
        "feature with no spread over the target's rows (such as an early row far outside the "
        "feature spread seen so far; the row still teaches it). "
        "`scale_ratio_moved` is a `corrchange` span past its critical value whose two columns' "
        "scale ratio moved inside it, so its `flag` is null. `not_separated` is a `pca` component "
        "the data does not yet tell apart from a neighbor: the gap between their two variances "
        "is not past its sampling error, and its loadings and score are null. "
        "`level_beyond_sample` is a `tdigest` or `ddsketch` level "
        "past what the rows before it identify, `1/(n + 1)` or `n/(n + 1)` of `n` rows. "
        "`feature_negative` is a `garch` row under GARCH or GJR with an input below 0, which its "
        "variance equation cannot read: the row reports nothing and is learned as a row of "
        'weight 0; and an `ew_class` row under `likelihood="multinomial"` or '
        '`"complement"` with a count below 0, refused the same way. '
        '`feature_not_a_category` is an `ew_class` row under `likelihood="categorical"` with '
        "a feature that is not a whole number from 0 to its `n_categories` less 1, refused the "
        "same way. "
        "`series_fitted_exactly` is a `dynamic_factor` start whose fit leaves one series four "
        "residual degrees of freedom or fewer, or whose rows are enough to span the series and do "
        "not: a total beside its parts, a copy of another series, or more factors than the panel "
        "has (leave the total or the copy out, or give fewer factors). "
        "`target_not_positive` alone names a row whose prediction stands: a multiplicative `holt` "
        "season's row whose target, or the level or seasonal factor its update would make, is 0 "
        "or below, which is predicted and not learned. `outside_link_range` is a `glm` fit "
        "whose link gives no mean at the row (or a `tobit` row whose limits cross), the "
        "inverse and power links at `η ≤ 0` and the log link past its clip of `±30`, where its "
        "mean would read `e^±30` whatever the fit says (divide the target by a power of ten). "
        "`not_converged` is a start (`gmm`, `garch`, `dcc`, `sarima`, `dynamic_factor`, `tobit`) "
        "whose "
        "fit is not yet at "
        "its optimum, so it buffers more rows; `above_max_state_bytes` a start's buffer at its "
        "`max_state_bytes` with no start; `on_bound` a `sarima` start on a stationarity or "
        "invertibility bound (difference the series, or add a constant feature for its mean), "
        "or a `dynamic_factor` start whose factors' VAR is not stable (give fewer lags); "
        "`level_collapsed` a `ddsketch` level read from the bucket its sketch merged its "
        "smallest magnitudes into at `max_state_bytes`, or whose tail takes in its weight. "
        "`inherited_label_window` is the bank's own as well, named before every other: a "
        "`label_clock` spec with a `window_size`, in a bank loaded from a file an earlier "
        "version saved, whose window still holds rows that version kept by their label time; "
        "every field that reads the window is null until they have left it, and from then on "
        "the window holds what a fresh run's does. `sigma`, and what reads it (`zscore`, "
        "`se_coef`, the conformal interval's bounds, `conformal_p`), stay null, with the reason "
        "named, for up to a window more, until the errors of the predictions served from such "
        "a window have left the residual spread's window too; the prediction stands on those "
        "rows",
        "where nothing was withheld",
    ),
    (
        "coef",
        "the numbers behind the fit, as one flat list written after the row is learned: a "
        "regression's coefficients, or what a model that is not a regression keeps in their "
        "place, such as its centers or state means. Its builder's docstring lays the list "
        "out. A model that solves on a schedule (`solve_every`) shows its latest solve. The "
        "entries of a target or class with no fit yet are null: a target no solve has fit, a "
        "`holt` target not yet observed, an `ew_class` class not yet seen. `hmm` writes zeros, "
        "not nulls, on its seeding rows before the last. `ewridge` does not run a "
        "solve that comes due while its weight is too far below the floor for any row to "
        "read it before the next one, so there it shows the last fit solved. "
        "Under an `embargo`, learning the row waits for the delay, so `coef` is written "
        "after the rows this row releases, and is the fit the next row is predicted with "
        "only when the next row releases none",
        "on every row but those `coef_every` or `max_rows_between_coefs` fills, which with "
        "neither are each group's last row not skipped in each chunk; on an "
        "`ill_conditioned` row; and before the model has anything to report, such as a first "
        "solve",
    ),
]


def table(head: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    """A GitHub table, one row per tuple; an empty string is an empty cell."""

    def line(cells: tuple[str, ...]) -> str:
        return "|" + "|".join(f" {c} " if c else " " for c in cells) + "|"

    return "\n".join([line(head), "|" + "---|" * len(head), *map(line, rows)])


#: Where each optional output is shown, and the fields any spec can add.
OPTIONAL: list[tuple[str, str]] = [
    (
        "the diagnostics: `emit_sigma`, `emit_zscore`, `emit_selected`, "
        "`emit_averaged`, `emit_drift`, `emit_metrics` (boolean or list of score names, with "
        "`metric_quantiles`), `emit_autocorr`, `resid_quantiles`, "
        "`conformal` (scalar or list of levels, with `conformal_symmetric`), `emit_conformal_p`, "
        "`emit_calibration`, `emit_spiegelhalter` (logistic models), `emit_breaks`, "
        "`emit_specification`, `emit_arch_lm`, `emit_white`, `emit_tails`, `emit_influence`, "
        "`emit_cooks_distance` and `emit_dfbetas` (`ewridge`'s, `rls`'s and `kalman`'s), "
        "`emit_feature_health`, and `feature_ks_window_rows` / `feature_ks_recent_rows` "
        "or their clock form `feature_ks_window_size` / `feature_ks_recent_span` "
        "(not `holt`'s, which has no features)",
        "[Is the model working?](DIAGNOSTICS.md), for the models that "
        "predict a target. `emit_metrics`' `hit_rate_<t>` is null throughout on an `sgd` "
        'fit with `loss="poisson"`, whose rate and count have no sign to hit. The clock '
        "form adds `ks_n_ref` and `ks_n_recent` (`i64`, one pair an instance): the rows in "
        "the reference and the recent sample the row's `ks_p_<feature>` is read from, "
        "before the row; `ks_stat_<feature>` and `ks_p_<feature>` are null only where "
        "one of them is 0",
    ),
    (
        "`emit_error_inflation` (`ewridge`'s, `rls`'s, `kalman`'s, `glm`'s and `tobit`'s) and "
        "`emit_se_coef` (`ewridge`'s, `rls`'s and `kalman`'s)",
        "[Warm-up gates](MODELS.md#warm-up-gates)",
    ),
    (
        '`emit_robust_se` (with optional `robust_se_types`, `"hc0"` and `"hc2"`), '
        "`ewridge`'s, `rls`'s and `huber`'s",
        "[Can its t be trusted?](DIAGNOSTICS.md#can-its-t-be-trusted)",
    ),
    (
        "`emit_clocks`, every model's",
        "[Learn targets known late](how-to/learn-targets-known-late.md#check-that-it-worked),"
        " and the table of its two fields after this one",
    ),
    (
        "`emit_target_weight`, every model's with a target: `weight_sum_<t>`, the weight `<t>`'s"
        " `min_weight` reads, beside `weight_sum`",
        "[Warm-up gates](MODELS.md#warm-up-gates)",
    ),
    (
        "`emit_se_eta`, `glm`'s: `se_eta_<t>`, the standard error of the link-scale prediction its "
        'gate reads at the row and holds to `max_se` (a row `se_gate="probability"` serves past '
        "the limit reads above it)",
        "[`glm`'s table](#glm), and its "
        "[entry](models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie)",
    ),
    (
        "`emit_huber_scale`, `huber`'s: `huber_scale_<t>`, the scale each row's cut is drawn in",
        "[`huber`'s table](#huber), and its [entry](models/regression.md#huber--robust-regression)",
    ),
    (
        "`emit_loglik` and `emit_mahal`, `kalman`'s: `loglik_<t>` and `mahal_<t>`, each target's "
        "out-of-sample Gaussian innovation log-likelihood and Mahalanobis distance",
        "[`kalman`'s table](#kalman), and its "
        "[entry](models/regression.md#kalman--random-walk-β-dynamic-linear-model)",
    ),
    (
        "`leaf_interval`, `hoeffding_tree_regressor`'s: `leaf_lo_<t>` and `leaf_hi_<t>` "
        "(`leaf_lo_c<lvl>_<t>`, `leaf_hi_c<lvl>_<t>` for a list of levels), the interval about "
        'the prediction from each leaf\'s residual sketch (`leaf_interval_kind="quantile"`, the '
        "default) or locally scaled normalized conformal calibration "
        '(`leaf_interval_kind="conformal"`), null beside a null prediction, while a leaf sketch '
        "is empty, or while the leaf scale is undefined or the conformal window is too short",
        "its [entry](models/forecasting-and-trees.md#leaf-intervals)",
    ),
    (
        "`emit_n_replaced`, `arf_*`'s, `hat_*`'s, `hoeffding_tree_*`'s (under "
        "`alternate_share`) and the online bagging and boosting wrappers': `n_replaced` "
        "(`n_replaced_<t>` per target on `arf_regressor`, `hat_regressor` and "
        "`hoeffding_tree_regressor`), the trees, subtrees or members replaced on a drift "
        "before the row; `emit_n_dropped`, `amrules`': `n_dropped_<t>`, the rules dropped",
        "the [`arf_classifier`](#arf_classifier), [`arf_regressor`](#arf_regressor), "
        "[`hat_classifier`](#hat_classifier), [`hat_regressor`](#hat_regressor), "
        "[`hoeffding_tree_classifier`](#hoeffding_tree_classifier), "
        "[`hoeffding_tree_regressor`](#hoeffding_tree_regressor), "
        "[`online_bagging_classifier`](#online_bagging_classifier), "
        "[`online_bagging_regressor`](#online_bagging_regressor), "
        "[`online_boosting_classifier`](#online_boosting_classifier) and "
        "[`amrules`](#amrules) tables",
    ),
    (
        "`emit_n_atoms`, `krls`'s: `n_atoms`, the dictionary or window size before the row",
        "[`krls`'s table](#krls), and its "
        "[entry](models/forecasting-and-trees.md#krls--online-kernel-regression)",
    ),
    (
        "`ew_cov`'s extra `stats`, its `lags` (`lag_corr_l<l>_<a>_<b>`), `pca` (`pc<j>_*`) and "
        "`mahal_quantiles` (`mahal_q<p>`)",
        "its own "
        "[section](models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) and "
        "its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov)",
    ),
    (
        "`seqtest`'s `a` and `b`, which replace its four fields with `log_e_a_<t>`, "
        "`log_e_b_<t>`, `wins_a_<t>` and `wins_b_<t>`",
        "its own [section](models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) "
        "and its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest)",
    ),
    (
        "`deco`'s named blocks, which turn `u` and `rho` into one field per block and pair of "
        "blocks",
        "its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco)",
    ),
]
CLOCK_FIELDS: list[tuple[str, str, str]] = [
    (
        "scored_clock",
        "the clock the row was predicted at, in the clock column's own type; with no clock, the "
        "row's index in its group",
        "never",
    ),
    (
        "learned_clock",
        "the clock of the newest row the model had learned from at a positive weight when this "
        "row was predicted, in "
        "the same type: under an `embargo`, at least the delay behind `scored_clock`",
        "before the first row learned, and after a reset",
    ),
    (
        "known_clock",
        "the clock from which the row's target may be used, in the same type: `scored_clock` "
        "with no delay, plus the `embargo` under one, or the row's `label_clock` value; on a "
        "temporal clock, rounded up to the column's unit",
        "on a formula target, which is known from rows after its own, and on `predict`",
    ),
]

#: The header of every field table on the page.
FIELD_HEAD = ("field", "dtype", "what it holds", "also null", "known at")

#: The *known at* cell of a pre-target and a post-target field.
PRE_TARGET, POST_TARGET = "its row", "the row's known time"


def dtypes(spec: dict) -> dict[str, str]:
    """Each field's dtype, as the bank declares it to polars."""
    index = rp.spec.output_index(spec)
    return dict(zip(index["field"], index["dtype"], strict=True))


def known_at(spec: dict) -> dict[str, str]:
    """Each field's *known at* cell: whether it reads its row's target."""
    index = rp.spec.output_index(spec)
    return {
        f: POST_TARGET if post_target(spec, k) else PRE_TARGET
        for f, k in zip(index["field"], index["kind"], strict=True)
    }


def field_rows(rows: list[tuple[str, str, str]], spec: dict) -> list[tuple[str, ...]]:
    """`(field, holds, also null)` rows with the dtype `spec` declares for
    each, and when it is known."""
    declared, known = dtypes(spec), known_at(spec)
    return [(f"`{f}`", f"`{declared[f]}`", holds, null, known[f]) for f, holds, null in rows]


#: The specs the two tables of fields that are not one model's take their
#: dtypes from: the plainest `ewridge`, and the same with `emit_clocks`.
SHARED_SPEC = _build("ewridge")
CLOCK_SPEC = {**SHARED_SPEC, "emit_clocks": True}


#: Counts as the page spells them.
WORDS = dict(
    enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
)


def withheld_reasons() -> list[str]:
    """`withheld_reason`'s values, by their codes, as the bank declares them:
    the field is a `Categorical`, so its dtype does not list them."""
    from rheon import _rheon

    return list(_rheon.withheld_reasons())


def with_reasons(rows: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """`rows` with `{reasons}` and `{n_reasons}` filled in from the bank, and
    every reason named in the prose, so a new one cannot go unexplained."""
    reasons = withheld_reasons()
    listed = ", ".join(f"`{r}`" for r in reasons[:-1]) + f" or `{reasons[-1]}`"
    out = [
        tuple(
            c.replace("{reasons}", listed).replace("{n_reasons}", WORDS[len(reasons)]) for c in row
        )
        for row in rows
    ]
    rows_of_it = [" ".join(row) for row in out if "withheld_reason" in row[0]]
    prose = " ".join(rows_of_it)
    unexplained = [r for r in reasons if prose.count(f"`{r}`") < 2 and r not in EXPLAINED]
    if rows_of_it and unexplained:
        raise SystemExit(
            f"withheld_reason values the page names but does not explain: {unexplained}"
        )
    return out


#: The reasons the page names without a sentence of their own: the gates a
#: spec sets by name.
EXPLAINED = {"below_min_settled_frac", "below_min_weight", "above_max_error_inflation"}


#: Each dtype `output_index` names, and the polars type a field of it has.
DTYPES: list[tuple[str, str]] = [
    ("`f64`", "`Float64`"),
    ("`i64`", "`Int64`"),
    ("`bool`", "`Boolean`"),
    (
        "`list[f64]`",
        "`List(Float64)`: `coef` and the fields laid out like it. A list stores nothing for a "
        "null row, and `coef` is null on most rows. For an `(n, k)` matrix, `k` the height of "
        "`rp.spec.coef_index(spec)`, keep the rows that carry it and fix their width. For the "
        "output `out` of a spec named `m`: "
        '`out.select(pl.col("m").struct.field("coef")).filter(pl.col("coef").is_not_null())'
        '.select(pl.col("coef").list.to_array(k)).to_series().to_numpy()`',
    ),
    (
        "`list[list[f64]]`",
        "`List(List(Float64))`: `smoothed_coef` and `smoothed_se_coef` under `embargo` or a "
        "formula target, one inner list per emitting release on that row (null when zero "
        "releases emitted), and per-target `smoothed_coef_<t>` and `smoothed_se_coef_<t>` under "
        "`smooth_span`, one inner list of `<t>`'s coefficients per span the row closes (null when "
        "none)",
    ),
    (
        "`enum`",
        "an `Enum` of its values, in their order: an `ew_class` spec's `classes` for `class`, a "
        "`bandit` spec's `arms` for `arm`, a grid's slots for `selected_<t>`",
    ),
    (
        "`cat`",
        "a `Categorical`: `withheld_reason`, one of {n_reasons} reasons, and a `dist_fit` "
        "target's `withheld_reason_<t>`. The reasons are an open set that grows as models are "
        "added, and an `Enum` of one release's list would be another dtype in the next, so the "
        "outputs of two releases would not stack, join or compare; a `Categorical` is one dtype "
        "whatever values it holds",
    ),
    (
        "`clock`",
        "the clock column's own type, an integer clock in its own width; with no clock, "
        "`Int64`, the group's row index",
    ),
    (
        "`list[clock]`",
        "`List(<clock>)`: `smoothed_for` and `smoothed_for_<t>` under `embargo`, a formula "
        "target or `smooth_span`, parallel to the row's smoothed lists (null when none was "
        "emitted)",
    ),
]


#: The recipe in *The fields of your own spec*: run here, so the page shows what it prints.
RECIPE = """\
from rheon import polars as rp

grid = rp.spec.ewridge(
    "ridge", targets=["y"], features=["x0", "x1"],
    half_life=[100.0, 500.0], ridge=[1e-6, 0.5],  # a grid: one fit per pair of values
)
print(rp.spec.output_fields(grid))  # every field, by name
index = rp.spec.output_index(grid)  # every field, with the values its name encodes
for row in index.filter(kind="pred").select("field", "target", "ridge", "half_life").iter_rows():
    print(*row)
"""


def printed(code: str) -> str:
    """What `code` prints, run in a namespace of its own."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "outputs_doc.RECIPE", "exec"), {"__name__": "__recipe__"})
    return out.getvalue().rstrip("\n")


def call(name: str) -> str:
    """The builder call `_build` makes for `name`, as a reader would type it."""
    kw = {**BASE_KWARGS, **MINIMAL[name]}
    args = ", ".join(f"{k}={v!r}" for k, v in kw.items() if v is not None)
    return f'rp.spec.{name}("m", {args})'.replace("'", '"')


#: Common fields grouped by operational role for the quick-index table at the top of the page.
ROLE_INDEX: list[tuple[str, str, str]] = [
    (
        "**Predictions and estimates**",
        "`pred_<t>`, `resid_<t>`, `coef`, `forecast_<h>_<t>`, `class`, `p_<label>`, "
        "`cluster`, `arm`, `score`",
        "[Fields most models write](#fields-most-models-write) and each model's table",
    ),
    (
        "**Uncertainty and intervals**",
        "`pred_std_<t>`, `se_coef`, `lo_c<level>_<t>`, `hi_c<level>_<t>`, "
        "`conformal_p_<t>`, `q<level>_<t>`, `es<level>_<t>`, `var_<h>_<t>`",
        "[`kalman`](#kalman), [`dist_fit`](#dist_fit), [`garch`](#garch), and "
        "[DIAGNOSTICS.md](DIAGNOSTICS.md#conformal-intervals)",
    ),
    (
        "**Readiness and withholding**",
        "`weight_sum`, `settled_frac`, `withheld_reason`, `support_coef`, "
        "`weight_sum_<t>`, `scored_clock`, `learned_clock`, `known_clock`",
        "[Fields most models write](#fields-most-models-write) and "
        "[What is not listed](#what-is-not-listed)",
    ),
    (
        "**Diagnostics, scale, and breaks**",
        "`sigma_<t>`, `zscore_<t>`, `huber_scale_<t>`, `mahal`, `p_change`, "
        "`run_length`, `flag`, `log_e_pos_<t>`, `lm_jump_<t>`",
        "[What is not listed](#what-is-not-listed), [DIAGNOSTICS.md](DIAGNOSTICS.md), and "
        "[`bocpd`](#bocpd) / [`corrchange`](#corrchange) / [`seqtest`](#seqtest)",
    ),
]


READING = f"""\
## Common fields by role

Across model families, output fields fall into four operational roles:

{table(("role", "common fields", "where defined"), ROLE_INDEX)}

## The fields of your own spec

A spec of your own can carry a grid, several targets or another name, and
each changes its fields' names. Ask the spec itself:
`rp.spec.output_fields` lists every field it writes, and
`rp.spec.output_index` gives each field with the target, ridge and
half-life its name encodes, and its dtype. Here a spec with two half-lives
and two ridge values has four predictions of `y`, one per pair:

```python
{RECIPE}```

```text
{printed(RECIPE)}
```

## Field names

Each table lists the fields of the model's plainest spec, whose target is
`y` and whose features are `x0`, and `x1` where the model needs two. Your
own spec's fields carry your column names in their place.

**Every name follows one grammar, which is stable.** Read left to right, a
name is the kind (`pred`, `abs_resid`, `lag_corr`), then its qualifier, then
the target or the columns it is about (`_<t>`, `_<f>`, `_<a>_<b>`), then the
grid point after `__` and the instance after `@`. An instance is the part of
the model that fits one half-life of a grid. A qualifier is a number
glued to the letter that says what it is: `q` a quantile level, `c` a
conformal coverage level, `l` a lag (`abs_resid_q0.05_y`, `pinball_q0.9_y`,
`lo_c0.9_y`, `mahal_q0.99`, `lag_corr_l1_x0_x1`). The grid point
uses letters too, `r` a ridge and `p` a lasso penalty, and the instance `h`,
a half-life. A thing the spec has several of is numbered where it is named,
glued to its word: a principal component `pc0` (`pc0_var`), an `hmm` state
`state0` (`filtered_state0`), a `kmeans` center `cluster0`
(`coef_cluster0_x1`). A number in a name renders as a plain decimal in
`[1e-6, 1e7)`, as `0.000001`, and in compact scientific notation outside
it, as `1e-300`. [Find an output field by what it
holds](how-to/find-an-output-field.md) builds a grid and reads its fields.

{table(("in a name", "stands for", "in this page's tables"), NAME_PARTS)}

EW, in a *what it holds* cell, is short for exponentially weighted.

## Field types

A field's dtype is the type the bank declares to Polars before it reads a
row, as `rp.spec.output_index(spec)` lists it:

{table(("dtype", "the Polars type"), with_reasons(DTYPES))}

**Every integer is an `Int64`**, in a field and in every frame the bank and
`rp.spec` return: a count, a state, a cluster label, a position, a row's
index. It is Polars' own default integer, so a join, a concatenation or a
comparison between two frames never meets two widths. Only the clock values
differ, in a field or in a frame such as `groups()`' `clock_last`: an
integer clock keeps its own width.

## When a field is null

**Every field is null on a skipped row**: a row whose features or weight
hold a null, or a value that counts as one (NaN, ±inf, or a magnitude above
`1e100`). The model learns nothing from such a row. `audit` skips no row:
it reads every row and counts what it cannot use. A row of weight 0 is
not skipped: it is predicted, and the model learns nothing from it.

**Most of a model's own fields are also null on a withheld row**: a row
whose outputs a gate held back, or whose fit cannot be trusted there.
`withheld_reason` names which ([Warm-up gates](MODELS.md#warm-up-gates)). Each
table's last column, *also null*, says where a field is null besides a
skipped row, and *withheld* there means such a row.

## When a field is known

**Each table's last column, *known at*, says from when a field may be
used.** A field known at *its row* uses nothing from the row's own target:
a prediction, an interval, `weight_sum`, a diagnostic of the fit as it
stood. It may be read on the row, as an input to a decision made there. A
field known at *the row's known time* reads the row's target: a residual
and what is formed from it (`zscore`, `pit`, a log score), or a fit written
after the row is learned (`coef`, `se_coef`). Its value on a row is not
available until the target is, which is the row's clock with no delay, its
clock plus the `embargo`, or its `label_clock` value; a model fed it as a
feature of the same row would read the future. `emit_clocks` writes that
time as `known_clock`. A model with no target writes only fields known at
its row.

## Fields most models write

Four fields appear in nearly every model's table, and are defined here once:

{table(FIELD_HEAD, with_reasons(field_rows(SHARED_FIELDS, SHARED_SPEC)))}

## What is not listed

The optional outputs are left out of the tables: the `emit_*` switches (all
but `emit_clocks` and `huber`'s `emit_huber_scale`, whose fields are listed),
`conformal`, `resid_quantiles`, and the options that add or rename a model's
fields, such as `ew_cov`'s `stats`. Each optional output is shown where
the docs set it:

{table(("the switch", "where the docs show it"), OPTIONAL)}

`emit_clocks` is the one switch every model takes, and it adds three fields:

{table(FIELD_HEAD, field_rows(CLOCK_FIELDS, CLOCK_SPEC))}
"""


def stem(
    field: str, targets: tuple[str, ...], features: tuple[str, ...], terms: Sequence[str] = ()
) -> str:
    """The `MEANING` key a realized field name belongs to; ``terms``, an
    ``ewm_moments`` spec's, are named by the user."""
    base, _, _grid = field.partition("__")
    if base in terms:
        return "<term>"
    if base.startswith("se_") and base[3:] in terms:
        return "se_<term>"
    # Features first: the unsupervised models name a *feature* as their
    # nominal target, so `pred_x0` there is a feature's predictive mean and
    # not a regression's prediction.
    for f in features:
        if base == f"pred_{f}":
            return "pred_<f>"
        for pre in ("mean", "var", "std", "approx_n_unique"):
            if base == f"{pre}_{f}":
                return f"{pre}_<f>"
    for t in targets:
        for pre in (
            "pred_std",
            "se_eta",
            "pred",
            "resid",
            "huber_scale",
            "n_replaced",
            "n_dropped",
            "penalty_selected",
            "log_e_pos",
            "log_e_neg",
            "n_pos",
            "n_neg",
            "intensity",
            "var",
            "zscore",
            "rv",
            "bv",
            "tv",
            "tq",
            "bns",
            "lm_jump",
            "lm",
            "lrv",
            "n_kish",
            "smoothed_coef",
            "smoothed_se_coef",
            "smoothed_for",
            "loglik",
            "mahal",
            "loc",
            "scale",
            "df",
            "lambda",
            "nu",
            "gamma",
            "delta",
            "a",
            "b",
            "s",
            "c",
            "pit",
            "log_score",
            "withheld_reason",
            "latent_mean",
            "p_censored",
        ):
            if base == f"{pre}_{t}":
                return f"{pre}_<t>"
        # a forecast at a horizon, labelled `h<span>` or by its name
        for pre in ("forecast_sum", "forecast_var", "forecast"):
            if base.startswith(pre + "_") and base.endswith(f"_{t}"):
                return f"{pre}_<h>_<t>"
        if base.startswith("var_sum_") and base.endswith(f"_{t}"):
            return "var_sum_<h>_<t>"
        if base.startswith("var_") and base.endswith(f"_{t}"):
            return "var_<h>_<t>"
        level, sep, column = base.partition("_")
        if sep and column == t:
            for pre in ("q", "es"):
                if level.startswith(pre) and _is_number(level[len(pre) :]):
                    return f"{pre}<level>_<t>"
    for t in targets:
        rest = base.removeprefix("power_p").removesuffix(f"_{t}")
        if base.startswith("power_p") and base.endswith(f"_{t}") and rest.isdigit():
            return "power_p<k>_<t>"
    for pre in ("corr", "cov", "partial_corr", "spot_cov"):
        if base.startswith(pre + "_"):
            return f"{pre}_<a>_<b>"
    for f in features:
        for t in targets:
            for pre in ("mi_mm", "mi", "spearman", "kendall", "xi"):
                if base == f"{pre}_{f}_{t}":
                    return f"{pre}_<f>_<t>"
    for pre in ("filtered_state", "predicted_state", "smoothed_state", "smoothed_factor", "factor"):
        if base.startswith(pre) and base[len(pre) :].isdigit():
            return f"{pre}<j>"
    for kind in ("stat", "p"):
        rest = base.removeprefix("causality").removesuffix(f"_{kind}")
        if base.startswith("causality") and base.endswith(f"_{kind}") and rest.isdigit():
            return f"causality<i>_{kind}"
    if base.startswith("dist_") and base[5:].isdigit():
        return "dist_<j>"
    if base.startswith("p_") and base[2:].isdigit():
        return "p_<j>"
    if base.startswith("p_") and base not in ("p_change", "p_arm"):
        return "p_<label>"
    if base.startswith("score_"):
        return "score_<arm>"
    if base.startswith("pc") and "_" in base and base[2 : base.index("_")].isdigit():
        rest = base[base.index("_") + 1 :]
        return "pc<j>_loading_<f>" if rest.startswith("loading_") else f"pc<j>_{rest}"
    return base


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def check_families() -> None:
    """`FAMILIES` must place every model of `MINIMAL` exactly once."""
    listed = [name for names in FAMILIES.values() for name in names]
    missing = sorted(set(MINIMAL) - set(listed))
    unknown = sorted(set(listed) - set(MINIMAL))
    twice = sorted({name for name in listed if listed.count(name) > 1})
    if missing or unknown or twice:
        raise SystemExit(
            "outputs_doc.py: FAMILIES must name every model of MINIMAL exactly once; "
            f"missing {missing}, not a model {unknown}, named twice {twice}"
        )


def main() -> None:
    check_families()
    print("<!-- kind: reference -->")
    print(GENERATED)
    print("# What each model writes\n")
    print(INTRO)
    print("| family | models |")
    print("|---|---|")
    for family, names in FAMILIES.items():
        slug = FAMILY_SLUGS[family]
        links = " · ".join(f"[`{name}`](#{name})" for name in names)
        print(f"| [{family}](models/{slug}.md) | {links} |")
    print()
    print(READING)
    for names in FAMILIES.values():
        for name in names:
            spec = _build(name)
            declared = dtypes(spec)
            targets = tuple(spec.get("targets") or ())
            features = tuple(spec.get("features") or ())
            terms = tuple(spec["model"].get("terms", {}))
            print(f"\n## `{name}`\n")
            if name in STATE_ONLY:
                print(f"{STATE_ONLY[name]}\n")
            print(f"The fields of `{call(name)}`:\n")
            rows = []
            known = known_at(spec)
            for f, dtype in declared.items():
                s = stem(f, targets, features, terms)
                null = ALSO_NULL_BY_MODEL.get((name, s), ALSO_NULL.get(s, "**undocumented**"))
                meaning = MEANING_BY_MODEL.get((name, s), MEANING.get(s, "**undocumented**"))
                rows.append((f"`{f}`", f"`{dtype}`", meaning, null, known[f]))
            print(table(FIELD_HEAD, rows))
            if name in SWITCHED:
                switch, extra = SWITCHED[name]
                kw = {**BASE_KWARGS, **MINIMAL[name], **extra}
                switched = getattr(rp.spec, name)(
                    "m", **{k: v for k, v in kw.items() if v is not None}
                )
                more, known = dtypes(switched), known_at(switched)
                # A switch may add targets (`hmm`'s regression), whose
                # fields stem by the switched spec's own.
                targets = tuple(switched.get("targets") or ())
                rows = []
                for f, dtype in more.items():
                    if f in declared:
                        continue
                    s = stem(f, targets, features, terms)
                    null = ALSO_NULL_BY_MODEL.get((name, s), ALSO_NULL.get(s, "**undocumented**"))
                    meaning = MEANING_BY_MODEL.get((name, s), MEANING.get(s, "**undocumented**"))
                    rows.append((f"`{f}`", f"`{dtype}`", meaning, null, known[f]))
                print(f"\nUnder `{switch}`, it also writes:\n")
                print(table(FIELD_HEAD, rows))


if __name__ == "__main__":
    main()
