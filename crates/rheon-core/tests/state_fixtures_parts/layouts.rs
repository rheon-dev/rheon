//! The layouts each schema moved, each written by a fixture: a part of
//! `state_fixtures.rs`, kept apart to hold that file under the repository's
//! size cap for a source file.

use super::*;

/// A layout a schema bump moved is written by a fixture that holds it, so
/// a change to its tags or fields cannot pass the harness unseen (review
/// round 5, D3): `sgd`'s per-loss state -- the residual scale under the
/// Huber loss (schema 40), the target's spread under the epsilon-insensitive
/// one (44) -- `ewridge`'s kept systems (38, under `set_keep_factor`),
/// `bocpd`'s warm-up rows (40), `rls`'s second weight sum `s₂` and the
/// robust models' data shares (45, docs/PLAN.md task 116). Each was empty
/// in every fixture before. The standardizing models' warm-up (47,
/// docs/PLAN.md task 206) is written twice for each of `sgd` and `pa`:
/// saved inside it, its count short of 22 and not switched, and saved past
/// it, switched, where the coefficients mean another thing. `kalman`'s
/// anchor, the squared innovations its prior is sized from and its clock
/// since an observation (49, docs/PLAN.md task 211): the last written by
/// `kalman_gap`, saved after a row whose targets are null, where `kalman`'s
/// clocks are 0, its last row having observed both targets. The clusters'
/// centres as pairs (51, docs/PLAN.md task 215, D2): each summary in a list
/// keeps its own low parts, so the check runs through every element, and
/// some of `kmeans`' centres and of `micro`'s must hold one. The row counts
/// of `ewridge`'s and `lasso`'s cross-moments (52, docs/PLAN.md task 217),
/// per target and over every row, live and in every snapshot a window
/// holds. `audit`'s state (54, docs/PLAN.md task 223 (b)): its pairs, its
/// clock's regular steps, and per column its lag pairs and a digest with
/// both centroids and values waiting; its counters' two forms, and its
/// moments over a power of two (`audit_scaled`), are
/// `an_audits_counters_are_written_in_both_forms`'. Its smallest change per
/// column and the changes at it (59, task 233). A blocked `ewridge`'s held
/// targets (62, task 257), `acc.held`, written only while a block holds a
/// target's values: `ewridge_blocked` is saved mid-block. The Huber
/// scale's two forms (63, task 271): `huber_mad` and `sgd_huber_mad` keep
/// a sketch of `|e|` per target, `huber_mad` its own scale memory, and each
/// cfg names its scale, `"mad"` there and `"rms"` in `huber` and
/// `sgd_huber`; each MAD sketch names its band (task 271 (b)). `huber`'s
/// feature sets (63, task 272 (a)): `huber_sets` names them in its cfg and
/// holds a fit per target and set; `huber_sum` asks for the sum-scale
/// prior and the emitted scale. `marginal`'s Huber location per bin (63,
/// task 272 (c)): `marginal_bins_huber` keeps each cell's robust weight and
/// each target's location and scale, and its cfg names its statistic and
/// cut. `holt`'s line fit (64, task 278, D-H): its weight, mean age and
/// spread per target, under a half-life (`holt`) and without one
/// (`holt_inf`). `marginal`'s windowed lag moments about an origin (64,
/// task 280 phase 3): `marginal_window_lags` keeps the origin and the
/// lagged sides' sums. `corrchange`'s count of the rows its window ring has
/// taken (66, task 328): `corrchange_window` is saved past the ring's
/// first row, so the count is more than the ring holds.
#[test]
fn every_layout_a_schema_moved_is_written_by_a_fixture() {
    if regenerating() {
        return;
    }
    const FORMS: [(&str, &[&str]); 482] = [
        // PLAN 753, schema 75: `Σw²` beside each weight the default
        // `min_weight` floor reads on Kish's size.
        ("pa_kish", &["model", "Pa", "kish"]),
        ("ftrl_kish", &["model", "Ftrl", "kish"]),
        ("sgd_kish", &["model", "Sgd", "kish"]),
        ("glm_kish", &["model", "Glm", "kish"]),
        ("expectile_kish", &["model", "Expectile", "kish"]),
        ("kalman_kish", &["model", "Kalman", "kish"]),
        ("kmeans_kish", &["model", "KMeans", "kish"]),
        ("micro_kish", &["model", "Micro", "kish"]),
        (
            "online_bagging_kish",
            &["model", "OnlineBaggingClassifier", "kish"],
        ),
        (
            "online_bagging_regressor_kish",
            &["model", "OnlineBaggingRegressor", "kish"],
        ),
        (
            "online_boosting_kish",
            &["model", "OnlineBoostingClassifier", "kish"],
        ),
        // `pca`'s fourth moments along its directions, the kurtosis its gap
        // test is scaled by (PLAN 584 M19-6).
        ("pca", &["model", "StreamPca", "fourth"]),
        // PLAN 569, at schema 72: `ftrl`'s scaler and warm-up under
        // `standardize`, past the warm-up's count and inside it.
        ("ftrl_standardized", &["model", "Ftrl", "scaler", "m"]),
        ("ftrl_standardized", &["model", "Ftrl", "warmup", "w"]),
        (
            "ftrl_standardized_warming",
            &["model", "Ftrl", "scaler", "c"],
        ),
        (
            "ftrl_standardized_warming",
            &["model", "Ftrl", "warmup", "w2"],
        ),
        // Schema 72, unreleased (task 488): `holt`'s fixed forms -- each season, the
        // damping, both starts, a start holding its rows, and the clocks
        // the seasonal values were learned at.
        ("holt_season_add", &["model", "Holt", "season"]),
        ("holt_season_add", &["model", "Holt", "season_at"]),
        // Each phase's weight, its gain's `W` (584, M13-4).
        ("holt_season_add", &["model", "Holt", "season_w"]),
        // The level's and the trend's weights, their gains' `W` (584 B2, M13-4).
        ("holt_season_mul_damped", &["model", "Holt", "gain_w"]),
        (
            "holt_season_add",
            &["model", "Holt", "cfg", "initial_seasonal"],
        ),
        ("holt_season_mul_damped", &["model", "Holt", "season"]),
        (
            "holt_season_mul_damped",
            &["model", "Holt", "cfg", "damping_half_life"],
        ),
        ("holt_heuristic", &["model", "Holt", "season"]),
        ("holt_heuristic", &["model", "Holt", "clock"]),
        ("holt_heuristic_holding", &["model", "Holt", "held"]),
        // Schema 76 (PLAN 908): the trend's weight of a release before, held
        // by rows below 0 until a row puts it on the clock.
        ("holt_slopes_by_rows", &["model", "Holt", "w_trend"]),
        ("holt_known_slopes_by_rows", &["model", "Holt", "gain_w"]),
        (
            "holt_heuristic_slopes_by_rows",
            &["model", "Holt", "gain_w"],
        ),
        // `power_variation` (task 555): the sums, the last raw returns, the
        // scales' rings, a window's credits and rows, a clock window's
        // stamps and clock, and a cap's overrun.
        (
            "power_variation",
            &["model", "PowerVariation", "series", "1", "hi"],
        ),
        (
            "power_variation",
            &["model", "PowerVariation", "series", "1", "raw"],
        ),
        (
            "power_variation",
            &["model", "PowerVariation", "series", "1", "rings", "1"],
        ),
        (
            "power_variation_window",
            &["model", "PowerVariation", "series", "0", "held"],
        ),
        (
            "power_variation_window",
            &["model", "PowerVariation", "series", "1", "credits"],
        ),
        (
            "power_variation_window",
            &["model", "PowerVariation", "window", "rows"],
        ),
        (
            "power_variation_clock_window",
            &["model", "PowerVariation", "window", "rows", "0", "stamp"],
        ),
        (
            "power_variation_clock_window",
            &["model", "PowerVariation", "window", "place"],
        ),
        (
            "power_variation_clock_capped",
            &["model", "PowerVariation", "over"],
        ),
        // `realized` (task 499): the sums and the last returns, Lee and
        // Mykland's ring of products, a window's terms and rows, a clock
        // window's stamps and clock, and a cap's warning and overrun.
        ("realized", &["model", "Realized", "series", "1", "hi"]),
        (
            "realized",
            &["model", "Realized", "series", "1", "lm", "products"],
        ),
        (
            "realized_window",
            &["model", "Realized", "series", "0", "held"],
        ),
        (
            "realized_window",
            &["model", "Realized", "series", "1", "held"],
        ),
        ("realized_window", &["model", "Realized", "window", "rows"]),
        (
            "realized_clock_window",
            &["model", "Realized", "window", "rows", "0", "stamp"],
        ),
        (
            "realized_clock_window",
            &["model", "Realized", "window", "place"],
        ),
        // PLAN 551, at schema 72: the ratio level's sums, the form a spec
        // builds, under each dynamics, with a pair's second denominator, and
        // the standardiser's share inside its warm-up.
        ("deco", &["model", "Deco", "ratio", "num"]),
        ("deco", &["model", "Deco", "ratio", "den"]),
        ("deco", &["model", "Deco", "ratio", "w2_share"]),
        ("deco_linear", &["model", "Deco", "ratio", "den_b"]),
        ("deco_linear", &["model", "Deco", "ratio", "lin_num"]),
        ("deco_linear", &["model", "Deco", "ratio", "lin_den"]),
        ("deco_linear", &["model", "Deco", "ratio", "lin_den_b"]),
        ("deco_warming", &["model", "Deco", "ratio", "w2_share"]),
        ("deco_bounded", &["model", "Deco", "ratio", "u_bar"]),
        ("deco_bounded", &["model", "Deco", "ratio", "lin_u"]),
        // Schema 72 (task 554, parts 4 and 5): `ewm_moments`' summaries over
        // legs, its lag buffers (and their stamps on a clock), the clock's
        // place and a window's ring (and its stamps on a clock), and the
        // boundary of the window's two stacks, `flip`.
        ("ewm_moments_lags", &["model", "EwmMoments", "sums"]),
        // PLAN 578j, at schema 72 before any release: a summary's scale, the
        // form a stream whose moments pass the largest double leaves.
        (
            "ewm_moments_scaled",
            &["model", "EwmMoments", "sums", "0", "e"],
        ),
        ("ewm_moments_lags", &["model", "EwmMoments", "bufs"]),
        (
            "ewm_moments_clock_lags",
            &["model", "EwmMoments", "bufs", "0", "stamps"],
        ),
        ("ewm_moments_clock_lags", &["model", "EwmMoments", "place"]),
        (
            "ewm_moments_window",
            &["model", "EwmMoments", "ring", "vals"],
        ),
        (
            "ewm_moments_clock_window",
            &["model", "EwmMoments", "ring", "vals"],
        ),
        (
            "ewm_moments_clock_window",
            &["model", "EwmMoments", "ring", "stamps"],
        ),
        (
            "ewm_moments_window",
            &["model", "EwmMoments", "ring", "flip"],
        ),
        (
            "ewm_moments_clock_window",
            &["model", "EwmMoments", "ring", "flip"],
        ),
        // Schema 70 (rule 5's twenty-second exception): the stabilized
        // prior's `ŝ` and `V` under `full` in each form and under `diag`,
        // the factor form's `f`, and a spec's own `prior_rows`.
        ("hmm_full", &["model", "Hmm", "stabilized", "scale"]),
        ("hmm_full", &["model", "Hmm", "stabilized", "scale_weight"]),
        (
            "hmm_full",
            &["model", "Hmm", "stabilized", "factored_prior"],
        ),
        ("hmm_full_narrow", &["model", "Hmm", "stabilized", "scale"]),
        ("hmm_diag", &["model", "Hmm", "stabilized", "scale"]),
        ("hmm_diag", &["model", "Hmm", "stabilized", "scale_weight"]),
        ("hmm_full_warming", &["model", "Hmm", "cfg", "prior_rows"]),
        // Schema 72 (review 2026-11-23, HMM-3): given states of the same
        // diagonal with variances that differ, `ŝ` in units of them.
        ("hmm_given", &["model", "Hmm", "stabilized", "scale"]),
        ("hmm_given", &["model", "Hmm", "stabilized", "scale_weight"]),
        // Schema 72 (review 584, M2-2): under `full` the pooled target's
        // `Ŝ` off the diagonal, in both forms, and the factor form's
        // correlation as factored and its drift; and (M2-13) the factor
        // form under a shape.
        (
            "hmm_full",
            &["model", "Hmm", "stabilized", "pooled", "cross"],
        ),
        (
            "hmm_full",
            &["model", "Hmm", "stabilized", "pooled", "factored_corr"],
        ),
        (
            "hmm_full_narrow",
            &["model", "Hmm", "stabilized", "pooled", "cross"],
        ),
        (
            "hmm_given_wide",
            &["model", "Hmm", "stabilized", "factored_prior"],
        ),
        ("hmm_given_wide", &["model", "Hmm", "factor_states"]),
        // Schema 72 (review 584, M2-1 and M2-8): the smoother's ring keeps
        // the filter's posterior after each row, and under `tvtp` each
        // row's matrix.
        (
            "hmm_smoothed",
            &["model", "Hmm", "extras", "smoother", "posts"],
        ),
        (
            "hmm_smoothed_tvtp",
            &["model", "Hmm", "extras", "smoother", "posts"],
        ),
        (
            "hmm_smoothed_tvtp",
            &["model", "Hmm", "extras", "smoother", "pis"],
        ),
        // Schema 69 (task 479): a wide `full` state's factor.
        ("hmm_full", &["model", "Hmm", "factor_states"]),
        // Schema 66 (task 327): a diagonal shape's variances alone.
        ("hmm_diag", &["model", "Hmm", "diag_states"]),
        ("ew_class_diag", &["model", "EwClass", "diag_classes"]),
        ("ew_class_window", &["model", "EwClass", "diag_classes"]),
        // Schema 66 (task 328): the rows a window's ring has taken.
        ("corrchange_window", &["model", "CorrChange", "ring_rows"]),
        (
            "marginal_window_lags",
            &["model", "Marginal", "lag", "origin", "x"],
        ),
        (
            "marginal_window_lags",
            &["model", "Marginal", "lag", "origin", "bx"],
        ),
        (
            "marginal_window_lags",
            &["model", "Marginal", "lag", "origin", "by"],
        ),
        ("holt", &["model", "Holt", "fit_weight"]),
        ("holt", &["model", "Holt", "fit_age"]),
        ("holt", &["model", "Holt", "fit_spread"]),
        ("holt_inf", &["model", "Holt", "fit_weight"]),
        ("holt_inf", &["model", "Holt", "fit_age"]),
        ("holt_inf", &["model", "Holt", "fit_spread"]),
        ("huber_sets", &["model", "Robust", "cfg", "feature_sets"]),
        (
            "marginal_bins_huber",
            &["model", "Marginal", "bins", "hist", "om"],
        ),
        (
            "marginal_bins_huber",
            &["model", "Marginal", "bins", "hist", "scales", "w"],
        ),
        (
            "marginal_bins_huber",
            &["model", "Marginal", "bins", "hist", "scales", "mad"],
        ),
        (
            "marginal_bins_huber",
            &["model", "Marginal", "cfg", "bins", "stat", "huber", "delta"],
        ),
        ("huber_mad", &["model", "Robust", "mad"]),
        (
            "huber_mad",
            &["model", "Robust", "cfg", "huber_scale_decay"],
        ),
        ("sgd_huber_mad", &["model", "Sgd", "mad"]),
        ("ewridge_blocked", &["model", "EwRidge", "acc", "held", "y"]),
        (
            "ewridge_blocked",
            &["model", "EwRidge", "acc", "held", "w_end"],
        ),
        ("ewridge", &["model", "EwRidge", "acc", "cross", "nj"]),
        ("ewridge", &["model", "EwRidge", "acc", "cross", "n"]),
        (
            "ewridge_window",
            &["model", "EwRidge", "acc", "cross", "nj"],
        ),
        ("ewridge_window", &["model", "EwRidge", "acc", "cross", "n"]),
        ("lasso", &["model", "Lasso", "acc", "cross", "nj"]),
        ("lasso", &["model", "Lasso", "acc", "cross", "n"]),
        ("lasso_window", &["model", "Lasso", "acc", "cross", "nj"]),
        ("lasso_window", &["model", "Lasso", "acc", "cross", "n"]),
        ("sgd", &["model", "Sgd", "warmup"]),
        ("sgd_warming", &["model", "Sgd", "warmup"]),
        ("pa", &["model", "Pa", "warmup"]),
        ("pa_warming", &["model", "Pa", "warmup"]),
        ("kalman", &["model", "Kalman", "anchor_hi"]),
        ("kalman", &["model", "Kalman", "anchor_lo"]),
        ("kalman", &["model", "Kalman", "anchor_scale"]),
        ("kalman", &["model", "Kalman", "basis"]),
        ("kalman_gap", &["model", "Kalman", "moments_gap"]),
        ("sgd_huber", &["model", "Sgd", "sig2"]),
        ("sgd_huber", &["model", "Sgd", "wsig"]),
        ("sgd_eps", &["model", "Sgd", "spread"]),
        (
            "ewridge_leverage",
            &["model", "EwRidge", "ready", "systems"],
        ),
        ("bocpd_warming", &["model", "Bocpd", "warm"]),
        ("rls", &["model", "Rls", "s2"]),
        ("huber", &["model", "Robust", "support"]),
        ("quantile", &["model", "Robust", "support"]),
        ("audit", &["model", "Audit", "pairs"]),
        ("audit", &["model", "Audit", "clock", "regular"]),
        ("glm_refit", &["model", "Glm", "refit"]),
        ("glm_refit_done", &["model", "Glm", "refit"]),
        ("glm_cap", &["model", "Glm", "gram"]),
        // With no refit, a level waiting on both targets, and on one with
        // the other's fit started from its level (review 584, B1c).
        ("glm_cap", &["model", "Glm", "level", "0", "xy"]),
        ("glm_level", &["model", "Glm", "level", "1", "xy"]),
        // The adaptive refit between two checks (PLAN 584, M8-8): the row of
        // the check and the share of weight its rows keep since.
        ("glm_adaptive", &["model", "Glm", "refit", "0", "tried"]),
        ("glm_adaptive", &["model", "Glm", "refit", "0", "kept"]),
        ("glm_adaptive", &["model", "Glm", "refit", "0", "decay"]),
        ("glm_adaptive", &["model", "Glm", "x_square"]),
        // Past the row midway to the next check (PLAN 781): the share that
        // row keeps since, which the plateau reads beside the check's.
        (
            "glm_adaptive_midway",
            &["model", "Glm", "refit", "0", "kept_mid"],
        ),
        // The second-order term's decayed squared weights, under a Poisson
        // and a binomial fit after their refits (review 584).
        ("glm_poisson", &["model", "Glm", "w_target_d2"]),
        // The gate's dispersion under the Gamma (PLAN 693): `[S, W_S]` a
        // target.
        ("glm_standardized_gamma", &["model", "Glm", "dispersion"]),
        ("glm_binomial", &["model", "Glm", "w_target_d2"]),
        // A `hawkes` window in both of its blocks (task 498): the older's
        // forward sums, the newer's sum `B`.
        ("hawkes", &["model", "Hawkes", "q"]),
        ("hawkes_window", &["model", "Hawkes", "window", "time"]),
        ("hawkes_window", &["model", "Hawkes", "window", "fwd"]),
        ("hawkes_window", &["model", "Hawkes", "window", "new_sum"]),
        ("hawkes_window", &["model", "Hawkes", "window", "weight"]),
        // Saved on a row with no event while the newer block holds three
        // rows (HAWKES-7): the clock since the newest row, and the newer
        // rows' gaps.
        (
            "hawkes_window_quiet",
            &["model", "Hawkes", "window", "last"],
        ),
        (
            "hawkes_window_quiet",
            &["model", "Hawkes", "window", "time"],
        ),
        // A window of clock units, its rows stamped: a stamp a row, and the
        // stamp the clock was last handed.
        (
            "hawkes_clock_window",
            &["model", "Hawkes", "window", "stamp"],
        ),
        (
            "hawkes_clock_window",
            &["model", "Hawkes", "window", "track", "last"],
        ),
        // `expectile` (task 501): the one pass's sums, the refit's buffer,
        // a window of rows and one of clock units with its stamps, and the
        // clock rows of weight 0 left uncounted.
        ("expectile", &["model", "Expectile", "gram"]),
        ("expectile", &["model", "Expectile", "clock", "carry"]),
        ("expectile_refit", &["model", "Expectile", "refit"]),
        (
            "expectile_adaptive",
            &["model", "Expectile", "refit", "0", "tried"],
        ),
        (
            "expectile_adaptive",
            &["model", "Expectile", "refit", "0", "kept"],
        ),
        (
            "expectile_adaptive",
            &["model", "Expectile", "refit", "0", "decay"],
        ),
        (
            "expectile_adaptive_midway",
            &["model", "Expectile", "refit", "0", "kept_mid"],
        ),
        ("expectile_refit_done", &["model", "Expectile", "refit"]),
        ("expectile_window", &["model", "Expectile", "window", "x"]),
        ("expectile_window", &["model", "Expectile", "window", "y"]),
        (
            "expectile_clock_window",
            &["model", "Expectile", "window", "stamp"],
        ),
        (
            "expectile_clock_window",
            &["model", "Expectile", "clock", "last"],
        ),
        // `garch`'s series (task 492), a path into the list by index: its
        // start's buffer, then each process's lags once started, the
        // targeted GARCH's Huber score, a skewed t's shape, EGARCH's
        // binned residuals and FIGARCH's ring, and a start of a clock span's
        // stamp. Started on realistic series (PLAN 550): the degenerate
        // cases' starts now wait (PLAN 548), and `garch_started` holds the
        // fit such a wait withheld.
        ("garch", &["model", "Garch", "series", "1", "buffer"]),
        ("garch_started", &["model", "Garch", "series", "0", "theta"]),
        // the forecasts' horizons (task 559): several, out of order, and a
        // work cap of the spec's own
        (
            "garch_realistic",
            &["model", "Garch", "cfg", "forecast_rows"],
        ),
        (
            "garch_figarch_realistic",
            &["model", "Garch", "cfg", "max_forecast_work"],
        ),
        ("garch_realistic", &["model", "Garch", "series", "0", "h"]),
        (
            "garch_realistic",
            &["model", "Garch", "series", "0", "filter", "sens"],
        ),
        ("garch_t_realistic", &["model", "Garch", "series", "1", "h"]),
        (
            "garch_targeted_realistic",
            &["model", "Garch", "series", "0", "kappa"],
        ),
        (
            "garch_targeted_realistic",
            &["model", "Garch", "series", "0", "slope"],
        ),
        (
            "garch_skewt_realistic",
            &["model", "Garch", "series", "0", "theta"],
        ),
        (
            "garch_egarch_realistic",
            &["model", "Garch", "series", "0", "zbins"],
        ),
        (
            "garch_figarch_realistic",
            &["model", "Garch", "series", "0", "filter", "ring"],
        ),
        ("garch_span", &["model", "Garch", "series", "0", "buffer"]),
        ("garch_bound", &["model", "Garch", "series", "0", "buffer"]),
        // `dcc`'s stage (task 493): its start's buffer, then the targets,
        // `Q`, its sensitivities and the information, the decay carried to
        // the next row, given parameters, the margins, and a start of a
        // clock span's stamp.
        ("dcc", &["model", "Dcc", "stage", "buffer"]),
        ("dcc_started", &["model", "Dcc", "stage", "qbar"]),
        ("dcc_started", &["model", "Dcc", "stage", "nbar"]),
        // Schema 72, PLAN 558 part 5: `dist_fit`'s skewed t, a target's
        // started fit (its four parameters, the anchor and trusted sums of
        // its convergence check, PLAN 584-pre) and a target still
        // buffering its start, under a fitted and a fixed location (the t's place,
        // written empty before them, is held below).
        (
            "dist_fit_skewt_heavy",
            &["model", "DistFit", "skewt", "0", "fit", "theta"],
        ),
        (
            "dist_fit_skewt_heavy",
            &["model", "DistFit", "skewt", "0", "fit", "anchor"],
        ),
        (
            "dist_fit_skewt_heavy",
            &["model", "DistFit", "skewt", "0", "fit", "g_t"],
        ),
        (
            "dist_fit_skewt_heavy",
            &["model", "DistFit", "skewt", "0", "fit", "c_t"],
        ),
        (
            "dist_fit_skewt_heavy",
            &["model", "DistFit", "skewt", "0", "fit", "w_t"],
        ),
        // PLAN 584-pre: the skewed t after a re-anchor.
        (
            "dist_fit_skewt_reanchored",
            &["model", "DistFit", "skewt", "0", "fit", "anchor"],
        ),
        (
            "dist_fit_skewt_reanchored",
            &["model", "DistFit", "skewt", "0", "fit", "g_t"],
        ),
        // PLAN 584 M5-4: a target's start buffering its rows, with its last
        // try's maximum kept (the moments it read before are gone).
        (
            "dist_fit_skewt",
            &["model", "DistFit", "skewt", "1", "start", "rows"],
        ),
        (
            "dist_fit_skewt",
            &["model", "DistFit", "skewt", "1", "start", "cand"],
        ),
        (
            "dist_fit_skewt_floc",
            &["model", "DistFit", "skewt", "1", "fit", "theta"],
        ),
        // Schema 72, PLAN 558 part 5: `dist_fit`'s t, a target's started
        // fit (its parameters, the anchor and trusted sums of its
        // convergence check, PLAN 584-pre) and a target still
        // buffering its start, under a fitted and a fixed location.
        (
            "dist_fit_t",
            &["model", "DistFit", "t", "0", "fit", "theta"],
        ),
        (
            "dist_fit_t",
            &["model", "DistFit", "t", "0", "fit", "anchor"],
        ),
        ("dist_fit_t", &["model", "DistFit", "t", "0", "fit", "g_t"]),
        ("dist_fit_t", &["model", "DistFit", "t", "0", "fit", "c_t"]),
        ("dist_fit_t", &["model", "DistFit", "t", "0", "fit", "w_t"]),
        // PLAN 584-pre: the t after a re-anchor.
        (
            "dist_fit_t_reanchored",
            &["model", "DistFit", "t", "0", "fit", "anchor"],
        ),
        (
            "dist_fit_t_reanchored",
            &["model", "DistFit", "t", "0", "fit", "g_t"],
        ),
        (
            "dist_fit_t",
            &["model", "DistFit", "t", "1", "start", "rows"],
        ),
        // PLAN 584 M5-8: the Kish ratio in place of the sum of squared weights.
        ("dist_fit_t", &["model", "DistFit", "t", "0", "kappa"]),
        // PLAN 584 M5-4: a start that reached no maximum waits, its buffer
        // at the bound `max_state_bytes` gives it, and Johnson's SU's and the
        // normal inverse Gaussian's standardized moments (M5-7) beside a
        // started fit that has moved off its start on a heavy, skewed stream
        // (M5-12f), Johnson's SU's at a fixed location too.
        (
            "dist_fit_nig_buffering",
            &["model", "DistFit", "nig", "0", "start", "wait"],
        ),
        (
            "dist_fit_nig_buffering",
            &["model", "DistFit", "nig", "1", "start", "cand"],
        ),
        (
            "dist_fit_t_bound",
            &["model", "DistFit", "cfg", "max_state_bytes"],
        ),
        (
            "dist_fit_t_bound",
            &["model", "DistFit", "t", "0", "start", "rows"],
        ),
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "s3"],
        ),
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "s4"],
        ),
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "fit", "anchor"],
        ),
        (
            "dist_fit_johnsonsu_floc",
            &["model", "DistFit", "jsu", "0", "fit", "theta"],
        ),
        (
            "dist_fit_nig_heavy",
            &["model", "DistFit", "nig", "0", "fit", "g_t"],
        ),
        (
            "dist_fit_ged_heavy",
            &["model", "DistFit", "ged", "0", "fit", "anchor"],
        ),
        (
            "dist_fit_t_heavy",
            &["model", "DistFit", "t", "0", "fit", "c_t"],
        ),
        (
            "dist_fit_skewt_heavy",
            &["model", "DistFit", "skewt", "0", "fit", "g_t"],
        ),
        (
            "dist_fit_t_floc",
            &["model", "DistFit", "t", "1", "fit", "theta"],
        ),
        ("dcc_started", &["model", "Dcc", "stage", "q"]),
        ("dcc_started", &["model", "Dcc", "stage", "dq"]),
        ("dcc_started", &["model", "Dcc", "stage", "h"]),
        ("dcc_started", &["model", "Dcc", "stage", "theta"]),
        ("dcc_started", &["model", "Dcc", "stage", "lr"]),
        ("dcc_withheld", &["model", "Dcc", "stage", "buffer"]),
        ("dcc_bound", &["model", "Dcc", "stage", "buffer"]),
        ("dcc_given", &["model", "Dcc", "cfg", "params"]),
        ("dcc_margins", &["model", "Dcc", "margins", "series"]),
        ("dcc_margins", &["model", "Dcc", "stage", "buffer"]),
        ("dcc_span", &["model", "Dcc", "place"]),
        ("dcc_margins_null", &["model", "Dcc", "null_e2"]),
        ("dcc_margins_null", &["model", "Dcc", "null_w"]),
        ("dcc_margins_null", &["model", "Dcc", "stage", "buffer"]),
        // `tdigest`'s digests (PLAN 544): a buffer before the first
        // merge, then the centroids beside it, and the weights.
        ("tdigest", &["model", "TDigest", "digests", "1", "buffer"]),
        ("tdigest", &["model", "TDigest", "target_w2"]),
        (
            "tdigest_merged",
            &["model", "TDigest", "digests", "0", "centroids"],
        ),
        (
            "tdigest_merged",
            &["model", "TDigest", "digests", "0", "buffer"],
        ),
        // Its decayed form (PLAN 766): the decay and the forward scale.
        ("tdigest_decayed", &["model", "TDigest", "cfg", "decay"]),
        ("tdigest_decayed", &["model", "TDigest", "forward"]),
        // A decaying `garch` (PLAN 768): the decay; while starting the
        // forward scale; once started `V` and the mean of `z⁴`, on each
        // form a fixture freezes (EGARCH's decayed bins, the targeted Huber
        // means and a t's shape beside them).
        ("garch_decayed_warming", &["model", "Garch", "cfg", "decay"]),
        (
            "garch_decayed_warming",
            &["model", "Garch", "series", "0", "forward"],
        ),
        ("garch_decayed_started", &["model", "Garch", "cfg", "decay"]),
        (
            "garch_decayed_started",
            &["model", "Garch", "series", "0", "w2_sum"],
        ),
        (
            "garch_decayed_started",
            &["model", "Garch", "series", "0", "mean_z4"],
        ),
        (
            "garch_decayed_egarch",
            &["model", "Garch", "series", "0", "w2_sum"],
        ),
        (
            "garch_decayed_egarch",
            &["model", "Garch", "series", "0", "zbins"],
        ),
        (
            "garch_decayed_targeted",
            &["model", "Garch", "series", "0", "w2_sum"],
        ),
        (
            "garch_decayed_targeted",
            &["model", "Garch", "series", "0", "kappa"],
        ),
        (
            "garch_decayed_t",
            &["model", "Garch", "series", "0", "w2_sum"],
        ),
        (
            "garch_decayed_t",
            &["model", "Garch", "series", "0", "mean_z4"],
        ),
        (
            "garch_decayed_t",
            &["model", "Garch", "series", "1", "mean_z4"],
        ),
        // `ddsketch`'s sketches (PLAN 544, part 7): both stores, then a row
        // window's ring and counts, then a clock window's stamps and clock.
        (
            "ddsketch",
            &["model", "DdSketch", "sketches", "0", "pos", "w"],
        ),
        (
            "ddsketch",
            &["model", "DdSketch", "sketches", "1", "neg", "w"],
        ),
        ("ddsketch_rows", &["model", "DdSketch", "ring", "codes"]),
        (
            "ddsketch_rows",
            &["model", "DdSketch", "sketches", "0", "pos", "n"],
        ),
        ("ddsketch_clock", &["model", "DdSketch", "ring", "stamp"]),
        ("ddsketch_decayed", &["model", "DdSketch", "cfg", "decay"]),
        (
            "ddsketch_clock",
            &["model", "DdSketch", "cfg", "window_clock"],
        ),
        // GARCH-X (task 559, part 4): the inputs' count, their running
        // mean once started, and the start's inputs within it.
        ("garch_x_realistic", &["model", "Garch", "cfg", "n_inputs"]),
        (
            "garch_x_realistic",
            &["model", "Garch", "series", "1", "xbar"],
        ),
        ("garch_x_start", &["model", "Garch", "series", "0", "xbuf"]),
        // A refit over a span of the clock (task 538): the span in each
        // cfg, glm's clock summed from the steps, and each buffer.
        ("glm_refit_clock", &["model", "Glm", "cfg", "refit_clock"]),
        ("glm_refit_clock", &["model", "Glm", "own"]),
        ("glm_refit_clock", &["model", "Glm", "refit", "0", "rows"]),
        (
            "expectile_refit_clock",
            &["model", "Expectile", "cfg", "refit_clock"],
        ),
        (
            "expectile_refit_clock",
            &["model", "Expectile", "refit", "0", "rows"],
        ),
        // Task 538, part 2: kmeans' warm-up over a span and its cadences.
        ("kmeans_spans_warming", &["model", "KMeans", "place"]),
        ("kmeans_spans_warming", &["model", "KMeans", "buf"]),
        ("kmeans_spans", &["model", "KMeans", "cfg", "warm_clock"]),
        ("kmeans_spans", &["model", "KMeans", "cfg", "update_every"]),
        (
            "kmeans_spans",
            &["model", "KMeans", "cfg", "split_merge_every"],
        ),
        ("kmeans_spans", &["model", "KMeans", "since_update"]),
        ("kmeans_spans", &["model", "KMeans", "since_split"]),
        ("hmm_warm_span", &["model", "Hmm", "cfg", "warm_clock"]),
        ("hmm_warm_span", &["model", "Hmm", "place"]),
        ("hmm_warm_span", &["model", "Hmm", "buffer"]),
        ("bocpd_warm_span", &["model", "Bocpd", "cfg", "warm_clock"]),
        ("bocpd_warm_span", &["model", "Bocpd", "place"]),
        ("bocpd_warm_span", &["model", "Bocpd", "warm"]),
        (
            "corrchange_permute_every",
            &["model", "CorrChange", "cfg", "permute_every"],
        ),
        (
            "corrchange_permute_every",
            &["model", "CorrChange", "since_draw"],
        ),
        // Task 553: each kind's span on the clock.
        (
            "corrchange_monitor_clock",
            &["model", "CorrChange", "cfg", "span_clock"],
        ),
        (
            "corrchange_monitor_clock",
            &["model", "CorrChange", "cfg", "max_state_bytes"],
        ),
        (
            "corrchange_monitor_clock",
            &["model", "CorrChange", "clock"],
        ),
        (
            "corrchange_monitor_clock",
            &["model", "CorrChange", "first"],
        ),
        (
            "corrchange_sequential_clock",
            &["model", "CorrChange", "cfg", "monitor_clock"],
        ),
        (
            "corrchange_sequential_clock_monitoring",
            &["model", "CorrChange", "monitoring", "history"],
        ),
        (
            "corrchange_sequential_clock_monitoring",
            &["model", "CorrChange", "monitoring", "horizon"],
        ),
        (
            "corrchange_sequential",
            &["model", "CorrChange", "monitoring", "lrv0"],
        ),
        ("corrchange_window_clock", &["model", "CorrChange", "keys"]),
        (
            "corrchange_window_clock",
            &["model", "CorrChange", "perm_counts"],
        ),
        (
            "huber_refit_span",
            &["model", "Robust", "cfg", "refit_clock"],
        ),
        ("huber_refit_span", &["model", "Robust", "place"]),
        (
            "huber_refit_span",
            &["model", "Robust", "refit", "0", "rows"],
        ),
        (
            "quantile_refit_span",
            &["model", "Robust", "refit", "0", "rows"],
        ),
        (
            "sgd_huber_refit_span",
            &["model", "Sgd", "cfg", "refit_clock"],
        ),
        ("sgd_huber_refit_span", &["model", "Sgd", "place"]),
        (
            "sgd_huber_refit_span",
            &["model", "Sgd", "refit", "0", "rows"],
        ),
        // Task 538: the span's cap, settable (537's rule).
        (
            "glm_refit_clock",
            &["model", "Glm", "cfg", "max_state_bytes"],
        ),
        (
            "huber_refit_span",
            &["model", "Robust", "cfg", "max_state_bytes"],
        ),
        (
            "sgd_huber_refit_span",
            &["model", "Sgd", "cfg", "max_state_bytes"],
        ),
        // `ar`'s slots (PLAN 584 M12-18): the spacing and the carried place.
        ("ar_spacing", &["model", "Ar", "cfg", "spacing"]),
        ("ar_spacing", &["model", "Ar", "pos"]),
        // `ar` (task 486): each target's ring of lags, full and filling,
        // and its fit, solved and not yet.
        ("ar", &["model", "Ar", "rings", "1"]),
        ("ar", &["model", "Ar", "fits", "1", "beta"]),
        ("ar", &["model", "Ar", "cfg", "lags"]),
        ("ar_select", &["model", "Ar", "chosen", "1"]),
        ("ar_select", &["model", "Ar", "chosen", "0"]),
        ("ar_window", &["model", "Ar", "fits", "0", "win"]),
        // `spectral` (task 491): each target's transform and its weights'.
        ("spectral", &["model", "Spectral", "sums", "1", "x"]),
        ("spectral", &["model", "Spectral", "sums", "0", "u"]),
        // Under Lomb-Scargle, the weights' transform at twice each
        // frequency.
        ("spectral_ls", &["model", "Spectral", "sums", "1", "v"]),
        // Under a window, its blocks and the closed blocks' total.
        ("spectral_window", &["model", "Spectral", "win", "blocks"]),
        ("spectral_window", &["model", "Spectral", "win", "total"]),
        ("ar_filling", &["model", "Ar", "rings", "0"]),
        ("ar_filling", &["model", "Ar", "fits", "0", "acc"]),
        // `vector_ar`: its ring, full and filling, its fit, and what the
        // last solve read: each test's statistic, the variances, and the
        // chosen coefficients under `select`.
        ("vector_ar", &["model", "VectorAr", "ring"]),
        ("vector_ar", &["model", "VectorAr", "fit", "beta"]),
        ("vector_ar", &["model", "VectorAr", "last", "wald"]),
        ("vector_ar", &["model", "VectorAr", "last", "coef_var"]),
        ("vector_ar", &["model", "VectorAr", "cfg", "causality"]),
        ("vector_ar_select", &["model", "VectorAr", "last", "chosen"]),
        ("vector_ar_window", &["model", "VectorAr", "fit", "win"]),
        ("vector_ar_filling", &["model", "VectorAr", "ring"]),
        // `audit` HLL++ and sliding-window HLL++ (PLAN 509): plain registers,
        // sliding row-window Pareto entries, and sliding clock-window entries
        // and place.
        ("audit_hll", &["model", "Audit", "cfg", "distinct"]),
        (
            "audit_hll",
            &["model", "Audit", "hll", "sketches", "Plain", "0"],
        ),
        ("audit_hll_rows", &["model", "Audit", "cfg", "distinct"]),
        (
            "audit_hll_rows",
            &[
                "model",
                "Audit",
                "hll",
                "sketches",
                "SlidingRows",
                "cols",
                "0",
                "entries",
            ],
        ),
        // Review 584 M17-11 (4): a temporal stamp in a clock window, the
        // row clock's, a set cap, and a window saved past its cap.
        (
            "audit_hll_ns",
            &[
                "model",
                "Audit",
                "hll",
                "sketches",
                "SlidingClock",
                "last_stamp",
                "Ns",
            ],
        ),
        (
            "audit_hll_ns",
            &["model", "Audit", "cfg", "distinct", "max_state_bytes"],
        ),
        (
            "audit_hll_on_rows",
            &[
                "model",
                "Audit",
                "hll",
                "sketches",
                "SlidingClock",
                "last_stamp",
                "Int",
            ],
        ),
        ("audit_hll_over", &["model", "Audit", "hll", "over"]),
        ("audit_hll_clock", &["model", "Audit", "cfg", "distinct"]),
        (
            "audit_hll_clock",
            &[
                "model",
                "Audit",
                "hll",
                "sketches",
                "SlidingClock",
                "cols",
                "0",
                "entries",
            ],
        ),
        // `dependence`: decayed MI tables & scale, warm-up hold, row-windowed
        // value ring & held ranks, and clock-windowed stamps & cadence.
        (
            "dependence_mi_decayed",
            &["model", "Dependence", "mi_tables", "weights"],
        ),
        // Each target's squared weights, Miller-Madow's Kish size (584 B2, M14-8).
        (
            "dependence_mi_decayed",
            &["model", "Dependence", "target_w2"],
        ),
        (
            "dependence_mi_decayed",
            &["model", "Dependence", "mi_tables", "x_edges"],
        ),
        (
            "dependence_mi_decayed",
            &["model", "Dependence", "mi_tables", "scale"],
        ),
        (
            "dependence_warming",
            &["model", "Dependence", "mi_hold", "xs"],
        ),
        // A margin pending beside the tables (PLAN 584 M14-3).
        (
            "dependence_pending",
            &["model", "Dependence", "mi_hold", "xs"],
        ),
        (
            "dependence_pending",
            &["model", "Dependence", "mi_tables", "weights"],
        ),
        (
            "dependence_window_rows",
            &["model", "Dependence", "val_ring", "xs"],
        ),
        (
            "dependence_window_rows",
            &["model", "Dependence", "held_spearman"],
        ),
        (
            "dependence_window_rows",
            &["model", "Dependence", "held_xi"],
        ),
        // The shares the edges were learned at, under a window that learns
        // them again on a margin's drift (PLAN 584).
        (
            "dependence_window_rows",
            &["model", "Dependence", "mi_tables", "at_learn"],
        ),
        (
            "dependence_window_clock",
            &["model", "Dependence", "val_ring", "stamps"],
        ),
        (
            "dependence_window_clock",
            &["model", "Dependence", "rank_since"],
        ),
        // `hoeffding_tree_classifier` & `hoeffding_tree_regressor` (task 503):
        // branches, leaves, active observers, and capped-leaf deactivation.
        (
            "hoeffding_tree_classifier",
            &["model", "HoeffdingTreeClassifier", "branches"],
        ),
        (
            "hoeffding_tree_classifier",
            &["model", "HoeffdingTreeClassifier", "leaves"],
        ),
        (
            "hoeffding_tree_classifier_capped",
            &["model", "HoeffdingTreeClassifier", "branches"],
        ),
        (
            "hoeffding_tree_regressor",
            &["model", "HoeffdingTreeRegressor", "trees", "0", "branches"],
        ),
        (
            "hoeffding_tree_regressor",
            &["model", "HoeffdingTreeRegressor", "trees", "1", "branches"],
        ),
        (
            "hoeffding_tree_regressor_capped",
            &["model", "HoeffdingTreeRegressor", "trees", "0", "branches"],
        ),
        // `amf_classifier` & `amf_regressor` (task 617): nodes past the
        // root, their class counts and boxes, CTW weights moved, node caps,
        // and each target's running scales: the target's spread and the
        // forest's out-of-sample squared error.
        (
            "amf_classifier",
            &[
                "model",
                "AmfClassifier",
                "trees",
                "0",
                "nodes",
                "1",
                "counts",
            ],
        ),
        (
            "amf_classifier",
            &[
                "model",
                "AmfClassifier",
                "trees",
                "0",
                "nodes",
                "0",
                "log_weight",
            ],
        ),
        (
            "amf_classifier_plain",
            &["model", "AmfClassifier", "cfg", "max_nodes"],
        ),
        (
            "amf_regressor",
            &["model", "AmfRegressor", "targets", "0", "r_ss"],
        ),
        (
            "amf_regressor",
            &["model", "AmfRegressor", "targets", "1", "r_ss"],
        ),
        (
            "amf_regressor",
            &[
                "model",
                "AmfRegressor",
                "targets",
                "0",
                "trees",
                "0",
                "nodes",
                "1",
                "box_max",
            ],
        ),
        (
            "amf_regressor",
            &[
                "model",
                "AmfRegressor",
                "targets",
                "1",
                "trees",
                "2",
                "nodes",
                "0",
                "log_weight",
            ],
        ),
        (
            "amf_regressor_target",
            &["model", "AmfRegressor", "targets", "0", "y_ss"],
        ),
        (
            "amf_regressor_absolute",
            &["model", "AmfRegressor", "cfg", "max_nodes"],
        ),
        // `bandit`: per-arm decayed data information and right-hand side, and
        // schema-74 scale-free pooled context/reward/noise state.
        ("bandit", &["model", "Bandit", "arms", "0", "d_info"]),
        ("bandit", &["model", "Bandit", "arms", "0", "d_rhs"]),
        ("bandit_lints", &["model", "Bandit", "arms", "1", "d_rhs"]),
        (
            "bandit_eps_greedy",
            &["model", "Bandit", "arms", "2", "d_info"],
        ),
        (
            "bandit_scale_free",
            &["model", "Bandit", "equi", "ctx", "c"],
        ),
        (
            "bandit_scale_free",
            &["model", "Bandit", "equi", "reward_mean"],
        ),
        ("bandit_scale_free", &["model", "Bandit", "equi", "arm_syy"]),
        ("bandit_scale_free", &["model", "Bandit", "equi", "arm_w"]),
        (
            "krls_auto_warming",
            &[
                "model", "Krls", "scale", "Warming", "features", "0", "blocks",
            ],
        ),
        (
            "krls_auto_warming",
            &[
                "model", "Krls", "scale", "Warming", "features", "0", "diffs",
            ],
        ),
        (
            "krls_auto_frozen",
            &["model", "Krls", "scale", "Frozen", "inv_sd"],
        ),
        (
            "krls_auto_frozen",
            &["model", "Krls", "scale", "Frozen", "center"],
        ),
        (
            "krls_auto_frozen",
            &["model", "Krls", "scale", "Frozen", "drift_var"],
        ),
        // `half_space_trees`: latest and reference tumbling mass arrays.
        ("half_space_trees", &["model", "HalfSpaceTrees", "l"]),
        ("half_space_trees", &["model", "HalfSpaceTrees", "r"]),
        (
            "half_space_trees_warming",
            &["model", "HalfSpaceTrees", "l"],
        ),
        // The swap period on the clock: its place and the start stamp, the
        // form a layout that writes only when set must freeze non-empty.
        (
            "half_space_trees_clock",
            &["model", "HalfSpaceTrees", "clock", "place", "last"],
        ),
        (
            "half_space_trees_clock",
            &["model", "HalfSpaceTrees", "clock", "start"],
        ),
        (
            "half_space_trees_clock",
            &["model", "HalfSpaceTrees", "cfg", "window_clock"],
        ),
        // Learned limits (schema 74, TREE-08/RUN-09): resolved `learned_limits`
        // after window 1, and `warm_buf` + `explicit_oob` during window 1.
        (
            "half_space_trees_learned",
            &["model", "HalfSpaceTrees", "learned_limits"],
        ),
        (
            "half_space_trees_learned",
            &["model", "HalfSpaceTrees", "r"],
        ),
        (
            "half_space_trees_learned_warming",
            &["model", "HalfSpaceTrees", "learned_limits"],
        ),
        (
            "half_space_trees_learned_warming",
            &["model", "HalfSpaceTrees", "warm_buf"],
        ),
        (
            "half_space_trees_learned_warming",
            &["model", "HalfSpaceTrees", "explicit_oob"],
        ),
        // `random_cut_forest`: trees, bounding boxes, ring, FIFO, and shingle lag ring.
        ("random_cut_forest", &["model", "RandomCutForest", "ring"]),
        (
            "random_cut_forest",
            &["model", "RandomCutForest", "trees", "0", "boxes"],
        ),
        (
            "random_cut_forest",
            &["model", "RandomCutForest", "trees", "0", "free_nodes"],
        ),
        (
            "random_cut_forest_shingle",
            &["model", "RandomCutForest", "shingle"],
        ),
        // `sarima` (task 487): each target's ring and its flags, the
        // filter's mean and covariance, the regressors' rings; filling,
        // the ring alone.
        ("sarima", &["model", "Sarima", "series", "1", "ys"]),
        ("sarima", &["model", "Sarima", "series", "0", "a"]),
        ("sarima", &["model", "Sarima", "series", "0", "p"]),
        ("sarima", &["model", "Sarima", "xs", "1"]),
        ("sarima", &["model", "Sarima", "cfg", "params", "1", "exog"]),
        ("sarima_filling", &["model", "Sarima", "series", "0", "ys"]),
        ("sarima_filling", &["model", "Sarima", "xs", "0"]),
        // Estimated (task 487, part 3): a run's parameters, `R`, its rings
        // and its regressors' filtered ring; a buffer's slots and their
        // regressors before the start (in both fixtures; `sarima_estimated`
        // holds a run and a buffer side by side).
        (
            "sarima_estimated",
            &["model", "Sarima", "est", "0", "run", "x"],
        ),
        (
            "sarima_estimated",
            &["model", "Sarima", "est", "0", "run", "rm"],
        ),
        // Constrained undecayed run in parameter coordinates (PLAN 786).
        (
            "sarima_estimated_constrained",
            &["model", "Sarima", "est", "0", "run", "x"],
        ),
        (
            "sarima_estimated_constrained",
            &["model", "Sarima", "est", "0", "run", "rm"],
        ),
        (
            "sarima_estimated",
            &["model", "Sarima", "est", "0", "run", "rings", "z"],
        ),
        (
            "sarima_estimated",
            &["model", "Sarima", "est", "0", "run", "rings", "xf", "1"],
        ),
        (
            "sarima_buffering",
            &["model", "Sarima", "est", "1", "buf", "w"],
        ),
        (
            "sarima_buffering",
            &["model", "Sarima", "est", "1", "buf", "xw"],
        ),
        // Decayed (PLAN 767): the decay, each buffering target's forward
        // scale, and a started run's decayed `V`, `V2` and its regressors'
        // decayed means and mean squares (the running gate's).
        (
            "sarima_decayed_buffering",
            &["model", "Sarima", "cfg", "decay"],
        ),
        (
            "sarima_decayed_buffering",
            &["model", "Sarima", "est", "0", "forward"],
        ),
        (
            "sarima_decayed_buffering",
            &["model", "Sarima", "est", "1", "forward"],
        ),
        (
            "sarima_decayed_started",
            &["model", "Sarima", "cfg", "decay"],
        ),
        (
            "sarima_decayed_started",
            &["model", "Sarima", "est", "0", "run", "v"],
        ),
        (
            "sarima_decayed_started",
            &["model", "Sarima", "est", "0", "run", "v2"],
        ),
        (
            "sarima_decayed_started",
            &["model", "Sarima", "est", "1", "run", "xm"],
        ),
        // `gmm` (task 506): its started components, and before the start
        // its buffer and the last try's fits with `K` and `K − 1`
        // components (584).
        ("gmm", &["model", "Gmm", "comps", "Full", "0", "w_sum"]),
        (
            "gmm_spherical",
            &["model", "Gmm", "comps", "Spherical", "0", "w_sum"],
        ),
        // A quantile fit's squared weights, decayed squared weights, and signed
        // IQR sketch (PLAN 651, PLAN 821).
        ("quantile", &["model", "Robust", "wsq"]),
        ("quantile", &["model", "Robust", "vsq"]),
        ("quantile_uneven", &["model", "Robust", "wsq"]),
        ("quantile_mad", &["model", "Robust", "iqr"]),
        ("quantile_refit_done", &["model", "Robust", "iqr"]),
        // The store a quantile's level is read from (PLAN 889): one a target,
        // where the fit has moved on it and its rows' size, and the features'
        // means where the fit's scales keep none.
        ("quantile_mad", &["model", "Robust", "level"]),
        ("quantile_refit_done", &["model", "Robust", "level"]),
        (
            "quantile_refit_done",
            &["model", "Robust", "level", "0", "moved"],
        ),
        (
            "quantile_refit_done",
            &["model", "Robust", "level", "0", "per_row"],
        ),
        // The bet against the level it serves, and the rows a state from before
        // schema 76 has no residuals of (`a_bet_in_progress_and_the_rows_never_read_are_frozen` holds the values).
        (
            "quantile_raw",
            &["model", "Robust", "level", "0", "bets", "two", "wealth"],
        ),
        (
            "quantile_raw",
            &["model", "Robust", "level", "0", "bets", "two", "under"],
        ),
        (
            "quantile_raw",
            &["model", "Robust", "level", "0", "bets", "two", "rows"],
        ),
        (
            "quantile_raw",
            &["model", "Robust", "level", "0", "bets", "two", "held"],
        ),
        (
            "quantile_older",
            &["model", "Robust", "level", "0", "unread"],
        ),
        (
            "quantile_older",
            &["model", "Robust", "level", "0", "stood"],
        ),
        ("quantile_raw", &["model", "Robust", "level", "0", "centre"]),
        ("quantile_raw", &["model", "Robust", "level", "1", "centre"]),
        // `expectile`'s features' moments at the rows' raw weights under a
        // ridge (PLAN 678): each feature's mean and spread beside an
        // intercept, its mean square without one; at weights 0 to 2.5.
        ("expectile", &["model", "Expectile", "raw_moments", "0"]),
        (
            "expectile_refit_done",
            &["model", "Expectile", "raw_moments", "1"],
        ),
        (
            "expectile_ridge_no_intercept",
            &["model", "Expectile", "raw_moments", "0"],
        ),
        // `pca`'s fourth moments at a power of two (PLAN 680), after a
        // value at the input bound.
        ("pca_far", &["model", "StreamPca", "fourth_scale"]),
        // Ledoit and Wolf's fourth moments at a power of two (PLAN 646),
        // after a value at the input bound.
        (
            "ew_cov_lw_far",
            &["model", "EwCovModel", "shrink", "fourth", "s"],
        ),
        // `tied`'s pooled covariance (PLAN 641), where 72 kept a total,
        // of one component and of two.
        (
            "gmm_tied",
            &["model", "Gmm", "comps", "Tied", "pooled", "0"],
        ),
        (
            "gmm_tied",
            &["model", "Gmm", "comps", "Tied", "comps", "0", "w_sum"],
        ),
        (
            "gmm_tied_pair",
            &["model", "Gmm", "comps", "Tied", "pooled", "5"],
        ),
        (
            "gmm_tied_pair",
            &["model", "Gmm", "comps", "Tied", "comps", "1", "w_sum"],
        ),
        // Review 584 M19-14: `Comps::Diag`, a krls decay pending on a null
        // row, and the krls state's own fields.
        ("gmm_diag", &["model", "Gmm", "comps", "Diag", "0"]),
        ("gmm_full_buffer", &["model", "Gmm", "since_try"]),
        (
            "krls_decayed_waiting",
            &["model", "Krls", "mode", "Ald", "pending_decay"],
        ),
        ("krls", &["model", "Krls", "mode", "Ald", "atoms"]),
        ("krls", &["model", "Krls", "mode", "Ald", "l_d"]),
        ("krls", &["model", "Krls", "w_target"]),
        ("gmm_buffer", &["model", "Gmm", "buf_w"]),
        ("gmm_buffer", &["model", "Gmm", "last_fit"]),
        ("gmm_buffer", &["model", "Gmm", "last_fewer"]),
        // PLAN 558 part 5, PLAN 584 M5-4: the GED fit: a started target's
        // anchor, trusted sums and fit on a heavy stream; on a short linear
        // one, both targets' starts still buffering, the Kish ratio beside.
        ("dist_fit_ged", &["model", "DistFit", "ged", "0", "kappa"]),
        (
            "dist_fit_ged",
            &["model", "DistFit", "ged", "1", "start", "rows"],
        ),
        (
            "dist_fit_ged_heavy",
            &["model", "DistFit", "ged", "0", "fit", "theta"],
        ),
        (
            "dist_fit_ged_heavy",
            &["model", "DistFit", "ged", "0", "fit", "g_t"],
        ),
        (
            "dist_fit_ged_heavy",
            &["model", "DistFit", "ged", "0", "fit", "c_t"],
        ),
        (
            "dist_fit_ged_heavy",
            &["model", "DistFit", "ged", "0", "fit", "w_t"],
        ),
        // PLAN 558: the GED fit after a re-anchor: the anchor and trusted sums.
        (
            "dist_fit_ged_reanchored",
            &["model", "DistFit", "ged", "0", "fit", "anchor"],
        ),
        // PLAN 558, PLAN 584 M5-1: Johnson's SU in its stepped coordinates:
        // a started target's fit, its information, anchor and trusted sums;
        // on the short linear stream, a target's start buffering.
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "fit", "theta"],
        ),
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "fit", "info"],
        ),
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "fit", "g_t"],
        ),
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "fit", "c_t"],
        ),
        (
            "dist_fit_johnsonsu_heavy",
            &["model", "DistFit", "jsu", "0", "fit", "w_t"],
        ),
        (
            "dist_fit_johnsonsu",
            &["model", "DistFit", "jsu", "1", "start", "rows"],
        ),
        (
            "dist_fit_johnsonsu",
            &["model", "DistFit", "jsu", "1", "s4"],
        ),
        // PLAN 558: the normal inverse Gaussian, as Johnson's SU.
        (
            "dist_fit_nig_heavy",
            &["model", "DistFit", "nig", "0", "fit", "theta"],
        ),
        (
            "dist_fit_nig_heavy",
            &["model", "DistFit", "nig", "0", "fit", "info"],
        ),
        (
            "dist_fit_nig_heavy",
            &["model", "DistFit", "nig", "0", "fit", "anchor"],
        ),
        (
            "dist_fit_nig_heavy",
            &["model", "DistFit", "nig", "0", "fit", "c_t"],
        ),
        (
            "dist_fit_nig_heavy",
            &["model", "DistFit", "nig", "0", "fit", "w_t"],
        ),
        ("dist_fit_nig", &["model", "DistFit", "nig", "1", "s4"]),
        (
            "dist_fit_nig_floc",
            &["model", "DistFit", "nig", "0", "start", "wait"],
        ),
        // PLAN 610: positive families (`lognormal`, `gamma`, `weibull`) and
        // lattice `resolution` (`gamma_log`, `fit2` started and buffering,
        // `cfg.resolution`).
        ("dist_fit_lognormal", &["model", "DistFit", "fit", "0", "m"]),
        (
            "dist_fit_gamma",
            &["model", "DistFit", "gamma_log", "0", "m"],
        ),
        (
            "dist_fit_gamma",
            &["model", "DistFit", "gamma_log", "1", "c"],
        ),
        (
            "dist_fit_weibull",
            &["model", "DistFit", "fit2", "0", "fit", "theta"],
        ),
        (
            "dist_fit_weibull",
            &["model", "DistFit", "fit2", "0", "fit", "info"],
        ),
        (
            "dist_fit_weibull",
            &["model", "DistFit", "fit2", "0", "fit", "c_t"],
        ),
        (
            "dist_fit_weibull",
            &["model", "DistFit", "fit2", "0", "fit", "w_t"],
        ),
        (
            "dist_fit_weibull_buffering",
            &["model", "DistFit", "fit2", "0", "start", "rows"],
        ),
        (
            "dist_fit_resolution",
            &["model", "DistFit", "cfg", "resolution"],
        ),
        (
            "dist_fit_resolution",
            &["model", "DistFit", "fit2", "0", "fit", "theta"],
        ),
        (
            "dist_fit_gamma_resolution",
            &["model", "DistFit", "cfg", "resolution"],
        ),
        (
            "dist_fit_gamma_resolution",
            &["model", "DistFit", "fit2", "0", "fit", "theta"],
        ),
        // PLAN 690: Student's t under lattice `resolution` caches `I_h(theta)`
        // in `TState::info` (absent on continuous `t`).
        (
            "dist_fit_t_resolution",
            &["model", "DistFit", "cfg", "resolution"],
        ),
        (
            "dist_fit_t_resolution",
            &["model", "DistFit", "t", "0", "fit", "info"],
        ),
        (
            "dist_fit_t_resolution",
            &["model", "DistFit", "t", "1", "fit", "info"],
        ),
    ];
    // Continuous `t` omits the optional lattice `info` cache (PLAN 690).
    {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == "dist_fit_t")
            .expect("dist_fit_t");
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        assert!(
            at(&v, &["model", "DistFit", "t", "0", "fit", "info"]).is_none(),
            "dist_fit_t: continuous t must omit TState::info"
        );
    }
    // Capped Hoeffding tree fixtures hold at least one cap-deactivated leaf.
    {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == "hoeffding_tree_classifier_capped")
            .expect("hoeffding_tree_classifier_capped");
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let leaves = at(&v, &["model", "HoeffdingTreeClassifier", "leaves"])
            .and_then(rmpv::Value::as_array)
            .expect("classifier leaves");
        assert!(
            leaves
                .iter()
                .any(|l| at(l, &["capped"]).and_then(rmpv::Value::as_bool) == Some(true)),
            "hoeffding_tree_classifier_capped: expected at least one capped leaf"
        );
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == "hoeffding_tree_regressor_capped")
            .expect("hoeffding_tree_regressor_capped");
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let leaves = at(
            &v,
            &["model", "HoeffdingTreeRegressor", "trees", "0", "leaves"],
        )
        .and_then(rmpv::Value::as_array)
        .expect("regressor leaves");
        assert!(
            leaves
                .iter()
                .any(|l| at(l, &["capped"]).and_then(rmpv::Value::as_bool) == Some(true)),
            "hoeffding_tree_regressor_capped: expected at least one capped leaf"
        );
    }
    // The trees' squared-weight sums (PLAN 606): a classifier leaf with
    // observers writes one per class, a regressor slot its own, and in these
    // weighted cases (2.5, 1, 0.5) some differ from the weight beside them,
    // the form a stream of unit weights never takes. A leaf without
    // observers writes none (the capped case's deactivated leaves).
    {
        let model = |name: &str| {
            let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
            rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
        };
        let num = |v: &rmpv::Value, p: &[&str]| at(v, p).and_then(rmpv::Value::as_f64);
        for name in [
            "hoeffding_tree_classifier",
            "hoeffding_tree_classifier_capped",
        ] {
            let v = model(name);
            let leaves = at(&v, &["model", "HoeffdingTreeClassifier", "leaves"])
                .and_then(rmpv::Value::as_array)
                .expect("classifier leaves");
            let (mut kept, mut moved, mut bare) = (0, false, 0);
            for l in leaves {
                match at(l, &["w2"]).and_then(rmpv::Value::as_array) {
                    Some(w2) => {
                        assert!(!at(l, &["obs"]).unwrap().is_nil(), "{name}: w2 without obs");
                        kept += 1;
                        for (c, w) in w2.iter().enumerate() {
                            let n = num(l, &["obs", &c.to_string(), "n"]).unwrap();
                            moved |= w.as_f64().unwrap() != n;
                        }
                    }
                    None => {
                        assert!(at(l, &["obs"]).unwrap().is_nil(), "{name}: obs without w2");
                        bare += 1;
                    }
                }
            }
            assert!(kept > 0 && moved, "{name}: a leaf's w2, other than its W");
            if name.ends_with("_capped") {
                assert!(bare > 0, "{name}: a leaf without observers writes no w2");
            }
        }
        let v = model("hoeffding_tree_regressor");
        let leaves = at(
            &v,
            &["model", "HoeffdingTreeRegressor", "trees", "0", "leaves"],
        )
        .and_then(rmpv::Value::as_array)
        .expect("regressor leaves");
        let mut moved = false;
        let mut leaf_stats_w2_moved = false;
        for l in leaves {
            let (sw2, sn) = (
                num(l, &["stats_w2"]).unwrap(),
                num(l, &["stats", "n"]).unwrap(),
            );
            leaf_stats_w2_moved |= sw2 != sn;
            for ob in at(l, &["obs"])
                .and_then(rmpv::Value::as_array)
                .into_iter()
                .flatten()
            {
                for sl in at(ob, &["slots"]).and_then(rmpv::Value::as_array).unwrap() {
                    let (w2, n) = (num(sl, &["w2"]).unwrap(), num(sl, &["y_var", "n"]).unwrap());
                    moved |= w2 != n;
                }
            }
        }
        assert!(
            moved,
            "hoeffding_tree_regressor: a slot's w2, other than its W"
        );
        assert!(
            leaf_stats_w2_moved,
            "hoeffding_tree_regressor: a leaf's stats_w2, other than its W"
        );
        // Linear/perceptron leaf residual squared-weight sum (`resid_w2`, PLAN 695).
        for name in [
            "hoeffding_tree_regressor_linear",
            "hoeffding_tree_regressor_perceptron",
        ] {
            let v = model(name);
            let lms = at(
                &v,
                &[
                    "model",
                    "HoeffdingTreeRegressor",
                    "trees",
                    "0",
                    "leaf_models",
                ],
            )
            .and_then(rmpv::Value::as_array)
            .expect("leaf_models");
            let mut resid_w2_moved = false;
            for lm in lms {
                let rw2 = num(lm, &["resid_w2"]).unwrap();
                let rn = num(lm, &["resid_stats", "n"]).unwrap();
                resid_w2_moved |= rw2 != rn;
            }
            assert!(
                resid_w2_moved,
                "{name}: a leaf model's resid_w2, other than its W"
            );
        }
        // Locally scaled normalized conformal state (`leaf_conformal`, PLAN 696).
        let lc = model("hoeffding_tree_regressor_local_conformal");
        assert_eq!(
            at(
                &lc,
                &[
                    "model",
                    "HoeffdingTreeRegressor",
                    "cfg",
                    "leaf_interval_kind"
                ]
            )
            .and_then(rmpv::Value::as_str),
            Some("conformal")
        );
        assert!(
            held(
                at(
                    &lc,
                    &[
                        "model",
                        "HoeffdingTreeRegressor",
                        "trees",
                        "0",
                        "leaf_conformal",
                        "entries",
                    ]
                )
                .expect("leaf_conformal.entries")
            ) > 0
        );
    }
    // The adaptive leaf's lean sums and the hurdle's nonzero statistics
    // (PLAN 608 and its follow-up): a classifier under the pre-prune writes
    // the sums, not the
    // correct weights; the sparse case's leaves hold mixed features and
    // their statistics, a class with none among them (all its values zero),
    // and both kinds of nonzero values (the indicator's one constant, and a
    // spread).
    {
        let model = |name: &str| {
            let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
            rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
        };
        for name in [
            "hoeffding_tree_classifier",
            "hoeffding_tree_classifier_sparse",
        ] {
            let v = model(name);
            let cfg = at(&v, &["model", "HoeffdingTreeClassifier", "cfg"]).expect("classifier cfg");
            assert_eq!(
                at(cfg, &["split_test"]).and_then(rmpv::Value::as_str),
                Some("class_means"),
                "{name}: default split_test frozen"
            );
            assert!(
                at(cfg, &["nb_prior"]).is_none(),
                "{name}: default nb_prior omitted"
            );
            assert!(
                at(cfg, &["nb_prior_odds"]).is_none(),
                "{name}: default nb_prior_odds omitted"
            );
            let leaves = at(&v, &["model", "HoeffdingTreeClassifier", "leaves"])
                .and_then(rmpv::Value::as_array)
                .expect("classifier leaves");
            assert!(
                leaves
                    .iter()
                    .any(|l| at(l, &["mix_cov"]).is_some() && at(l, &["mix_var"]).is_some()),
                "{name}: a leaf's lean sums"
            );
            assert!(
                leaves
                    .iter()
                    .all(|l| at(l, &["mc_correct"]).is_none() && at(l, &["nb_correct"]).is_none()),
                "{name}: no correct weights under the pre-prune"
            );
        }
        // Drift adaptation by capped alternate subtrees (PLAN 735): the
        // settings, every node's watch (branches and leaves), alternates
        // live on a branch and on a leaf with their races, one race all
        // zero (the form a swap below leaves), a fall side's prefix apart
        // from the rise's, and the counters; none of them in a plain
        // tree's file.
        {
            let v = model("hoeffding_tree_classifier_alternates");
            let m = at(&v, &["model", "HoeffdingTreeClassifier"]).expect("alternates model");
            let alt = at(m, &["cfg", "alternates"]).expect("cfg.alternates");
            assert_eq!(at(alt, &["share"]).and_then(rmpv::Value::as_f64), Some(0.4));
            let list = |key: &str| {
                at(m, &[key])
                    .and_then(rmpv::Value::as_array)
                    .unwrap_or_else(|| panic!("{key}"))
                    .clone()
            };
            let (watches, leaf_watches) = (list("watches"), list("leaf_watches"));
            assert_eq!(watches.len(), list("branches").len());
            assert_eq!(leaf_watches.len(), list("leaves").len());
            let f = |w: &rmpv::Value, path: &[&str]| at(w, path).and_then(rmpv::Value::as_f64);
            let racing = |w: &rmpv::Value| f(w, &["alt", "race", "w"]).is_some_and(|x| x > 0.0);
            assert!(watches.iter().any(racing), "a branch's alternate racing");
            assert!(leaf_watches.iter().any(racing), "a leaf's alternate racing");
            assert!(
                leaf_watches
                    .iter()
                    .any(|w| f(w, &["alt", "race", "looks"]) == Some(0.0)),
                "a live alternate whose race is all zero"
            );
            assert!(
                watches.iter().chain(&leaf_watches).any(|w| {
                    let (a, p, q) = (
                        f(w, &["rise", "a", "w"]).unwrap_or(0.0),
                        f(w, &["rise", "p", "w"]).unwrap_or(0.0),
                        f(w, &["rise", "q", "w"]).unwrap_or(0.0),
                    );
                    q > 0.0 && q < a && q != p && p < a
                }),
                "a watch whose rise and fall prefixes both stand apart"
            );
            for (key, least) in [("grown", 1), ("swapped", 1), ("pruned", 0)] {
                assert!(
                    at(m, &["drift_counts", key])
                        .and_then(rmpv::Value::as_u64)
                        .is_some_and(|n| n >= least),
                    "drift_counts.{key}"
                );
            }
            for name in [
                "hoeffding_tree_classifier",
                "hoeffding_tree_classifier_sparse",
            ] {
                let p = model(name);
                let m = at(&p, &["model", "HoeffdingTreeClassifier"]).expect(name);
                for key in ["watches", "leaf_watches", "drift_counts"] {
                    assert!(at(m, &[key]).is_none(), "{name}: {key} omitted");
                }
                assert!(at(m, &["cfg", "alternates"]).is_none(), "{name}");
                assert!(at(m, &["cfg", "emit_n_replaced"]).is_none(), "{name}");
            }
        }
        // Drift adaptation by capped alternate subtrees on the regression tree
        // (PLAN 784): settings (including emit_n_replaced), per-target watches
        // and counters, and live alternates; none in a plain tree's file.
        {
            let v = model("hoeffding_tree_regressor_alternates");
            let m = at(&v, &["model", "HoeffdingTreeRegressor"]).expect("htr alternates model");
            let alt = at(m, &["cfg", "alternates"]).expect("cfg.alternates");
            assert_eq!(at(alt, &["share"]).and_then(rmpv::Value::as_f64), Some(0.4));
            assert_eq!(
                at(m, &["cfg", "emit_n_replaced"]).and_then(rmpv::Value::as_bool),
                Some(true)
            );
            let trees = at(m, &["trees"])
                .and_then(rmpv::Value::as_array)
                .expect("trees");
            assert_eq!(trees.len(), 2);
            let f = |w: &rmpv::Value, path: &[&str]| at(w, path).and_then(rmpv::Value::as_f64);
            let mut any_swapped = false;
            let mut any_live = false;
            for (ti, t) in trees.iter().enumerate() {
                let branches = at(t, &["branches"])
                    .and_then(rmpv::Value::as_array)
                    .expect("branches");
                let leaves = at(t, &["leaves"])
                    .and_then(rmpv::Value::as_array)
                    .expect("leaves");
                let watches = at(t, &["watches"])
                    .and_then(rmpv::Value::as_array)
                    .expect("watches");
                let leaf_watches = at(t, &["leaf_watches"])
                    .and_then(rmpv::Value::as_array)
                    .expect("leaf_watches");
                assert_eq!(watches.len(), branches.len(), "tree {ti} watches");
                assert_eq!(leaf_watches.len(), leaves.len(), "tree {ti} leaf_watches");
                any_swapped |= at(t, &["drift_counts", "swapped"])
                    .and_then(rmpv::Value::as_u64)
                    .is_some_and(|n| n >= 1);
                any_live |= watches
                    .iter()
                    .chain(leaf_watches)
                    .any(|w| f(w, &["alt", "race", "w"]).is_some());
            }
            assert!(
                any_swapped,
                "expected at least one swap across target trees"
            );
            assert!(
                any_live,
                "expected at least one live alternate in saved state"
            );
            for name in [
                "hoeffding_tree_regressor",
                "hoeffding_tree_regressor_capped",
                "hoeffding_tree_regressor_linear",
            ] {
                let p = model(name);
                let m = at(&p, &["model", "HoeffdingTreeRegressor"]).expect(name);
                assert!(at(m, &["cfg", "alternates"]).is_none(), "{name}");
                assert!(at(m, &["cfg", "emit_n_replaced"]).is_none(), "{name}");
                for t in at(m, &["trees"]).and_then(rmpv::Value::as_array).unwrap() {
                    for key in ["watches", "leaf_watches", "drift_counts"] {
                        assert!(at(t, &[key]).is_none(), "{name}: {key} omitted");
                    }
                }
            }
        }
        // Opt-in two-part (spike-and-slab) Bernoulli prior fixture (PLAN 697):
        // persists nb_prior and nb_prior_odds, and carries mixed/nz hurdle stats.
        {
            let v = model("hoeffding_tree_classifier_two_part");
            let cfg = at(&v, &["model", "HoeffdingTreeClassifier", "cfg"]).expect("two_part cfg");
            assert_eq!(
                at(cfg, &["nb_prior"]).and_then(rmpv::Value::as_str),
                Some("two_part")
            );
            assert_eq!(
                at(cfg, &["nb_prior_odds"]).and_then(rmpv::Value::as_f64),
                Some(1.5)
            );
            let leaves = at(&v, &["model", "HoeffdingTreeClassifier", "leaves"])
                .and_then(rmpv::Value::as_array)
                .expect("two_part leaves");
            assert!(
                leaves
                    .iter()
                    .any(|l| at(l, &["mixed"]).is_some() && at(l, &["nz"]).is_some()),
                "hoeffding_tree_classifier_two_part: expected mixed/nz hurdle stats"
            );
        }
        // Opt-in `split_test = "hoeffding"` fixture (review 2026-12-11, TREE-04):
        // freezes the non-default `SplitTest::Hoeffding` variant.
        {
            let v = model("hoeffding_tree_classifier_hoeffding");
            let cfg = at(&v, &["model", "HoeffdingTreeClassifier", "cfg"]).expect("hoeffding cfg");
            assert_eq!(
                at(cfg, &["split_test"]).and_then(rmpv::Value::as_str),
                Some("hoeffding")
            );
        }
        let v = model("hoeffding_tree_classifier_sparse");
        let leaves = at(&v, &["model", "HoeffdingTreeClassifier", "leaves"])
            .and_then(rmpv::Value::as_array)
            .expect("classifier leaves");
        let (mut mixed, mut empty_class, mut spread, mut constant) = (0, false, false, false);
        for l in leaves {
            let Some(feats) = at(l, &["mixed"]).and_then(rmpv::Value::as_array) else {
                continue;
            };
            let nz = at(l, &["nz"])
                .and_then(rmpv::Value::as_array)
                .expect("nz beside mixed");
            assert_eq!(nz.len(), feats.len() * 3, "nz per mixed feature and class");
            mixed += feats.len();
            for z in nz {
                let n = at(z, &["n"]).and_then(rmpv::Value::as_f64).unwrap();
                let s = at(z, &["s"]).and_then(rmpv::Value::as_f64).unwrap();
                empty_class |= n == 0.0;
                spread |= s > 0.0;
                constant |= n > 1.0 && s == 0.0;
            }
        }
        assert!(
            mixed > 0 && empty_class && spread && constant,
            "hoeffding_tree_classifier_sparse: mixed {mixed}, a class with no nonzero value \
             {empty_class}, a spread {spread}, a constant {constant}"
        );
    }
    // Each refit's first stamp, written only under a span (task 538): in
    // glm on the summed clock, in expectile an integer stamp.
    for (name, variant) in [
        ("glm_refit_clock", "Glm"),
        ("expectile_refit_clock", "Expectile"),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let first = at(&v, &["model", variant, "refit", "0", "first"]).expect("a first stamp");
        assert!(!first.is_nil(), "{name}: no first stamp");
    }
    // kmeans' warm-up's first stamp (task 538, part 2), the first row's.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "kmeans_spans_warming")
        .expect("kmeans_spans_warming");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let first = at(&v, &["model", "KMeans", "warm_first"]).expect("a warm-up's first stamp");
    assert!(!first.is_nil(), "kmeans_spans_warming: no first stamp");
    // The span's first stamp, an integer stamp msgpack writes as integers
    // (which `held` does not count): present, not nil.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "garch_span")
        .expect("garch_span");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let first = at(&v, &["model", "Garch", "series", "0", "first"]).expect("a first stamp");
    assert!(!first.is_nil(), "garch_span: no first stamp");
    // garch's start at its bound: a ring whose oldest row is not the first
    // slot, rows let go, and the rows of its last try and since it, each
    // an integer `held` does not count.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "garch_bound")
        .expect("garch_bound");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    for j in ["0", "1"] {
        let series = |key: &str| {
            at(&v, &["model", "Garch", "series", j, key])
                .and_then(rmpv::Value::as_u64)
                .unwrap_or(0)
        };
        for key in ["head", "tried", "since", "dropped"] {
            assert!(series(key) > 0, "garch_bound: series {j}'s {key} is 0");
        }
    }
    // dcc's start over a span: its first stamp, the clock's 0 on this
    // stream, so present and not nil rather than held.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "dcc_span")
        .expect("dcc_span");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let first = at(&v, &["model", "Dcc", "stage", "first"]).expect("a first stamp");
    assert!(!first.is_nil(), "dcc_span: no first stamp");
    // dcc's withheld start: the flag set and a refit counted (a bool and an
    // integer, which `held` does not count); its statistic is 0 where the
    // fit sits at a = 0, so present rather than held.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "dcc_withheld")
        .expect("dcc_withheld");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let stage = |key: &str| at(&v, &["model", "Dcc", "stage", key]).cloned();
    assert_eq!(stage("withheld"), Some(rmpv::Value::Boolean(true)));
    assert!(
        stage("refits")
            .and_then(|r| r.as_u64())
            .is_some_and(|r| r >= 1)
    );
    assert!(stage("lr").is_some_and(|l| l.as_f64().is_some_and(f64::is_finite)));
    // dcc's margins read by their constant-variance nulls (review 584,
    // M4-7): every series marked (a bool, which `held` does not count), its
    // mean square above 0.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "dcc_margins_null")
        .expect("dcc_margins_null");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let nulled = at(&v, &["model", "Dcc", "nulled"]).and_then(rmpv::Value::as_array);
    assert!(nulled.is_some_and(|a| a.iter().all(|b| b.as_bool() == Some(true))));
    let e2 = at(&v, &["model", "Dcc", "null_e2"]).and_then(rmpv::Value::as_array);
    assert!(e2.is_some_and(|a| a.iter().all(|x| x.as_f64().is_some_and(|x| x > 0.0))));
    // dcc's start at its bound: a ring whose oldest row is not the first
    // slot, rows let go, and the rows of its last try and since it, each
    // an integer `held` does not count.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "dcc_bound")
        .expect("dcc_bound");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let stage = |key: &str| {
        at(&v, &["model", "Dcc", "stage", key])
            .and_then(rmpv::Value::as_u64)
            .unwrap_or(0)
    };
    for key in ["head", "tried", "since", "dropped"] {
        assert!(stage(key) > 0, "dcc_bound: {key} is 0");
    }
    // Every form of `ddsketch`'s layout (review 584, M21-15): a zero count
    // and its rows, a ring holding an absent target's code and a zero's, and
    // a clock window that keeps its edge under a cap its rows passed, the
    // overrun and the warning in the state.
    let ddsketch = |name: &str| {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    {
        let name = "ddsketch_rows";
        let v = ddsketch(name);
        let codes: Vec<i64> = at(&v, &["model", "DdSketch", "ring", "codes"])
            .and_then(rmpv::Value::as_array)
            .expect("a ring")
            .iter()
            .filter_map(rmpv::Value::as_i64)
            .collect();
        assert!(codes.contains(&3), "{name}: no absent target's code");
        assert!(codes.contains(&2), "{name}: no zero's code");
        let zero =
            at(&v, &["model", "DdSketch", "sketches", "0", "zero_n"]).and_then(rmpv::Value::as_u64);
        assert!(zero.is_some_and(|n| n > 0), "{name}: zero_n {zero:?}");
        assert!(held(at(&v, &["model", "DdSketch", "sketches", "0", "zero_w"]).unwrap()) > 0);
    }
    let v = ddsketch("ddsketch_over");
    let over = at(&v, &["model", "DdSketch", "over"]).expect("the overrun");
    assert!(over.as_u64().is_some_and(|b| b > 1_480), "{over}");
    let warned = at(&v, &["model", "DdSketch", "warned"]).and_then(rmpv::Value::as_bool);
    assert_eq!(warned, Some(true));
    let closed = at(&v, &["model", "DdSketch", "cfg", "closed"]).and_then(rmpv::Value::as_str);
    assert_eq!(closed, Some("both"));
    let cap =
        at(&v, &["model", "DdSketch", "cfg", "max_state_bytes"]).and_then(rmpv::Value::as_u64);
    assert_eq!(cap, Some(1_480));
    // A clock window's cap (task 499): the bytes of the row that would have
    // passed it, an integer, and the warning raised.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "realized_clock_capped")
        .expect("realized_clock_capped");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let over = at(&v, &["model", "Realized", "over"]).expect("the overrun");
    assert!(over.as_u64().is_some_and(|b| b > 1_500), "{over}");
    let warned = at(&v, &["model", "Realized", "warned"]).and_then(rmpv::Value::as_bool);
    assert_eq!(warned, Some(true));
    // `deco_warming` is saved inside the standardiser's warm-up (PLAN 551):
    // its share at a fifth or more, so Kish's size at 5 or less, and no level;
    // `deco` past it.
    for (name, warm) in [("deco_warming", false), ("deco", true)] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let share = at(&v, &["model", "Deco", "ratio", "w2_share"])
            .and_then(rmpv::Value::as_f64)
            .expect("a share");
        let rho = at(&v, &["model", "Deco", "rho", "0"])
            .and_then(rmpv::Value::as_f64)
            .expect("a level");
        assert_eq!(share < 0.2, warm, "{name}: share {share}");
        assert_eq!(rho.is_finite(), warm, "{name}: level {rho}");
    }
    // The regressor's three step scales, each named by a fixture's cfg.
    for (name, scale) in [
        ("amf_regressor", "residual"),
        ("amf_regressor_target", "target"),
        ("amf_regressor_absolute", "absolute"),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let got =
            at(&v, &["model", "AmfRegressor", "cfg", "step_scale"]).and_then(rmpv::Value::as_str);
        assert_eq!(got, Some(scale), "{name}: its step scale");
    }
    // AMF byte-cap latch: persisted (`true`) once a tree hits `max_state_bytes`,
    // omitted (`None`) when `max_nodes` stops growth below the byte cap.
    for (name, variant, want) in [
        ("amf_classifier", "AmfClassifier", Some(true)),
        ("amf_classifier_plain", "AmfClassifier", None),
        ("amf_regressor", "AmfRegressor", Some(true)),
        ("amf_regressor_target", "AmfRegressor", Some(true)),
        ("amf_regressor_absolute", "AmfRegressor", None),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let got = at(&v, &["model", variant, "cap_warned"]).and_then(rmpv::Value::as_bool);
        assert_eq!(got, want, "{name}: its cap_warned latch");
    }
    // kmeans' radius outputs (PLAN 716): the flag is written (`true`) only
    // when set, so a state without it keeps its bytes.
    for (name, want) in [("kmeans_radius", Some(true)), ("kmeans", None)] {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let got = at(&v, &["model", "KMeans", "cfg", "emit_radius"]).and_then(rmpv::Value::as_bool);
        assert_eq!(got, want, "{name}: its emit_radius flag");
    }
    // Bandit scale-free / alpha_auto flags: persisted (`true`) on schema-74
    // scale-free states, omitted (`None`) on legacy states.
    for (name, want_sf, want_auto) in [
        ("bandit_scale_free", Some(true), Some(true)),
        ("bandit", None, None),
        ("bandit_lints", None, None),
        ("bandit_eps_greedy", None, None),
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        assert_eq!(
            at(&v, &["model", "Bandit", "cfg", "scale_free"]).and_then(rmpv::Value::as_bool),
            want_sf,
            "{name}: scale_free flag"
        );
        assert_eq!(
            at(&v, &["model", "Bandit", "cfg", "alpha_auto"]).and_then(rmpv::Value::as_bool),
            want_auto,
            "{name}: alpha_auto flag"
        );
    }
    for (name, path) in FORMS {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let Some(field) = at(&v, path) else {
            panic!("{name}: the state has no {}", path.join("."));
        };
        assert!(
            held(field) > 0,
            "{name}: {} is empty, so the fixture holds nothing of the layout it is there for",
            path.join(".")
        );
        if path.last() == Some(&"warmup") {
            let switched = at(field, &["switched"]).and_then(rmpv::Value::as_bool);
            assert_eq!(
                switched,
                Some(!name.ends_with("_warming")),
                "{name}: saved on the wrong side of the switch"
            );
        }
    }
    // Each shape keeps one list (66, task 327): the diagonal ones their
    // variances alone and no whole matrix, in the model and in every window
    // snapshot; the others their matrices and no diagonal list.
    for (name, variant, list, diag) in [
        ("hmm_diag", "Hmm", "states", true),
        ("hmm", "Hmm", "states", false),
        ("ew_class_diag", "EwClass", "classes", true),
        ("ew_class_window", "EwClass", "classes", true),
        ("ew_class_window_rows_diag", "EwClass", "classes", true),
        ("ew_class", "EwClass", "classes", false),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let len = |key: &str| {
            at(&v, &["model", variant, key])
                .and_then(rmpv::Value::as_array)
                .unwrap_or_else(|| panic!("{name}: the state has no {key}"))
                .len()
        };
        let (whole, part) = (len(list), len(&format!("diag_{list}")));
        assert_eq!(
            (whole == 0, part == 0),
            (diag, !diag),
            "{name}: {whole} {part}"
        );
        if let Some(ring) =
            at(&v, &["model", variant, "win", "snaps", "ring"]).and_then(rmpv::Value::as_array)
        {
            assert!(!ring.is_empty(), "{name}: the window holds no snapshot");
            for (i, item) in ring.iter().enumerate() {
                let moments = item.as_array().and_then(|t| t.get(2)).unwrap();
                let n = |key: &str| {
                    at(moments, &[key])
                        .and_then(rmpv::Value::as_array)
                        .map(Vec::len)
                };
                assert_eq!(n("classes"), Some(0), "{name}: snapshot {i}");
                // A block that is a row alone holds its own class's.
                let row = at(moments, &["of"]).is_some_and(|v| !v.is_nil());
                assert_eq!(
                    n("diag_classes"),
                    Some(if row { 1 } else { 3 }),
                    "{name}: snapshot {i}"
                );
                assert!(
                    held(at(moments, &["diag_classes"]).unwrap()) > 0,
                    "{name}: snapshot {i}"
                );
            }
        }
    }
    // `huber_sum` asks for the sum-scale prior and the emitted scale, and
    // the rest do not (63, task 272 (a)).
    for (name, want) in [("huber_sum", true), ("huber", false), ("huber_sets", false)] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        for field in ["ridge_scale", "emit_scale"] {
            let got = at(&v, &["model", "Robust", "cfg", field]).and_then(rmpv::Value::as_bool);
            assert_eq!(got, Some(want), "{name}: cfg.{field}");
        }
    }
    // Each Huber form names its scale, and the RMS's keeps no sketch.
    for (name, variant, scale) in [
        ("huber", "Robust", "rms"),
        ("huber_mad", "Robust", "mad"),
        ("sgd_huber", "Sgd", "rms"),
        ("sgd_huber_mad", "Sgd", "mad"),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let got = at(&v, &["model", variant, "cfg", "huber_scale"]).and_then(rmpv::Value::as_str);
        assert_eq!(got, Some(scale), "{name}: cfg.huber_scale");
        let sketches = at(&v, &["model", variant, "mad"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: the state has no mad"));
        assert_eq!(sketches.is_empty(), scale == "rms", "{name}: mad");
        // A MAD's sketch is bounded and names its band (docs/PLAN.md task
        // 271 (b)); a sketch without one loads unbounded.
        for q in sketches {
            let band = at(q, &["band"]).and_then(rmpv::Value::as_u64);
            let want = u64::from(rheon_core::MAD_BAND_OCTAVES);
            assert_eq!(band, Some(want), "{name}: mad.band");
        }
    }
    // Every snapshot a window holds keeps the counts as they stood before
    // its row; past the first rows, a target's are above 0.
    for (name, variant) in [("ewridge_window", "EwRidge"), ("lasso_window", "Lasso")] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let ring = at(&v, &["model", variant, "win", "snaps", "ring"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: the state has no window ring"));
        assert!(!ring.is_empty(), "{name}: the window holds no snapshot");
        for (i, item) in ring.iter().enumerate() {
            let moments = item.as_array().and_then(|t| t.get(2)).unwrap_or_else(|| {
                panic!("{name}: snapshot {i} is no (clock, stamp, moments, products)")
            });
            for field in ["nj", "n"] {
                let Some(count) = at(moments, &["acc", "cross", field]) else {
                    panic!("{name}: snapshot {i} has no acc.cross.{field}");
                };
                assert!(
                    held(count) > 0,
                    "{name}: snapshot {i}'s acc.cross.{field} is empty"
                );
            }
        }
    }
    // Where a windowed fit stands against the cut a read makes (PLAN 688):
    // due at the save after a row that brought a solve due, current after a
    // read that ran it, and absent where it is served as it is; and the
    // ring a read past the window emptied, flagged.
    for (name, age, emptied) in [
        ("ewridge_window", Some("due"), false),
        ("ewridge_window_current", Some("current"), false),
        ("ewridge_window_emptied", Some("due"), true),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let got = at(&v, &["model", "EwRidge", "fit_age"]).and_then(rmpv::Value::as_str);
        assert_eq!(got, age, "{name}: fit_age");
        let flag = at(&v, &["model", "EwRidge", "win", "snaps", "emptied"])
            .and_then(rmpv::Value::as_bool)
            .unwrap_or(false);
        assert_eq!(flag, emptied, "{name}: the ring's emptied flag");
        if emptied {
            let ring = at(&v, &["model", "EwRidge", "win", "snaps", "ring"])
                .and_then(rmpv::Value::as_array)
                .unwrap_or_else(|| panic!("{name}: the state has no window ring"));
            assert_eq!(ring.len(), 0, "{name}: an emptied window holds no block");
        }
    }
    // Every windowed model keeps the running products of its decays, one
    // per decay its window is read with -- two for `lasso`, its selection's
    // beside its moments' -- and every snapshot the products it was taken
    // at (docs/PLAN.md task 275).
    for (name, variant, decays) in [
        ("ewridge_window", "EwRidge", 1),
        ("lasso_window", "Lasso", 2),
        ("ew_cov_window", "EwCovModel", 1),
        ("ew_class_window", "EwClass", 1),
        ("marginal_window", "Marginal", 1),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let snaps = at(&v, &["model", variant, "win", "snaps"])
            .unwrap_or_else(|| panic!("{name}: the state has no window"));
        let live = at(snaps, &["decay"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: the window has no running products"));
        assert_eq!(live.len(), decays, "{name}: the running products");
        assert!(held(&rmpv::Value::Array(live.clone())) > 0, "{name}: decay");
        let ring = at(snaps, &["ring"])
            .and_then(rmpv::Value::as_array)
            .unwrap();
        assert!(!ring.is_empty(), "{name}: the window holds no snapshot");
        for (i, item) in ring.iter().enumerate() {
            let products = item
                .as_array()
                .and_then(|t| t.get(3))
                .and_then(rmpv::Value::as_array)
                .unwrap_or_else(|| panic!("{name}: snapshot {i} keeps no products"));
            assert_eq!(products.len(), decays, "{name}: snapshot {i}'s products");
            assert!(
                held(item.as_array().unwrap().get(3).unwrap()) > 0,
                "{name}: snapshot {i}"
            );
        }
    }
    type Listed<'a> = (&'a str, &'a [&'a str], &'a [&'a str]);
    const LISTED: [Listed; 8] = [
        ("kmeans", &["model", "KMeans", "clusters"], &["c_lo"]),
        // Schema 59 (task 233, C-1): each column's smallest change and the
        // changes at it, continuous values and a few values both.
        (
            "audit",
            &["model", "Audit", "columns"],
            &["min_change_count"],
        ),
        (
            "audit_exact",
            &["model", "Audit", "columns"],
            &["min_change_count"],
        ),
        ("micro", &["model", "Micro", "mc"], &["s", "c_lo"]),
        (
            "audit",
            &["model", "Audit", "columns"],
            &["digest", "centroids"],
        ),
        (
            "audit",
            &["model", "Audit", "columns"],
            &["digest", "buffer"],
        ),
        ("audit", &["model", "Audit", "columns"], &["lag"]),
        (
            "audit_exact",
            &["model", "Audit", "columns"],
            &["digest", "buffer"],
        ),
    ];
    for (name, list, inner) in LISTED {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let Some(items) = at(&v, list).and_then(rmpv::Value::as_array) else {
            panic!("{name}: the state has no list {}", list.join("."));
        };
        let mut lows = 0;
        for item in items {
            let Some(field) = at(item, inner) else {
                panic!(
                    "{name}: an element of {} has no {}",
                    list.join("."),
                    inner.join(".")
                );
            };
            lows += held(field);
        }
        assert!(
            lows > 0,
            "{name}: no {} in {} holds a number, so the fixture holds nothing of the layout",
            inner.join("."),
            list.join(".")
        );
    }
}

/// The low parts of the Kish sums a window without decay kept while it was a
/// difference of two sums (PLAN 778, schemas 75 to 77), which its conversion
/// reads: a kept set of each `*_window_flat` case holds them live and in its
/// snapshots, some of each not 0, the form a stream of weights whose squares
/// sum exactly never takes. A window whose sums are its own keeps none, under
/// a decay or without.
#[test]
fn a_flat_windows_low_parts_are_written_by_a_fixture() {
    if regenerating() {
        return;
    }
    /// Every low part under `v`, by the path it sits at.
    fn lows(v: &rmpv::Value, path: &mut Vec<String>, out: &mut Vec<(String, Vec<f64>)>) {
        match v {
            rmpv::Value::Map(m) => {
                for (k, x) in m {
                    let k = k.as_str().unwrap_or("?").to_owned();
                    if matches!(k.as_str(), "q_lo" | "ql" | "qt_lo") {
                        let nums = match x {
                            rmpv::Value::Array(a) => {
                                a.iter().filter_map(rmpv::Value::as_f64).collect()
                            }
                            x => x.as_f64().into_iter().collect(),
                        };
                        out.push((format!("{}/{k}", path.join("/")), nums));
                    }
                    path.push(k);
                    lows(x, path, out);
                    path.pop();
                }
            }
            rmpv::Value::Array(a) => {
                for x in a {
                    path.push("*".into());
                    lows(x, path, out);
                    path.pop();
                }
            }
            _ => {}
        }
    }
    let found = |f: &crate::cases::Fixture| {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let mut out = Vec::new();
        lows(&v, &mut Vec::new(), &mut out);
        out
    };
    let mut kept = 0;
    for name in ["lasso", "ewridge", "ew_cov", "ew_class", "marginal"] {
        for form in ["window", "window_flat"] {
            let name = format!("{name}_{form}");
            let now = frozen::ALL.iter().find(|f| f.name == name).expect(&name);
            let low = found(now);
            assert!(low.iter().all(|(_, v)| v.is_empty()), "{name}: {low:?}");
        }
        let name = format!("{name}_window_flat");
        for (schema, set) in previous_sets() {
            let Some(f) = set.iter().find(|f| f.name == name) else {
                continue;
            };
            let low = found(f);
            for in_ring in [false, true] {
                let some = low.iter().any(|(path, v)| {
                    path.contains("ring") == in_ring && v.iter().any(|x| *x != 0.0)
                });
                assert!(some, "v{schema}/{name}: in the ring {in_ring}: {low:?}");
            }
            kept += 1;
        }
    }
    assert_eq!(kept, 15, "three schemas of five cases");
}

/// Past their first values: a target whose bet stands above where one starts,
/// with the weight of its rows, and one that still counts rows its store never
/// had, at a level its fit has moved from.
#[test]
fn a_bet_in_progress_and_the_rows_never_read_are_frozen() {
    if regenerating() {
        return;
    }
    let of = |name: &str| -> Vec<[f64; 6]> {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let level = at(&v, &["model", "Robust", "level"]).unwrap();
        let read = |t: &rmpv::Value, path: &[&str]| at(t, path).unwrap().as_f64().unwrap();
        let held = |t: &rmpv::Value| {
            let of = |v: &rmpv::Value| {
                v.as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|b| b.as_f64())
                    .sum::<f64>()
            };
            let sides = ["neg", "pos"].map(|s| of(at(t, &["sketch", s, "buckets"]).unwrap()));
            (sides[0] + sides[1] + read(t, &["sketch", "zero"])) * read(t, &["sketch", "scale"])
        };
        (level.as_array().unwrap().iter())
            .map(|t| {
                [
                    read(t, &["bets", "two", "wealth"]),
                    read(t, &["bets", "two", "held"]),
                    read(t, &["unread"]),
                    read(t, &["stood"]).abs(),
                    read(t, &["top"]),
                    // Of the weight learned, what no row was taken at.
                    read(t, &["centre", "w"]) - held(t),
                ]
            })
            .collect()
    };
    let (raw, older) = (of("quantile_raw"), of("quantile_older"));
    let bet = |t: &[f64; 6]| t[0] > 1.0 && t[1] > 0.0;
    assert!(raw.iter().any(|t| bet(t) && t[2] == 0.0), "{raw:?}");
    assert!(older.iter().any(|t| t[2] > 0.0 && t[3] > 0.0), "{older:?}");
    // The heaviest weight a row was taken at, and a row not taken whole.
    assert!(raw.iter().any(|t| t[4] > 0.0 && t[5] > 1e-9), "{raw:?}");
}

/// Each form of a window's two stacks (PLAN 1205, `cases/window_stacks.rs`):
/// how many of its entries are the older stack's, whether its closed blocks
/// are pooled beside an open one, as a coarse cadence keeps them, and whether
/// the next row finds the older stack drained and a block gone, and so turns
/// the window over.
#[test]
fn the_windows_two_stacks_are_written_in_every_form() {
    if regenerating() {
        return;
    }
    for (model, variant) in [
        ("ew_cov", "EwCovModel"),
        ("marginal", "Marginal"),
        ("ew_class", "EwClass"),
        ("ewridge", "EwRidge"),
        ("lasso", "Lasso"),
    ] {
        for (form, fronts, coarse, due) in [
            ("late", 2, true, false),
            ("rows", 3, false, false),
            ("rows_filling", 0, false, false),
            ("rows_due", 0, false, true),
        ] {
            let name = format!("{model}_window_{form}");
            let f = (frozen::ALL.iter().find(|f| f.name == name))
                .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
            let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
            let win = at(&v, &["model", variant, "win"]).unwrap();
            let get = |key: &str| at(win, &["snaps", key]).filter(|v| !v.is_nil());
            assert_eq!(
                get("front").and_then(|v| v.as_u64()),
                Some(fronts),
                "{name}"
            );
            assert_eq!(
                get("run").is_some(),
                coarse,
                "{name}: the closed blocks pooled"
            );
            assert_eq!(get("open").is_some(), coarse, "{name}: the open block");
            let ring = get("ring").and_then(rmpv::Value::as_array).unwrap();
            assert!(
                ring.len() as u64 > fronts,
                "{name}: no block after the older"
            );
            let clock = at(win, &["clock"]).and_then(rmpv::Value::as_f64).unwrap();
            let window = get("window").and_then(rmpv::Value::as_f64).unwrap();
            let oldest = ring[0].as_array().and_then(|e| e[0].as_f64()).unwrap();
            assert!(oldest + window > clock, "{name}: a block that has left");
            let turns = fronts == 0 && oldest + window <= clock + 1.0;
            assert_eq!(turns, due, "{name}: the next row's cut");
        }
    }
}

/// The entries of a regression's window hold a Gram a target from the block
/// its targets parted in on, and one before; a row alone, which keeps no
/// co-moments, names how it reads its gaps, and pooled sums do not; and
/// beside a parent's prior each has every target's mean weight.
#[test]
fn a_regressions_window_is_written_in_every_form() {
    if regenerating() {
        return;
    }
    for (name, variant, grams, sized) in [
        ("ewridge_window_rows", "EwRidge", [1, 2], false),
        ("ewridge_window_rows_prior", "EwRidge", [1, 1], true),
        ("lasso_window_rows", "Lasso", [1, 2], false),
    ] {
        let f = (frozen::ALL.iter().find(|f| f.name == name))
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let snaps = at(&v, &["model", variant, "win", "snaps"]).unwrap();
        let fronts = at(snaps, &["front"]).and_then(|v| v.as_u64()).unwrap() as usize;
        let ring = at(snaps, &["ring"])
            .and_then(rmpv::Value::as_array)
            .unwrap();
        let (mut most, mut rows) = (0, 0);
        for (i, item) in ring.iter().enumerate() {
            let sums = &item.as_array().unwrap()[2];
            let len = |path: &[&str]| {
                at(sums, path)
                    .and_then(rmpv::Value::as_array)
                    .map_or(0, Vec::len)
            };
            let row = at(sums, &["acc", "row"]).is_some_and(|v| !v.is_nil());
            // One a late row joined is no longer a row alone.
            assert!(!(row && i < fronts), "{name}: entry {i}");
            rows += usize::from(row);
            assert_eq!(len(&["acc", "cross", "c"]) == 0, row, "{name}: entry {i}");
            let of = at(sums, &["acc", "grams", "of"]).unwrap();
            let parts = 1 + of
                .as_array()
                .unwrap()
                .iter()
                .filter_map(rmpv::Value::as_u64)
                .max()
                .unwrap() as usize;
            most = most.max(parts);
            assert!(parts >= grams[0], "{name}: entry {i}");
            assert_eq!(
                len(&["own_size"]),
                if sized { 2 } else { 0 },
                "{name}: entry {i}"
            );
        }
        assert_eq!(most, grams[1], "{name}: the finest entry");
        assert!(rows > 2 && rows < ring.len() - fronts, "{name}: {rows}");
    }
}
