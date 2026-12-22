//! Frozen state fixtures: one state of every [`ModelState`] variant, saved
//! mid-stream with what it keeps, embedded as bytes beside the rows that
//! follow it and the numbers they reported (docs/PLAN.md task 198; review
//! round 4, D1 and CF1). Each is held three ways, the first two by one test
//! (`every_fixture_goes_on_to_the_bit`):
//!
//! 1. **it loads**: the bytes decode, name the schema and variant the fixture
//!    says, and the model's `restore` takes them;
//! 2. **it goes on to the bit**: the rows after the save report what they
//!    reported when the fixture was written -- to the bit on the platform
//!    that wrote it, and elsewhere to the golden files' tolerance, since a
//!    decay or a log-likelihood runs through libm, whose last bit differs by
//!    platform (CLAUDE.md, no libm in the state); a NaN is a NaN on both;
//! 3. **it saves its bytes again**: the model restored from them writes the
//!    same bytes.
//!
//! The bank's own fixtures -- a bank file, a `with_windows` state and a
//! `refresh_time` state -- are `rheon-polars`' `tests/state_fixtures.rs`,
//! on the same three checks.
//!
//! **The fixtures are the schema's.** Every schema this build loads has a
//! set -- `SCHEMA_VERSION`, and each one a release carried from
//! `MIN_SCHEMA_VERSION` on (`RELEASED_SCHEMA_VERSIONS`; a schema between two
//! releases, which development builds alone wrote, is refused by its number
//! and keeps none, the user's decision of 2026-12-18, task 791) -- and
//! `the_fixtures_cover_the_schemas_this_build_loads` refuses a schema one
//! does not cover: a layout change cannot land without its fixtures. Before 1.0 a layout change regenerates the set and raises
//! the minimum with the version (hard rule 5's waiver):
//!
//! ```text
//! PRINT_STATE_FIXTURES=1 cargo test -p rheon-core --test state_fixtures
//! ```
//!
//! rewrites every file under `tests/state_fixtures/` whose case no longer
//! gives it (other bytes, or a continuation past the cross-platform bound)
//! from the cases in `tests/cases/mod.rs`, leaving the rest as written,
//! writer and all; `PRINT_STATE_FIXTURES=<case>[,<case>]` rewrites those
//! cases alone. A run without the variable checks them. `build.rs` finds
//! every `<case>.rs` there and under each `v<N>/`, so no shared list is
//! edited. Regenerate a moved number only once the move is intended.
//!
//! **From 1.0** the minimum stays at 1.0's schema, and a layout change
//! keeps the fixtures of the schema before it where a release carried that
//! schema (docs/PLAN.md §18 D1 and task 791; review round 5, D1 and D2).
//! The first 1.x layout change, from schema 44 to 45,
//! goes like this:
//!
//! 1. if 44 shipped in a release (it is in `RELEASED_SCHEMA_VERSIONS`),
//!    copy the current set, every `<case>.rs`, to
//!    `tests/state_fixtures/v44/` as it is -- the files are the schema's,
//!    and the directory is the kept set, which `build.rs` finds -- and add
//!    its count to `KEPT_COUNTS`; if no release carried 44, copy nothing:
//!    a state of 44 is refused once the schema moves past it;
//! 2. raise `SCHEMA_VERSION` to 45 and write the loader the change needs,
//!    in the model's `Deserialize` (`check_schema`'s doc);
//! 3. regenerate the current set, which is then schema 45's.
//!
//! Each kept set is held by `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`:
//! every fixture loads through the loader, goes on to the bit against its
//! own frozen continuation, and -- loaded, then saved -- writes the current
//! schema's fixture bytes of the same case, since the two are the same case
//! over the same rows (the exact-conversion check). A later change repeats
//! the steps with `v45/`: the loaders of 1.x stay.
//!
//! The variant names are the files' tags (the named encoding writes
//! `{"EwRidge": {...}}`), so they are frozen here too: a renamed variant
//! breaks every saved file.

mod cases;

/// The fixtures, discovered: `build.rs` lists every file under
/// `tests/state_fixtures/` and each `v<N>/` beside them, so a case added is
/// a file added and no list is edited by hand.
mod frozen {
    use crate::cases::Fixture;
    include!(concat!(env!("OUT_DIR"), "/state_fixtures_index.rs"));
}

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use cases::{Case, Fixture, Out, agree, all, hex, load, named, saved, writer};
use rheon_core::{
    MIN_SCHEMA_VERSION, ModelState, RELEASED_SCHEMA_VERSIONS, SCHEMA_VERSION, State, loads_schema,
};

/// The schemas before the current one whose fixtures are kept, each under
/// `tests/state_fixtures/v<N>/` and loaded by this build: `previous` lists
/// them, and `previous_sets` is each set as `build.rs` found it in its
/// directory. Only a schema a release carried keeps a set
/// (`RELEASED_SCHEMA_VERSIONS`; the user, 2026-12-18, task 791): 61, 62,
/// 63, 64, 67 and 72 before the current 75. The sets of 65, 66, 68 to 71,
/// 73 and 74, which development builds alone wrote, were deleted, and a
/// state of those schemas is refused by its number. The paragraphs below
/// name each change by the schema before it; a change after a schema
/// with no set is held by the kept sets older than it. A form whose only
/// frozen copy was in a deleted set is kept where a release wrote it, as
/// that release's own build wrote it (task 793: the 64, 67 and 72 files
/// the paragraphs below name). A form no release wrote needs no fixture:
/// the cases first frozen at 73 or 74 of a configuration 2.1.0 could not
/// build are held by `v75/` as 2.2.0 wrote them, and a form only 65, 66 or
/// 68 to 71 wrote (the first forms of `marginal_bins_refit_first_value_frozen`,
/// `kalman_square_root` and `hmm_full_warming`, whose 72 forms `v72/`
/// holds) by none.
/// The released forms not yet kept are task 794's. None before 1.0,
/// where a layout change regenerates the set instead (the module doc has
/// the steps from 1.0). 61, 1.0's, kept since 62 moved a blocked
/// `ewridge`'s layout (docs/PLAN.md task 257): its states load through the
/// field's default, a blocked one's targets current through its held rows.
/// No kept case is blocked, so each converts to the current bytes exactly;
/// a blocked state saved mid-block at 61 goes on from its held rows within
/// the fold's bound of the definition, not to the bits a 62 build reaches
/// from the same rows (`gaps::fold_tests`). 62 kept since 63 gave `huber`
/// and `sgd(loss="huber")` a robust scale (docs/PLAN.md task 271): a 62
/// state has no `huber_scale` and was fitted under the RMS, so it loads as
/// `huber_scale = "rms"` (`HuberScale::of_a_state_before_63`), with no
/// sketch, and goes on to the bit; the `huber` and `sgd_huber` cases are
/// the RMS's, so each converts to the current bytes exactly, and the MAD's
/// form is the new cases `huber_mad` and `sgd_huber_mad`.
///
/// 63 kept since 64 gave `huber` and `sgd(loss = "huber")` the refit of
/// each target's first rows (docs/PLAN.md task 277): a 63 state has no
/// `refit_rows` and no buffers and was fitted without a refit, so it loads
/// with `refit_rows = 0` and none, and goes on to the bit, never refitting
/// rows its stream has long passed; every kept case is the refit's off
/// form, so each converts to the current bytes exactly, and the refit's
/// forms are the new cases `huber_refit` and `sgd_huber_refit`, saved
/// with their buffers half full, and `huber_refit_done` and
/// `sgd_huber_refit_done`, saved after the refit. 64 gave `kalman` its
/// covariance in units of the noise and a diffuse intercept too (task
/// 278): a 63 state has no `noise_units` and loads as the form it was
/// fitted in, `P` absolute and the noise estimate in the gain, and goes on
/// to the bit; the kept `kalman` and `kalman_gap` cases are that form, so
/// each converts to the current bytes exactly, and the new form is the
/// case `kalman_noise_units`, saved with its intercepts still diffuse. 64
/// gave `kalman` and `lasso` `min_weight_holds_learning` too (task 278,
/// D10): a 61-63 state has none and loads as `true`, the gate holding
/// learning back as it was fitted, and goes on as before; the kept cases
/// are that form, so each converts to the current bytes as it did, and the
/// form a spec builds, the gate withholding the output alone, is the cases
/// `kalman_output_only` and `lasso_floor`. 64 gave `ewridge`
/// `min_weight_output_only` too (task 278): a 61-63 state has none and
/// loads as `false`, its residual variance and first solve held back to
/// `min_weight` as they were fitted, and goes on to the bit; every kept
/// `ewridge` case is that form, and re-saved writes the mark `false`, as
/// the current case of the same name does, so each converts to the current
/// bytes; the form a spec with a `min_weight` builds is the case
/// `ewridge_output_only`. 64 gave `ewridge`, `lasso`, `huber` and
/// `quantile` `first_period_by_share` too (task 278, "Default cadence
/// first"): a 61-63 state has none and loads as `false`, its explicit
/// cadence counted from its first solve as it was fitted, and goes on to
/// the bit; every kept case is that form, and re-saved writes the mark
/// `false`, as the current case of the same name does, so each converts to
/// the current bytes; the form a spec with an explicit `solve_every` builds
/// is the cases `ewridge_first_period`, `lasso_first_period` and
/// `huber_first_period`, saved inside the first period, and
/// `ewridge_never`, at `solve_every = inf`, the form with no first period. 64 gave
/// `marginal(bin_stat = "huber")` its own refit of the first rows (task 278): a 63 state has no
/// `refit_rows` in its bins' cfg and no refit record, loads with
/// `refit_rows = 0` and goes on to the bit as the one pass it was fitted
/// in; the kept `marginal_bins` and `marginal_bins_huber` cases are that
/// form, so each converts to the current bytes exactly, and the refit's
/// forms are the new cases `marginal_bins_refit`, saved holding its rows
/// beside given edges, and `marginal_bins_refit_done`, saved after it ran
/// past a learned warm-up.
///
/// The windowed cases convert otherwise since the running products
/// (schema 63 before its release, docs/PLAN.md task 275): a ring saved
/// without them loads with none, so the first read after loading is the
/// saved state's to the bit, and its snapshots go on decaying by the summed
/// clock until they leave. Once a snapshot taken after the load is the
/// boundary, its products decay it and the reads part from the old build's
/// in the last bits (from row 12 of 16 in `ewridge_window`), as a fresh
/// run's do, within the golden tolerance; and the state it saves is not
/// the current fixture's, whose reads took the products from the first
/// row. So a windowed case is held to its first row exactly, the rest to
/// the golden tolerance, and to saving bytes that load back to the same.
///
/// The `kmeans` cases convert otherwise since task 278 (before 63's
/// release; rule 5's second exception, the user's, 2026-10-25): `init =
/// "lloyd"` starts from greedy k-means++ and runs each start to its fixed
/// point, where it took ten Lloyd passes from plain k-means++. A `kmeans`
/// state of schema 61-63 saved before it seeded seeds by the new rule after
/// loading: the same centres and distances to the bit, the cluster labels
/// possibly permuted, held to one consistent relabelling of the frozen
/// labels on every row (`kmeans_warming`, which seeds four rows after the
/// save; its bytes are the current set's). A state saved after seeding
/// continues to the bit (`kmeans`); its centres are in the old rule's
/// order, so its bytes are not the current set's, which the new rule
/// seeded, and it is held to saving bytes that load back to the same.
///
/// The `holt` case converts otherwise since task 278 (D-H, schema 64 before
/// its release): a state of schema 61-63 keeps no line fit, so it loads
/// without one and goes on with the textbook gains alone, the recursion it
/// was fitted under -- to the bit until task 291a moved their rounding,
/// within [`MOVED`]'s bound since. The current set's `holt` was fitted with
/// the line fit, so a kept state's bytes are not its, and it is held to
/// saving bytes that load back to the same, as `kmeans` is.
///
/// The `lasso` cases convert otherwise since task 278 too (rule 5's third
/// exception, the user's, 2026-10-25): the descent's stopping rule reads a
/// sweep's move against `tol` times the target's spread, where it read it
/// against `tol` itself, so where the spread is not 1 a descent stops on
/// another sweep. A `lasso` state of schema 61-63 continues within 1e-9
/// relative, not to the bit, and re-saves the same bytes; [`MOVED`] lists
/// the cases and their bound, and holds an unwindowed one's converted
/// state to the current fixture's field for field, its floats within the
/// bound.
///
/// The `ew_cov` cases continue otherwise since task 294 (rule 5's sixth
/// exception, the user's, 2026-11-01): an accumulator's co-moment matrix is
/// kept as its lower triangle, where a build before updated it whole, each
/// entry `(a·b·d_i)·d_j` and its mirror `(a·b·d_j)·d_i` rounded apart. A
/// state of schema 61-63 loads as its lower triangle, mirrored -- the
/// triangle every build computed alike -- so it re-saves the current
/// fixture's bytes exactly, but an output read from the upper triangle,
/// a covariance or a correlation, reads the mirror where the frozen
/// continuation read the entry rounded on its own; [`CONTINUES_WITHIN`]
/// lists the cases and their bound.
///
/// 64 kept since 65 stopped choosing a residual sketch's anchor from the
/// residuals one pass sees (task 323): while a refit waits, the MAD is
/// read exactly from the `|e|` its buffer keeps beside each row, the
/// sketch taking none; a sketch no refit anchors keeps its grid fixed at
/// one. A kept state's sketches are anchored at their first value, or await
/// it, and its refit buffers hold no `|e|`, so its model's restore marks
/// each anchored sketch to keep the old rule, reads its scale from the
/// sketch it feeds until its refit, and it goes on to the bit. Converted,
/// every anchored sketch carries the mark and every open buffer says it
/// holds no `|e|`, which a state this build makes does not, and the rows
/// before the save were scaled by the old rule, so such a case -- one
/// whose kept state holds an anchored sketch, or whose current state holds
/// an `|e|` or deviations for a refit -- is held to its marks and to
/// saving bytes that load back to the same ([`kept_scale_rule`]), not to
/// the current fixture's bytes.
///
/// 66 made two changes (tasks 327 and 328). First, `hmm` and
/// `ew_class` under `covariance_type = "diag"` keep their variances alone
/// (task 327): a 65 state keeps each state's or class's whole co-moments,
/// and each window snapshot's, of which the shape read the diagonal alone,
/// so it loads as their diagonals, goes on to the bit, and saves the
/// current fixture's bytes of the same case -- the windowed
/// `ew_class_window` too, its snapshots carrying their running products
/// since 63 (the windowed rule below is for the sets before them). The
/// cases `hmm_diag` and `ew_class_diag` were written into `v65/` by the
/// schema-65 build until task 791 deleted that set; since task 793 `v64/`
/// holds each as 1.4.0's own build wrote it (a 1.4.0 checkout with the
/// cases added, its printer run), which converts: `ew_class_diag` to the
/// current bytes exactly, and `hmm_diag` under the prior
/// ([`UNDER_THE_PRIOR`]). Second, `corrchange(kind = "window")` keeps the count
/// of rows its ring has taken, `ring_rows`, which numbers the rows its
/// merged sums are cut by (task 328). It is written only where it is not 0,
/// so a monitor or sequential state's bytes are as they were; a window's
/// state of 65 has none and is numbered from its ring's oldest row. The
/// case `corrchange_window` was written into `v65/` by the schema-65
/// build until task 791; since task 793 `v64/` holds it as 1.4.0's own
/// build wrote it, renumbered on load ([`RENUMBERED`]).
///
/// 67 made two changes (task 340), of which one touches a
/// model's state: `marginal`'s mark `before_65` -- carried by a histogram
/// still to be built from a state of schema 64 or earlier, which the freeze
/// then builds by that build's rule -- is cleared at the freeze, where it
/// acts last, so from there the state saves the current form; a build
/// before wrote it on every later save. A state of 65 or 66 saved past its
/// freeze carried the mark still and loaded without it; no release carried
/// either schema, and since task 791 such a state is refused, and the
/// loader's clearing and `v66/`'s marked file went with it.
/// `marginal_bins_refit_first_value`, saved inside its warm-up, loads
/// marked as before, and its kept file is the current one. The other
/// change, the notices a bank's stream keeps, is the bank harness's. Every
/// other kept case converts to the current bytes exactly.
///
/// 67 kept since 68 let `kalman` hold its covariance as the square root's
/// factor (docs/PLAN.md task 281 (3)), written with the field
/// `covariance_form` only where it is not the covariance form: a 67 state
/// has none and loads as the covariance form it is, so every kept case
/// converts to the current bytes exactly. The new form is the case
/// `kalman_square_root`, which has no kept file.
///
/// 69 made a wide `full` `hmm` state keep the Cholesky
/// factor of its matrix as the state (task 479; rule 5's twentieth
/// exception, the user's, 2026-11-20): at 13 features or more, once seeded,
/// a state is its weight, means and `M = σ·L Lᵀ`, written in
/// `factor_states` only where it is not empty, and a learned row moves the
/// factor by rotations. A 68 state of that width holds co-moments; it loads
/// as their factor and goes on in the factor form. The cases `hmm_full`
/// (13 features) and `hmm_full_narrow` (12, which keeps the co-moments)
/// were written into `v68/` by the schema-68 build until task 791; since
/// task 793 `v67/` holds each as 2.0.0's own build wrote it, co-moments at
/// both widths, and each goes on under the prior ([`UNDER_THE_PRIOR`]),
/// the wide one taken up as its factor; `hmm/tests_stabilized.rs` and
/// `hmm/tests_shape.rs` hold the conversion too, from a 67 state built by
/// hand.
///
/// 70 put each `full` and `diag` `hmm` state of a model that
/// learns under a stabilized prior (rule 5's twenty-second exception, the
/// user's, 2026-11-20): the model keeps `ŝ`, `V` and, in the factor form,
/// `f`, in `stabilized`, written only where the model has a prior, and
/// writes `factor_states` always, empty or not, since it is no longer the
/// last field. A state of 69 or earlier holds no prior and loads with one
/// seeded from its moments ([`UNDER_THE_PRIOR`]: of the kept sets, `v64/`'s
/// `hmm_diag` and `v67/`'s `hmm_diag`, `hmm_full` and `hmm_full_narrow`);
/// the `tied` case `hmm` takes none, and converts to the
/// current bytes exactly, as every other kept case does. The case `hmm_full_warming`, saved inside its warm-up
/// with a `prior_rows` of its own, has no kept file.
///
/// And since review C1 (rule 5's twenty-third exception, the user's,
/// 2026-11-20), with no layout change and no schema bump, `sgd` and `pa`
/// under `standardize` read a row in the stream's own unit of weight. Every
/// kept `sgd_*` and `pa*` case is weighted, so the current set's were
/// regenerated and a kept state of those cases of 68 or earlier continues
/// by the new read, within [`READ_ANEW`]'s bounds of its frozen
/// continuation, not to the bit; it saves bytes that load back to the same.
/// (The `v69/` set, written with C1's read, went with task 791.)
///
/// 72 (PLAN 542's envelope, then PLAN 551 before any release
/// carried 72): `deco`'s level is the ratio of the means, in `ratio`, where
/// `rho_bar` kept the EW mean of `u`. A `deco` state of 71 or earlier loads
/// with its level restarted (rule 5's twenty-sixth exception,
/// [`RESTARTED_LEVEL`]): every kept `deco` file is held to that, not to the
/// current bytes. The ratio's forms are the cases `deco`, `deco_linear` and
/// `deco_warming`.
///
/// 72 kept since 73 (task 626): a bank's row held for its label keeps its
/// own column `coef_prior`; and (PLAN 633; review 2026-12-05, THY-10)
/// `kalman` under `calibrated_noise` keeps the rows' EW count `wr` beside
/// the instants' `wn`, and a readout of one row reads one row's noise. A
/// 72 state has no `wr` and loads with it seeded from `wn`. Where a kept
/// case has one row an instant the two counts are the same numbers, and it
/// converts to the current bytes exactly and continues to the bit: every
/// kept case but `kalman_smooth_break`, held to rule 5's forty-sixth
/// exception ([`ROWS_COUNT_FROM_LOAD`]). The form with the counts apart is
/// the case `kalman_tied`; since task 793 `v72/` holds 2.1.0's own file of
/// it, held, as every kept `kalman` of 73 or earlier is, to rule 5's
/// seventy-third exception (`kalman_discount`).
///
/// Also 72 kept since 73 (PLAN 635; review 2026-12-05, THY-08): `glm`
/// keeps each target's mean squares of the features and their weight,
/// where 72 kept one shared by the targets. A multi-target state of 72
/// loads with the shared ones copied to each target; every kept case has
/// its targets null on the same rows, so each converts to the current
/// bytes exactly and continues to the bit. A single target's are written
/// as before. The form with the targets' scales apart is the case
/// `glm_null_target` ([`glm_keeps_each_targets_scales`]); since task 793
/// `v72/` holds 2.1.0's own file of it, held, as every kept `glm` of 72
/// is, to rule 5's eighty-first exception (`glm_own_size`; it moves 8.4e-2
/// at most, inside that exception's 0.15).
///
/// Also 72 kept since 73 (PLAN 639; review 2026-12-05, THY-27 (1)):
/// `spectral` under Lomb-Scargle with `detrend` keeps each target's sums
/// about an anchor, written only once one is not 0. A 72 state has none,
/// and loads with every anchor 0, which are 72's sums exactly: every kept
/// spectral case is at no level, so each converts to the current bytes
/// exactly and continues to the bit. The form with anchors is the cases
/// `spectral_ls_level` and `spectral_window_level`
/// ([`spectral_keeps_each_targets_anchor`]). 2.1.0 wrote states at a
/// level too, and its own files of both cases do not convert: they go on
/// with numbers where 2.1.0 went on with none. `v72/` keeps both since
/// task 798, under rule 5's 86th exception (`spectral_level_kept`).
///
/// Also 72 kept since 73 (PLAN 641; review 2026-12-05, THY-23): `gmm`
/// under `tied` keeps the shared covariance as the components' covariances
/// summed at their weights, `pooled`, where 72 kept every row's moments,
/// `total`, and read the shared covariance as the total less the
/// components' spread about the total mean. A 72 state loads with `pooled`
/// set to the covariance 72 read, in 72's arithmetic. The kept case
/// `gmm_tied` is of one component, whose mean is the total's, so the
/// spread is 0 and the total's steps are the pooled steps: it converts to
/// the current bytes exactly and continues to the bit. The form with two
/// components is the case `gmm_tied_pair`
/// ([`gmm_tied_keeps_its_pooled_covariance`]). 2.1.0's own file of it loads
/// and re-saves the same but goes on 4.6e-15 of `1 + |pred|` from its
/// frozen continuation: kept under the 84th exception ([`tied_pooled`]).
///
/// Also 72 kept since 73 (PLAN 646, review 2026-12-05 THY-14; PLAN 680):
/// Ledoit and Wolf's fourth moments (`ew_cov`, `ew_class`; power `s`) and
/// `pca`'s along its directions (the kurtosis its gap test is scaled by;
/// power `fourth_scale`) are kept at a power of two of their own, written
/// only when it is not 0. A 72 state has none and loads at 0, its sums
/// exactly; every kept case's sums are inside the doubles, so each converts
/// to the current bytes exactly and continues to the bit. The forms with a
/// power are the cases `ew_cov_lw_far`
/// ([`ledoit_wolfs_fourth_moments_keep_their_power`]) and `pca_far`
/// ([`pcas_fourth_moments_keep_their_power`]). 2.1.0's own files of both
/// hold sums already past the doubles' range (`ew_cov_lw_far`'s fourth
/// moment is infinite), so they continue to their frozen continuations to
/// the bit but do not convert to the current bytes: kept under the 83rd
/// exception ([`far_sums`]).
///
/// Also 72 kept since 73 (PLAN 678; rule 5's fiftieth exception, the
/// user's, 2026-12-06): `expectile` under a ridge reads each slope's penalty
/// from its feature's spread at the rows' raw weights, kept in
/// `raw_moments`, where 72 read it at the sides' weights its sums hold. A
/// 72 state loads with them seeded from those sums, so its penalty at the
/// load is the one it was saved with ([`MOMENTS_SEEDED`]). Every kept case
/// but the windows (which keep no moments and convert exactly) is under a
/// ridge at `tau = 0.8`, so none converts to the current bytes. The form
/// without an intercept is the case `expectile_ridge_no_intercept`. 2.1.0's
/// own file of it, at a ridge of 0.3, goes on 0.134 of `1 + |pred|` from its
/// frozen continuation, past 1e-5: kept under the fiftieth as widened
/// ([`ridge_binding`]).
///
/// Also (PLAN 690): `t`'s lattice `TState::info`, absent from every kept 72
/// state; frozen in `dist_fit_t_resolution`.
///
/// 74 (the bank's breaks) and 75 (idle closes, Kish sums, carried
/// cross-sections) reach the kept `v72/` set as the tables below say, each
/// naming the schemas it holds; the sets of 73 and 74, each of which went
/// on to the bit, went with task 791.
///
/// The kept schemas, each a `v<N>/` directory found beside the current set.
fn previous() -> Vec<u32> {
    frozen::PREVIOUS_SETS.iter().map(|(s, _)| *s).collect()
}

/// Each kept schema's set, as `build.rs` found it on disk.
fn previous_sets() -> Vec<(u32, &'static [&'static Fixture])> {
    frozen::PREVIOUS_SETS.to_vec()
}

/// The cases whose numbers a later fix moved without touching the layout,
/// each with how far its continuation may part from a previous set's
/// frozen one. A previous fixture of such a case was fitted under the old
/// arithmetic, so neither its continuation nor its converted state is the
/// current build's to the bit: it is held to loading, to saving bytes that
/// load back to the same, and to its continuation within the bound, by
/// [`agree`]'s relative measure. The current set is regenerated as for any
/// change that moves a number, and holds them to the bit.
///
/// Its converted state is held to the current fixture's field for field:
/// the same keys, lengths and every number but a float the same, each
/// float within the bound ([`same_but_floats`]), so the loader's work is
/// still checked whole -- but under a window, whose converted ring differs
/// by design (the doc above `previous`).
///
/// - `lasso`, `lasso_window`: the descent's stopping rule compares a
///   sweep's move with `tol` times the target's spread, not with `tol`
///   itself (task 278, D3), so a descent stops on another sweep where the
///   spread is not 1. On these rows that moved the predictions by at most
///   5.8e-11 (`lasso`) and 1.7e-11 (`lasso_window`) of `1 + |pred|`,
///   measured 2026-10-25 on both kept sets; the bound is 17 times the
///   larger.
/// - `holt`: the recursion divides into each denominator once and keeps
///   the reciprocal to multiply by (task 291a, the user's, 2026-11-01), so
///   the textbook gains a state of schema 61-63 goes on with round
///   otherwise in their last bits. On these rows that moved the
///   predictions by at most 7.5e-17 of `1 + |pred|` (2.3e-16 relative),
///   measured 2026-11-01 on all three kept sets; the bound is 133 times
///   that.
/// - `bocpd`, `bocpd_warming`: two features or more under the diagonal
///   covariance take the features' `ln ψₙ` and `ln(1 + z²/νₙ)` as the logs of
///   products of blocks of 8, and `ln(νₙπ var)` as `ln ψₙ + ln(π(κₙ+1)/κₙ)`
///   (rule 5's sixteenth exception, the user's, 2026-11-17), so a log density
///   parts from the old arithmetic's in its last bits and a kept state's
///   log joint, which the rows before its save made, is the old build's.
///   On these rows that moved 9 and 10 of 112 numbers by at most 1.4e-15 of
///   `1 + |value|`, measured 2026-11-17 as the set before the change
///   against the regenerated one (the kept sets' continuations are the
///   former's); the bound is 70 times that.
/// - `corrchange_window`: the permutation critical value is drawn by Lemire's
///   multiply-shift reduction in place of a remainder (rule 5's seventeenth
///   exception, the user's, 2026-11-17), so a state's saved `perm_crit` and
///   every critical value the continuation redraws part from the old
///   draws', by a few percent in general and as the rows are few here by
///   more. On these rows `perm_crit` moved by 0.115 and the redrawn `crit`
///   by 0.140 of `1 + |crit|` (schemas 65 and 66, over the rows after the save,
///   measured 2026-11-18 as each kept set against the regenerated one;
///   those sets went with task 791, and `v67/` holds the case since);
///   no `flag` flipped. The bound, 0.25, is under the 0.5 a flipped flag
///   would be, so a flip fails the test.
/// - `micro`: the rows' mean weight is taken at the old mean's and the
///   row's shares, where the Welford step cancelled (rule 5's thirtieth
///   exception, the user's, 2026-11-23: "Exception 30, full fix"), so a
///   kept state's `w_mean` holds the old step's last bits. On these rows it
///   moved by one ulp (2.2e-16 relative), measured 2026-11-23 on every kept
///   set; the bound is 45 times that.
/// - `ar`, `ar_filling`, `ar_select`, `ar_spacing`, `ar_window`,
///   `vector_ar`, `vector_ar_filling`, `vector_ar_origin`,
///   `vector_ar_window`: the shared linear dot product sums four
///   features or more in four accumulators (PLAN 666), so a kept state's
///   fitted sums, which the rows before its save formed, part from this
///   build's in their last bits, and so does each prediction after the load
///   (rule 5's fifty-fourth exception, the user's, 2026-12-09). On these rows
///   the converted state moved by at most 5.9e-16 and the continuation by at
///   most 3.9e-16 of `1 + |value|` (`vector_ar_window`; the `ar` cases at
///   most 2.7e-16), measured 2026-12-09 on macOS arm64 on the kept set of 72;
///   the bound is 2e-15, 3.4 times the larger. `ar_select`'s is 1 on its
///   residual variance alone, by the sixtieth exception ([`MOVED_ONLY`]),
///   and this 2e-15 on every other number ([`MOVED_ONLY_ELSEWHERE`]).
const MOVED: &[(&str, f64)] = &[
    ("lasso", 1e-9),
    ("lasso_window", 1e-9),
    ("holt", 1e-14),
    ("bocpd", 1e-13),
    ("bocpd_warming", 1e-13),
    ("corrchange_window", 0.25),
    ("micro", 1e-14),
    ("ar", 2e-15),
    ("ar_filling", 2e-15),
    ("ar_select", 1.0),
    ("ar_spacing", 2e-15),
    ("ar_window", 2e-15),
    ("vector_ar", 2e-15),
    ("vector_ar_filling", 2e-15),
    ("vector_ar_origin", 2e-15),
    ("vector_ar_window", 2e-15),
];

/// The [`MOVED`] cases whose bound covers only some numbers, each with the
/// output slots and the state keys it covers; every other number of the
/// case is held as an unmoved case's is (review S5: `corrchange_window`'s
/// 0.25, justified for the permutation critical value alone, covered every
/// float of the converted state and every slot of the continuation, so a
/// loader that mis-scaled the weight passed).
///
/// - `corrchange_window`: `crit`, slot 1 of `stat`, `crit`, `flag`,
///   `since_flag`, `since_change`, and the state's `perm_crit`, both the
///   draws'; the statistic, the flag, the counts, the weight and the rest
///   of the state continue as an unmoved case's do.
/// - `ar_select`: the state's `wsig` and `sig2`, the fits' residual
///   variance, which a 2.1.0 state learned from an unidentified fit's
///   coefficients and this build does not (rule 5's sixtieth exception, the
///   user's, 2026-12-10): `v72/ar_select` converts with `wsig` 9.3196 where
///   this build holds 9.2274 and `sig2` 0.01195 where it holds 0.00598
///   (macOS arm64, 2026-12-10), so the bound on them is 1. `ar` reports
///   neither, so no output slot is covered; every other number keeps the
///   fifty-fourth exception's 2e-15 ([`MOVED_ONLY_ELSEWHERE`]).
const MOVED_ONLY: &[(&str, std::ops::Range<usize>, &[&str])] = &[
    ("corrchange_window", 1..2, &["perm_crit"]),
    ("ar_select", 0..0, &["wsig", "sig2"]),
];

/// A [`MOVED_ONLY`] case's bound on the numbers its keys and slots do not
/// cover, where an earlier exception bounds every number of the case: 0,
/// an unmoved case's, where none is listed.
const MOVED_ONLY_ELSEWHERE: &[(&str, f64)] = &[("ar_select", 2e-15)];

/// [`MOVED_ONLY_ELSEWHERE`]'s bound for `name`.
fn moved_elsewhere(name: &str) -> f64 {
    MOVED_ONLY_ELSEWHERE
        .iter()
        .find(|(n, _)| *n == name)
        .map_or(0.0, |(_, b)| *b)
}

/// A [`MOVED`] case's bound at the state's field `path` (as
/// [`same_but_floats`] names it): the whole bound, or under
/// [`MOVED_ONLY`] the bound on its keys and [`moved_elsewhere`]'s
/// elsewhere. A key is matched by the last segment of the path, its index
/// dropped (`"wsig"[0]` is `wsig`).
fn moved_bound_at(name: &str, bound: f64, path: &str) -> f64 {
    match MOVED_ONLY.iter().find(|(n, _, _)| *n == name) {
        None => bound,
        Some((_, _, keys)) => {
            let last = path.rsplit('.').next().unwrap_or(path);
            let last = last.split('[').next().unwrap_or(last).trim_matches('"');
            if keys.contains(&last) {
                bound
            } else {
                moved_elsewhere(name)
            }
        }
    }
}

/// A [`MOVED`] case's bound at output slot `n`: the whole bound, or under
/// [`MOVED_ONLY`] the bound on its slots and `base` (or
/// [`moved_elsewhere`]'s, the larger) elsewhere.
fn moved_slot_bound(name: &str, bound: f64, base: f64, n: usize) -> f64 {
    match MOVED_ONLY.iter().find(|(c, _, _)| *c == name) {
        Some((_, slots, _)) if !slots.contains(&n) => base.max(moved_elsewhere(name)),
        _ => base.max(bound),
    }
}

/// The cases whose state converts exactly but whose continuation a later
/// change moved, each with how far it may part from a previous set's
/// frozen one by [`agree`]'s measure: unlike a [`MOVED`] case, its
/// converted state is still held to the current fixture's bytes.
///
/// - `ew_cov`, `ew_cov_window`: the co-moment matrix is kept as its lower
///   triangle (task 294), so a covariance or correlation of pair `(i, j)`,
///   `i < j`, reads entry `(j, i)`, where the frozen continuation read
///   entry `(i, j)`, rounded apart from it. On these rows that moved the
///   outputs by at most 1.9e-16 (`ew_cov`) and 7.1e-16 (`ew_cov_window`)
///   of `1 + |out|`, from the first row after the load, measured
///   2026-11-01 on all three kept sets; the bound is the user's, 1e-15.
///   It holds the `corr` slots alone, numbers 6 to 8 of both cases (after
///   three means and three variances; `cases::all`), and no other: the
///   means, variances, Mahalanobis distances, its quantiles, the lagged
///   correlations and the component read the lower triangle only, and
///   continue to the bit (task 316, review 11's S2-1).
/// - `ew_cov_accumulator`: the bare accumulator's slots are its two means
///   and then its 2 × 2 co-moments row by row (`cases::Accumulator`), so
///   number 3 is `cov(0, 1)`, an upper entry, read through the mirror
///   from `(1, 0)` since task 294 and read directly before it. On these
///   rows the two entries are the same double, so it continues to the bit;
///   that is the data's doing, not the arithmetic's, so it is held to the
///   same 1e-15 as the model's `corr` (task 316, review 11's S2-3).
///
/// - `isotonic` (PLAN 586 C4): the fit is repaired block by block, each
///   block's value its points' compensated sums over its weight, where the
///   build that froze the set summed each merge's mean times its weight as
///   scipy does; the state converts to the current bytes exactly, and the
///   predictions after the load part from the frozen ones wherever blocks
///   merge, by at most 4.1e-16 of `1 + |pred|` on these rows (both slots;
///   `isotonic_decayed` 1.7e-16; measured 2026-12-07 on macOS arm64; within rounding of the exact fit,
///   which the new form is closer to on average). The bound, 1e-15, is the
///   one `ew_cov`'s order of reading took: rule 5's fifty-third exception,
///   the user's (2026-12-08; docs/records/STATE-CONTINUATION.md).
const CONTINUES_WITHIN: &[(&str, f64, std::ops::Range<usize>)] = &[
    ("isotonic", 1e-15, 0..2),
    ("isotonic_decayed", 1e-15, 0..2),
    ("ew_cov", 1e-15, 6..9),
    ("ew_cov_window", 1e-15, 6..9),
    ("ew_cov_accumulator", 1e-15, 3..4),
];

/// The `corrchange(kind = "window")` cases of schema 64, written by 1.4.0's
/// own build into `v64/` (task 793; until task 791 the schema-65 build's
/// `v65/` file held the form, which no release wrote), each with how far
/// its statistic may part from the frozen one by [`agree`]'s measure, and
/// the slots that statistic fills. A state of 65 or earlier keeps no
/// `ring_rows` (task 328), so it loads numbered from its ring's oldest
/// row: converted, it is the current fixture's field for field but that
/// count, which is the ring's length where the current fixture's counts
/// every row the ring has taken ([`renumbered_rule`]). The statistic is
/// merged from blocks cut by that numbering, where the build that saved it
/// computed it in two passes over the ring, so it continues within the
/// merged sums' rounding of the frozen one; every other slot -- `crit`,
/// `flag`, `since_flag`, `since_change` and the weight -- continues to the
/// bit, but for the redrawn critical value ([`MOVED`]). Rule 5's ninth
/// exception, the user's (2026-11-05).
///
/// - `corrchange_window`: two windows of 16 rows over two columns, four
///   blocks a window, the ring saved past its first row (32 rows held, 36
///   taken). On these rows the statistic moved by at most 4.1e-16 of
///   `1 + |stat|` (a few units in its last place), measured 2026-11-05 on
///   macOS arm64 on the schema-65 build's file of the same rows; the bound
///   is 24 times that.
const RENUMBERED: &[(&str, f64, std::ops::Range<usize>)] = &[("corrchange_window", 1e-14, 0..1)];

/// `garch`'s states of schema 71 and before, whose forecast was one
/// `horizon` (task 559): each loads as the one horizon it named, and goes
/// on reporting its sum beside it, so a target's slots are four where they
/// were three (the variance, the standardized residual, the forecast, and
/// now the sum). The sums, which the old build did not report, are dropped
/// from the comparison ([`narrowed`]); every other number goes on to the
/// bit, the forecast's arithmetic being the old build's. This is such a
/// row in schema 71's layout from this build's, the sums dropped: each
/// target's four slots to the three of before.
fn narrowed(got: &Out) -> Out {
    let mut out = got.clone();
    out.pred = got
        .pred
        .chunks(4)
        .flat_map(|c| c[..3].iter().copied())
        .collect();
    out
}

/// The `hmm` cases a kept set holds under `covariance_type` `"full"` and
/// `"diag"` with `learn` on, which go on under the stabilized prior (schema
/// 70; rule 5's twenty-second exception, the user's, 2026-11-20). A state
/// of 69 or earlier keeps no prior: it loads with one seeded from its
/// states' moments -- `ŝ` their variances pooled by weight, `V` their total
/// weight -- and a factor form (`hmm_full`, 13 features, which a set before
/// 69 keeps in co-moments) taken up again under it, at its target. So
/// neither its continuation nor its converted state is the old build's, nor
/// this build's from the same rows, whose prior acted from the seeding:
/// each is held to loading, to saving bytes that load back the same and
/// hold the prior ([`under_the_prior_rule`]), to the frozen continuation's
/// `weight_sum` to the bit, and to a number wherever the frozen
/// continuation has one. The `tied` case `hmm` takes no prior, and goes on
/// to the bit. Of the kept sets older than 70, `v64/` and `v67/` hold
/// `hmm_diag`, and `v67/` `hmm_full` and `hmm_full_narrow`, each written
/// by its release's own build (1.4.0 and 2.0.0; task 793): until task 791
/// the two full cases were held from `v68/` and `v69/`, which no release
/// wrote.
const UNDER_THE_PRIOR: &[&str] = &["hmm_diag", "hmm_full", "hmm_full_narrow"];

/// The `deco` cases a kept set holds, whose level restarts on load (PLAN
/// 551; rule 5's twenty-sixth exception, the user's "Switch, restarting the
/// level", 2026-11-22). A state of 71 or earlier keeps the EW mean of `u`
/// (`rho_bar`), from which the ratio's sums cannot be had: it loads with its
/// standardiser as saved and its level's sums empty ([`restarted_level_rule`]),
/// so its continuation is neither the old build's nor this build's from the
/// same rows. It is held to saving bytes that load back the same; to the
/// frozen continuation's `weight_sum` and `u` (slot 0), which the
/// standardiser alone gives, to the bit; and to `rho` and `loglik` null on
/// the rows before the level relearns, a number on the rows after, the
/// relearning reached within the continuation. `deco.rs`'s
/// `a_state_from_before_the_ratio_restarts_its_level` holds the restarted
/// level to a model emptied by hand, to the bit.
const RESTARTED_LEVEL: &[&str] = &["deco"];

/// The `huber` and `quantile` cases of schema 71 or earlier (rule 5's
/// twenty-ninth exception, the user's "Exception 29: start fresh",
/// 2026-11-23; review 2026-11-23, REG-18): under `standardize` the state
/// keeps each target's features' moments over every row, which a state of
/// 71 or earlier holds none of. It loads with them empty and starts them at
/// its first row after the load, its scales the band's until they give one,
/// so its continuation is neither the old build's nor this build's from the
/// same rows. It is held to [`started_fresh_rule`] -- saving bytes that load
/// back the same, its moments empty and in the current layout -- and to
/// its frozen continuation's `weight_sum` to the bit, each prediction a
/// number where the frozen one is, and within [`STARTED_FRESH_BOUND`] of it
/// relatively; a case without `standardize` keeps none and goes on to the
/// bit.
fn started_fresh(name: &str, schema: u32) -> bool {
    schema < 72 && (name.starts_with("huber") || name.starts_with("quantile"))
}

/// What a fresh start of the scales moves a kept `huber` or `quantile`
/// state's predictions by, relative to the larger of each and 1, over the
/// 16 rows after its load ([`started_fresh`]): the largest measured over
/// `v61/` to `v71/` is 1.56e-5 (`huber`, its fourth row; 3,540 of 4,554
/// predictions moved, every null kept). The scales move the ridge's
/// weight on each slope, `1e-6` of its standardized square, and the
/// columns kept, which no kept case drops.
const STARTED_FRESH_BOUND: f64 = 2e-5;

/// The weighted `sgd` and `pa` cases under `standardize` (rule 5's
/// twenty-third exception, the user's, 2026-11-20; review C1), each with
/// how far its continuation may part from a previous set's frozen one by
/// [`agree`]'s measure. The scaler reads a row in the stream's own unit of
/// weight, one row's `ŵ = Σw²/Σw` of the warm-up's rows, while it warms up
/// and the smaller of that and the row's own weight once the fit is held,
/// where it read every row at 1, and keeps `ŵ·n/(n + 1)` and then `ŵ` of
/// history into a row; at unit weights both are 1 and nothing moves. These
/// cases' rows are weighted, so the current set's states, written by this
/// build, are not what a kept state converts to (no layout changed: it
/// loads as it was), and a kept state continues by the new read from the
/// old read's moments and fit. It is held to saving bytes that load back to
/// the same, and its continuation within the bound. Measured 2026-11-20 on
/// macOS arm64 over every kept set (v61 to v68), the largest move of any
/// number after the save, in the comment; the bounds are about three times
/// those. A held fit's prediction reads no moment, and the first number
/// that moved is on row 3 after the save (row 4 for `sgd_resting`); a
/// warming case's prediction reads the moments, and moves from row 0.
/// `sgd_unstable` (a constant rate of 2, past the bound its gate holds)
/// reports every number after the save to the bit, measured, so its bound
/// is 0; its state moved, so it is listed.
const READ_ANEW: &[(&str, f64)] = &[
    ("sgd", 0.0003),                   // 1.1e-4
    ("sgd_warming", 0.1),              // 3.1e-2
    ("sgd_huber", 0.0025),             // 8.2e-4
    ("sgd_huber_mad", 0.005),          // 1.5e-3
    ("sgd_huber_mad_anchored", 0.005), // 1.9e-3
    ("sgd_huber_refit", 0.0006),       // 2.1e-4
    ("sgd_huber_refit_done", 0.0025),  // 8.5e-4
    ("sgd_spread", 0.0025),            // 8.1e-4
    ("sgd_unstable", 0.0),             // 0
    ("sgd_resting", 0.005),            // 1.6e-3
    ("sgd_spread_adagrad", 0.0035),    // 1.2e-3
    ("sgd_eps", 0.0012),               // 4.1e-4
    ("sgd_logistic", 0.0003),          // 1.1e-4
    ("pa", 0.002),                     // 6.8e-4
    ("pa_warming", 0.25),              // 8.6e-2
];

/// The `audit` cases, whose kept states counted the values of the rows of
/// weight 0 before the save (the user, 2026-11-21: an audit stops counting
/// such rows, hard rule 9). No layout changed, and what a kept state counted
/// cannot be told apart from the rest, so it loads as it was: it continues
/// to the bit (an audit's only output is `n_eff`, which never took such a
/// row's weight), saves bytes that load back to the same, and differs from
/// the current fixture's state in its columns' and pairs' counts and, since
/// PLAN 539 (a zero-weight row counts in no clock), its clock's, which
/// counted those rows' steps ([`counted_zero_weight_rule`]). The sets of
/// schema 70 and earlier; schema 71's was written by the build that counts
/// none, and converts to the current bytes exactly.
const COUNTED_ZERO_WEIGHT: &[&str] = &["audit", "audit_exact", "audit_scaled"];

/// The `kalman` case whose kept states were saved after rows that observed
/// no target (rule 5's thirty-fifth exception, the user's, 2026-11-24: "No
/// concern for continuing differently here"; review 2026-11-23, KAL-6).
/// Under `standardize` the moments' floor reads the moments' own gap, the
/// clock since the last row of weight above 0, which a state keeps as
/// `moments_gap` from schema 72; a state of 71 or earlier holds none, and
/// reads the clock since a target was observed, which is not the moments'
/// gap after such rows (here 2, where this build keeps 0). The rows are not
/// in the state, so no loader can know it. Such a state loads, continues to
/// the bit of its frozen continuation, and saves bytes that load back the
/// same; it is not held to the current fixture's bytes. The sets `v64/` and
/// `v67/`.
const MOMENTS_GAP: &[&str] = &["kalman_noise_units"];

/// The `sgd`, `pa` and `ftrl` cases a kept set holds (schemas 71 and
/// before), saved before review 584's rules (M6-1, M6-2, M6-3, M6-5, M6-8):
/// the step's cap, one row's weight as the scaler's mean weight, the
/// warm-up's switch once each feature's scale is known, the level's gains
/// compared as gains and its settling, the refit's ridge relative to each
/// column. Such a state keeps no mark of them -- `sgd`'s keeps the gate's
/// sums in the place this build writes its rules, and its warm-up no count
/// of the scaler's rows -- and goes on under the rules it was saved under,
/// so it continues to the bit of its frozen continuation and saves bytes
/// that load back the same; it is not held to the current fixture's bytes,
/// which this build writes under its own.
fn rules_before_584(name: &str) -> bool {
    name.starts_with("sgd") || name.starts_with("pa") || name.starts_with("ftrl_standardized")
}

/// The `lasso` cases whose first rows a floor on Kish's size reads apart
/// from one on the count of rows ever learned (review 584, M7-6): the
/// selection scores, and a target's first solve falls, where the Gram's
/// Kish size reaches a row per coefficient, which under a decay is a row or
/// two later than the count. No layout changed; a kept state is past its
/// first solve, so it loads as it was and continues to the bit of its
/// frozen continuation, and saves bytes that load back the same. The
/// current fixture's state, run from the same rows by this build, scored
/// and solved those first rows otherwise, so a kept state is not held to
/// its bytes. The sets `v64/` and `v67/`. Rule 5's thirty-eighth
/// exception, the user's, 2026-12-01.
const KISH_FLOOR: &[&str] = &["lasso_floor", "lasso_first_period"];

/// The `corrchange` cases whose statistics were replaced with no layout
/// changed (rule 5's twenty-seventh exception, the user's, 2026-11-22:
/// "Switch to the new statistics"; PLAN 553): `monitor` is the linear
/// CUSUM against the grid-corrected critical value, `sequential` the
/// Fisher-`z` detector. A kept state holds no number the old statistics
/// computed -- the span's or the history's rows, the history's correlation
/// and long-run deviation, the monitored rows' sums -- so it loads as it was
/// and goes on under the new statistics, and its frozen continuation, the
/// old statistics', is not what it is held to. What it keeps of the old
/// ones is where they flagged. What is held:
///
/// - `corrchange_monitor`: no span of these rows flagged under either
///   statistic before the save, so the kept state converts to the current
///   fixture's bytes exactly, and goes on to the current fixture's frozen
///   continuation to the bit: every output as this build computes it from
///   the same rows.
/// - `corrchange_sequential`: the old detector last flagged 8 learned rows
///   before the save and the new one 19, so the kept state's cycle began
///   at the old flag, and it is not the current fixture's. It is held to
///   saving bytes that load back to the same, and to its frozen
///   continuation's `weight_sum` to the bit; its reports are the new
///   detector's over the cycle the old one began, which no build reaches
///   from these rows, so no output of them is held to a number.
const NEW_STATISTICS: &[&str] = &["corrchange_monitor", "corrchange_sequential"];

/// The `quantile` cases whose kept states were saved before review 584's
/// warm-up (X2-1), which ends where the fit's predictions are known to
/// within the noise, about two rows a coefficient, where it ended at three:
/// such a state holds no `warm_by_variance` and goes on under the rule it
/// was saved under, to the bit of its frozen continuation, and saves so,
/// so it saves bytes that load back the same, not the current fixture's,
/// whose fit this build reached under the new rule.
const WARM_UP_BY_VARIANCE: &[&str] = &[
    "quantile",
    "quantile_mad",
    "quantile_refit",
    "quantile_refit_done",
    "quantile_refit_span",
];

/// The windowed `ew_class` cases of schema 71 or earlier (rule 5's
/// thirty-second exception, the user's, 2026-11-24: "No concern for
/// continuing differently here"; review 2026-11-23, COV-3): a window's
/// ridge is the prior's weight over the window's weight, `s·W / W_R`, where
/// it was the whole history's share `s`; and since PLAN 584 (M11-1) a unit
/// row at the window's start, `f / W_R`. No layout changed, so a kept state
/// converts to the current fixture's bytes exactly; its frozen
/// continuation, read with the old ridge, is not what it is held to. It
/// goes on as the current fixture does, every output to the bit. Since
/// the integration of review 584 a window's prior is its first learned
/// row's weight, which a window records beside each snapshot (`firsts`)
/// and a kept state holds no record of: it reads the unit row as it was
/// saved under, so it converts to the current fixture's bytes but for the
/// record ([`without_firsts`]), and goes on to the bit as the current
/// fixture does with its record taken out (rule 5's forty-third exception,
/// the user's, 2026-12-02).
const WINDOW_RIDGE: &[&str] = &["ew_class_window"];

/// The cases under a window of clock units whose read is now of the window
/// at the row's own stamp (review 584, CC1: M16-5, M22-3; hard rule 8: the
/// weight a row reports and gates on is that of the rows its fit is read
/// from). `hawkes` and `expectile` reported and gated on the weight before
/// the rows that left at the row; `realized` and `power_variation` read the
/// window as the row before left it. No layout changed, so a kept state
/// converts to the current fixture's bytes exactly; its frozen
/// continuation, read the old way, is not what it is held to: it goes on as
/// the current fixture does, every output to the bit. A continuation that
/// moves by design on a kept state: rule 5's forty-fourth exception, the
/// user's, 2026-12-02.
const WINDOW_AT_STAMP: &[&str] = &[
    "hawkes_clock_window",
    "expectile_clock_window",
    "realized_clock_window",
    "power_variation_clock_window",
];

/// The cases under a window cut from snapshots of a model's running sums
/// (PLAN 688; rule 5's fifty-seventh exception, the user's, 2026-12-09):
/// the window is now cut at the row read, not at the newest row learned, and
/// under a window a solve a learned row brings due runs at the next read.
/// No layout changed for a kept state: it loads with its fit served as it
/// stands (no `fit_age`, read as behind), saves bytes that load back the
/// same, and goes on under the new cut. Its frozen continuation, read at
/// the old cut, is not what it is held to, nor is the current fixture's
/// state, whose solves ran at the reads: each row's weight is the current
/// fixture's continuation's (the same rows in the window at each read), and
/// its predictions are read from the fit it kept until its next solve.
const CUT_AT_READ: &[&str] = &[
    "ar_window",
    "ew_class_fixed_window",
    "ew_class_window",
    "ew_cov_fixed_window",
    "ew_cov_oas_window",
    "ew_cov_window",
    "ewridge_window",
    "lasso_window",
    "marginal_window",
    "marginal_window_lags",
    "marginal_window_lags_joining",
    "spectral_window",
    "vector_ar_window",
];

use per_node::{PER_NODE_INFORMATION, per_node_differs};

/// The other windowed cases with a precision prior whose kept states
/// (schemas 61 to 71) hold no record of a window's first learned rows
/// ([`WINDOW_RIDGE`]): `ew_cov_window`. Such a state reads the unit row it
/// was saved under, so it goes on to its frozen continuation to the bit,
/// and converts to the current fixture's bytes but for the record. Rule
/// 5's forty-third exception, the user's, 2026-12-02, which covers
/// [`WINDOW_RIDGE`]'s kept states' missing record too.
const NO_FIRSTS_RECORD: &[&str] = &["ew_cov_window"];

/// `v` with every window's record of its first learned rows taken out
/// ([`WINDOW_RIDGE`]).
fn without_firsts(v: &rmpv::Value) -> rmpv::Value {
    match v {
        rmpv::Value::Map(m) => rmpv::Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some("firsts"))
                .map(|(k, v)| (k.clone(), without_firsts(v)))
                .collect(),
        ),
        rmpv::Value::Array(a) => rmpv::Value::Array(a.iter().map(without_firsts).collect()),
        v => v.clone(),
    }
}

/// The windowed `marginal` lag cases of schema 71 or earlier (review
/// 2026-11-23, MARG-1, the user's decision of 2026-11-24, "(a), exact"):
/// the lag moments keep, since, the sides now over the rows a lagged one
/// was matched with and their weights, which a kept state holds none of.
/// It loads with them started at 0 (`MarginalLags::start_matching`), and
/// its window reads them once its boundary is a snapshot taken after the
/// load, and the old way until then: so it goes on to its frozen
/// continuation to the bit, and converts to the current fixture's state
/// but for those sides ([`without_matched`]), which the current state
/// holds from its first row.
const MATCHED_FROM_LOAD: &[&str] = &["marginal_window_lags"];

/// The `lasso` cases of schema 71 or earlier (review 584, P7-4; rule 5's
/// forty-first exception, the user's, 2026-12-02): a state keeps its
/// count of coordinate descents, `solve_attempts`, from schema 72, the trials
/// `solve_failures` is drawn from, which a kept state holds none of. It loads
/// with the count at 0 and counts from the load, so it goes on to its frozen
/// continuation to the bit and converts to the current fixture's state but
/// for that count ([`without_attempts`]), which the current state holds from
/// its first row.
const ATTEMPTS_FROM_LOAD: &[&str] = &[
    "lasso",
    "lasso_first_period",
    "lasso_floor",
    "lasso_positive",
    "lasso_window",
];

/// The `kalman` cases of schema 72 whose stream has two rows at one clock
/// instant (PLAN 633; review 2026-12-05, THY-10; the user's U3, "switch"):
/// a state keeps the rows' EW count `wr` beside the instants' `wn` from
/// schema 73, which a kept state holds none of. It loads with `wr` seeded
/// from `wn`, so its readouts at the load read 2.1.0's scale and the rows'
/// count takes over as the rows decay in; every other field goes on to the
/// bit. `kalman_smooth_break`'s first case row steps the clock by 0 after
/// the twenty-one rows its build steps, so its two counts part by that
/// row: it converts to the current fixture's state but for `wr`
/// ([`without_rows_count`]), and its saved `wr` is its `wn`. It emits no
/// forecasts, so its continuation is the frozen one to the bit.
const ROWS_COUNT_FROM_LOAD: &[&str] = &["kalman_smooth_break"];

/// The cases whose rows pass through a re-map past `REMAP_LIMIT`, which
/// 2.2.0 refused whole, keeping `b` and `P` as numbers of the new
/// coordinates, and this build answers by re-opening the slot it cannot
/// carry (PLAN 795; rule 5's eighty-fifth exception, the user's,
/// 2026-12-18). A kept state holds the slot as 2.2.0 left it, pinned, and
/// cannot convert to the current fixture's bytes, whose slot was re-opened
/// on the same rows. It loads, saves bytes that load back the same, and
/// goes on to its frozen continuation to the bit.
const REOPENED_SLOT: &[(u32, &str)] = &[(75, "kalman_smooth_break")];

/// `v` with the rows' EW count taken out of every map
/// ([`ROWS_COUNT_FROM_LOAD`]).
fn without_rows_count(v: &rmpv::Value) -> rmpv::Value {
    match v {
        rmpv::Value::Map(m) => rmpv::Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some("wr"))
                .map(|(k, v)| (k.clone(), without_rows_count(v)))
                .collect(),
        ),
        rmpv::Value::Array(a) => rmpv::Value::Array(a.iter().map(without_rows_count).collect()),
        v => v.clone(),
    }
}

/// The cases of schema 72 that keep what 2.1.0 stored (PLAN 631; review
/// 2026-12-05, THY-04; rule 5's fifty-first exception, the user's,
/// 2026-12-06): from 631 a `dcc` stage does not buffer the row on which a
/// margin starts, its transition row, where 2.1.0 buffered it. A kept state
/// keeps the row it buffered, so its stage's `buffer` holds one row more,
/// and its `since` one more, than the current fixture's, whose stage never
/// took that row; every other field converts. It loads, saves bytes that
/// load back the same, and goes on to its frozen continuation to the bit;
/// it is not held to the current fixture's bytes ([`kept_as_stored`]).
const KEPT_AS_STORED: &[(&str, &[&str])] = &[("dcc_margins_null", &["buffer", "since"])];

/// `ours` with each map entry under one of `keys`, at any depth, taken
/// from `theirs` where the two are maps or lists of one shape: the rest of
/// a kept state against the current fixture's, apart from the fields a
/// [`KEPT_AS_STORED`] case keeps as it stored them.
fn kept_as_stored(ours: &rmpv::Value, theirs: &rmpv::Value, keys: &[&str]) -> rmpv::Value {
    use rmpv::Value;
    match (ours, theirs) {
        (Value::Map(a), Value::Map(b)) if a.len() == b.len() => Value::Map(
            a.iter()
                .zip(b)
                .map(|((ka, va), (kb, vb))| {
                    let moved = ka == kb && ka.as_str().is_some_and(|k| keys.contains(&k));
                    let v = if moved {
                        vb.clone()
                    } else {
                        kept_as_stored(va, vb, keys)
                    };
                    (ka.clone(), v)
                })
                .collect(),
        ),
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => Value::Array(
            a.iter()
                .zip(b)
                .map(|(va, vb)| kept_as_stored(va, vb, keys))
                .collect(),
        ),
        _ => ours.clone(),
    }
}

/// The `quantile` cases of schema 72 (PLAN 651; review 2026-12-05,
/// THY-25; rule 5's forty-ninth exception, the user's, 2026-12-06): a
/// quantile fit's warm-up reads Kish's size of its rows' weights from schema
/// 73, from `wsq`, their squared weights decayed as their count is, which a
/// kept state holds none of and whose rows are gone. It loads without them
/// and goes on under the rule it was saved under, its warm-up reading the
/// rows' count: it goes on to its frozen continuation to the bit and saves
/// bytes that load back the same, `wsq` empty. The case's rows are weighted
/// (0, 0.5, 1 and 2.5), so the current fixture's fit, whose warm-up read
/// Kish's size of them from the first row, is another: a kept state is not
/// held to its bytes. `quantile_uneven` (weights to the eighth power) is
/// 2.1.0's own file of that case, kept since task 793 under the same rule.
const SQUARES_FROM_LOAD: &[&str] = &[
    "quantile",
    "quantile_mad",
    "quantile_refit",
    "quantile_refit_done",
    "quantile_refit_span",
    "quantile_uneven",
];

/// The `expectile` cases of schema 72 under a ridge at a level other than
/// 1/2 (PLAN 678; rule 5's fiftieth exception, the user's, 2026-12-06, on
/// U3, "switch, seeded"): from schema 73 the one pass reads each slope's
/// penalty from its feature's spread at the rows' raw weights, which it
/// keeps (`raw_moments`), where 72 read the spread at the sides' weights its
/// sums hold. A kept state has none and its rows are gone: it loads with
/// them seeded from its sums -- each feature's side-weighted mean and
/// spread -- so its penalty, and its fit, at the load are 2.1.0's; the rows
/// it learns after come in at their raw weights. The rows before the save
/// were fitted under the old penalty, so the current fixture's state, whose
/// rows were fitted under the new one from the first fit, is another: a
/// kept state is held to loading, to its seeded moments being its sums', to
/// saving bytes that load back the same, and to its continuation within
/// [`MOMENTS_SEEDED_BOUND`] of the frozen one (`expectile_ridge_no_intercept`:
/// [`ridge_binding`]).
const MOMENTS_SEEDED: &[&str] = &[
    "expectile",
    "expectile_adaptive",
    "expectile_refit",
    "expectile_refit_clock",
    "expectile_refit_done",
];

/// How far a [`MOMENTS_SEEDED`] case's continuation may part from its
/// frozen one, by [`agree`]'s measure (relative to `1 + |pred|`): at the
/// cases' ridge of 1e-6 the penalty's spread moves the fit by about that
/// share of itself. On these rows the largest gap was 3.7e-6
/// (`expectile_refit_done`; 2.0e-6, 5.2e-7, 3.5e-6 and 3.1e-6 for the
/// others in the list's order), measured 2026-12-06 on macOS arm64; the
/// bound is 2.7 times the largest. `weight_sum` goes on to the bit.
const MOMENTS_SEEDED_BOUND: f64 = 1e-5;

/// `v` with the count of coordinate descents taken out of every map
/// ([`ATTEMPTS_FROM_LOAD`]).
fn without_attempts(v: &rmpv::Value) -> rmpv::Value {
    match v {
        rmpv::Value::Map(m) => rmpv::Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some("solve_attempts"))
                .map(|(k, v)| (k.clone(), without_attempts(v)))
                .collect(),
        ),
        rmpv::Value::Array(a) => rmpv::Value::Array(a.iter().map(without_attempts).collect()),
        v => v.clone(),
    }
}

/// `v` with the sides over the matched rows, and the mark of whether they
/// cover every row, taken out of every map ([`MATCHED_FROM_LOAD`]).
fn without_matched(v: &rmpv::Value) -> rmpv::Value {
    match v {
        rmpv::Value::Map(m) => rmpv::Value::Map(
            m.iter()
                .filter(|(k, _)| !matches!(k.as_str(), Some("matched" | "whole")))
                .map(|(k, v)| (k.clone(), without_matched(v)))
                .collect(),
        ),
        rmpv::Value::Array(a) => rmpv::Value::Array(a.iter().map(without_matched).collect()),
        v => v.clone(),
    }
}

/// The `garch` cases of schema 71 saved within a start that had cleared its
/// buffer: the start's rule of that schema tried at one, two and four times
/// `warm_rows` and then let every row go and buffered afresh, which no
/// count of tries ends now (Fable's W13 review, A2, for `garch`: a try that
/// does not start keeps its rows). The rows let go are not in the state,
/// so no build reaches the current fixture's state from it. It loads as it
/// was, its buffer a first one (its next try at `warm_rows`, at once where
/// it holds them), and goes on under the current rule: held to saving bytes
/// that load back to the same, to its frozen continuation's `weight_sum` to
/// the bit, and to a null wherever that continuation has one, since the
/// start is still waiting. No release wrote such a state: `garch` is new
/// since 2.0.0, whose schema was 67. Rule 5's twenty-eighth exception, the
/// user's, 2026-11-23 (`docs/records/STATE-CONTINUATION.md`).
const KEPT_START: &[&str] = &[
    "garch_egarch",
    "garch_figarch",
    "garch_skewt",
    "garch_started",
    "garch_targeted",
];

/// How far a continuation may part from the one frozen, on a platform other
/// than the writer's: the golden files' tolerance (`tests/golden.rs`).
const TOL: f64 = 1e-12;

const REGENERATE: &str = "PRINT_STATE_FIXTURES=1 cargo test -p rheon-core --test state_fixtures";

fn regenerating() -> bool {
    std::env::var("PRINT_STATE_FIXTURES").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The cases `PRINT_STATE_FIXTURES` names: `None` for `1`, every case;
/// otherwise its comma-separated case names, so a fixer who changed one
/// model rewrites that model's files and no other.
fn named_cases() -> Option<Vec<String>> {
    let v = std::env::var("PRINT_STATE_FIXTURES").ok()?;
    (v != "1").then(|| v.split(',').map(|n| n.trim().to_owned()).collect())
}

/// Whether the fixture written for `case`, as this build compiled it in,
/// is still what the case gives: the same state bytes, and a continuation
/// within the bound a reader on another writer's platform is held to
/// (exact on the writer's own). Such a file is left as written, its writer
/// and its last bits with it, when every case is regenerated (review X5-11).
fn still_holds(case: &Case) -> bool {
    let Some(f) = frozen::ALL.iter().find(|f| f.name == case.name) else {
        return false;
    };
    if PER_NODE_INFORMATION.contains(&f.name) {
        return per_node_differs(case, f).is_none();
    }
    let (m, _) = saved(case);
    if named(&m.state()) != f.bytes() {
        return false;
    }
    let Ok(mut m) = load(case, &f.bytes()) else {
        return false;
    };
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    f.rows().iter().zip(f.outs()).all(|(row, want)| {
        let got = m.step(row);
        got.pred.len() == want.pred.len()
            && got.extra.len() == want.extra.len()
            && got
                .pred
                .iter()
                .zip(&want.pred)
                .chain([(&got.n_eff, &want.n_eff)])
                .chain(got.extra.iter().zip(&want.extra))
                .all(|(g, w)| agree(*g, *w, tol))
    })
}

fn case_of(f: &Fixture) -> Case {
    all()
        .into_iter()
        .find(|c| c.name == f.name)
        .unwrap_or_else(|| {
            panic!(
                "{}: no case of that name; regenerate with `{REGENERATE}`",
                f.name
            )
        })
}

/// A frozen continuation as PLAN 584's rules make it, number by number:
/// `hawkes` reports an intensity at or above 0, and a node with no event in
/// the observation is struck from the system, its intensity 0 where every
/// intensity was null (M16-4, M16-7); `corrchange` reports a null `flag`
/// (and `n_flagged`) where no statistic or no critical value was tested,
/// and no critical value where a window holds fewer than two rows (M15-6,
/// M15-10). Every other case and number is the frozen one.
fn moved_584(name: &str, got: &Out, want: &Out) -> Out {
    let mut out = want.clone();
    if name.starts_with("hawkes") {
        for (w, g) in out.pred.iter_mut().zip(&got.pred) {
            if (w.is_nan() && *g == 0.0) || *w < 0.0 {
                *w = 0.0;
            } else if w.is_nan() && g.is_finite() && *g >= 0.0 {
                // A struck node beside it: the others' intensities are
                // identified now, where all were null.
                *w = *g;
            }
        }
    }
    if name.starts_with("corrchange") && out.pred.len() >= 5 {
        let tested = out.pred[0].is_finite() && out.pred[1].is_finite();
        if !tested && got.pred[2].is_nan() {
            out.pred[2] = f64::NAN;
            if out.pred.len() > 5 {
                out.pred[5] = f64::NAN;
            }
        }
        if out.pred[1].is_infinite() && got.pred[1].is_nan() {
            out.pred[1] = f64::NAN;
        }
    }
    out
}

fn same_out(what: &str, got: &Out, want: &Out, tol: f64) {
    same_out_by(what, got, want, |_| tol);
}

/// [`same_out`], each number `i` (the predictions', then `n_eff`, then the
/// extras') within its own `tol(i)`.
fn same_out_by(what: &str, got: &Out, want: &Out, tol: impl Fn(usize) -> f64) {
    let pairs = got
        .pred
        .iter()
        .zip(&want.pred)
        .chain([(&got.n_eff, &want.n_eff)])
        .chain(got.extra.iter().zip(&want.extra));
    assert_eq!(
        (got.pred.len(), got.extra.len()),
        (want.pred.len(), want.extra.len()),
        "{what}: the row reports another number of slots"
    );
    for (i, (g, w)) in pairs.enumerate() {
        assert!(
            agree(*g, *w, tol(i)),
            "{what}, number {i}: got {g:e} ({:#018x}), frozen {w:e} ({:#018x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

#[test]
fn every_fixture_goes_on_to_the_bit() {
    if regenerating() {
        return;
    }
    for f in frozen::ALL {
        let case = case_of(f);
        // The file is the schema and the model's variant it names, and
        // `load` (decode, then `restore`) takes it.
        let s: State = rheon_testkit::decode_state(&f.bytes())
            .unwrap_or_else(|e| panic!("{}: the bytes do not decode: {e}", f.name));
        assert_eq!(s.schema_version, f.schema, "{}", f.name);
        let variant = format!("{:?}", s.model);
        assert!(
            variant.starts_with(&format!("{}(", f.variant)),
            "{}: a state of {}",
            f.name,
            variant.split('(').next().unwrap()
        );
        let mut m = load(&case, &f.bytes()).unwrap_or_else(|e| panic!("{}: {e}", f.name));
        let tol = if f.writer == writer() { 0.0 } else { TOL };
        for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
            let got = m.step(row);
            same_out(
                &format!("{}, row {i} after the save", f.name),
                &got,
                &want,
                tol,
            );
        }
    }
}

#[test]
fn every_fixture_saves_its_bytes_again() {
    if regenerating() {
        return;
    }
    for f in frozen::ALL {
        let case = case_of(f);
        let bytes = f.bytes();
        let m = load(&case, &bytes).unwrap_or_else(|e| panic!("{}: {e}", f.name));
        assert!(
            named(&m.state()) == bytes,
            "{}: the state restored from the fixture saves other bytes",
            f.name
        );
    }
}

/// The `.rs` files directly in `dir`, counted: what `build.rs` discovers
/// there, read again at run time, so a test binary built before a fixture
/// was added or removed is caught rather than trusted.
fn fixtures_on_disk(dir: &Path) -> Result<usize, String> {
    Ok(std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "rs"))
        .count())
}

/// The set a kept schema has on disk: the fixtures under `dir/v<schema>/`,
/// counted; or why there is none.
fn set_on_disk(dir: &Path, schema: u32) -> Result<usize, String> {
    let set = dir.join(format!("v{schema}"));
    if !set.is_dir() {
        return Err(format!(
            "schema {schema} has no set under {}: a kept schema keeps its fixtures there",
            set.display()
        ));
    }
    match fixtures_on_disk(&set)? {
        0 => Err(format!(
            "schema {schema}: {} holds no fixture",
            set.display()
        )),
        n => Ok(n),
    }
}

/// The schema of the current set: the one every fixture in it was written
/// at.
fn current_schema() -> u32 {
    let schemas: Vec<u32> = frozen::ALL.iter().map(|f| f.schema).collect();
    assert!(
        !schemas.is_empty(),
        "no current fixture was discovered under {}: regenerate with `{REGENERATE}`",
        dir().display()
    );
    assert!(
        schemas.iter().all(|s| *s == schemas[0]),
        "one schema a set: {schemas:?}"
    );
    schemas[0]
}

/// Every schema this build claims to load has its fixtures, and every
/// fixture is of a schema it loads: so `SCHEMA_VERSION` cannot move without
/// a set of its own, and `MIN_SCHEMA_VERSION` cannot sit below the oldest
/// set kept. A kept schema's set is on disk, under `v<N>/`, every fixture
/// in it of schema `N`, and each set compiled in holds every file its
/// directory does (review round 5, D2; discovery, task 281 (4)).
#[test]
fn the_fixtures_cover_the_schemas_this_build_loads() {
    if regenerating() {
        return;
    }
    let schema = current_schema();
    assert_eq!(
        schema, SCHEMA_VERSION,
        "SCHEMA_VERSION is {SCHEMA_VERSION} and the frozen state fixtures are of {schema}: a \
         layout change ships its fixtures. Before 1.0, regenerate them with `{REGENERATE}` and \
         raise MIN_SCHEMA_VERSION (and the bank's minimum) to the new schema; from 1.0, keep \
         this set as the previous schema's (the module doc), write its loader, then regenerate"
    );
    assert_eq!(
        fixtures_on_disk(&dir()),
        Ok(frozen::ALL.len()),
        "the current set compiled in is not the files on disk: rebuild the test"
    );
    let previous = previous();
    let covered: Vec<u32> = previous.iter().copied().chain([schema]).collect();
    // The schemas a release carried and the current one: a schema between
    // two releases is refused (`loads_schema`), and keeps no set.
    let claimed: Vec<u32> = (MIN_SCHEMA_VERSION..=SCHEMA_VERSION)
        .filter(|v| loads_schema(*v))
        .collect();
    assert_eq!(
        claimed, covered,
        "this build loads schemas {claimed:?} (each a release carried, and the current one) and \
         fixtures cover {covered:?}: each schema it loads needs a frozen set, held to its \
         loader, and a schema no release carried keeps none (copy the current set to v<N>/ \
         only when N is in RELEASED_SCHEMA_VERSIONS)"
    );
    for v in MIN_SCHEMA_VERSION..SCHEMA_VERSION {
        assert_eq!(
            loads_schema(v),
            RELEASED_SCHEMA_VERSIONS.contains(&v),
            "schema {v}: this build loads exactly the released schemas before the current one"
        );
    }
    for (schema, set) in &previous_sets() {
        let on_disk = set_on_disk(&dir(), *schema).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            on_disk,
            set.len(),
            "schema {schema}: v{schema}/ holds {on_disk} fixtures and {} were compiled in",
            set.len()
        );
        for f in *set {
            assert_eq!(
                f.schema, *schema,
                "v{schema}/{}.rs is another schema's",
                f.name
            );
        }
    }
}

/// How many fixtures each kept schema's set holds, frozen when the set was
/// copied (review S4). The kept sets are the only test of an old schema's
/// loader, and the checks above hold only that a set is not empty and
/// that what was compiled in is what is on disk, so a deleted file or a
/// partial copy passed. A new kept set adds its line here, with the count
/// of the current set it was copied from. Only a schema a release carried
/// keeps a set (the user, 2026-12-18; task 791): the sets of 65, 66, 68 to
/// 71, 73 and 74, which development builds alone wrote, were deleted, and
/// a state of those schemas is refused by its number.
const KEPT_COUNTS: &[(u32, usize)] = &[
    (61, 41),
    (62, 42),
    (63, 47),
    (64, 78),
    (67, 84),
    (72, 321),
    (75, 394),
];

/// The names one set holds that the next does not, each set given as a
/// label and its fixtures' names, oldest first: a later set is copied from
/// the current one, which only gains cases, so each set holds every name
/// of the one before it.
fn names_dropped(sets: &[(String, Vec<&str>)]) -> Vec<String> {
    let mut out = Vec::new();
    for pair in sets.windows(2) {
        let (old, new) = (&pair[0], &pair[1]);
        for name in &old.1 {
            if !new.1.contains(name) {
                out.push(format!("{}/{name}.rs is not in {}", old.0, new.0));
            }
        }
    }
    out
}

/// Each kept set is whole: its count is the one frozen in [`KEPT_COUNTS`],
/// and its names hold every name of the set before it, the current set
/// every name of the newest kept one (review S4).
#[test]
fn every_kept_set_is_whole() {
    if regenerating() {
        return;
    }
    let sets = previous_sets();
    let counts: Vec<(u32, usize)> = sets.iter().map(|(s, set)| (*s, set.len())).collect();
    assert_eq!(
        counts, KEPT_COUNTS,
        "the kept sets' counts of fixtures (schema, count) are not the frozen ones: a kept \
         file was deleted or added. A new kept set adds its line to KEPT_COUNTS"
    );
    let names = |set: &[&Fixture]| set.iter().map(|f| f.name).collect::<Vec<&str>>();
    let mut chain: Vec<(String, Vec<&str>)> = sets
        .iter()
        .map(|(s, set)| (format!("v{s}"), names(set)))
        .collect();
    chain.push(("the current set".to_owned(), names(frozen::ALL)));
    let dropped = names_dropped(&chain);
    assert!(
        dropped.is_empty(),
        "each set holds every case of the set before it:\n{}",
        dropped.join("\n")
    );
}

/// The chain check on its own: a name the next set lacks is named.
#[test]
fn a_set_missing_a_case_of_the_one_before_is_named() {
    let set = |label: &str, names: &[&'static str]| (label.to_owned(), names.to_vec());
    let whole = [
        set("v1", &["a", "b"]),
        set("v2", &["a", "b", "c"]),
        set("now", &["a", "b", "c", "d"]),
    ];
    assert!(names_dropped(&whole).is_empty());
    let partial = [
        set("v1", &["a", "b"]),
        set("v2", &["a", "c"]),
        set("now", &["a", "c"]),
    ];
    assert_eq!(names_dropped(&partial), ["v1/b.rs is not in v2"]);
}

/// The on-disk check behind the coverage test, proven on a directory of
/// its own (review round 5, D2): a schema with no set, or an empty one, is
/// refused; a set with fixtures passes and is counted.
#[test]
fn a_kept_schema_without_its_set_on_disk_is_refused() {
    let root =
        std::env::temp_dir().join(format!("rheon-state-fixture-sets-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let missing = set_on_disk(&root, 44).unwrap_err();
    assert!(
        missing.contains("schema 44 has no set") && missing.contains("v44"),
        "{missing}"
    );
    let set = root.join("v44");
    std::fs::create_dir_all(&set).unwrap();
    std::fs::write(set.join("notes.txt"), "not a fixture\n").unwrap();
    let empty = set_on_disk(&root, 44).unwrap_err();
    assert!(empty.contains("no fixture"), "{empty}");
    std::fs::write(set.join("ewridge.rs"), "// a fixture\n").unwrap();
    assert_eq!(set_on_disk(&root, 44), Ok(1));
    std::fs::write(set.join("sgd.rs"), "// a fixture\n").unwrap();
    assert_eq!(set_on_disk(&root, 44), Ok(2));
    assert!(set_on_disk(&root, 43).is_err(), "another schema has no set");
    std::fs::remove_dir_all(&root).unwrap();
}

/// Each kept schema's fixtures, held to the loader the change after it
/// shipped (the module doc; review round 5, D1 and D2): every one loads,
/// goes on to the bit against its own frozen continuation -- as it did
/// when written -- and, loaded then saved, writes the current schema's
/// fixture bytes of the same case: the same case over the same rows, so
/// the converted state is the one this build writes, field for field (the
/// exact-conversion check), where the two files share a writer: a libm
/// bit in a decayed sum differs by platform. Nothing to run before 1.0,
/// where no set is kept.
#[test]
fn every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes() {
    if regenerating() {
        return;
    }
    for (schema, set) in previous_sets() {
        assert!(!set.is_empty(), "schema {schema}: an empty set");
        for f in set {
            let what = format!("v{schema}/{}", f.name);
            assert_eq!(f.schema, schema, "{what}: a fixture of schema {}", f.schema);
            let case = case_of(f);
            let mut m = load(&case, &f.bytes()).unwrap_or_else(|e| {
                panic!("{what}: the state does not load through this build's loader: {e}")
            });
            let current = frozen::ALL
                .iter()
                .find(|c| c.name == f.name)
                .unwrap_or_else(|| {
                    panic!("{what}: the current set has no fixture of that case; a kept case stays")
                });
            // The exact conversion compares bytes, and a libm bit in a
            // decayed sum differs by platform: it is held where the case's
            // kept fixture and its current one share a writer, and skipped
            // with a note where they do not, so the current set can be
            // regenerated on another platform (review X5-11).
            let same_writer = current.writer == f.writer;
            if !same_writer {
                eprintln!(
                    "{what}: written on {}, the current fixture on {}: the exact conversion \
                     is not checked for this case",
                    f.writer, current.writer
                );
            }
            let windowed = holds_a_window(&f.bytes());
            let moved = MOVED.iter().find(|(n, _)| *n == f.name).map(|&(_, b)| b);
            let renumbered = RENUMBERED
                .iter()
                .find(|(n, _, _)| *n == f.name && schema < 66)
                .map(|(_, b, slots)| (*b, slots.clone()));
            let within = CONTINUES_WITHIN
                .iter()
                .find(|(n, _, _)| *n == f.name)
                .map(|(_, b, slots)| (*b, slots.clone()))
                .or_else(|| renumbered.clone());
            // Seeded by the `lloyd` rule before task 278 (plain k-means++
            // starts, ten Lloyd passes): the rule since finds the same
            // centres in another order (the doc above `previous`).
            let reseeded = f.name == "kmeans_warming";
            // A `full` or `diag` `hmm` of 69 or earlier goes on under the
            // prior ([`UNDER_THE_PRIOR`]).
            let under_prior = schema < 70 && UNDER_THE_PRIOR.contains(&f.name);
            // A `deco` of 71 or earlier restarts its level ([`RESTARTED_LEVEL`]).
            let restarted = schema < 72 && RESTARTED_LEVEL.contains(&f.name);
            // A `garch` of 71 within a start that cleared its rows goes on
            // under the current start rule ([`KEPT_START`]).
            let kept_start = schema < 72 && KEPT_START.contains(&f.name);
            // A `quantile` of 71 or earlier keeps its warm-up's rule
            // ([`WARM_UP_BY_VARIANCE`]).
            let warm_rule_kept = schema < 72 && WARM_UP_BY_VARIANCE.contains(&f.name);
            // A weighted `sgd` or `pa` under `standardize` of 68 or earlier
            // reads its rows in the stream's own unit of weight since review
            // C1 ([`READ_ANEW`]); a set of 69 was written by C1's read.
            let read_anew = READ_ANEW
                .iter()
                .find(|(n, _)| *n == f.name && schema < 69)
                .map(|&(_, b)| b);
            let kept = rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap();
            let fresh = started_fresh(f.name, schema);
            if CUT_AT_READ.contains(&f.name) {
                // Rule 5's fifty-seventh exception ([`CUT_AT_READ`]).
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let tol = if current.writer == writer() && schema >= 65 {
                    0.0
                } else {
                    TOL
                };
                let mut moved = 0.0f64;
                for (i, ((row, frozen), now)) in f
                    .rows()
                    .iter()
                    .zip(f.outs())
                    .zip(current.outs())
                    .enumerate()
                {
                    let got = m.step(row);
                    assert!(
                        agree(got.n_eff, now.n_eff, tol),
                        "{what}, row {i} after the save: weight_sum {} against the current \
                         fixture's {}",
                        got.n_eff,
                        now.n_eff
                    );
                    for (g, w) in got.pred.iter().zip(&frozen.pred) {
                        if g.is_finite() && w.is_finite() {
                            moved = moved.max((g - w).abs() / (1.0 + w.abs()));
                        }
                    }
                }
                eprintln!("{what}: moved from its frozen continuation by at most {moved:e}");
                continue;
            }
            if prior_at_read::kept(schema, f.name) {
                prior_at_read::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            if sequential_level::kept(schema, f.name) {
                sequential_level::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            if hst_reference_weight::kept(schema, f.name) {
                hst_reference_weight::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            if own_size_788::kept(schema, f.name) {
                own_size_788::check(&case, &mut m, f, current, &what);
                continue;
            }
            if glm_own_size::kept(schema, f.name) {
                glm_own_size::check(&case, &mut m, f, schema, &what);
                continue;
            }
            if quantile_conquer::kept(schema, f.name) {
                quantile_conquer::check(&case, &mut m, f, schema, &what);
                continue;
            }
            if refit_decay::kept(schema, f.name) {
                refit_decay::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            if far_sums::kept(schema, f.name) {
                far_sums::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            if tied_pooled::kept(schema, f.name) {
                tied_pooled::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            if ridge_binding::kept(schema, f.name) {
                ridge_binding::check(&case, &mut m, f, current, &what);
                continue;
            }
            if spectral_counts::kept(schema, f.name) {
                spectral_counts::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            if spectral_level_kept::kept(schema, f.name) {
                spectral_level_kept::check(&case, &mut m, f, current, same_writer, &what);
                continue;
            }
            // A `holt` of 61-63 keeps no line fit (the doc above `previous`).
            if fresh {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                started_fresh_rule(&kept, &decode(&saved), &decode(&current.bytes()), &what);
            } else if under_prior || restarted || kept_start || warm_rule_kept {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                if restarted {
                    restarted_level_rule(&kept, &decode(&saved), &decode(&current.bytes()), &what);
                } else if under_prior {
                    under_the_prior_rule(&kept, &decode(&saved), &what);
                }
            } else if f.name == "kmeans" || f.name == "holt" {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
            } else if schema <= 64
                && (sketches(&kept, "anchor") > 0 || holds_for_a_refit(&current.bytes()))
            {
                kept_scale_rule(&case, &kept, &named(&m.state()), &what);
            } else if (windowed && schema < 65) || moved.is_some() {
                // A window's snapshots from before task 275 carry no running
                // products (the doc above `previous`): converted, they say
                // so, and the state saves bytes that load back to the same.
                // A moved case's (`MOVED`) state is the old arithmetic's,
                // and saves bytes that load back to the same.
                let saved = named(&m.state());
                assert_eq!(holds_a_window(&saved), windowed, "{what}: the window");
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                // A window's converted ring lacks the running products, as
                // above, so a windowed case is not held field for field.
                if let Some(bound) = moved.filter(|_| !windowed) {
                    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                    let at = |path: &str| moved_bound_at(f.name, bound, path);
                    if renumbered.is_some() {
                        // A window of 65 or earlier: its count is the
                        // ring's length ([`RENUMBERED`]), and its floats are
                        // within the bound.
                        renumbered_rule(&saved, &current.bytes(), &at, &what);
                    } else if schema <= 71 && ATTEMPTS_FROM_LOAD.contains(&f.name) {
                        // The count of descents starts at the load
                        // ([`ATTEMPTS_FROM_LOAD`]).
                        same_but_floats(
                            &without_attempts(&decode(&saved)),
                            &without_attempts(&decode(&current.bytes())),
                            &at,
                            &what,
                        );
                    } else {
                        same_but_floats(&decode(&saved), &decode(&current.bytes()), &at, &what);
                    }
                }
            } else if read_anew.is_some() {
                // Its state is the old read's, not the current fixture's
                // (whose rows before the save were read anew), so it is held
                // to saving bytes that load back to the same.
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
            } else if schema <= 71 && KISH_FLOOR.contains(&f.name) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
            } else if schema <= 70 && COUNTED_ZERO_WEIGHT.contains(&f.name) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                counted_zero_weight_rule(&saved, &current.bytes(), &what);
            } else if NEW_STATISTICS.contains(&f.name) && named(&m.state()) != current.bytes() {
                // The old detector's cycle ([`NEW_STATISTICS`]): the
                // sequential case alone, its state the kept one's.
                assert_eq!(f.name, "corrchange_sequential", "{what}: converts exactly");
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
            } else if schema < 72 && MATCHED_FROM_LOAD.contains(&f.name) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                assert_eq!(
                    without_matched(&decode(&saved)),
                    without_matched(&decode(&current.bytes())),
                    "{what}: converted, but for the sides over the matched rows"
                );
            } else if schema <= 71 && rules_before_584(f.name) {
                // Kept under the rules it was saved under
                // ([`rules_before_584`]): held to loading back the same.
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                assert!(saved != current.bytes(), "{what}: now converts exactly");
            } else if kalman_discount::kept(schema, f.name) {
                kalman_discount::tier_a(&case, &named(&m.state()), &current.bytes(), &what);
            } else if REOPENED_SLOT.contains(&(schema, f.name)) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                assert!(saved != current.bytes(), "{what}: now converts exactly");
            } else if schema == 72 && ROWS_COUNT_FROM_LOAD.contains(&f.name) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                let (ours, theirs) = (decode(&saved), decode(&current.bytes()));
                assert_eq!(
                    without_rows_count(&ours),
                    without_rows_count(&theirs),
                    "{what}: converted, but for the rows' count"
                );
                let count = |v: &rmpv::Value, key: &str| at(v, &["model", "Kalman", key]).cloned();
                assert_eq!(count(&ours, "wr"), count(&ours, "wn"), "{what}: seeded");
                assert_ne!(
                    count(&ours, "wr"),
                    count(&theirs, "wr"),
                    "{what}: now converts exactly"
                );
            } else if schema == 72 && MOMENTS_SEEDED.contains(&f.name) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let ours = rmpv::decode::read_value(&mut &saved[..]).unwrap();
                moments_seeded_rule(&kept, &ours, &what);
                assert!(saved != current.bytes(), "{what}: now converts exactly");
            } else if let Some((_, keys)) = KEPT_AS_STORED
                .iter()
                .find(|(name, _)| schema == 72 && *name == f.name)
            {
                // Rule 5's fifty-first exception: the state keeps what 2.1.0
                // stored, and is held to it alone.
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                assert!(saved != current.bytes(), "{what}: now converts exactly");
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                let encode = |v: &rmpv::Value| {
                    let mut out = Vec::new();
                    rmpv::encode::write_value(&mut out, v).unwrap();
                    out
                };
                let theirs = decode(&current.bytes());
                assert!(
                    encode(&kept_as_stored(&decode(&saved), &theirs, keys)) == encode(&theirs),
                    "{what}: converted, but for {keys:?}"
                );
            } else if schema == 72 && SQUARES_FROM_LOAD.contains(&f.name) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let ours = rmpv::decode::read_value(&mut &saved[..]).unwrap();
                assert!(
                    at(&ours, &["model", "Robust", "wsq"])
                        .and_then(|v| v.as_array())
                        .is_some_and(|v| v.is_empty()),
                    "{what}: the count kept"
                );
                assert!(saved != current.bytes(), "{what}: now converts exactly");
            } else if schema <= 71 && ATTEMPTS_FROM_LOAD.contains(&f.name) {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                assert_eq!(
                    without_attempts(&decode(&saved)),
                    without_attempts(&decode(&current.bytes())),
                    "{what}: converted, but for the count of descents"
                );
            } else if schema <= 71 && MOMENTS_GAP.contains(&f.name) {
                // The moments' gap ([`MOMENTS_GAP`]): today's reading, held
                // to loading back the same.
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                assert!(saved != current.bytes(), "{what}: now converts exactly");
            } else if schema < 72
                && (WINDOW_RIDGE.contains(&f.name) || NO_FIRSTS_RECORD.contains(&f.name))
            {
                // No record of the first rows ([`WINDOW_RIDGE`]): converted
                // but for it, and held to loading back the same.
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                assert_eq!(
                    without_firsts(&decode(&saved)),
                    without_firsts(&decode(&current.bytes())),
                    "{what}: converted, but for the record of the first rows"
                );
            } else if kish::kept_73(schema, f.name) {
                kish::tier_a(&case, &named(&m.state()), &current.bytes(), &what);
            } else if ftrl_aged::kept(schema, f.name) {
                ftrl_aged::tier_a(&case, &named(&m.state()), &current.bytes(), &what);
            } else if glm_first_rows::kept(schema, f.name) {
                glm_first_rows::tier_a(&case, &named(&m.state()), &current.bytes(), &what);
            } else if schema == 72 && w2_seeded_bound(f.name).is_some() {
                let saved = named(&m.state());
                let again = load(&case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    named(&again.state()) == saved,
                    "{what}: saved, loaded, saved"
                );
                let ours = rmpv::decode::read_value(&mut &saved[..]).unwrap();
                // A state whose leaves hold no observers at the save (the
                // capped regressor's) has no `w2` to seed.
                assert_eq!(
                    w2_seeded_rule(&ours, &what) > 0,
                    holds_observers(&ours),
                    "{what}: a w2 seeded wherever observers are kept"
                );
                assert!(saved != current.bytes(), "{what}: now converts exactly");
            } else if faded::kept(schema, f.name) {
                faded::tier_a(&case, &named(&m.state()), &current.bytes(), &what);
            } else if realized_bv::kept(schema, f.name) {
                realized_bv::tier_a(&case, &named(&m.state()), &current.bytes(), &what);
            } else if renumbered.is_some() {
                renumbered_rule(&named(&m.state()), &current.bytes(), &|_| 0.0, &what);
            } else if same_writer {
                assert!(
                    named(&m.state()) == current.bytes(),
                    "{what}: loaded, the state does not save the current schema's fixture bytes \
                     of the same case: the loader converts it to another state than this build \
                     reaches from the same rows"
                );
            }
            let tol = if f.writer == writer() { 0.0 } else { TOL };
            let mut relabel: Vec<(u64, u64)> = Vec::new();
            let mut relearned = false;
            // Under the new statistics ([`NEW_STATISTICS`]): a state that
            // converts to the current fixture's goes on as that fixture does,
            // every output to the bit; one that does not, by its frozen
            // `weight_sum`.
            let new_statistics = NEW_STATISTICS.contains(&f.name);
            let exact = new_statistics && named(&m.state()) == current.bytes();
            // Read at the row's stamp ([`WINDOW_AT_STAMP`]): converted to the
            // current fixture's bytes, it goes on as that fixture does.
            let at_stamp = schema < 72 && WINDOW_AT_STAMP.contains(&f.name);
            if at_stamp {
                assert!(
                    named(&m.state()) == current.bytes(),
                    "{what}: converts to the current fixture's bytes"
                );
            }
            // The window's ridge ([`WINDOW_RIDGE`]): as the current fixture
            // does with its record of the first rows taken out.
            let window_ridge = schema < 72 && WINDOW_RIDGE.contains(&f.name);
            let current_outs = if window_ridge {
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                let mut bytes = Vec::new();
                rmpv::encode::write_value(&mut bytes, &without_firsts(&decode(&current.bytes())))
                    .unwrap();
                let mut c = load(&case, &bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
                f.rows().iter().map(|row| c.step(row)).collect()
            } else {
                current.outs()
            };
            let mut brier = brier::Kept::of(schema, f, &case, &what);
            let ftrl_moved = ftrl_aged::kept(schema, f.name);
            let mut ftrl_worst = 0.0f64;
            let kalman_moved = kalman_discount::kept(schema, f.name);
            let mut kalman_worst = 0.0f64;
            for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
                if ftrl_moved {
                    let got = m.step(row);
                    ftrl_aged::check_row(
                        &got,
                        &want,
                        tol,
                        &mut ftrl_worst,
                        &format!("{what}, row {i} after the save"),
                    );
                    continue;
                }
                if kalman_moved {
                    let got = m.step(row);
                    kalman_discount::check_row(
                        &got,
                        &want,
                        tol,
                        &mut kalman_worst,
                        &format!("{what}, row {i} after the save"),
                    );
                    continue;
                }
                if let Some(b) = brier.as_mut() {
                    b.row(&m.step(row), row, &want, &format!("{what}, row {i}"));
                    continue;
                }
                if window_ridge {
                    let got = m.step(row);
                    let tol = if current.writer == writer() { 0.0 } else { TOL };
                    // A ring from before the running products (schema 61
                    // to 64) reads in its last bits as a fresh run's does.
                    let tol = if windowed && schema < 65 && i > 0 {
                        tol.max(TOL)
                    } else {
                        tol
                    };
                    same_out(
                        &format!("{what}, row {i} after the save"),
                        &got,
                        &current_outs[i],
                        tol,
                    );
                    continue;
                }
                if at_stamp {
                    let got = m.step(row);
                    let tol = if current.writer == writer() { 0.0 } else { TOL };
                    same_out(
                        &format!("{what}, row {i} after the save"),
                        &got,
                        &current_outs[i],
                        tol,
                    );
                    continue;
                }
                if new_statistics {
                    let got = m.step(row);
                    let what = format!("{what}, row {i} after the save");
                    if exact {
                        let tol = if current.writer == writer() { 0.0 } else { TOL };
                        same_out(&what, &got, &current_outs[i], tol);
                    } else {
                        assert!(agree(got.n_eff, want.n_eff, tol), "{what}: weight_sum");
                    }
                    continue;
                }
                if reseeded {
                    let got = m.step(row);
                    let (g, w) = (got.pred[0], want.pred[0]);
                    if !(g.is_nan() && w.is_nan()) {
                        let pair = (w.to_bits(), g.to_bits());
                        assert!(
                            relabel.iter().all(|&(a, b)| (a == pair.0) == (b == pair.1)),
                            "{what}, row {i} after the save: label {w} read as {g}, not one \
                             relabelling of the frozen labels ({relabel:?})"
                        );
                        relabel.push(pair);
                    }
                    let mut want = want.clone();
                    want.pred[0] = g;
                    same_out(&format!("{what}, row {i} after the save"), &got, &want, tol);
                    continue;
                }
                // Under a window, the first read is the saved state's to the
                // bit; once a snapshot taken after the load is the boundary,
                // its products decay it, and the reads part from the old
                // build's in their last bits, as a fresh run's do.
                let tol = if windowed && schema < 65 && i > 0 {
                    tol.max(TOL)
                } else {
                    tol
                };
                let base = read_anew.map_or(tol, |b| tol.max(b));
                // Seeded moments ([`MOMENTS_SEEDED`]): the predictions within
                // the bound, `weight_sum` (the last number) to the bit.
                let seeded = schema == 72 && MOMENTS_SEEDED.contains(&f.name);
                let w2_seeded = w2_seeded_bound(f.name).filter(|_| schema == 72);
                let tol = moved.map_or(base, |b| base.max(b));
                let got = m.step(row);
                // A `garch` of before the horizons reported one forecast
                // (3 slots a target); this build reports its sum beside it
                // (4), which the old build did not, so the sums are dropped
                // from every comparison below and the rest goes on to the
                // bit (`narrowed`).
                let one_horizon = f.variant == "Garch"
                    && schema <= 71
                    && got.pred.len() == want.pred.len() / 3 * 4
                    && got.pred.len() != want.pred.len();
                let got = if one_horizon { narrowed(&got) } else { got };
                if fresh {
                    let what = format!("{what}, row {i} after the save");
                    assert!(agree(got.n_eff, want.n_eff, tol), "{what}: weight_sum");
                    assert_eq!(got.pred.len(), want.pred.len(), "{what}");
                    for (g, w) in got.pred.iter().zip(&want.pred) {
                        assert_eq!(g.is_nan(), w.is_nan(), "{what}: {g} against {w}");
                        if w.is_finite() {
                            let rel = (g - w).abs() / w.abs().max(1.0);
                            assert!(rel <= STARTED_FRESH_BOUND, "{what}: {g} against {w}");
                        }
                    }
                    continue;
                }
                if restarted {
                    // `weight_sum` and `u` to the bit; `rho` and `loglik` null
                    // until the level relearns, then numbers.
                    let what = format!("{what}, row {i} after the save");
                    assert!(agree(got.n_eff, want.n_eff, tol), "{what}: weight_sum");
                    assert_eq!(got.pred.len(), 3, "{what}: an unblocked case");
                    assert!(agree(got.pred[0], want.pred[0], tol), "{what}: u");
                    relearned |= got.pred[1].is_finite();
                    assert_eq!(
                        got.pred[1].is_finite(),
                        relearned,
                        "{what}: rho {}",
                        got.pred[1]
                    );
                    if got.pred[1].is_nan() {
                        assert!(got.pred[2].is_nan(), "{what}: loglik without a level");
                    }
                    continue;
                }
                if under_prior || kept_start {
                    // `weight_sum` to the bit, and a number wherever the
                    // frozen continuation has one (and, for a kept start,
                    // nowhere else either: it still waits).
                    let what = format!("{what}, row {i} after the save");
                    assert!(agree(got.n_eff, want.n_eff, tol), "{what}: weight_sum");
                    assert_eq!(got.pred.len(), want.pred.len(), "{what}");
                    for (g, w) in got.pred.iter().zip(&want.pred) {
                        assert_eq!(g.is_nan(), w.is_nan(), "{what}: {g} against {w}");
                    }
                    continue;
                }
                if let Some((_, slots)) = &within {
                    assert!(
                        slots.end <= got.pred.len(),
                        "{what}: CONTINUES_WITHIN names slots past the predictions"
                    );
                }
                // PLAN 584's moves of what a row reports, each by its rule
                // ([`moved_584`]): the frozen number is mapped to what the
                // rule makes of it, and the rest held as before.
                let want = moved_584(f.name, &got, &want);
                let (want, _) = glm_first_rows::cut_withheld(schema, f.name, &got, &want);
                let want = &want;
                same_out_by(
                    &format!("{what}, row {i} after the save"),
                    &got,
                    want,
                    |n| {
                        // A moved case's bound on the slots it covers
                        // ([`MOVED_ONLY`]), the unmoved tolerance elsewhere.
                        let tol = moved.map_or(tol, |b| moved_slot_bound(f.name, b, base, n));
                        let tol = if seeded && n < got.pred.len() {
                            tol.max(MOMENTS_SEEDED_BOUND)
                        } else if let Some(b) = w2_seeded.filter(|_| n < got.pred.len()) {
                            tol.max(b)
                        } else {
                            tol
                        };
                        match &within {
                            Some((b, slots)) if slots.contains(&n) => tol.max(*b),
                            _ => tol,
                        }
                    },
                );
            }
            if ftrl_moved {
                assert!(
                    ftrl_worst > 0.0 && ftrl_worst <= 0.25,
                    "{what}: ftrl max relative move {ftrl_worst:.6e}"
                );
            }
            if kalman_moved {
                assert!(
                    kalman_worst > 0.0 && kalman_worst <= 0.35,
                    "{what}: kalman max relative move {kalman_worst:.6e}"
                );
            }
            if let Some(b) = brier {
                b.done(&what);
            }
            // A restarted level is gated on its own weight (584, M14-11):
            // over a continuation shorter than `min_weight`'s worth of its
            // own rows it is relearning and withheld, as a fresh level is,
            // and the rows above hold it null with its density throughout.
            assert!(
                !restarted || relearned || f.variant == "Deco",
                "{what}: the level never relearned"
            );
        }
    }
}

/// The maps in `v`, at any depth, that hold the key `key`: the sketches a
/// state keeps that are anchored (`"anchor"`), or marked to anchor at their
/// first value (`"anchor_by_first_value"`).
fn sketches(v: &rmpv::Value, key: &str) -> usize {
    match v {
        rmpv::Value::Map(m) => {
            // A quantile sketch's: beside its `band` (a window's operator
            // keeps an `anchor` of its own).
            let has = |name: &str| m.iter().any(|(k, _)| k.as_str() == Some(name));
            usize::from(has(key) && has("band"))
                + m.iter().map(|(_, v)| sketches(v, key)).sum::<usize>()
        }
        rmpv::Value::Array(a) => a.iter().map(|v| sketches(v, key)).sum(),
        _ => 0,
    }
}

/// Whether a state's refit buffers keep each row's `|e|` (`resid`, a list,
/// empty once the refit is done) or a histogram holds its deviations
/// (`held`, with its `pending` decay): the forms a state of schema 64 has
/// none of, and the mark of a case whose rows before the save were scaled
/// by the rule since.
fn holds_for_a_refit(bytes: &[u8]) -> bool {
    fn any(v: &rmpv::Value) -> bool {
        match v {
            rmpv::Value::Map(m) => m.iter().any(|(k, v)| {
                // A refit buffer's: beside its `learned` count.
                (k.as_str() == Some("resid")
                    && v.is_array()
                    && m.iter().any(|(k, _)| k.as_str() == Some("learned")))
                    || (k.as_str() == Some("held") && at(v, &["pending"]).is_some())
                    || any(v)
            }),
            rmpv::Value::Array(a) => a.iter().any(any),
            _ => false,
        }
    }
    any(&rmpv::decode::read_value(&mut &bytes[..]).unwrap())
}

/// A kept state of schema 64, `kept`, converted to `saved`, whose scale the
/// old rule kept (the doc above `previous`): every anchored sketch is
/// marked to keep anchoring at its first value and nothing else is; no
/// buffer or histogram holds an `|e|` or deviations for a refit; and the
/// state saves bytes that load back to the same.
/// A kept `audit` state, converted (`saved`), against the current
/// fixture's ([`COUNTED_ZERO_WEIGHT`]): the same but for its columns,
/// pairs and clock, which counted the rows of weight 0 the current state
/// leaves out, so each column read at least as many rows and the clock at
/// least as many steps.
fn counted_zero_weight_rule(saved: &[u8], current: &[u8], what: &str) {
    use rmpv::Value;
    fn audit(v: &Value) -> Option<&Vec<(Value, Value)>> {
        match v {
            Value::Map(m) if m.iter().any(|(k, _)| k.as_str() == Some("columns")) => Some(m),
            Value::Map(m) => m.iter().find_map(|(_, v)| audit(v)),
            Value::Array(a) => a.iter().find_map(audit),
            _ => None,
        }
    }
    fn rows(m: &[(Value, Value)]) -> Vec<u64> {
        let (_, Value::Array(cols)) = m
            .iter()
            .find(|(k, _)| k.as_str() == Some("columns"))
            .unwrap()
        else {
            panic!("columns are a list")
        };
        cols.iter()
            .map(|c| {
                let Value::Map(c) = c else {
                    panic!("a column is a map")
                };
                let get = |k: &str| {
                    c.iter()
                        .find(|(n, _)| n.as_str() == Some(k))
                        .map(|(_, v)| v)
                        .unwrap_or_else(|| panic!("{k}"))
                };
                let Value::Map(moments) = get("moments") else {
                    panic!("moments")
                };
                let n = moments
                    .iter()
                    .find(|(k, _)| k.as_str() == Some("n"))
                    .and_then(|(_, v)| v.as_u64())
                    .unwrap();
                ["null", "nan", "pos_inf", "neg_inf", "beyond"]
                    .iter()
                    .map(|k| get(k).as_u64().unwrap())
                    .sum::<u64>()
                    + n
            })
            .collect()
    }
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (kept, now) = (decode(saved), decode(current));
    let (kept, now) = (audit(&kept).unwrap(), audit(&now).unwrap());
    assert_eq!(kept.len(), now.len(), "{what}: the fields");
    for ((k, a), (_, b)) in kept.iter().zip(now) {
        if !matches!(k.as_str(), Some("columns" | "pairs" | "clock")) {
            assert_eq!(a, b, "{what}: {k}");
        }
    }
    // And its clock, which counted the steps of the rows of weight 0 before
    // the save (PLAN 539: such a row counts in no clock).
    let steps = |m: &[(Value, Value)]| {
        m.iter()
            .find(|(k, _)| k.as_str() == Some("clock"))
            .and_then(|(_, c)| match c {
                Value::Map(c) => c
                    .iter()
                    .find(|(k, _)| k.as_str() == Some("steps"))
                    .and_then(|(_, v)| v.as_u64()),
                _ => None,
            })
    };
    let (sa, sb) = (steps(kept), steps(now));
    assert!(
        sa >= sb,
        "{what}: the kept clock counted {sa:?} steps, the current {sb:?}"
    );
    let (a, b) = (rows(kept), rows(now));
    assert!(
        a.iter().zip(&b).all(|(a, b)| a >= b) && a != b,
        "{what}: the kept columns read {a:?} rows, the current {b:?}"
    );
}

fn kept_scale_rule(case: &Case, kept: &rmpv::Value, saved: &[u8], what: &str) {
    const MARK: &str = "anchor_by_first_value";
    let converted = rmpv::decode::read_value(&mut &saved[..]).unwrap();
    let anchored = sketches(kept, "anchor");
    assert_eq!(
        sketches(&converted, MARK),
        anchored,
        "{what}: each of the {anchored} anchored sketches is marked, and no other"
    );
    assert_eq!(
        sketches(kept, MARK),
        0,
        "{what}: a kept state carries no mark"
    );
    assert!(
        !holds_for_a_refit(saved),
        "{what}: held for a refit by the new rule"
    );
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
}

/// A `corrchange(kind = "window")` state of schema 64, converted to
/// `saved` ([`RENUMBERED`]): numbered from its ring's oldest row, so its
/// `ring_rows` is the ring's length, and every other field is the current
/// fixture's, `current`, exactly -- each float within `bound` of its twin
/// by [`agree`]'s measure, 0 for the bit.
fn renumbered_rule(saved: &[u8], current: &[u8], bound: &dyn Fn(&str) -> f64, what: &str) {
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (got, want) = (decode(saved), decode(current));
    let model = ["model", "CorrChange"];
    let count =
        |v: &rmpv::Value| at(v, &[model[0], model[1], "ring_rows"]).and_then(rmpv::Value::as_u64);
    let ring = at(&got, &[model[0], model[1], "ring"])
        .and_then(rmpv::Value::as_array)
        .map_or(0, Vec::len) as u64;
    assert_eq!(
        count(&got),
        Some(ring),
        "{what}: numbered from the ring's oldest row"
    );
    let taken = count(&want).unwrap_or_else(|| panic!("{what}: the current fixture has no count"));
    assert!(
        taken > ring,
        "{what}: the current fixture's ring has taken no more rows than it holds"
    );
    // The count aside, the converted state is the current one's.
    fn without_count(v: &rmpv::Value) -> rmpv::Value {
        match v {
            rmpv::Value::Map(m) => rmpv::Value::Map(
                m.iter()
                    .filter(|(k, _)| k.as_str() != Some("ring_rows"))
                    .map(|(k, v)| (k.clone(), without_count(v)))
                    .collect(),
            ),
            rmpv::Value::Array(a) => rmpv::Value::Array(a.iter().map(without_count).collect()),
            v => v.clone(),
        }
    }
    same_but_floats(&without_count(&got), &without_count(&want), bound, what);
}

/// `got` is `want` field for field -- the same map keys in the same order,
/// the same array lengths, every value but a float equal -- and each float
/// within `bound` of its twin by [`agree`]'s measure: a [`MOVED`] case's
/// converted state beside the current fixture's.
fn same_but_floats(got: &rmpv::Value, want: &rmpv::Value, bound: &dyn Fn(&str) -> f64, what: &str) {
    use rmpv::Value as V;
    match (got, want) {
        (V::Map(g), V::Map(w)) => {
            assert_eq!(g.len(), w.len(), "{what}: a map of another size");
            for ((gk, gv), (wk, wv)) in g.iter().zip(w) {
                assert_eq!(gk, wk, "{what}: another key");
                same_but_floats(gv, wv, bound, &format!("{what}.{gk}"));
            }
        }
        (V::Array(g), V::Array(w)) => {
            assert_eq!(g.len(), w.len(), "{what}: an array of another length");
            for (i, (gv, wv)) in g.iter().zip(w).enumerate() {
                same_but_floats(gv, wv, bound, &format!("{what}[{i}]"));
            }
        }
        (V::F64(g), V::F64(w)) => {
            let b = bound(what);
            assert!(
                agree(*g, *w, b),
                "{what}: {g:e} against {w:e} (bound {b:e})"
            );
        }
        _ => assert_eq!(got, want, "{what}"),
    }
}

/// Whether a saved state holds a window's ring of snapshots: a model's
/// `win.snaps.ring`, non-empty.
fn holds_a_window(bytes: &[u8]) -> bool {
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let Some(model) = at(&v, &["model"]).and_then(rmpv::Value::as_map) else {
        return false;
    };
    model.iter().any(|(_, m)| {
        at(m, &["win", "snaps", "ring"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|r| !r.is_empty())
    })
}

/// The variant names of [`ModelState`], as serde lists them: the one place
/// the list exists outside the enum.
fn variants() -> Vec<String> {
    let err = serde_json::from_str::<ModelState>(r#"{"Nope": null}"#)
        .unwrap_err()
        .to_string();
    let quoted: Vec<&str> = err.split('`').skip(1).step_by(2).collect();
    assert_eq!(quoted[0], "Nope", "{err}");
    quoted[1..].iter().map(|s| s.to_string()).collect()
}

/// The variant names are the tags every state file carries, so a rename
/// breaks every file written before it: they are frozen. A new model adds a
/// name here, and a fixture.
#[test]
fn the_variant_names_are_frozen() {
    const FROZEN: [&str; 66] = [
        "EwCov",
        "EwRidge",
        "Rls",
        "Lasso",
        "Kalman",
        "Robust",
        "Ftrl",
        "EwCovModel",
        "Sgd",
        "Pa",
        "Holt",
        "KMeans",
        "Micro",
        "EwClass",
        "SeqTest",
        "Marginal",
        "Deco",
        "Rcov",
        "Hmm",
        "CorrChange",
        "Bocpd",
        "Audit",
        "Glm",
        "Hawkes",
        "Expectile",
        "Garch",
        "Dcc",
        "Realized",
        "StreamPca",
        "PowerVariation",
        "TDigest",
        "DdSketch",
        "EwmMoments",
        "Ar",
        "Spectral",
        "Isotonic",
        "VectorAr",
        "Krls",
        "Dependence",
        "HoeffdingTreeClassifier",
        "HoeffdingTreeRegressor",
        "Bandit",
        "HalfSpaceTrees",
        "RandomCutForest",
        "DistFit",
        "Sarima",
        "Gmm",
        "AmfClassifier",
        "AmfRegressor",
        "HatClassifier",
        "HatRegressor",
        "SgtClassifier",
        "SgtRegressor",
        "AmRules",
        "ArfClassifier",
        "ArfRegressor",
        "OnlineBaggingClassifier",
        "OnlineBaggingRegressor",
        "OnlineBoostingClassifier",
        "KnnRegressor",
        "KnnClassifier",
        "Fm",
        "DynamicFactor",
        "Multinomial",
        "Tobit",
        "Ordinal",
    ];
    assert_eq!(
        variants(),
        FROZEN,
        "a ModelState variant was renamed, removed or added: its name is the tag in every \
         state file, so a rename needs a loader for the old tag; a new one adds its name here \
         and a case in tests/cases/mod.rs"
    );
}

/// Every variant has a fixture, and every case is frozen: a case added or
/// renamed in `tests/cases/mod.rs` needs the fixtures regenerated.
#[test]
fn every_variant_and_every_case_has_a_fixture() {
    if regenerating() {
        return;
    }
    // The fixtures are discovered in file-name order and the cases are in
    // file order: compared as sets, and counted, so a discovery that found
    // nothing fails here too.
    let mut names: Vec<&str> = frozen::ALL.iter().map(|f| f.name).collect();
    let mut cases: Vec<&str> = all().iter().map(|c| c.name).collect();
    names.sort_unstable();
    cases.sort_unstable();
    assert!(!cases.is_empty(), "no case in tests/cases/mod.rs");
    assert_eq!(
        names, cases,
        "the frozen fixtures are not the cases: regenerate with `{REGENERATE}`"
    );
    for v in variants() {
        assert!(
            frozen::ALL.iter().any(|f| f.variant == v),
            "{v}: no frozen state; add a case to tests/cases/mod.rs and regenerate"
        );
    }
    for c in all() {
        assert!(
            c.before > 0 && c.rows().len() == c.before + cases::CONTINUATION,
            "{}",
            c.name
        );
    }
}

/// A [`MOMENTS_SEEDED`] state's moments, as loaded and saved, are the kept
/// state's sums: per target, beside an intercept each feature's mean (`G`'s
/// first column) then its spread (`G`'s diagonal), without one its mean
/// square (the diagonal); every other field the kept state's.
fn moments_seeded_rule(kept: &rmpv::Value, ours: &rmpv::Value, what: &str) {
    let model = |v: &rmpv::Value| at(v, &["model", "Expectile"]).cloned().unwrap();
    let (old, new) = (model(kept), model(ours));
    let icpt = at(&old, &["cfg", "fit_intercept"]).and_then(|v| v.as_bool()) == Some(true);
    let nf = at(&old, &["cfg", "n_features"])
        .and_then(|v| v.as_u64())
        .unwrap() as usize;
    let gram = at(&old, &["gram"]).and_then(|v| v.as_array()).unwrap();
    let got = at(&new, &["raw_moments"])
        .and_then(|v| v.as_array())
        .unwrap();
    assert_eq!(got.len(), gram.len(), "{what}: a target's moments each");
    let tri = |i: usize, j: usize| i * (i + 1) / 2 + j;
    for (g, r) in gram.iter().zip(got) {
        let g: Vec<f64> = g
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let want: Vec<f64> = if icpt {
            (1..=nf)
                .map(|i| g[tri(i, 0)])
                .chain((1..=nf).map(|i| g[tri(i, i)]))
                .collect()
        } else {
            (0..nf).map(|i| g[tri(i, i)]).collect()
        };
        let r: Vec<f64> = r
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&r), bits(&want), "{what}: seeded from the sums");
    }
    let without = |v: &rmpv::Value| match v {
        rmpv::Value::Map(m) => rmpv::Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some("raw_moments"))
                .cloned()
                .collect(),
        ),
        v => v.clone(),
    };
    assert_eq!(without(&new), without(&old), "{what}: the rest as kept");
}

/// `v` at a path of map keys, or `None` where a key is absent.
fn at<'a>(v: &'a rmpv::Value, path: &[&str]) -> Option<&'a rmpv::Value> {
    path.iter()
        .try_fold(v, |v, key| match (v, key.parse::<usize>()) {
            // a number steps into a list
            (rmpv::Value::Array(a), Ok(i)) => a.get(i),
            _ => v
                .as_map()?
                .iter()
                .find(|(k, _)| k.as_str() == Some(key))
                .map(|(_, v)| v),
        })
}

/// How much of a layout `v` holds: its finite, non-zero numbers, through
/// any nesting, and a non-zero 128-bit integer (a temporal [`Stamp`], which
/// msgpack writes as 16 bytes). An empty layout writes an empty vector, a
/// zero (`rls`'s `s2` before a row) or a NaN (a share no solve has fit).
fn held(v: &rmpv::Value) -> usize {
    match v {
        rmpv::Value::Array(a) => a.iter().map(held).sum(),
        rmpv::Value::Map(m) => m.iter().map(|(_, v)| held(v)).sum(),
        rmpv::Value::Binary(b) => usize::from(b.iter().any(|&x| x != 0)),
        v => usize::from(v.as_f64().is_some_and(|f| f.is_finite() && f != 0.0)),
    }
}

#[path = "state_fixtures_parts/layouts.rs"]
mod layouts;
#[path = "state_fixtures_parts/tree_leaves.rs"]
mod tree_leaves;

#[path = "state_fixtures_parts/brier.rs"]
mod brier;
#[path = "state_fixtures_parts/faded.rs"]
mod faded;
#[path = "state_fixtures_parts/far_sums.rs"]
mod far_sums;
#[path = "state_fixtures_parts/fm.rs"]
mod fm;
#[path = "state_fixtures_parts/glm_first_rows.rs"]
mod glm_first_rows;
#[path = "state_fixtures_parts/glm_own_size.rs"]
mod glm_own_size;
#[path = "state_fixtures_parts/hst_reference_weight.rs"]
mod hst_reference_weight;
#[path = "state_fixtures_parts/kish.rs"]
mod kish;
#[path = "state_fixtures_parts/multinomial.rs"]
mod multinomial;
#[path = "state_fixtures_parts/naive_bayes.rs"]
mod naive_bayes;
#[path = "state_fixtures_parts/ordinal.rs"]
mod ordinal;
#[path = "state_fixtures_parts/own_size_788.rs"]
mod own_size_788;
#[path = "state_fixtures_parts/per_node.rs"]
mod per_node;
#[path = "state_fixtures_parts/prior_at_read.rs"]
mod prior_at_read;
#[path = "state_fixtures_parts/quantile_conquer.rs"]
mod quantile_conquer;
#[path = "state_fixtures_parts/refit_decay.rs"]
mod refit_decay;
#[path = "state_fixtures_parts/ridge_binding.rs"]
mod ridge_binding;
#[path = "state_fixtures_parts/sequential_level.rs"]
mod sequential_level;
use kish::{holds_observers, w2_seeded_bound, w2_seeded_rule};
#[path = "state_fixtures_parts/dynamic_factor.rs"]
mod dynamic_factor_forms;
#[path = "state_fixtures_parts/forms_written.rs"]
mod forms_written;
#[path = "state_fixtures_parts/ftrl_aged.rs"]
mod ftrl_aged;
#[path = "state_fixtures_parts/gate_bound.rs"]
mod gate_bound;
#[path = "state_fixtures_parts/hmm_switching.rs"]
mod hmm_switching;
#[path = "state_fixtures_parts/kalman_discount.rs"]
mod kalman_discount;
#[path = "state_fixtures_parts/knn.rs"]
mod knn;
#[path = "state_fixtures_parts/own_size_forms.rs"]
mod own_size_forms;
#[path = "state_fixtures_parts/realized_bv.rs"]
mod realized_bv;
#[path = "state_fixtures_parts/refit_forms.rs"]
mod refit_forms;
#[path = "state_fixtures_parts/refit_slide.rs"]
mod refit_slide;
#[path = "state_fixtures_parts/shrink_diag.rs"]
mod shrink_diag;
#[path = "state_fixtures_parts/smooth_span.rs"]
mod smooth_span;
#[path = "state_fixtures_parts/spectral_counts.rs"]
mod spectral_counts;
#[path = "state_fixtures_parts/spectral_level_kept.rs"]
mod spectral_level_kept;
#[path = "state_fixtures_parts/tied_pooled.rs"]
mod tied_pooled;
#[path = "state_fixtures_parts/tobit.rs"]
mod tobit_forms;
#[path = "state_fixtures_parts/wired_ensembles.rs"]
mod wired_ensembles;
#[path = "state_fixtures_parts/wired_trees.rs"]
mod wired_trees;

/// The bins' refit forms (schema 64, docs/PLAN.md task 278):
/// `marginal_bins_refit` is saved with its edges given and its rows held,
/// fewer than its count, and its continuation reaches the count, so the
/// refit runs on a row the fixture holds; `marginal_bins_refit_done` is
/// saved after its refit ran past a learned warm-up, its rows let go and
/// each target's passes kept. The cases with the refit off write a count of
/// 0, no passes and no held rows once the edges exist.
#[test]
fn the_bins_refit_is_written_holding_and_done() {
    if regenerating() {
        return;
    }
    let parts = |bytes: &[u8]| -> (u64, bool, usize, usize) {
        let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let cap = at(&v, &["model", "Marginal", "cfg", "bins", "refit_rows"])
            .and_then(rmpv::Value::as_u64)
            .expect("cfg.bins.refit_rows");
        let refit = at(&v, &["model", "Marginal", "bins", "refit"]).expect("bins.refit");
        let done = at(refit, &["done"]).and_then(rmpv::Value::as_bool).unwrap();
        let passes = at(refit, &["passes"])
            .and_then(rmpv::Value::as_array)
            .map_or(0, |p| p.iter().filter(|x| x.as_u64() > Some(0)).count());
        let held = at(&v, &["model", "Marginal", "bins", "held"])
            .and_then(rmpv::Value::as_array)
            .map_or(0, Vec::len);
        (cap, done, passes, held)
    };
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "marginal_bins_refit")
        .unwrap();
    let (cap, done, passes, held) = parts(&f.bytes());
    assert!(
        cap == 30 && !done && passes == 0 && held > 0 && held < 30,
        "marginal_bins_refit: {:?}",
        (cap, done, passes, held)
    );
    let mut m = load(&case_of(f), &f.bytes()).unwrap();
    for row in f.rows() {
        m.step(&row);
    }
    let after = parts(&named(&m.state()));
    assert!(
        after.1 && after.2 == 2 && after.3 == 0,
        "marginal_bins_refit: the continuation does not reach the refit: {after:?}"
    );
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "marginal_bins_refit_done")
        .unwrap();
    assert_eq!(
        parts(&f.bytes()),
        (20, true, 2, 0),
        "marginal_bins_refit_done"
    );
    let off = frozen::ALL
        .iter()
        .find(|f| f.name == "marginal_bins_huber")
        .unwrap();
    assert_eq!(parts(&off.bytes()), (0, false, 0, 0), "marginal_bins_huber");
}

/// The gate's two forms and the quantile band's scale (schema 64,
/// docs/PLAN.md task 278, D10 and D-Q): every case a state written before
/// 64 converts to says `min_weight` held learning back (`true`, the field
/// such a state lacks), and the forms since -- the refit cases and
/// `quantile_mad` -- say it withholds the output alone (`false`), the
/// robust ones each holding the floor's count of its targets' first rows.
/// `quantile_mad` draws its band in the MAD, a sketch of `|e|` a target and
/// each holding residuals; `quantile` in the RMS, with none.
#[test]
fn the_gates_forms_and_the_quantile_scale_are_written() {
    if regenerating() {
        return;
    }
    let decode = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap()
    };
    for (name, variant, holds) in [
        ("huber", "Robust", true),
        ("huber_mad", "Robust", true),
        ("quantile", "Robust", true),
        ("sgd_huber", "Sgd", true),
        ("sgd_huber_mad", "Sgd", true),
        ("huber_refit", "Robust", false),
        ("huber_refit_done", "Robust", false),
        ("huber_joining", "Robust", false),
        ("quantile_mad", "Robust", false),
        ("quantile_refit", "Robust", false),
        ("quantile_refit_done", "Robust", false),
        ("sgd_huber_refit", "Sgd", false),
        ("sgd_huber_refit_done", "Sgd", false),
        ("sgd_spread", "Sgd", false),
        ("sgd_unstable", "Sgd", false),
        ("sgd_spread_adagrad", "Sgd", false),
        ("sgd_resting", "Sgd", false),
    ] {
        let v = decode(name);
        let got = at(&v, &["model", variant, "cfg", "min_weight_holds_learning"])
            .and_then(rmpv::Value::as_bool);
        assert_eq!(got, Some(holds), "{name}: cfg.min_weight_holds_learning");
        // The robust floor's counts: one a target under the form since,
        // none under the old. Each is above 0 by the save, and at the floor
        // (a row per coefficient: two features and the intercept) but in
        // `huber_joining`, whose second target joined on the row before the
        // save and holds one row of the three: the form a count below the
        // floor takes (review round 10, S2-3).
        if variant == "Robust" {
            let counts: Vec<u64> = at(&v, &["model", variant, "seen"])
                .and_then(rmpv::Value::as_array)
                .map_or(Vec::new(), |a| {
                    a.iter()
                        .map(|c| c.as_u64().unwrap_or_else(|| panic!("{name}: {c}")))
                        .collect()
                });
            assert_eq!(counts.len(), if holds { 0 } else { 2 }, "{name}: seen");
            let want: &[u64] = match (holds, name) {
                (true, _) => &[],
                (false, "huber_joining") => &[3, 1],
                (false, _) => &[3, 3],
            };
            assert_eq!(counts, want, "{name}: seen");
        }
    }
    for (name, scale, key, sketches) in [
        ("quantile", "rms", "mad", 0),
        ("quantile_mad", "mad", "iqr", 2),
    ] {
        let v = decode(name);
        let got = at(&v, &["model", "Robust", "cfg", "huber_scale"]).and_then(rmpv::Value::as_str);
        assert_eq!(got, Some(scale), "{name}: cfg.huber_scale");
        let list = at(&v, &["model", "Robust", key])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: {key}"));
        assert_eq!(list.len(), sketches, "{name}: a sketch a target");
        if key == "iqr" {
            assert!(
                list.iter().all(|q| {
                    let n = at(q, &["neg", "buckets"])
                        .and_then(rmpv::Value::as_array)
                        .map_or(0, Vec::len);
                    let p = at(q, &["pos", "buckets"])
                        .and_then(rmpv::Value::as_array)
                        .map_or(0, Vec::len);
                    n + p > 0
                }),
                "{name}: each signed sketch holds residuals"
            );
        } else {
            assert!(
                list.iter().all(|q| held(q) > 0),
                "{name}: each sketch holds residuals"
            );
        }
    }
}

/// A collapsed `ddsketch`'s form (review 584, X3-7): `ddsketch_collapsed`
/// writes a floor in a store of each target's sketch, the merged bucket
/// first; the uncollapsed cases write none.
#[test]
fn the_collapsed_sketch_form_is_written() {
    if regenerating() {
        return;
    }
    let floors = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let d = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let sketches = at(&d, &["model", "DdSketch", "sketches"])
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("{name}: sketches"))
            .clone();
        sketches
            .iter()
            .map(|sk| {
                ["pos", "neg"]
                    .iter()
                    .filter(|store| at(sk, &[store, "floor"]).is_some())
                    .count()
            })
            .collect::<Vec<_>>()
    };
    let collapsed = floors("ddsketch_collapsed");
    assert!(
        collapsed.iter().all(|&n| n > 0),
        "a floor in each target's sketch: {collapsed:?}"
    );
    for name in [
        "ddsketch",
        "ddsketch_rows",
        "ddsketch_clock",
        "ddsketch_decayed",
    ] {
        assert!(floors(name).iter().all(|&n| n == 0), "{name}");
    }
}

/// The warm-up's forms of review 584 (M6-2, M6-3): every standardizing
/// case writes its count of the scaler's weighted rows, `rows`, once it has
/// learned one; a warming case writes each feature's terms beside it, and a
/// switched one none (they are dropped at the switch). A kept set's warm-up
/// writes neither, which is how it is read as one saved before them.
#[test]
fn the_warm_ups_new_forms_are_written() {
    if regenerating() {
        return;
    }
    let warmup = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", f.variant, "warmup"])
            .cloned()
            .unwrap_or_else(|| panic!("{name}: no warm-up"))
    };
    for (name, warming) in [
        ("sgd_warming", true),
        ("pa_warming", true),
        ("ftrl_standardized_warming", true),
        ("sgd", false),
        ("pa", false),
        ("ftrl_standardized", false),
    ] {
        let w = warmup(name);
        let rows = at(&w, &["rows"]).and_then(rmpv::Value::as_f64);
        assert!(rows.is_some_and(|r| r > 1.0), "{name}: rows {w}");
        let terms = at(&w, &["terms"]).and_then(|t| t.as_array().map(Vec::len));
        let switched = at(&w, &["switched"]).and_then(rmpv::Value::as_bool);
        assert_eq!(switched, Some(!warming), "{name}: {w}");
        if warming {
            assert!(terms.is_some_and(|n| n > 0), "{name}: terms {w}");
            assert!(held(at(&w, &["terms"]).unwrap()) > 0, "{name}: {w}");
        } else {
            assert_eq!(terms, None, "{name}: terms past the switch {w}");
        }
    }
}

/// `min_weight`'s two forms in `kalman` and `lasso` (schema 64,
/// docs/PLAN.md task 278, D10): every case a state written before 64
/// converts to says it held learning back (`true`, the field such a state
/// lacks), and `kalman_output_only` and `lasso_floor` say it withholds the
/// output alone (`false`). Each of those two is saved where the gate
/// withholds the continuation's first rows and lets out the rest, and the
/// rows it withholds are learned from: flipped to the old form, the same
/// state goes on to other numbers (the explicit `q`, read over the residual
/// variance, carries `kalman`'s into its predictions; `lasso`'s selection
/// reports its own).
#[test]
fn the_gates_two_forms_are_written_and_act() {
    if regenerating() {
        return;
    }
    let decode = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        (f, rmpv::decode::read_value(&mut &f.bytes()[..]).unwrap())
    };
    for (name, variant, holds) in [
        ("kalman", "Kalman", true),
        ("kalman_gap", "Kalman", true),
        ("kalman_noise_units", "Kalman", true),
        ("kalman_output_only", "Kalman", false),
        ("lasso", "Lasso", true),
        ("lasso_window", "Lasso", true),
        ("lasso_floor", "Lasso", false),
    ] {
        let (f, mut v) = decode(name);
        let path = ["model", variant, "cfg", "min_weight_holds_learning"];
        let got = at(&v, &path).and_then(rmpv::Value::as_bool);
        assert_eq!(got, Some(holds), "{name}: cfg.min_weight_holds_learning");
        if holds {
            continue;
        }
        let outs = f.outs();
        let withheld = outs
            .iter()
            .filter(|o| o.pred.iter().all(|p| p.is_nan()))
            .count();
        let shown = outs
            .iter()
            .filter(|o| o.pred.iter().all(|p| p.is_finite()))
            .count();
        assert!(
            withheld >= 1 && shown >= 1,
            "{name}: the continuation withholds {withheld} rows and shows {shown}"
        );
        // The same state in the old form.
        let field = path.iter().try_fold(&mut v, |v, key| match v {
            rmpv::Value::Map(m) => m
                .iter_mut()
                .find(|(k, _)| k.as_str() == Some(key))
                .map(|(_, v)| v),
            _ => None,
        });
        *field.unwrap() = rmpv::Value::from(true);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &v).unwrap();
        let mut old = load(&case_of(f), &bytes).unwrap();
        let moved = f
            .rows()
            .iter()
            .zip(&outs)
            .filter(|(row, want)| {
                let got = old.step(row);
                let bits = |o: &Out| {
                    o.pred
                        .iter()
                        .chain(&o.extra)
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                };
                bits(&got) != bits(want)
            })
            .count();
        assert!(moved > 0, "{name}: the gate's form moves nothing");
    }
}

/// `ewridge`'s `min_weight` withholding the output alone (schema 64,
/// docs/PLAN.md task 278): `ewridge_output_only` writes the mark `true` (as
/// `ewridge_first_period`, the form a spec builds, does), and every other
/// `ewridge` case `false`, the form a state saved before it,
/// which has no mark, loads as: the residual variance and the first solve
/// held back to `min_weight`. The fixture is saved where the gate withholds the
/// continuation's first rows and lets out the rest; its variance folds the
/// withheld rows at the model's own floor, so the same state with the mark
/// taken out goes on to another variance, and the same predictions (no
/// output reads it; the first solve is long past).
#[test]
fn ewridges_output_only_form_is_written_and_acts() {
    if regenerating() {
        return;
    }
    let mark = ["model", "EwRidge", "min_weight_output_only"];
    for f in frozen::ALL.iter().filter(|f| f.variant == "EwRidge") {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let got = at(&v, &mark).and_then(rmpv::Value::as_bool);
        // The first period's and the never cadence's cases are the form a
        // spec builds, with this mark.
        let want = Some(matches!(
            f.name,
            "ewridge_output_only" | "ewridge_first_period" | "ewridge_never"
        ));
        assert_eq!(got, want, "{}: min_weight_output_only", f.name);
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "ewridge_output_only")
        .expect("ewridge_output_only: no fixture; add the case and regenerate");
    let outs = f.outs();
    let withheld = outs
        .iter()
        .filter(|o| o.pred.iter().all(|p| p.is_nan()))
        .count();
    let shown = outs
        .iter()
        .filter(|o| o.pred.iter().all(|p| p.is_finite()))
        .count();
    assert!(
        withheld >= 1 && shown >= 1,
        "the continuation withholds {withheld} rows and shows {shown}"
    );
    let mut v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    if let Some(rmpv::Value::Map(m)) = at(&v, &["model", "EwRidge"]).cloned().as_mut() {
        m.retain(|(k, _)| k.as_str() != Some("min_weight_output_only"));
        let model = match &mut v {
            rmpv::Value::Map(top) => top
                .iter_mut()
                .find(|(k, _)| k.as_str() == Some("model"))
                .map(|(_, v)| v)
                .unwrap(),
            _ => unreachable!("a state is a map"),
        };
        *model = rmpv::Value::Map(vec![("EwRidge".into(), rmpv::Value::Map(m.clone()))]);
    } else {
        panic!("an EwRidge model");
    }
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &v).unwrap();
    let case = case_of(f);
    let (mut new, mut old) = (
        load(&case, &f.bytes()).unwrap(),
        load(&case, &bytes).unwrap(),
    );
    for (row, want) in f.rows().iter().zip(&outs) {
        let (a, b) = (new.step(row), old.step(row));
        let bits = |o: &Out| o.pred.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(want), "the frozen continuation");
        assert_eq!(bits(&a), bits(&b), "the mark moved a prediction");
    }
    let sig2 = |m: &dyn cases::Run| {
        let s = named(&m.state());
        let v = rmpv::decode::read_value(&mut s.as_slice()).unwrap();
        format!("{}", at(&v, &["model", "EwRidge", "sig2"]).expect("sig2"))
    };
    let (a, b) = (sig2(new.as_ref()), sig2(old.as_ref()));
    println!("sig2 with the mark {a}, without it {b}");
    assert_ne!(a, b, "the mark moved no residual variance");
}

/// An explicit cadence's first period on the default weight-share schedule
/// (schema 64, task 278, "Default cadence first"): each `*_first_period`
/// case writes the mark `true`, and every other case of its variant
/// `false`, the form a state saved before it, which has no mark, loads as.
/// Each is saved inside the period, which its continuation's row 42 ends:
/// the period's solves move its predictions there, so the same state with
/// the mark taken out goes on to other numbers, and the state it saves at
/// the end has the mark cleared. `ewridge_never`, a cadence that never
/// comes due (`inf`), is the spec's form that takes no mark.
#[test]
fn the_first_periods_form_is_written_and_acts() {
    if regenerating() {
        return;
    }
    let forms = [
        ("ewridge_first_period", "EwRidge"),
        ("lasso_first_period", "Lasso"),
        ("huber_first_period", "Robust"),
    ];
    for (_, variant) in forms {
        let mark = ["model", variant, "first_period_by_share"];
        for f in frozen::ALL.iter().filter(|f| f.variant == variant) {
            let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
            let got = at(&v, &mark).and_then(rmpv::Value::as_bool);
            let want = Some(forms.iter().any(|(name, _)| *name == f.name));
            assert_eq!(got, want, "{}: first_period_by_share", f.name);
        }
    }
    // A cadence that never comes due takes no mark, though the spec sets
    // it: `ewridge_never`, at `solve_every = inf`, written as the double.
    let never = frozen::ALL
        .iter()
        .find(|f| f.name == "ewridge_never")
        .expect("ewridge_never: no fixture; add the case and regenerate");
    let v = rmpv::decode::read_value(&mut never.bytes().as_slice()).unwrap();
    let every = at(&v, &["model", "EwRidge", "cfg", "solve_every"]).and_then(rmpv::Value::as_f64);
    assert_eq!(every, Some(f64::INFINITY), "ewridge_never: cfg.solve_every");
    let mark = at(&v, &["model", "EwRidge", "first_period_by_share"]);
    assert_eq!(mark.and_then(rmpv::Value::as_bool), Some(false));
    for (name, variant) in forms {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let mut v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let field =
            ["model", variant, "first_period_by_share"]
                .iter()
                .try_fold(&mut v, |v, key| match v {
                    rmpv::Value::Map(m) => m
                        .iter_mut()
                        .find(|(k, _)| k.as_str() == Some(key))
                        .map(|(_, v)| v),
                    _ => None,
                });
        *field.unwrap() = rmpv::Value::from(false);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &v).unwrap();
        let case = case_of(f);
        let (mut new, mut old) = (
            load(&case, &f.bytes()).unwrap(),
            load(&case, &bytes).unwrap(),
        );
        let bits = |o: &Out| o.pred.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
        let mut moved = 0;
        for (row, want) in f.rows().iter().zip(&f.outs()) {
            let (a, b) = (new.step(row), old.step(row));
            assert_eq!(bits(&a), bits(want), "{name}: the frozen continuation");
            moved += usize::from(bits(&a) != bits(&b));
        }
        println!("{name}: the period's solves moved {moved} predictions");
        assert!(moved > 0, "{name}: the mark moved no prediction");
        let end = rmpv::decode::read_value(&mut named(&new.state()).as_slice()).unwrap();
        let mark = at(&end, &["model", variant, "first_period_by_share"]);
        assert_eq!(
            mark.and_then(rmpv::Value::as_bool),
            Some(false),
            "{name}: the period ended on row 42 and cleared the mark"
        );
    }
}

/// `kalman`'s covariance in units of the noise (schema 64, docs/PLAN.md task
/// 278): `kalman_noise_units` names the form in its cfg and is saved with
/// every covariance's intercept still diffuse -- its row and column 0 --
/// after rows that moved the moments and the clock since an observation,
/// and its continuation takes the diffuse step. `kalman` and `kalman_gap`
/// are the form before, which writes no `noise_units`, so a state saved
/// before it loads as that form.
#[test]
fn kalmans_noise_units_form_is_written_with_its_intercept_open() {
    if regenerating() {
        return;
    }
    let intercepts = |v: &rmpv::Value| -> Vec<f64> {
        at(v, &["model", "Kalman", "p"])
            .and_then(rmpv::Value::as_array)
            .expect("p")
            .iter()
            .map(|p| p.as_array().unwrap()[0].as_f64().unwrap())
            .collect()
    };
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "kalman_noise_units")
        .expect("kalman_noise_units: no fixture; add the case and regenerate");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let units = at(&v, &["model", "Kalman", "cfg", "noise_units"]).and_then(rmpv::Value::as_bool);
    assert_eq!(units, Some(true), "cfg.noise_units");
    let open = intercepts(&v);
    assert!(
        open.len() == 2 && open.iter().all(|p| *p == 0.0),
        "{open:?}"
    );
    assert!(
        at(&v, &["model", "Kalman", "elapsed"]).is_none(),
        "elapsed is retired (clock-only ageing)"
    );
    let mut m = load(&case_of(f), &f.bytes()).unwrap();
    for row in f.rows() {
        m.step(&row);
    }
    let after = rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap();
    let closed = intercepts(&after);
    assert!(
        closed.iter().all(|p| *p > 0.0),
        "the continuation takes the step: {closed:?}"
    );
    for name in ["kalman", "kalman_gap"] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        assert!(
            at(&v, &["model", "Kalman", "cfg", "noise_units"]).is_none(),
            "{name}"
        );
    }
}

/// The forms of `kalman`'s fixed-lag smoother (schema 72, before any
/// release), read from a state by case name: `kalman_smooth` holds slots
/// with a gain and `K`'s triangle and a pending pair; `kalman_smooth_shared`
/// one ring of both targets' means and no `K`; `kalman_smooth_early` a
/// ring short of its lag with a slope not yet sized and a row `min_weight`
/// held; `kalman_smooth_break` a slot whose gain is empty, the chain cut by
/// a refused re-map.
fn smoother_forms(state_of: &dyn Fn(&str) -> rmpv::Value) {
    let ring = |name: &str| -> rmpv::Value {
        let v = state_of(name);
        let rings = at(&v, &["model", "Kalman", "smoother", "rings"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no smoother"))
            .clone();
        assert!(!rings.is_empty(), "{name}");
        rings[0].clone()
    };
    let slots = |r: &rmpv::Value| -> Vec<rmpv::Value> {
        at(r, &["slots"])
            .and_then(rmpv::Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    let len = |v: &rmpv::Value, key: &str| {
        at(v, &[key])
            .and_then(rmpv::Value::as_array)
            .map_or(0, Vec::len)
    };
    let full = ring("kalman_smooth");
    let s = slots(&full);
    assert_eq!(s.len(), 7, "a full ring holds lag - 1 slots");
    assert!(s.iter().all(|x| len(x, "g") == 9 && len(x, "kk") == 6));
    assert!(at(&full, &["pending"]).is_some_and(|p| !p.is_nil()));
    let shared = ring("kalman_smooth_shared");
    let s = slots(&shared);
    assert!(!s.is_empty() && s.iter().all(|x| len(x, "c") == 6 && len(x, "kk") == 0));
    let early = ring("kalman_smooth_early");
    let described: Vec<rmpv::Value> = slots(&early)
        .iter()
        .chain(at(&early, &["pending"]))
        .filter_map(|x| at(x, &["of"]).cloned())
        .collect();
    let any_of = |key: &str, hit: &dyn Fn(&rmpv::Value) -> bool| {
        described.iter().any(|d| {
            at(d, &[key])
                .and_then(rmpv::Value::as_array)
                .is_some_and(|v| v.iter().any(hit))
        })
    };
    assert!(
        any_of("sized", &|b| b.as_bool() == Some(false)),
        "an unsized slot"
    );
    assert!(any_of("held", &|b| b.as_u64() != Some(0)), "a held row");
    let cut = ring("kalman_smooth_break");
    assert!(
        slots(&cut)
            .iter()
            .any(|x| len(x, "g") == 0 && len(x, "kk") == 6)
    );
}

/// The smoother's cases hold each of its forms when saved, before any
/// file is written: what the frozen files will freeze.
#[test]
fn kalmans_smoother_cases_hold_each_form() {
    smoother_forms(&|name| {
        let case = all().into_iter().find(|c| c.name == name).expect("a case");
        let (m, _) = saved(&case);
        rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap()
    });
}

/// The frozen files write every form of the smoother, and every other
/// `kalman` case writes no `smoother`.
#[test]
fn kalmans_smoother_is_written_in_each_form() {
    if regenerating() {
        return;
    }
    smoother_forms(&|name| {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    });
    for f in frozen::ALL {
        if f.variant == "Kalman" && !f.name.starts_with("kalman_smooth") {
            let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
            // None, or nil where the weight scale's counts are written after
            // it (review 584, M1-2).
            assert!(
                at(&v, &["model", "Kalman", "smoother"]).is_none_or(rmpv::Value::is_nil),
                "{}",
                f.name
            );
        }
    }
}

/// `kalman`'s square root (schema 68, docs/PLAN.md task 281 (3)):
/// `kalman_square_root` names its form, `covariance_form = "square_root"`,
/// and holds each covariance as the factor `L = Cᵀ`, lower triangular with
/// its upper triangle 0 to the bit, a positive diagonal and an entry below
/// it that is not 0, so the factor's every write has acted; its
/// continuation keeps it so. Every other `kalman` case, the covariance
/// form, writes no `covariance_form`, which a state saved before 68 lacks.
#[test]
fn kalmans_square_root_is_written_as_its_factor() {
    if regenerating() {
        return;
    }
    let k = 3;
    let factors = |v: &rmpv::Value| -> Vec<Vec<f64>> {
        at(v, &["model", "Kalman", "p"])
            .and_then(rmpv::Value::as_array)
            .expect("p")
            .iter()
            .map(|p| {
                p.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            })
            .collect()
    };
    let lower = |l: &[f64]| {
        l.len() == k * k
            && (0..k * k).all(|ij| ij / k >= ij % k || l[ij].to_bits() == 0)
            && (0..k).all(|i| l[i * k + i] > 0.0)
            && (0..k * k).any(|ij| ij / k > ij % k && l[ij] != 0.0)
    };
    // `kalman_calibrated` too, unstandardized (review 584, M1-2).
    let roots = [
        "kalman_square_root",
        "kalman_calibrated",
        "kalman_bound_root",
    ];
    for name in roots {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let form = at(&v, &["model", "Kalman", "covariance_form"]).and_then(rmpv::Value::as_str);
        assert_eq!(form, Some("square_root"), "{name}: covariance_form");
        let held = factors(&v);
        assert!(
            held.len() == 2 && held.iter().all(|l| lower(l)),
            "{name}: {held:?}"
        );
        let mut m = load(&case_of(f), &f.bytes()).unwrap();
        for row in f.rows() {
            m.step(&row);
        }
        let after = rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap();
        assert!(
            factors(&after).iter().all(|l| lower(l)),
            "{name}: the continuation"
        );
    }
    // The others write no form, or, where the moments' gap is written
    // after it (review 2026-11-23, KAL-6), the default one.
    for f in frozen::ALL.iter().filter(|f| f.variant == "Kalman") {
        if roots.contains(&f.name) {
            continue;
        }
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let form = at(&v, &["model", "Kalman", "covariance_form"]).and_then(rmpv::Value::as_str);
        let gap = at(&v, &["model", "Kalman", "moments_gap"]);
        assert!(
            form.is_none() || (form == Some("covariance") && gap.is_some()),
            "{}",
            f.name
        );
        // The moments' gap (schema 72, updated at schema 74 once `elapsed` was
        // retired): written only when nonzero (`kalman_gap`, saved after a
        // zero-weight row with `d_clock = 1.0`), omitted when 0.
        let want = (f.name == "kalman_gap").then_some(1.0);
        assert_eq!(gap.and_then(rmpv::Value::as_f64), want, "{}", f.name);
    }
}

/// `hmm`'s factor form (schema 69, task 479): `hmm_full`, 13 features
/// under `full`, holds each state as its weight, means, ridge scale, `σ` in
/// `[1/4, 1]` and `L`, the lower triangle of a Cholesky factor of order 13
/// (91 numbers, every pivot positive, an entry below one not 0), and no
/// co-moments; the factor has moved since its take-up, so some `σ` is
/// below 1, and its continuation keeps the form. `hmm_full_narrow`, 12
/// features, and every other `hmm` case write `factor_states` empty (since
/// schema 70; a state saved before 69 lacks it). Under the prior the
/// factor form's `f` has moved off its target, `P₀ψ`, by its decay and the
/// moves since its take-up; the `tied` case `hmm` writes no prior.
#[test]
fn a_wide_full_hmm_is_written_as_its_factors() {
    if regenerating() {
        return;
    }
    let d = 13;
    let forms = |v: &rmpv::Value| -> Vec<(f64, Vec<f64>)> {
        at(v, &["model", "Hmm", "factor_states"])
            .and_then(rmpv::Value::as_array)
            .expect("factor_states")
            .iter()
            .map(|f| {
                let sigma = at(f, &["sigma"]).and_then(rmpv::Value::as_f64).unwrap();
                let l = at(f, &["l"])
                    .and_then(rmpv::Value::as_array)
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                (sigma, l)
            })
            .collect()
    };
    let factor = |(sigma, l): &(f64, Vec<f64>)| {
        let col = |j: usize| j * d - j * j.saturating_sub(1) / 2;
        (0.25..=1.0).contains(sigma)
            && l.len() == d * (d + 1) / 2
            && (0..d).all(|j| l[col(j)] > 0.0)
            && l.iter().all(|x| x.is_finite())
            && (0..d).any(|j| (j + 1..d).any(|i| l[col(j) + i - j] != 0.0))
    };
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "hmm_full")
        .expect("hmm_full: no fixture; add the case and regenerate");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let held = forms(&v);
    assert!(held.len() == 2 && held.iter().all(factor), "{held:?}");
    assert!(
        held.iter().any(|(sigma, _)| *sigma < 1.0),
        "no factor has moved"
    );
    let states = at(&v, &["model", "Hmm", "states"]).and_then(rmpv::Value::as_array);
    assert_eq!(
        states.map(Vec::len),
        Some(0),
        "co-moments beside the factors"
    );
    let mut m = load(&case_of(f), &f.bytes()).unwrap();
    for row in f.rows() {
        m.step(&row);
    }
    let after = rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap();
    assert!(forms(&after).iter().all(factor), "the continuation");
    // The factored prior has moved off its target since the take-up: the
    // prior's moves and decay are in the state.
    let list = |path: &[&str]| -> Vec<f64> {
        at(&v, path)
            .and_then(rmpv::Value::as_array)
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let scale = list(&["model", "Hmm", "stabilized", "scale"]);
    let prior = list(&["model", "Hmm", "stabilized", "factored_prior"]);
    assert_eq!((scale.len(), prior.len()), (d, d));
    let p0 = d as f64;
    assert!(
        scale
            .iter()
            .zip(&prior)
            .any(|(s, f)| (f - p0 * s).abs() > 1e-9 * p0 * s),
        "f at its target: {prior:?}"
    );
    // `hmm_given_wide` holds the form under a shape (review 584, M2-13).
    let wide = frozen::ALL
        .iter()
        .find(|f| f.name == "hmm_given_wide")
        .expect("hmm_given_wide: no fixture");
    let v = rmpv::decode::read_value(&mut wide.bytes().as_slice()).unwrap();
    assert!(
        forms(&v).len() == 2 && forms(&v).iter().all(factor),
        "hmm_given_wide"
    );
    for f in frozen::ALL
        .iter()
        .filter(|f| f.variant == "Hmm" && f.name != "hmm_full" && f.name != "hmm_given_wide")
    {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        assert_eq!(
            at(&v, &["model", "Hmm", "factor_states"])
                .and_then(rmpv::Value::as_array)
                .map(Vec::len),
            Some(0),
            "{}",
            f.name
        );
        assert_eq!(
            at(&v, &["model", "Hmm", "stabilized"]).is_some(),
            f.name != "hmm",
            "{}: the prior",
            f.name
        );
    }
}

/// `audit`'s counters in both of their forms (schema 54, docs/PLAN.md task
/// 223 (b)): a summary past the cap, with decrements, and exact counts below
/// it. Integers, which [`held`] does not count, so read here.
#[test]
fn an_audits_counters_are_written_in_both_forms() {
    if regenerating() {
        return;
    }
    for (name, over) in [("audit", true), ("audit_exact", false)] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let columns = at(&v, &["model", "Audit", "columns"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: the state has no columns"));
        for c in columns {
            let counts = at(c, &["counts"]).unwrap();
            assert_eq!(
                at(counts, &["over"]).and_then(rmpv::Value::as_bool),
                Some(over),
                "{name}"
            );
            let held_counts = at(counts, &["counts"])
                .and_then(rmpv::Value::as_array)
                .map_or(0, Vec::len);
            assert!(held_counts > 0, "{name}: no counter is held");
            let decrements = at(counts, &["decrements"]).and_then(rmpv::Value::as_u64);
            assert_eq!(decrements.is_some_and(|d| d > 0), over, "{name}");
        }
    }
    // And its moments over a power of two above 1, for values past 2^65.
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "audit_scaled")
        .expect("audit_scaled: no fixture; add the case and regenerate");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let columns = at(&v, &["model", "Audit", "columns"])
        .and_then(rmpv::Value::as_array)
        .expect("audit_scaled: the state has no columns");
    for c in columns {
        let scale = at(c, &["moments", "scale"]).and_then(rmpv::Value::as_f64);
        assert!(
            scale.is_some_and(|s| s > 1.0),
            "audit_scaled: scale {scale:?}"
        );
    }
}

/// `ew_cov`'s `bias` in both of its values (schema 61, docs/PLAN.md task
/// 244): `false`, the default, in `ew_cov`, whose statistics and components
/// the factor scales, and `true` in `ew_cov_window`. A bool, which [`held`]
/// does not count, so read here.
#[test]
fn ew_covs_bias_is_written_in_both_values() {
    if regenerating() {
        return;
    }
    for (name, bias) in [("ew_cov", false), ("ew_cov_window", true)] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let got = at(&v, &["model", "EwCovModel", "cfg", "bias"]).and_then(rmpv::Value::as_bool);
        assert_eq!(got, Some(bias), "{name}");
    }
}

/// Shrinkage's forms (schema 72, docs/PLAN.md task 511), each frozen
/// non-empty: Ledoit and Wolf's fourth moments `t`, `f` and the kept Kish
/// size; OAS's kept size, unwindowed and windowed; a fixed intensity with a
/// given target, and toward `μ I` under a window; and the classifier's, a
/// state a class, `tied` under Ledoit and Wolf's, `full` under OAS and a
/// fixed intensity with a target under a window. The cfg's tail is written
/// in each, the row cap as nil before a shrinkage that follows it.
#[test]
fn the_shrinkage_is_written_in_every_form() {
    if regenerating() {
        return;
    }
    shrinkage_forms(&|name: &str| {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    });
}

/// [`the_shrinkage_is_written_in_every_form`]'s checks on the states the
/// cases write as this build runs them, with no file read: the cases hold
/// every form, whichever platform wrote the fixtures.
#[test]
fn the_shrinkage_cases_write_every_form() {
    let cases = cases::all();
    shrinkage_forms(&|name: &str| {
        let case = cases
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("{name}: no case"));
        let (m, _) = saved(case);
        rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap()
    });
}

/// The shrinkage's forms in the states `model` gives by case name.
fn shrinkage_forms(model: &dyn Fn(&str) -> rmpv::Value) {
    for (name, estimator, fourth, window) in [
        ("ew_cov_lw", "ledoit_wolf", true, false),
        ("ew_cov_oas", "oas", false, false),
        ("ew_cov_oas_window", "oas", false, true),
        ("ew_cov_fixed", "fixed", false, false),
        ("ew_cov_fixed_window", "fixed", false, true),
    ] {
        let v = model(name);
        let m = at(&v, &["model", "EwCovModel"]).unwrap_or_else(|| panic!("{name}"));
        let sh = at(m, &["cfg", "shrinkage"]).unwrap_or_else(|| panic!("{name}: no shrinkage"));
        let tag = match sh {
            rmpv::Value::String(s) => s.as_str().map(str::to_string),
            rmpv::Value::Map(kv) => kv.first().and_then(|(k, _)| k.as_str()).map(str::to_string),
            _ => None,
        };
        assert_eq!(tag.as_deref(), Some(estimator), "{name}");
        if estimator == "fixed" {
            let fixed = at(sh, &["fixed", "intensity"]).and_then(rmpv::Value::as_f64);
            assert!(
                fixed.is_some_and(|s| s > 0.0 && s < 1.0),
                "{name}: {fixed:?}"
            );
        }
        let st = at(m, &["shrink"]).unwrap_or_else(|| panic!("{name}: no shrink state"));
        let kish = at(st, &["kish"]).and_then(rmpv::Value::as_f64);
        assert!(kish.is_some_and(|n| n > 1.0), "{name}: kish {kish:?}");
        let f = at(st, &["fourth"]).unwrap_or_else(|| panic!("{name}: no fourth"));
        if fourth {
            assert!(held(f) >= 4, "{name}: the fourth moments are empty");
        } else {
            assert!(f.is_nil(), "{name}: fourth moments it does not read");
        }
        assert_eq!(
            at(m, &["win"]).is_some_and(|w| !w.is_nil()),
            window,
            "{name}"
        );
    }
    let fixed = model("ew_cov_fixed");
    let target = at(
        &fixed,
        &["model", "EwCovModel", "cfg", "shrinkage", "fixed", "target"],
    )
    .expect("the given target");
    assert!(held(target) >= 5, "the target is empty");
    // The classifier's, one state a class.
    for (name, estimator, fourth, window) in [
        ("ew_class_tied_lw", "ledoit_wolf", true, false),
        ("ew_class_full_oas", "oas", false, false),
        ("ew_class_fixed_window", "fixed", false, true),
    ] {
        let v = model(name);
        let m = at(&v, &["model", "EwClass"]).unwrap_or_else(|| panic!("{name}"));
        let sh = at(m, &["cfg", "shrinkage"]).unwrap_or_else(|| panic!("{name}: no shrinkage"));
        let tag = match sh {
            rmpv::Value::String(s) => s.as_str().map(str::to_string),
            rmpv::Value::Map(kv) => kv.first().and_then(|(k, _)| k.as_str()).map(str::to_string),
            _ => None,
        };
        assert_eq!(tag.as_deref(), Some(estimator), "{name}");
        let states = at(m, &["shrink"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no shrink states"));
        assert_eq!(states.len(), 3, "{name}");
        for st in states {
            let kish = at(st, &["kish"]).and_then(rmpv::Value::as_f64);
            assert!(kish.is_some_and(|n| n > 1.0), "{name}: kish {kish:?}");
            let f = at(st, &["fourth"]).unwrap_or_else(|| panic!("{name}: no fourth"));
            if fourth {
                assert!(held(f) >= 2, "{name}: the fourth moments are empty");
            } else {
                assert!(f.is_nil(), "{name}");
            }
        }
        assert_eq!(
            at(m, &["win"]).is_some_and(|w| !w.is_nil()),
            window,
            "{name}"
        );
    }
    // A model without shrinkage writes neither field.
    for name in ["ew_class", "ew_class_window"] {
        let v = model(name);
        let m = at(&v, &["model", "EwClass"]).unwrap();
        assert!(at(m, &["shrink"]).is_none(), "{name}");
        assert!(at(m, &["cfg", "shrinkage"]).is_none(), "{name}");
    }
    for name in ["ew_cov", "ew_cov_window"] {
        let v = model(name);
        let m = at(&v, &["model", "EwCovModel"]).unwrap();
        assert!(at(m, &["shrink"]).is_none(), "{name}");
        assert!(at(m, &["cfg", "shrinkage"]).is_none(), "{name}");
    }
}

// --- regeneration -----------------------------------------------------------

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/state_fixtures")
}

/// `bits` as a Rust array of hex literals, eight a line.
fn words(out: &mut String, name: &str, bits: &[u64]) {
    writeln!(out, "    {name}: &[").unwrap();
    for chunk in bits.chunks(4) {
        let line: Vec<String> = chunk.iter().map(|b| format!("{b:#018x}")).collect();
        writeln!(out, "        {},", line.join(", ")).unwrap();
    }
    writeln!(out, "    ],").unwrap();
}

fn file_of(case: &Case) -> String {
    let (mut m, rows) = saved(case);
    let bytes = named(&m.state());
    let after = &rows[case.before..];
    let outs: Vec<Out> = after.iter().map(|r| m.step(r)).collect();
    // The state saved before the continuation, loaded, goes on as the model
    // that never stopped, and saves its bytes again: a fixture that fails
    // its own checks is not written.
    let mut back = load(case, &bytes).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    assert!(
        named(&back.state()) == bytes,
        "{}: re-saves other bytes",
        case.name
    );
    for (r, want) in after.iter().zip(&outs) {
        same_out(case.name, &back.step(r), want, 0.0);
    }
    let n_pred = outs[0].pred.len();
    let n_extra = outs[0].extra.len();
    let n_targets = after[0].y.len();
    let s: State = rheon_testkit::decode_state(&bytes).unwrap();
    let mut out = String::new();
    writeln!(
        out,
        "// @generated by `{REGENERATE}`: do not edit by hand.\n\
         // The `{}` case of tests/cases/mod.rs after {} rows, and its next {} rows.\n\
         pub const FIXTURE: crate::cases::Fixture = crate::cases::Fixture {{",
        case.name,
        case.before,
        after.len()
    )
    .unwrap();
    writeln!(out, "    name: {:?},", case.name).unwrap();
    writeln!(out, "    variant: {:?},", case.variant).unwrap();
    writeln!(out, "    schema: {},", s.schema_version).unwrap();
    writeln!(out, "    writer: {:?},", writer()).unwrap();
    writeln!(out, "    state: \"\\").unwrap();
    let h = hex(&bytes);
    for (i, chunk) in h.as_bytes().chunks(96).enumerate() {
        let tail = if (i + 1) * 96 >= h.len() { "\"," } else { "\\" };
        writeln!(out, "        {}{tail}", std::str::from_utf8(chunk).unwrap()).unwrap();
    }
    let x: Vec<u64> = after
        .iter()
        .flat_map(|r| r.x.iter().map(|v| v.to_bits()))
        .collect();
    words(&mut out, "x", &x);
    writeln!(out, "    y: &[").unwrap();
    for r in after.iter().filter(|r| !r.y.is_empty()) {
        let ys: Vec<String> =
            r.y.iter()
                .map(|v| match v {
                    Some(v) => format!("Some({:#018x})", v.to_bits()),
                    None => "None".into(),
                })
                .collect();
        writeln!(out, "        {},", ys.join(", ")).unwrap();
    }
    writeln!(out, "    ],").unwrap();
    let d: Vec<u64> = after.iter().map(|r| r.d.to_bits()).collect();
    let w: Vec<u64> = after.iter().map(|r| r.w.to_bits()).collect();
    words(&mut out, "d", &d);
    words(&mut out, "w", &w);
    let pred: Vec<u64> = outs
        .iter()
        .flat_map(|o| o.pred.iter().map(|v| v.to_bits()))
        .collect();
    let n_eff: Vec<u64> = outs.iter().map(|o| o.n_eff.to_bits()).collect();
    let extra: Vec<u64> = outs
        .iter()
        .flat_map(|o| o.extra.iter().map(|v| v.to_bits()))
        .collect();
    words(&mut out, "pred", &pred);
    words(&mut out, "n_eff", &n_eff);
    words(&mut out, "extra", &extra);
    writeln!(
        out,
        "    n_features: {},\n    n_targets: {n_targets},\n    n_pred: {n_pred},\n    n_extra: {n_extra},\n}};",
        case.n_features
    )
    .unwrap();
    out
}

/// Rewrites the fixtures when `PRINT_STATE_FIXTURES` is set: with `1`,
/// every case whose file no longer holds ([`still_holds`]) and none that
/// does, so a file another platform wrote keeps its writer and its bits
/// where nothing moved them, and the files of cases gone are removed; with
/// case names, `PRINT_STATE_FIXTURES=garch_started,dcc_started`, those
/// cases' files alone.
#[test]
fn regenerate_when_asked() {
    if !regenerating() {
        return;
    }
    let dir = dir();
    std::fs::create_dir_all(&dir).unwrap();
    let cases = all();
    let named = named_cases();
    if let Some(names) = &named {
        let unknown: Vec<&String> = names
            .iter()
            .filter(|n| !cases.iter().any(|c| c.name == n.as_str()))
            .collect();
        assert!(
            unknown.is_empty(),
            "PRINT_STATE_FIXTURES names no case {unknown:?}"
        );
    } else {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            if path.extension().is_some_and(|e| e == "rs") && !cases.iter().any(|c| c.name == stem)
            {
                std::fs::remove_file(&path).unwrap();
                println!("removed {stem}.rs: no case of that name");
            }
        }
    }
    // No index: `build.rs` discovers the files on the next build.
    let (mut wrote, mut kept) = (0, 0);
    for case in &cases {
        let chosen = match &named {
            Some(names) => names.iter().any(|n| n == case.name),
            None => !still_holds(case),
        };
        if !chosen {
            kept += 1;
            continue;
        }
        let text = file_of(case);
        std::fs::write(dir.join(format!("{}.rs", case.name)), &text).unwrap();
        println!("wrote {}.rs ({} bytes)", case.name, text.len());
        wrote += 1;
    }
    // A run that rewrote the files tested nothing: the other tests return
    // early under the variable. It fails, so it never stands for a test run
    // (review S20: a broken build regenerated its fixtures and passed).
    panic!(
        "PRINT_STATE_FIXTURES rewrote {wrote} fixtures, left {kept} as written, and tested \
         nothing; run again without it to test them"
    );
}

/// Where `got` is not `want` field for field -- the same map keys in the
/// same order, the same array lengths, every value but a float equal, and
/// each float within `bound` by [`agree`] -- the first place it is not:
/// [`same_but_floats`] as a finding rather than a panic.
fn first_difference(got: &rmpv::Value, want: &rmpv::Value, bound: f64, at: &str) -> Option<String> {
    use rmpv::Value as V;
    match (got, want) {
        (V::Map(g), V::Map(w)) => {
            if g.len() != w.len() {
                return Some(format!("{at}: {} keys against {}", g.len(), w.len()));
            }
            g.iter().zip(w).find_map(|((gk, gv), (wk, wv))| {
                if gk == wk {
                    first_difference(gv, wv, bound, &format!("{at}.{gk}"))
                } else {
                    Some(format!("{at}: key {gk} against {wk}"))
                }
            })
        }
        (V::Array(g), V::Array(w)) => {
            if g.len() != w.len() {
                return Some(format!("{at}: {} entries against {}", g.len(), w.len()));
            }
            g.iter()
                .zip(w)
                .enumerate()
                .find_map(|(i, (gv, wv))| first_difference(gv, wv, bound, &format!("{at}[{i}]")))
        }
        (V::F64(g), V::F64(w)) => {
            (!agree(*g, *w, bound)).then(|| format!("{at}: {g:e} against {w:e}"))
        }
        _ => (got != want).then(|| format!("{at}: {got} against {want}")),
    }
}

/// Where the current build's run of `case` is not the committed fixture
/// `f`, which another platform wrote: the state's layout exactly and its
/// numbers within the golden files' tolerance, the continuation's inputs
/// to the bit and its reports within the same tolerance. A decay or a
/// log-likelihood runs through libm, whose last bit is the platform's.
/// `garch` calls no platform library (its `ln`, `exp` and `ln_1p` are the
/// `libm` crate's), nor does `tdigest` (its sine and cosine are series and
/// its `sqrt` correctly rounded), nor `ddsketch` (its logarithm and power
/// are series), so their cases are held to the bit: a
/// start fitted on another platform's last bits once took another path, 28%
/// away.
fn differs_from_another_writer(case: &Case, f: &Fixture) -> Option<String> {
    // `ddsketch`'s decayed form multiplies by the platform's `exp2`.
    let exact_ddsketch = f.variant == "DdSketch" && f.name != "ddsketch_decayed";
    let tol = if matches!(
        f.variant,
        "Garch"
            | "TDigest"
            | "HoeffdingTreeClassifier"
            | "HoeffdingTreeRegressor"
            | "AmfClassifier"
            | "AmfRegressor"
            | "HatClassifier"
            | "HatRegressor"
            | "SgtClassifier"
            | "SgtRegressor"
            | "AmRules"
            | "ArfClassifier"
            | "ArfRegressor"
    ) || exact_ddsketch
    {
        0.0
    } else {
        TOL
    };
    let (mut m, rows) = saved(case);
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let state = first_difference(
        &decode(&named(&m.state())),
        &decode(&f.bytes()),
        tol,
        "state",
    );
    if state.is_some() {
        return state;
    }
    let after = &rows[case.before..];
    let frozen = f.rows();
    if after.len() != frozen.len() {
        return Some(format!(
            "{} continuation rows against {}",
            after.len(),
            frozen.len()
        ));
    }
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let ybits = |v: &[Option<f64>]| v.iter().map(|x| x.map(f64::to_bits)).collect::<Vec<_>>();
    for (i, ((r, fr), want)) in after.iter().zip(&frozen).zip(f.outs()).enumerate() {
        let same_row = bits(&r.x) == bits(&fr.x)
            && ybits(&r.y) == ybits(&fr.y)
            && r.d.to_bits() == fr.d.to_bits()
            && r.w.to_bits() == fr.w.to_bits();
        if !same_row {
            return Some(format!("row {i} after the save: another input"));
        }
        let got = m.step(r);
        let numbers = |o: &Out| {
            o.pred
                .iter()
                .copied()
                .chain([o.n_eff])
                .chain(o.extra.iter().copied())
                .collect::<Vec<_>>()
        };
        let (g, w) = (numbers(&got), numbers(&want));
        if g.len() != w.len() || g.iter().zip(&w).any(|(a, b)| !agree(*a, *b, tol)) {
            return Some(format!("row {i} after the save: another report"));
        }
    }
    None
}

/// **The committed fixtures are what this build writes.** Every case of
/// the current schema is run as `PRINT_STATE_FIXTURES=1` runs it, in
/// memory, and set beside its committed file: where the platform that
/// wrote the file is this one, the text [`file_of`] would write must be
/// the file's, byte for byte; elsewhere the state's layout must be the
/// same and its numbers and the continuation's within the golden
/// tolerance ([`differs_from_another_writer`]). The other checks load a
/// fixture, go on from it and save it again, which a file written before
/// a change in what a case saves still passes: it loads and re-saves its
/// own bytes. This one fails on such a file, and names it, so a change
/// that moves what a case writes regenerates the set in the same change.
#[test]
fn the_committed_fixtures_are_what_this_build_writes() {
    if regenerating() {
        return;
    }
    let mut stale = Vec::new();
    for case in &all() {
        let file = format!("{}.rs", case.name);
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == case.name)
            .unwrap_or_else(|| {
                panic!("{file}: no committed fixture; regenerate with `{REGENERATE}`")
            });
        let why = if PER_NODE_INFORMATION.contains(&f.name) {
            per_node_differs(case, f)
        } else if f.writer == writer() {
            let committed = std::fs::read_to_string(dir().join(&file))
                .unwrap_or_else(|e| panic!("{file}: {e}"));
            (file_of(case) != committed).then(|| "the text this build writes is another".to_owned())
        } else {
            differs_from_another_writer(case, f)
        };
        if let Some(why) = why {
            stale.push(format!("{file} ({why})"));
        }
    }
    assert!(
        stale.is_empty(),
        "{} committed fixture(s) are not what this build writes: {}. If the change that moved \
         them is intended, regenerate the set with `{REGENERATE}`",
        stale.len(),
        stale.join("; ")
    );
}

/// The anchored MAD sketches' forms (schema 64, task 278, the user's
/// 2026-10-26; schema 65, task 323). `huber_mad_anchored`,
/// `sgd_huber_mad_anchored`, `marginal_bins_huber_anchored`, `quantile_mad`
/// and `huber_mad_awaiting` set the flag with the refit off, every sketch
/// on the grid fixed at 1; `quantile_refit` is saved while its refit
/// waits, its sketches untouched on the grid, and `quantile_refit_done`
/// after it, anchored at the converged residuals' median. The cases
/// without the flag write it `false` and keep no anchor, the form a state
/// saved before schema 64 goes on in. A sketch a state of 64 or earlier
/// held is marked to keep anchoring at its first value:
/// `huber_mad_awaiting_first_value` writes that mark on every sketch,
/// saved awaiting, and `huber_refit_first_value` on every sketch, saved
/// mid-buffer, anchored at its first residual; no other case writes it.
#[test]
fn the_anchored_sketch_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let robust = ["model", "Robust"];
    let sgd = ["model", "Sgd"];
    let bins = ["model", "Marginal", "bins", "hist", "scales"];
    let robust_cfg = ["model", "Robust", "cfg"];
    let sgd_cfg = ["model", "Sgd", "cfg"];
    let bins_cfg = ["model", "Marginal", "cfg", "bins"];
    #[derive(Clone, Copy, Debug)]
    enum Anchors {
        None,
        Grid,
        Set,
        Awaiting,
    }
    // (case, where its sketches are, where its flag is, whether it is set,
    // its anchors)
    type Form<'a> = (&'a str, &'a [&'a str], &'a [&'a str], bool, Anchors);
    let cases: [Form; 13] = [
        (
            "huber_mad_anchored",
            &robust,
            &robust_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "huber_mad_awaiting_first_value",
            &robust,
            &robust_cfg,
            true,
            Anchors::Awaiting,
        ),
        (
            "huber_refit_first_value",
            &robust,
            &robust_cfg,
            true,
            Anchors::Set,
        ),
        ("quantile_mad", &robust, &robust_cfg, true, Anchors::Grid),
        ("quantile_refit", &robust, &robust_cfg, true, Anchors::Grid),
        (
            "quantile_refit_done",
            &robust,
            &robust_cfg,
            true,
            Anchors::Set,
        ),
        (
            "huber_mad_awaiting",
            &robust,
            &robust_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "sgd_huber_mad_anchored",
            &sgd,
            &sgd_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "marginal_bins_huber_anchored",
            &bins,
            &bins_cfg,
            true,
            Anchors::Grid,
        ),
        (
            "marginal_bins_refit_done",
            &bins,
            &bins_cfg,
            true,
            Anchors::Set,
        ),
        ("huber_mad", &robust, &robust_cfg, false, Anchors::None),
        ("sgd_huber_mad", &sgd, &sgd_cfg, false, Anchors::None),
        (
            "marginal_bins_huber",
            &bins,
            &bins_cfg,
            false,
            Anchors::None,
        ),
    ];
    // The histogram a state of 64 builds at its freeze anchors each sketch
    // at its first deviation, marked so; `marginal_bins_refit_first_value_frozen`
    // is saved past that freeze, its mark `before_65` cleared there (schema
    // 67) and its two sketches marked.
    let marked_cases = [
        "huber_mad_awaiting_first_value",
        "huber_refit_first_value",
        "marginal_bins_refit_first_value_frozen",
    ];
    for (name, place, flag_at, flag, anchors) in cases {
        let v = decoded(name);
        let path: Vec<&str> = flag_at.iter().copied().chain(["mad_anchor"]).collect();
        let got = at(&v, &path).and_then(rmpv::Value::as_bool);
        assert_eq!(got, Some(flag), "{name}: cfg.mad_anchor");
        let is_q = name.starts_with("quantile");
        let key = if is_q { "iqr" } else { "mad" };
        let path: Vec<&str> = place.iter().copied().chain([key]).collect();
        let sketches = at(&v, &path)
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no sketches"));
        assert_eq!(sketches.len(), 2, "{name}: a sketch a target");
        for q in sketches {
            if is_q {
                let an = at(q, &["neg", "anchor"]).and_then(rmpv::Value::as_f64);
                let ap = at(q, &["pos", "anchor"]).and_then(rmpv::Value::as_f64);
                for a in [an, ap] {
                    match anchors {
                        Anchors::None => assert_eq!(a, None, "{name}: an anchor without the flag"),
                        Anchors::Grid => assert_eq!(a, Some(1.0), "{name}: the grid fixed at 1"),
                        Anchors::Set => assert!(
                            a.is_some_and(|a| a > 0.0 && a != 1.0),
                            "{name}: anchor {a:?}"
                        ),
                        Anchors::Awaiting => assert_eq!(a, Some(0.0), "{name}: awaiting"),
                    }
                }
            } else {
                let mark = at(q, &["anchor_by_first_value"]).and_then(rmpv::Value::as_bool);
                assert_eq!(
                    mark,
                    marked_cases.contains(&name).then_some(true),
                    "{name}: anchor_by_first_value"
                );
                let a = at(q, &["anchor"]).and_then(rmpv::Value::as_f64);
                match anchors {
                    Anchors::None => assert_eq!(a, None, "{name}: an anchor without the flag"),
                    Anchors::Grid => assert_eq!(a, Some(1.0), "{name}: the grid fixed at 1"),
                    Anchors::Set => assert!(
                        a.is_some_and(|a| a > 0.0 && a != 1.0),
                        "{name}: anchor {a:?}"
                    ),
                    Anchors::Awaiting => assert_eq!(a, Some(0.0), "{name}: awaiting"),
                }
            }
        }
    }
    // While a refit waits its buffers hold each row's `|e|`, a finite
    // number at least 0 or -1 where the scale took none, and the sketch
    // holds nothing; a state of 64 read by this build holds none, its
    // sketch fed.
    for (name, place, keeps) in [
        ("huber_refit", &robust, true),
        ("quantile_refit", &robust, true),
        ("sgd_huber_refit", &sgd, true),
        ("huber_refit_first_value", &robust, false),
    ] {
        let v = decoded(name);
        let path: Vec<&str> = place.iter().copied().chain(["refit"]).collect();
        let bufs = at(&v, &path).and_then(rmpv::Value::as_array).unwrap();
        assert_eq!(bufs.len(), 2, "{name}: a buffer a target");
        for b in bufs {
            let rows = at(b, &["rows"]).and_then(rmpv::Value::as_array).unwrap();
            let learned = at(b, &["learned"]).and_then(rmpv::Value::as_u64).unwrap();
            assert!(!rows.is_empty() && learned > 0, "{name}: an open buffer");
            let resid = at(b, &["resid"]).unwrap();
            if keeps {
                let e = resid.as_array().unwrap();
                assert_eq!(e.len() as u64, learned, "{name}: an |e| a row");
                assert!(
                    e.iter().filter_map(rmpv::Value::as_f64).any(|e| e > 0.0),
                    "{name}: {e:?}"
                );
            } else {
                assert!(resid.is_nil(), "{name}: {resid:?}");
            }
        }
        let is_q = name.starts_with("quantile");
        let key = if is_q { "iqr" } else { "mad" };
        let path: Vec<&str> = place.iter().copied().chain([key]).collect();
        let fed = at(&v, &path)
            .and_then(rmpv::Value::as_array)
            .unwrap()
            .iter()
            .any(|q| {
                if is_q {
                    at(q, &["neg", "buckets"])
                        .and_then(rmpv::Value::as_array)
                        .is_some_and(|b| !b.is_empty())
                        || at(q, &["pos", "buckets"])
                            .and_then(rmpv::Value::as_array)
                            .is_some_and(|b| !b.is_empty())
                } else {
                    at(q, &["buckets"])
                        .and_then(rmpv::Value::as_array)
                        .is_some_and(|b| !b.is_empty())
                }
            });
        assert_eq!(fed, !keeps, "{name}: the sketch fed");
    }
    // A histogram whose refit waits holds each row's deviations from each
    // target's location; one a state of 64 left inside its warm-up builds
    // its histogram by that build's rule, and says so.
    let v = decoded("marginal_bins_refit");
    let held = at(&v, &["model", "Marginal", "bins", "hist", "scales", "held"]).unwrap();
    let e = at(held, &["e"]).and_then(rmpv::Value::as_array).unwrap();
    let w = at(held, &["w"]).and_then(rmpv::Value::as_array).unwrap();
    assert!(!w.is_empty() && e.len() == 2 * w.len(), "{held:?}");
    assert!(e.iter().filter_map(rmpv::Value::as_f64).any(|e| e > 0.0));
    let v = decoded("marginal_bins_refit_first_value");
    let b = at(&v, &["model", "Marginal", "bins"]).unwrap();
    assert!(at(b, &["hist"]).is_some_and(rmpv::Value::is_nil));
    assert_eq!(
        at(b, &["before_65"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );
    assert!(
        at(b, &["held"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|h| !h.is_empty())
    );
    // Past its freeze the mark is cleared (schema 67, task 340): the
    // histogram is built, the refit's rows are held on, and the field is
    // not written. (The schema-66 build's file of the same case, marked
    // past its freeze, went with the unreleased sets in task 791.)
    let v = decoded("marginal_bins_refit_first_value_frozen");
    let b = at(&v, &["model", "Marginal", "bins"]).unwrap();
    assert!(at(b, &["hist"]).is_some_and(|h| !h.is_nil()));
    assert!(at(b, &["before_65"]).is_none(), "cleared at the freeze");
    assert!(
        at(b, &["held"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|h| !h.is_empty()),
        "saved before its refit"
    );
    for f in frozen::ALL {
        if f.name != "marginal_bins_refit_first_value" {
            let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
            assert_eq!(sketches(&v, "before_65"), 0, "{}", f.name);
        }
    }
    // No other fixture writes the mark.
    for f in frozen::ALL {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let marked = sketches(&v, "anchor_by_first_value");
        let want = if marked_cases.contains(&f.name) { 2 } else { 0 };
        assert_eq!(marked, want, "{}: marked sketches", f.name);
    }
}

/// A fixture written on another platform is compared number by number, and
/// a configuration can hold an infinity (`solve_every`, `revert_half_life`):
/// equal infinities agree at any tolerance, and unequal numbers at none.
#[test]
fn equal_infinities_agree_at_any_tolerance() {
    for tol in [0.0, 1e-12] {
        assert!(agree(f64::INFINITY, f64::INFINITY, tol));
        assert!(agree(f64::NEG_INFINITY, f64::NEG_INFINITY, tol));
        assert!(!agree(f64::INFINITY, f64::NEG_INFINITY, tol));
        assert!(!agree(f64::INFINITY, 1e300, tol));
        assert!(!agree(1e300, f64::INFINITY, tol));
        assert!(agree(f64::NAN, -f64::NAN, tol));
        assert!(!agree(f64::NAN, 1.0, tol));
    }
    assert!(!agree(1.0, 1.0 + 1e-15, 0.0));
    assert!(agree(1.0, 1.0 + 1e-15, 1e-12));
}

/// A kept `full` or `diag` `hmm` state put under the prior
/// ([`UNDER_THE_PRIOR`]): the kept state holds none, and the converted one
/// holds `ŝ` and `V`, `ŝ` one number a feature, and `f` beside the factor
/// form alone, one a feature; a seeded state's `ŝ` and `V` not 0, and a
/// factor form's states each `σ = 1`, taken up again.
fn under_the_prior_rule(kept: &rmpv::Value, saved: &rmpv::Value, what: &str) {
    assert!(
        at(kept, &["model", "Hmm", "stabilized"]).is_none(),
        "{what}: the kept state holds a prior"
    );
    let d = at(saved, &["model", "Hmm", "cfg", "n_features"])
        .and_then(rmpv::Value::as_u64)
        .unwrap() as usize;
    let list = |path: &[&str]| -> Vec<f64> {
        at(saved, path)
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{what}: no {}", path.join(".")))
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let scale = list(&["model", "Hmm", "stabilized", "scale"]);
    let prior = list(&["model", "Hmm", "stabilized", "factored_prior"]);
    let weight = at(saved, &["model", "Hmm", "stabilized", "scale_weight"])
        .and_then(rmpv::Value::as_f64)
        .unwrap();
    let seeded = at(saved, &["model", "Hmm", "seeded"])
        .and_then(rmpv::Value::as_bool)
        .unwrap();
    let factors = at(saved, &["model", "Hmm", "factor_states"])
        .and_then(rmpv::Value::as_array)
        .map_or(0, Vec::len);
    assert_eq!(scale.len(), d, "{what}: ŝ");
    assert_eq!(prior.len(), if factors > 0 { d } else { 0 }, "{what}: f");
    assert_eq!(
        seeded,
        weight > 0.0 && scale.iter().all(|s| *s > 0.0),
        "{what}: ŝ and V"
    );
    for f in at(saved, &["model", "Hmm", "factor_states"])
        .and_then(rmpv::Value::as_array)
        .into_iter()
        .flatten()
    {
        assert_eq!(
            at(f, &["sigma"]).and_then(rmpv::Value::as_f64),
            Some(1.0),
            "{what}: taken up again"
        );
    }
}

/// A `huber` or `quantile` state of 71 or earlier, loaded and saved
/// ([`started_fresh`]): every key the kept state held, in the current
/// fixture's layout key for key, with each target's moments over every row
/// empty -- no weight, every moment 0 -- and its scales none under
/// `standardize`, and neither without it.
fn started_fresh_rule(kept: &rmpv::Value, saved: &rmpv::Value, current: &rmpv::Value, what: &str) {
    let model = |v: &rmpv::Value| -> Vec<(String, rmpv::Value)> {
        at(v, &["model", "Robust"])
            .and_then(rmpv::Value::as_map)
            .unwrap_or_else(|| panic!("{what}: no Robust"))
            .iter()
            .map(|(k, v)| (k.as_str().unwrap().to_owned(), v.clone()))
            .collect()
    };
    let keys = |m: &[(String, rmpv::Value)]| m.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
    let (s, mut c) = (model(saved), model(current));
    // A kept state goes on under the warm-up it was saved under and writes
    // no `warm_by_variance` (`WARM_UP_BY_VARIANCE`), which a quantile fit
    // of this build writes.
    if !s.iter().any(|(k, _)| k == "warm_by_variance") {
        c.retain(|(k, _)| k != "warm_by_variance");
    }
    assert_eq!(keys(&s), keys(&c), "{what}: the current layout");
    let get = |m: &[(String, rmpv::Value)], k: &str| {
        m.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    };
    for (k, _) in model(kept) {
        assert!(get(&s, &k).is_some(), "{what}: {k} dropped");
    }
    let standardize = at(saved, &["model", "Robust", "cfg", "standardize"])
        .and_then(rmpv::Value::as_bool)
        .unwrap();
    let spread = get(&s, "spread").unwrap();
    let scales = get(&s, "spread_scale").unwrap();
    let (spread, scales) = (spread.as_array().unwrap(), scales.as_array().unwrap());
    if standardize {
        assert!(
            !spread.is_empty() && spread.len() == scales.len(),
            "{what}: one a target"
        );
        for d in spread {
            assert_eq!(
                held(d) - usize::from(at(d, &["k"]).is_some()),
                0,
                "{what}: {d}"
            );
        }
        assert!(
            scales
                .iter()
                .all(|v| v.as_array().is_some_and(Vec::is_empty)),
            "{what}"
        );
    } else {
        assert!(spread.is_empty() && scales.is_empty(), "{what}");
    }
}

/// A `deco` state of 71 or earlier, loaded and saved ([`RESTARTED_LEVEL`]):
/// the kept state held the older level (`rho_bar`, `rho_bar_lo`) and no
/// sums; the saved one holds the kept standardiser, cfg and blocks as they
/// were, every `rho` NaN, every weight 0, the sums empty with the share at 1,
/// and the current fixture's layout, key for key.
fn restarted_level_rule(
    kept: &rmpv::Value,
    saved: &rmpv::Value,
    current: &rmpv::Value,
    what: &str,
) {
    let path = |k: &str| ["model", "Deco", k].map(String::from);
    let get = |v: &rmpv::Value, k: &str| at(v, &path(k).each_ref().map(String::as_str)).cloned();
    assert!(
        get(kept, "rho_bar").is_some() && get(kept, "ratio").is_none(),
        "{what}: the kept layout"
    );
    assert!(
        get(saved, "rho_bar").is_none() && get(saved, "rho_bar_lo").is_none(),
        "{what}: rho_bar kept"
    );
    for key in ["cfg", "diag", "blocks"] {
        assert_eq!(get(saved, key), get(kept, key), "{what}: {key} moved");
    }
    let floats = |v: Option<rmpv::Value>| -> Vec<f64> {
        v.and_then(|v| v.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let rho = floats(get(saved, "rho"));
    assert!(
        !rho.is_empty() && rho.iter().all(|v| v.is_nan()),
        "{what}: rho {rho:?}"
    );
    assert!(
        floats(get(saved, "rho_w")).iter().all(|&w| w == 0.0),
        "{what}: the weights"
    );
    let ratio = get(saved, "ratio").unwrap_or_else(|| panic!("{what}: no sums"));
    assert_eq!(
        at(&ratio, &["w2_share"]).and_then(rmpv::Value::as_f64),
        Some(1.0),
        "{what}"
    );
    for key in ["num", "den"] {
        let v = floats(at(&ratio, &[key]).cloned());
        assert!(
            v.len() == rho.len() && v.iter().all(|x| x.is_nan()),
            "{what}: {key} {v:?}"
        );
    }
    let keys = |v: &rmpv::Value| -> Vec<String> {
        at(v, &["model", "Deco"])
            .and_then(rmpv::Value::as_map)
            .unwrap()
            .iter()
            .map(|(k, _)| k.as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(keys(saved), keys(current), "{what}: the current layout");
}

/// The Kish sums' exponents (schema 72, review 2026-11-23, REG-12): each
/// `*_tiny_weights` case is fed every weight times `2^-664`, so each sum of
/// squared weights it keeps writes a non-zero exponent beside it -- the
/// warm-up's and every level's `w2_scale` in `sgd`, `rls`'s `s2_scale`,
/// and every Gram's `q_sum` in `ewridge`, written as `[q, s]` there, and
/// its targets' `q_scale` (review 584, M11-15) -- and the cases at ordinary
/// weights write none, the bytes they had.
#[test]
fn the_kish_sums_exponents_are_written() {
    if regenerating() {
        return;
    }
    fn found(v: &rmpv::Value, key: &str, out: &mut Vec<i64>) {
        match v {
            rmpv::Value::Map(m) => {
                for (k, v) in m {
                    if k.as_str() == Some(key) {
                        // `q_sum` is a float, or `[q, s]` beside a power.
                        match v {
                            // A target's powers, one a target (review 584,
                            // M11-15).
                            rmpv::Value::Array(a) if key == "q_scale" => {
                                out.extend(a.iter().map(|v| v.as_i64().unwrap()));
                            }
                            rmpv::Value::Array(a) => out.push(a[1].as_i64().unwrap()),
                            v if key == "q_sum" => {
                                assert!(v.is_f64() || v.is_nil(), "{v}");
                            }
                            v => out.push(v.as_i64().unwrap()),
                        }
                    }
                    found(v, key, out);
                }
            }
            rmpv::Value::Array(a) => a.iter().for_each(|v| found(v, key, out)),
            _ => {}
        }
    }
    let scales = |name: &str, key: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let mut out = Vec::new();
        found(&v, key, &mut out);
        out
    };
    for (name, key, at_least) in [
        ("sgd_tiny_weights", "w2_scale", 3),
        ("rls_tiny_weights", "s2_scale", 1),
        ("ewridge_tiny_weights", "q_sum", 1),
        ("ewridge_tiny_weights", "q_scale", 1),
    ] {
        let s = scales(name, key);
        assert!(
            s.len() >= at_least && s.iter().all(|&v| v != 0),
            "{name}: {key} {s:?}"
        );
    }
    // A settled level writes its exponent, 0, beside `done` (review 584,
    // M6-6), so the ordinary cases write none or 0.
    for (name, key) in [
        ("sgd_spread", "w2_scale"),
        ("rls", "s2_scale"),
        ("ewridge", "q_scale"),
    ] {
        assert!(scales(name, key).iter().all(|&s| s == 0), "{name}: {key}");
    }
}

/// The prior's shape flag (schema 72, review 2026-11-23, HMM-3): given
/// states of the same diagonal with variances that differ keep their shape
/// and write `shaped`, `true`; the cases with no shape write it `false`,
/// since the flag of the bound on a row's influence follows it (review 584,
/// M2-3), and a state without either loads as the build before read it.
#[test]
fn the_priors_shape_flag_is_written_where_a_shape_is_kept() {
    if regenerating() {
        return;
    }
    let shaped = |name: &str| {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        assert!(
            at(&v, &["model", "Hmm", "stabilized", "scale"]).is_some(),
            "{name}: no prior"
        );
        at(&v, &["model", "Hmm", "stabilized", "shaped"]).cloned()
    };
    assert_eq!(shaped("hmm_given"), Some(rmpv::Value::Boolean(true)));
    for name in [
        "hmm_diag",
        "hmm_full",
        "hmm_full_narrow",
        "hmm_full_warming",
    ] {
        assert_eq!(shaped(name), Some(rmpv::Value::Boolean(false)), "{name}");
    }
}

/// The scales from every row (schema 72, review 2026-11-23, REG-18): each
/// standardized `huber` and `quantile` case keeps, per target, its
/// features' moments over every row it learned, holding weight, and the
/// scales its band last moved at, one per feature; a case without
/// `standardize` keeps neither.
#[test]
fn the_scales_from_every_row_are_written() {
    if regenerating() {
        return;
    }
    let mut kept = 0;
    for f in frozen::ALL
        .iter()
        .filter(|f| f.name.starts_with("huber") || f.name.starts_with("quantile"))
    {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let get = |k: &str| at(&v, &["model", "Robust", k]).cloned().unwrap();
        let standardize = get("cfg")
            .as_map()
            .unwrap()
            .iter()
            .find(|(k, _)| k.as_str() == Some("standardize"))
            .and_then(|(_, v)| v.as_bool())
            .unwrap();
        let (spread, scales) = (get("spread"), get("spread_scale"));
        let (spread, scales) = (spread.as_array().unwrap(), scales.as_array().unwrap());
        if standardize {
            assert!(
                !spread.is_empty() && spread.len() == scales.len(),
                "{}",
                f.name
            );
            for d in spread {
                let w = at(d, &["w_sum"]).and_then(rmpv::Value::as_f64).unwrap();
                assert!(w > 0.0, "{}: {d}", f.name);
            }
            assert!(
                scales
                    .iter()
                    .any(|s| s.as_array().is_some_and(|a| !a.is_empty())),
                "{}: no scales",
                f.name
            );
            kept += 1;
        } else {
            assert!(spread.is_empty() && scales.is_empty(), "{}", f.name);
        }
    }
    assert!(kept >= 10, "{kept} standardized cases");
}

/// A windowed `marginal`'s lag moments keep, beside the lagged sides about
/// the origin, the sides now over the rows a lagged one was matched with
/// and those rows' weights, in one vector, `matched` (review 2026-11-23,
/// MARG-1): every current set of a windowed lag case writes it, in the live
/// moments and in every snapshot, non-empty, and the case whose second
/// target joins late holds a weight over the matched rows below its rows'
/// where the rows before it lacked a partner. A set of 71 or earlier
/// writes none, the form a state saved before them takes (its load starts
/// them).
#[test]
fn the_sides_over_the_matched_rows_are_written() {
    if regenerating() {
        return;
    }
    fn found<'v>(v: &'v rmpv::Value, out: &mut Vec<&'v rmpv::Value>) {
        match v {
            rmpv::Value::Map(m) => {
                for (k, v) in m {
                    if k.as_str() == Some("matched") {
                        out.push(v);
                    }
                    found(v, out);
                }
            }
            rmpv::Value::Array(a) => a.iter().for_each(|v| found(v, out)),
            _ => {}
        }
    }
    let decoded =
        |f: &crate::cases::Fixture| rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let floats = |m: &rmpv::Value| -> Vec<f64> {
        m.as_array()
            .unwrap_or_else(|| panic!("{m}"))
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    for name in ["marginal_window_lags", "marginal_window_lags_joining"] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = decoded(f);
        let mut out = Vec::new();
        found(&v, &mut out);
        // The live moments and at least one snapshot.
        assert!(out.len() >= 2, "{name}: written {} times", out.len());
        assert!(out.iter().all(|m| !floats(m).is_empty()), "{name}");
        if name == "marginal_window_lags_joining" {
            // Some value strictly inside (0, 1): a weight over the matched
            // rows below the rows' own (the weights are each target's share).
            let inside = out
                .iter()
                .flat_map(|m| floats(m))
                .any(|w| w > 0.0 && w < 0.999);
            assert!(
                inside,
                "{name}: no weight over the matched rows below the rows'"
            );
        }
    }
    // The sides are written from schema 72 (PLAN 584, M16); the sets kept
    // before it hold none.
    for (schema, set) in previous_sets().into_iter().filter(|(s, _)| *s < 72) {
        for f in set.iter().filter(|f| f.name == "marginal_window_lags") {
            let v = decoded(f);
            let mut out = Vec::new();
            found(&v, &mut out);
            assert!(
                out.is_empty(),
                "v{schema}/{}: matched in a set before it",
                f.name
            );
        }
    }
}

/// Every nonlinear `kalman` fixture writes its `obs` configuration non-empty
/// (`filter`, `family`, `link`, `ukf_rule`, `ukf_noise`), while every linear
/// `kalman` fixture writes no `obs` key at all.
#[test]
fn kalman_nonlinear_fixtures_write_their_obs_forms() {
    if regenerating() {
        return;
    }
    let decoded =
        |f: &crate::cases::Fixture| rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let expected = [
        (
            "kalman_ekf_poisson",
            "poisson",
            "log",
            "ekf",
            "scalar_index",
            "expected",
        ),
        (
            "kalman_ukf_gamma_inverse",
            "gamma",
            "inverse",
            "ukf",
            "scalar_index",
            "expected",
        ),
        (
            "kalman_ukf_gaussian_logit",
            "gaussian",
            "logit",
            "ukf",
            "scalar_index",
            "plugin",
        ),
        (
            "kalman_ukf_merwe_binomial",
            "binomial",
            "logit",
            "ukf",
            "merwe",
            "expected",
        ),
    ];
    for (name, fam, lnk, flt, rule, noise) in expected {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: missing fixture"));
        let v = decoded(f);
        let obs = at(&v, &["model", "Kalman", "cfg", "obs"])
            .unwrap_or_else(|| panic!("{name}: cfg.obs missing"));
        assert_eq!(
            at(obs, &["family"]).and_then(rmpv::Value::as_str),
            Some(fam),
            "{name}"
        );
        assert_eq!(
            at(obs, &["link"]).and_then(rmpv::Value::as_str),
            Some(lnk),
            "{name}"
        );
        assert_eq!(
            at(obs, &["filter"]).and_then(rmpv::Value::as_str),
            Some(flt),
            "{name}"
        );
        assert_eq!(
            at(obs, &["ukf_rule"]).and_then(rmpv::Value::as_str),
            Some(rule),
            "{name}"
        );
        assert_eq!(
            at(obs, &["ukf_noise"]).and_then(rmpv::Value::as_str),
            Some(noise),
            "{name}"
        );
    }
    for name in [
        "kalman",
        "kalman_gap",
        "kalman_noise_units",
        "kalman_output_only",
        "kalman_square_root",
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = decoded(f);
        assert!(
            at(&v, &["model", "Kalman", "cfg", "obs"]).is_none(),
            "{name}: linear kalman fixture must not write cfg.obs"
        );
    }
    // A linear case that writes `calibrated_noise`, the last field, writes
    // `obs` before it at its default (review 584, M1-2).
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "kalman_smooth")
        .unwrap();
    let v = decoded(f);
    assert_eq!(
        at(&v, &["model", "Kalman", "cfg", "obs", "filter"]).and_then(rmpv::Value::as_str),
        Some("linear"),
        "kalman_smooth"
    );
}

/// The `kalman` prior and innovation-diagnostic fixtures freeze `coef_prior`,
/// `emit_loglik` and `emit_mahal`, while older fixtures omit all three.
#[test]
fn kalman_extras_fixtures_write_prior_and_innovation_flags() {
    if regenerating() {
        return;
    }
    let decoded =
        |f: &crate::cases::Fixture| rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();

    let lin = frozen::ALL
        .iter()
        .find(|f| f.name == "kalman_prior_loglik_mahal")
        .expect("kalman_prior_loglik_mahal fixture");
    let lv = decoded(lin);
    assert!(
        at(&lv, &["model", "Kalman", "cfg", "coef_prior"]).is_some(),
        "kalman_prior_loglik_mahal: cfg.coef_prior missing"
    );
    assert_eq!(
        at(&lv, &["model", "Kalman", "cfg", "emit_loglik"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        at(&lv, &["model", "Kalman", "cfg", "emit_mahal"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );

    let nl = frozen::ALL
        .iter()
        .find(|f| f.name == "kalman_ekf_prior")
        .expect("kalman_ekf_prior fixture");
    let nv = decoded(nl);
    assert_eq!(
        at(&nv, &["model", "Kalman", "cfg", "obs", "filter"]).and_then(rmpv::Value::as_str),
        Some("ekf")
    );
    assert!(
        at(&nv, &["model", "Kalman", "cfg", "coef_prior"]).is_some(),
        "kalman_ekf_prior: cfg.coef_prior missing"
    );
    assert!(at(&nv, &["model", "Kalman", "cfg", "emit_loglik"]).is_none());
    assert!(at(&nv, &["model", "Kalman", "cfg", "emit_mahal"]).is_none());

    for name in [
        "kalman",
        "kalman_gap",
        "kalman_noise_units",
        "kalman_output_only",
        "kalman_square_root",
    ] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = decoded(f);
        assert!(
            at(&v, &["model", "Kalman", "cfg", "coef_prior"]).is_none(),
            "{name}"
        );
        assert!(
            at(&v, &["model", "Kalman", "cfg", "emit_loglik"]).is_none(),
            "{name}"
        );
        assert!(
            at(&v, &["model", "Kalman", "cfg", "emit_mahal"]).is_none(),
            "{name}"
        );
    }
}

/// `kalman_horizons` (schema 72, before any release; review 584, M1-7)
/// writes its `forecast_spans` non-empty, the field whose presence moves
/// every position after it, and so does `kalman_tied` (schema 73), whose
/// forecasts' variances read the mean row weight; every other `kalman`
/// fixture writes none.
#[test]
fn kalman_horizons_fixture_writes_its_forecast_spans() {
    if regenerating() {
        return;
    }
    for f in frozen::ALL.iter().filter(|f| f.variant == "Kalman") {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let spans = at(&v, &["model", "Kalman", "cfg", "forecast_spans"])
            .and_then(rmpv::Value::as_array)
            .map_or(0, Vec::len);
        if f.name == "kalman_horizons" {
            assert_eq!(spans, 3, "{}: forecast_spans not frozen", f.name);
        } else if f.name == "kalman_tied" {
            assert_eq!(spans, 2, "{}: forecast_spans not frozen", f.name);
        } else {
            assert_eq!(spans, 0, "{}: forecast_spans written", f.name);
        }
    }
    assert!(
        frozen::ALL.iter().any(|f| f.name == "kalman_horizons"),
        "kalman_horizons: no fixture; add the case and regenerate"
    );
}

/// `calibrated_noise` (schema 72, before any release; review 584, M1-2 and
/// M1-4): every case built in the spec's form since writes it with the
/// instants' EW count `wn` and (schema 73, PLAN 633) the rows' `wr`, one a
/// target, non-empty and above 0, and every case a state saved before it
/// continues writes none. `kalman_tied`, three rows an instant, holds the
/// two counts apart, and so does `kalman_smooth_break`, whose first case
/// row shares the instant of the last row its build steps; every other case
/// has one row an instant, where they are the same numbers.
#[test]
fn kalman_calibrated_fixtures_write_their_row_counts() {
    if regenerating() {
        return;
    }
    let calibrated = [
        "kalman_calibrated",
        "kalman_smooth",
        "kalman_smooth_shared",
        "kalman_smooth_early",
        "kalman_smooth_break",
        "kalman_smooth_span",
        "kalman_horizons",
        "kalman_prior_loglik_mahal",
        "kalman_tied",
        "kalman_bound",
        "kalman_bound_root",
        "kalman_bound_shared",
    ];
    for f in frozen::ALL.iter().filter(|f| f.variant == "Kalman") {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let flag =
            at(&v, &["model", "Kalman", "cfg", "calibrated_noise"]).and_then(rmpv::Value::as_bool);
        let wn = at(&v, &["model", "Kalman", "wn"]).and_then(rmpv::Value::as_array);
        let wr = at(&v, &["model", "Kalman", "wr"]).and_then(rmpv::Value::as_array);
        if calibrated.contains(&f.name) {
            assert_eq!(flag, Some(true), "{}", f.name);
            let wn = wn.unwrap_or_else(|| panic!("{}: wn not written", f.name));
            let wr = wr.unwrap_or_else(|| panic!("{}: wr not written", f.name));
            assert_eq!((wn.len(), wr.len()), (2, 2), "{}", f.name);
            assert!(
                wn.iter()
                    .chain(wr)
                    .all(|n| n.as_f64().is_some_and(|n| n > 0.0)),
                "{}: {wn:?} {wr:?}",
                f.name
            );
            let tied = ["kalman_tied", "kalman_smooth_break"].contains(&f.name);
            let apart = wn.iter().zip(wr).all(|(n, r)| r.as_f64() > n.as_f64());
            assert_eq!(apart, tied, "{}: {wn:?} {wr:?}", f.name);
            if !tied {
                assert_eq!(wn, wr, "{}", f.name);
            }
        } else {
            assert!(flag.is_none() && wn.is_none() && wr.is_none(), "{}", f.name);
        }
    }
    for name in calibrated {
        assert!(
            frozen::ALL.iter().any(|f| f.name == name),
            "{name}: no fixture; add the case and regenerate"
        );
    }
}

/// The `garch_scaled` fixture writes each series' `unit` non-zero, the
/// power of two a series at `10⁻⁸⁰` is read in, and `garch_started` writes
/// it 0.
#[test]
fn garch_scaled_fixture_writes_its_unit() {
    if regenerating() {
        return;
    }
    let decoded =
        |f: &crate::cases::Fixture| rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    for (name, nonzero) in [("garch_scaled", true), ("garch_started", false)] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = decoded(f);
        let series = at(&v, &["model", "Garch", "series"])
            .and_then(rmpv::Value::as_array)
            .expect("series");
        for s in series {
            let unit = at(s, &["unit"])
                .and_then(rmpv::Value::as_i64)
                .expect("unit");
            assert_eq!(unit != 0, nonzero, "{name}: unit {unit}");
        }
    }
}

/// The `ewridge_bounded` fixture writes its `constraint` form non-empty
/// (`lo`, `hi`, `sum`), while unconstrained and linear-equality `ewridge`
/// fixtures omit `cfg.constraint`.
#[test]
fn ewridge_bounded_fixture_writes_its_constraint_form() {
    if regenerating() {
        return;
    }
    let decoded =
        |f: &crate::cases::Fixture| rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "ewridge_bounded")
        .expect("ewridge_bounded fixture");
    let v = decoded(f);
    let con = at(&v, &["model", "EwRidge", "cfg", "constraint"])
        .expect("ewridge_bounded: cfg.constraint missing");
    assert_eq!(
        at(con, &["sum"]).and_then(rmpv::Value::as_f64),
        Some(1.0),
        "ewridge_bounded: constraint.sum"
    );
    assert!(
        at(con, &["lo"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        "ewridge_bounded: constraint.lo"
    );
    for name in ["ewridge", "ewridge_constrained"] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = decoded(f);
        assert!(
            at(&v, &["model", "EwRidge", "cfg", "constraint"]).is_none(),
            "{name}: must not write cfg.constraint"
        );
    }
}

/// The `ewridge_parent_prior` fixture writes `cfg.prior_weight`,
/// `cfg.prior_include_intercept`, `dynamic_prior`, and
/// `ready.systems[*].intercept_weight` non-empty, while earlier `ewridge`
/// fixtures without a dynamic prior omit them.
#[test]
fn ewridge_parent_prior_fixture_writes_its_forms() {
    if regenerating() {
        return;
    }
    let decoded =
        |f: &crate::cases::Fixture| rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "ewridge_parent_prior")
        .expect("ewridge_parent_prior fixture");
    let v = decoded(f);
    assert_eq!(
        at(&v, &["model", "EwRidge", "cfg", "prior_weight"]).and_then(rmpv::Value::as_f64),
        Some(5.0),
        "ewridge_parent_prior: cfg.prior_weight"
    );
    assert_eq!(
        at(&v, &["model", "EwRidge", "cfg", "prior_include_intercept"])
            .and_then(rmpv::Value::as_bool),
        Some(true),
        "ewridge_parent_prior: cfg.prior_include_intercept"
    );
    assert!(
        at(&v, &["model", "EwRidge", "dynamic_prior"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|a| a.len() == 2),
        "ewridge_parent_prior: dynamic_prior"
    );
    assert!(
        at(&v, &["model", "EwRidge", "ready", "systems"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|sys| {
                sys.iter().any(|s| {
                    at(s, &["intercept_weight"])
                        .and_then(rmpv::Value::as_f64)
                        .is_some_and(|w| w > 0.0)
                })
            }),
        "ewridge_parent_prior: ready.systems[*].intercept_weight"
    );
    assert!(
        at(&v, &["model", "EwRidge", "fit_age"])
            .and_then(rmpv::Value::as_str)
            .is_some(),
        "ewridge_parent_prior: fit_age"
    );
    assert!(
        at(&v, &["model", "EwRidge", "prior_clock", "solved_w"])
            .and_then(rmpv::Value::as_array)
            .is_some_and(|a| a.len() == 2 && a.iter().all(|x| x.as_f64().is_some_and(|w| w > 0.0))),
        "ewridge_parent_prior: prior_clock.solved_w"
    );
    for name in ["ewridge", "ewridge_constrained", "ewridge_bounded"] {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        let v = decoded(f);
        assert!(
            at(&v, &["model", "EwRidge", "cfg", "prior_weight"]).is_none(),
            "{name}: must not write cfg.prior_weight"
        );
        assert!(
            at(&v, &["model", "EwRidge", "dynamic_prior"]).is_none(),
            "{name}: must not write dynamic_prior"
        );
        assert!(
            at(&v, &["model", "EwRidge", "prior_clock"]).is_none(),
            "{name}: must not write prior_clock"
        );
    }
}

/// `dist_fit`'s second target joins late, so its moments come without a fit,
/// and the t's place (empty) is written before the skewed t's: both under the
/// fixtures saved for each family.
#[test]
fn dist_fit_second_target_joins_late_and_the_t_place_is_empty() {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "dist_fit_skewt")
        .expect("dist_fit_skewt");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let fit = at(&v, &["model", "DistFit", "skewt", "1", "fit"]).expect("the second target's fit");
    assert!(
        fit.is_nil(),
        "dist_fit_skewt: the second target has started"
    );
    let t = at(&v, &["model", "DistFit", "t"]).expect("the t's place");
    assert!(
        t.as_array().is_some_and(Vec::is_empty),
        "dist_fit_skewt: the t's place is not empty"
    );
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "dist_fit_t")
        .expect("dist_fit_t");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    let fit = at(&v, &["model", "DistFit", "t", "1", "fit"]).expect("the second target's fit");
    assert!(fit.is_nil(), "dist_fit_t: the second target has started");
}

/// The GED fixture taken after a re-anchor holds that form: each target's
/// anchor is off the start's shape (`ν = 2`, where the start puts it), so the
/// trusted sums restarted at a moved fit, and its trusted weight is under
/// the target's whole weight.
#[test]
fn dist_fit_ged_reanchored_holds_a_moved_anchor() {
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "dist_fit_ged_reanchored")
        .expect("dist_fit_ged_reanchored");
    let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
    for j in ["0", "1"] {
        let anchor = at(&v, &["model", "DistFit", "ged", j, "fit", "anchor"])
            .and_then(rmpv::Value::as_array)
            .expect("a started fit's anchor");
        let nu = anchor[2].as_f64().expect("the anchor's shape");
        assert!(nu != 2.0, "target {j}: the anchor is the start's");
        let w_t = at(&v, &["model", "DistFit", "ged", j, "fit", "w_t"])
            .and_then(rmpv::Value::as_f64)
            .expect("the trusted weight");
        let w = at(&v, &["model", "DistFit", "fit", j, "w_sum"])
            .and_then(rmpv::Value::as_f64)
            .expect("the target's weight");
        assert!(w_t < w, "target {j}: trusted {w_t} of {w}");
    }
}

/// The t and skewed-t fixtures taken after a re-anchor hold that form: each
/// target's anchor is off its fit's start, the trusted sums restarted at a
/// moved fit, so they hold under half the target's weight, and they are not
/// empty (rows were learned since).
#[test]
fn dist_fit_t_and_skewt_reanchored_hold_a_moved_anchor() {
    for (name, family) in [
        ("dist_fit_t_reanchored", "t"),
        ("dist_fit_skewt_reanchored", "skewt"),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .expect("the re-anchored fixture");
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        for j in ["0", "1"] {
            let fit = |k: &str| at(&v, &["model", "DistFit", family, j, "fit", k]);
            let w_t = fit("w_t")
                .and_then(rmpv::Value::as_f64)
                .expect("the trusted weight");
            let w = at(&v, &["model", "DistFit", "fit", j, "w_sum"])
                .and_then(rmpv::Value::as_f64)
                .expect("the target's weight");
            assert!(
                w_t > 0.0 && w_t < 0.5 * w,
                "{name} target {j}: trusted {w_t} of {w}"
            );
            let g_t = fit("g_t")
                .and_then(rmpv::Value::as_array)
                .expect("the trusted score");
            assert!(
                g_t.iter().any(|g| g.as_f64() != Some(0.0)),
                "{name} target {j}: an empty trusted score"
            );
        }
    }
}

/// The largest number any key named `key` holds anywhere in `v`.
fn most_under_key(v: &rmpv::Value, key: &str) -> f64 {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .map(|(k, x)| {
                let own = if k.as_str() == Some(key) {
                    x.as_f64()
                        .or_else(|| x.as_u64().map(|u| u as f64))
                        .or_else(|| x.as_bool().map(|b| f64::from(u8::from(b))))
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                own.max(most_under_key(x, key))
            })
            .fold(0.0, f64::max),
        rmpv::Value::Array(a) => a.iter().map(|x| most_under_key(x, key)).fold(0.0, f64::max),
        _ => 0.0,
    }
}

/// A start whose level is spent over its tries counts them in the state
/// (review X1-6): `sarima`'s `tries` and `gmm`'s `held_out_tests` are
/// written above 0 by a fixture that waited, so the form a waiting start
/// takes is frozen; and a quantile fit's `warm_by_variance` is written true
/// (review X2-1), the kept sets holding its old form.
#[test]
fn the_spent_levels_try_counts_are_written() {
    if regenerating() {
        return;
    }
    for (prefix, key) in [
        ("sarima", "tries"),
        ("gmm", "held_out_tests"),
        ("quantile", "warm_by_variance"),
    ] {
        let most = frozen::ALL
            .iter()
            .filter(|f| f.name.starts_with(prefix))
            .map(|f| {
                most_under_key(
                    &rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap(),
                    key,
                )
            })
            .fold(0.0, f64::max);
        assert!(most > 0.0, "no {prefix} fixture writes a {key} above 0");
    }
}

/// `glm` keeps each target's mean squares and their weight (PLAN 635;
/// review 2026-12-05, THY-08): `glm_null_target`, the second target null
/// on a stretch, writes `n_targets` sets of `n_features` mean squares and
/// a list of one weight a target, the two targets' apart; a single
/// target's (`glm_binomial`) writes one set and one number, as schema 72
/// did, and so does every kept multi-target case of 72, its shared set.
#[test]
fn glm_keeps_each_targets_scales() {
    if regenerating() {
        return;
    }
    let decoded = |f: &crate::cases::Fixture| -> rmpv::Value {
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let floats = |v: &rmpv::Value, key: &str| -> Vec<f64> {
        let field = at(v, &["model", "Glm", key]).unwrap_or_else(|| panic!("no {key}"));
        match field {
            rmpv::Value::Array(a) => a.iter().map(|x| x.as_f64().unwrap()).collect(),
            x => vec![x.as_f64().unwrap()],
        }
    };
    let is_list =
        |v: &rmpv::Value| at(v, &["model", "Glm", "x_weight"]).is_some_and(|w| w.is_array());
    let named = |set: &[&'static crate::cases::Fixture], name: &str| -> rmpv::Value {
        decoded(
            set.iter()
                .find(|f| f.name == name)
                .unwrap_or_else(|| panic!("no {name}")),
        )
    };
    let split = named(frozen::ALL, "glm_null_target");
    let (square, weight) = (floats(&split, "x_square"), floats(&split, "x_weight"));
    assert!(is_list(&split));
    assert_eq!(
        (square.len(), weight.len()),
        (4, 2),
        "{square:?} {weight:?}"
    );
    assert!(
        square[..2] != square[2..],
        "the targets' mean squares part: {square:?}"
    );
    assert!(weight[0] > weight[1] && weight[1] > 0.0, "{weight:?}");
    let one = named(frozen::ALL, "glm_binomial");
    assert!(!is_list(&one));
    assert_eq!(floats(&one, "x_square").len(), 2);
    let (_, kept) = previous_sets()
        .into_iter()
        .find(|(s, _)| *s == 72)
        .expect("schema 72's set");
    for name in ["glm_refit", "glm_adaptive", "glm_poisson", "glm_level"] {
        let v = named(kept, name);
        assert!(!is_list(&v), "v72/{name}");
        assert_eq!(floats(&v, "x_square").len(), 2, "v72/{name}");
        let now = named(frozen::ALL, name);
        let (a, b) = (floats(&now, "x_square"), floats(&now, "x_weight"));
        assert_eq!((a.len(), b.len()), (4, 2), "{name}");
        assert!(
            a[..2] == a[2..] && b[0] == b[1],
            "{name}: its targets share their rows"
        );
    }
}

/// `glm`'s probit and complementary log-log links and its negative
/// binomial family (docs/PLAN.md task 805), each written by its name.
#[test]
fn glm_keeps_its_new_links_and_families() {
    if regenerating() {
        return;
    }
    for (name, family, link) in [
        ("glm_probit", "binomial", "probit"),
        ("glm_cloglog", "binomial", "cloglog"),
        ("glm_negative_binomial", "negative_binomial", "log"),
        ("glm_identity", "poisson", "identity"),
        ("glm_sqrt", "poisson", "sqrt"),
    ] {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"));
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let word = |key: &str| {
            at(&v, &["model", "Glm", "cfg", key])
                .and_then(rmpv::Value::as_str)
                .map(str::to_owned)
        };
        assert_eq!(
            (word("family").as_deref(), word("link").as_deref()),
            (Some(family), Some(link)),
            "{name}"
        );
    }
}

/// `glm` under an offset (docs/PLAN.md task 803): `glm_offset` writes its
/// offset and exposure flags and a refit buffer of `n_features + 4` numbers
/// a row, its last two the offset and the exposure as given, the exposure
/// above 0; `glm_offset_level` writes a waiting level with the rows' own
/// weight `raw` beside its sums. A case with no offset writes neither flag
/// and no `raw`.
#[test]
fn glm_keeps_its_offsets() {
    if regenerating() {
        return;
    }
    let named = |name: &str| -> rmpv::Value {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let flag = |v: &rmpv::Value, key: &str| {
        at(v, &["model", "Glm", "cfg", key]).and_then(rmpv::Value::as_bool)
    };
    let v = named("glm_offset");
    assert_eq!(
        (flag(&v, "offset"), flag(&v, "exposure")),
        (Some(true), Some(true))
    );
    let nf = at(&v, &["model", "Glm", "cfg", "n_features"])
        .and_then(rmpv::Value::as_u64)
        .unwrap() as usize;
    let refit = at(&v, &["model", "Glm", "refit"])
        .and_then(rmpv::Value::as_array)
        .unwrap();
    assert_eq!(refit.len(), 2);
    for r in refit {
        let rows: Vec<f64> = at(r, &["rows"])
            .and_then(rmpv::Value::as_array)
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert!(!rows.is_empty());
        assert_eq!(rows.len() % (nf + 4), 0, "{}", rows.len());
        for row in rows.chunks_exact(nf + 4) {
            assert!(row[nf + 3] > 0.0, "an exposure a stream writes: {row:?}");
        }
    }
    let v = named("glm_offset_level");
    assert_eq!(flag(&v, "offset"), Some(true));
    let level = at(&v, &["model", "Glm", "level"])
        .and_then(rmpv::Value::as_array)
        .unwrap();
    let raws: Vec<f64> = level
        .iter()
        .filter_map(|l| at(l, &["raw"]).and_then(rmpv::Value::as_f64))
        .collect();
    assert!(
        !raws.is_empty() && raws.iter().all(|r| *r > 0.0),
        "{raws:?}"
    );
    for name in ["glm_level", "glm_cap", "glm_refit"] {
        let v = named(name);
        assert_eq!(
            (flag(&v, "offset"), flag(&v, "exposure")),
            (None, None),
            "{name}"
        );
        let raws = at(&v, &["model", "Glm", "level"])
            .and_then(rmpv::Value::as_array)
            .map_or(0, |l| {
                l.iter().filter(|l| at(l, &["raw"]).is_some()).count()
            });
        assert_eq!(raws, 0, "{name}");
    }
}

/// `spectral` keeps each target's anchor under Lomb-Scargle with `detrend`
/// (PLAN 639; review 2026-12-05, THY-27 (1)): `spectral_ls_level` and
/// `spectral_window_level`, two series at levels of `1e6` and `2e6`, write
/// one anchor a target, each near its level and apart from 0; every
/// ordinary case, and every spectral case of 72, writes none, which is the
/// anchor at 0 and the bytes as they were.
#[test]
fn spectral_keeps_each_targets_anchor() {
    if regenerating() {
        return;
    }
    let anchors = |f: &crate::cases::Fixture| -> Option<Vec<f64>> {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", "Spectral", "anchors"]).map(|a| {
            a.as_array()
                .expect("a list")
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
    };
    let named = |set: &[&'static crate::cases::Fixture], name: &str| {
        *set.iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    };
    for name in ["spectral_ls_level", "spectral_window_level"] {
        let a = anchors(named(frozen::ALL, name)).unwrap_or_else(|| panic!("{name}: none"));
        assert_eq!(a.len(), 2, "{name}: {a:?}");
        for (j, r) in a.iter().enumerate() {
            let level = 1e6 * (1.0 + j as f64);
            assert!(*r != 0.0 && (r - level).abs() < 10.0, "{name}: {a:?}");
        }
    }
    for name in ["spectral", "spectral_ls", "spectral_window"] {
        assert!(anchors(named(frozen::ALL, name)).is_none(), "{name}");
    }
    let (_, kept) = previous_sets()
        .into_iter()
        .find(|(s, _)| *s == 72)
        .expect("schema 72's set");
    for name in ["spectral", "spectral_ls", "spectral_window"] {
        assert!(anchors(named(kept, name)).is_none(), "v72/{name}");
    }
}

/// `gmm` under `tied` keeps its pooled covariance (PLAN 641; review
/// 2026-12-05, THY-23): `gmm_tied` and `gmm_tied_pair` write a `pooled`
/// triangle, `k (k + 1) / 2` numbers, and no `total`, `gmm_tied_pair` of
/// two components; schema 72's `gmm_tied` writes the `total` and no
/// `pooled`.
#[test]
fn gmm_tied_keeps_its_pooled_covariance() {
    if regenerating() {
        return;
    }
    let tied = |f: &crate::cases::Fixture| -> rmpv::Value {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", "Gmm", "comps", "Tied"])
            .unwrap_or_else(|| panic!("{}: a started tied mixture", f.name))
            .clone()
    };
    let named = |set: &[&'static crate::cases::Fixture], name: &str| {
        *set.iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    };
    for (name, kk) in [("gmm_tied", 1), ("gmm_tied_pair", 2)] {
        let t = tied(named(frozen::ALL, name));
        let pooled = at(&t, &["pooled"]).and_then(|p| p.as_array().cloned());
        assert_eq!(pooled.map(|p| p.len()), Some(6), "{name}");
        assert!(at(&t, &["total"]).is_none(), "{name}");
        let comps = at(&t, &["comps"]).and_then(|c| c.as_array().cloned());
        assert_eq!(comps.map(|c| c.len()), Some(kk), "{name}");
    }
    let (_, kept) = previous_sets()
        .into_iter()
        .find(|(s, _)| *s == 72)
        .expect("schema 72's set");
    let t = tied(named(kept, "gmm_tied"));
    assert!(at(&t, &["total"]).is_some() && at(&t, &["pooled"]).is_none());
}

/// Ledoit and Wolf's fourth moments keep their power of two (PLAN 646;
/// review 2026-12-05, THY-14): `ew_cov_lw_far`, saved five rows after a
/// value at the input bound, writes `s` above 0; `ew_cov_lw`, ordinary, and
/// schema 72's `ew_cov_lw` write none.
#[test]
fn ledoit_wolfs_fourth_moments_keep_their_power() {
    if regenerating() {
        return;
    }
    let power = |f: &crate::cases::Fixture| -> Option<i64> {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", "EwCovModel", "shrink", "fourth", "s"]).map(|s| s.as_i64().unwrap())
    };
    let named = |set: &[&'static crate::cases::Fixture], name: &str| {
        *set.iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    };
    assert!(power(named(frozen::ALL, "ew_cov_lw_far")).is_some_and(|s| s > 0));
    assert_eq!(power(named(frozen::ALL, "ew_cov_lw")), None);
    let (_, kept) = previous_sets()
        .into_iter()
        .find(|(s, _)| *s == 72)
        .expect("schema 72's set");
    assert_eq!(power(named(kept, "ew_cov_lw")), None);
}

/// `pca`'s fourth moments keep their power of two (PLAN 680): `pca_far`,
/// saved five rows after a value at the input bound, writes
/// `fourth_scale` above 0; `pca`, ordinary, and schema 72's `pca` write
/// none.
#[test]
fn pcas_fourth_moments_keep_their_power() {
    if regenerating() {
        return;
    }
    let power = |f: &crate::cases::Fixture| -> Option<i64> {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", "StreamPca", "fourth_scale"]).map(|s| s.as_i64().unwrap())
    };
    let named = |set: &[&'static crate::cases::Fixture], name: &str| {
        *set.iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    };
    assert!(power(named(frozen::ALL, "pca_far")).is_some_and(|s| s > 0));
    assert_eq!(power(named(frozen::ALL, "pca")), None);
    let (_, kept) = previous_sets()
        .into_iter()
        .find(|(s, _)| *s == 72)
        .expect("schema 72's set");
    assert_eq!(power(named(kept, "pca")), None);
}

/// A quantile fit keeps its rows' squared weights (PLAN 651; review
/// 2026-12-05, THY-25): `quantile_uneven`, whose rows' weights are the
/// case's to the eighth power, holds Kish's size of its rows, `wobs²/wsq`,
/// at under half their count, the warm-up's edge (6.37 rows at three
/// coefficients) between them; `quantile` holds them apart at the case's
/// weights; Huber keeps none, and schema 72's `quantile` wrote none.
#[test]
fn a_quantile_fit_keeps_its_squared_weights() {
    if regenerating() {
        return;
    }
    let robust = |f: &crate::cases::Fixture| -> rmpv::Value {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", "Robust"]).unwrap().clone()
    };
    let floats = |v: &rmpv::Value, key: &str| -> Vec<f64> {
        at(v, &[key])
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("no {key}"))
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let named = |set: &[&'static crate::cases::Fixture], name: &str| {
        *set.iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    };
    let edge = (7.0 + 33f64.sqrt()) / 2.0;
    for (name, apart) in [("quantile_uneven", 0.5), ("quantile", 1.0)] {
        let m = robust(named(frozen::ALL, name));
        let (w, n, q) = (floats(&m, "wobs"), floats(&m, "nobs"), floats(&m, "wsq"));
        assert_eq!(q.len(), 2, "{name}");
        for j in 0..2 {
            let kish = w[j] * w[j] / q[j];
            assert!(
                kish < apart * n[j] && kish < n[j],
                "{name}: {kish} of {}",
                n[j]
            );
            if name == "quantile_uneven" {
                assert!(kish < edge && n[j] > edge, "{name}: {kish}, {}", n[j]);
            }
        }
    }
    assert!(floats(&robust(named(frozen::ALL, "huber")), "wsq").is_empty());
    let (_, kept) = previous_sets()
        .into_iter()
        .find(|(s, _)| *s == 72)
        .expect("schema 72's set");
    assert!(at(&robust(named(kept, "quantile")), &["wsq"]).is_none());
}

/// Rule 5's forty-eighth exception ([`PER_NODE_INFORMATION`]): each case's
/// written state is its 2.1.0 fixture's within [`PER_NODE_STATE`], and the
/// frozen state goes on to its frozen continuation to the bit;
/// `dist_fit_nig_heavy`'s written state is not its fixture's to the bit, so
/// the bound is what holds it.
#[test]
fn the_per_node_information_states_hold_their_bound() {
    if regenerating() {
        return;
    }
    for name in PER_NODE_INFORMATION {
        let f = frozen::ALL.iter().find(|f| f.name == *name).unwrap();
        let case = case_of(f);
        assert_eq!(per_node_differs(&case, f), None, "{name}");
        if *name == "dist_fit_nig_heavy" {
            let (m, _) = saved(&case);
            assert!(named(&m.state()) != f.bytes(), "{name}: written to the bit");
        }
    }
}

/// The solve cadence's forms on `expectile`, and its raw-unit ridge's
/// (docs/PLAN.md task 607): a
/// state with `solve_every` writes it and its row cap in the settings and
/// a schedule beside them -- mid-period, the rows and the weight since the
/// last solve and a target waiting for the next; inside the first period,
/// its mark. A state without a cadence writes none of them, so no fixture
/// before the setting moved.
#[test]
fn the_cadence_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let d = decoded("expectile_cadence");
    let m = at(&d, &["model", "Expectile"]).unwrap();
    assert!(at(m, &["cfg", "solve_every"]).is_some());
    assert!(at(m, &["cfg", "max_rows_between_solves"]).is_some());
    let sc = at(m, &["schedule"]).expect("the schedule");
    assert!(
        at(sc, &["rows"])
            .and_then(rmpv::Value::as_u64)
            .is_some_and(|n| n > 0)
    );
    assert!(
        at(sc, &["weight"])
            .and_then(rmpv::Value::as_f64)
            .is_some_and(|w| w > 0.0)
    );
    let stale = at(sc, &["stale"]).and_then(rmpv::Value::as_array).unwrap();
    assert!(
        stale.iter().any(|v| v.as_bool() == Some(true)),
        "no target waits"
    );
    assert!(at(sc, &["first_period"]).is_none());
    let d = decoded("expectile_first_period");
    let sc = at(&d, &["model", "Expectile", "schedule"]).expect("the schedule");
    assert_eq!(
        at(sc, &["first_period"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );
    let d = decoded("expectile_raw_ridge");
    let m = at(&d, &["model", "Expectile"]).unwrap();
    assert_eq!(
        at(m, &["cfg", "standardize"]).and_then(rmpv::Value::as_bool),
        Some(false)
    );
    assert!(
        at(m, &["raw_moments"]).is_none(),
        "moments kept for a raw ridge"
    );
    let d = decoded("expectile");
    let m = at(&d, &["model", "Expectile"]).unwrap();
    assert!(at(m, &["raw_moments"]).is_some());
    for path in [
        &["schedule"][..],
        &["cfg", "solve_every"],
        &["cfg", "max_rows_between_solves"],
        &["cfg", "standardize"],
    ] {
        assert!(
            at(m, path).is_none(),
            "{path:?} in a state without a cadence"
        );
    }
}

/// `glm`'s `standardize` forms (docs/PLAN.md task 607): `True` writes the
/// setting and each feature's mean beside its spread; `False` the setting
/// and no means; a state without the setting, the first release's form,
/// writes neither, so no fixture before it moved.
#[test]
fn the_glm_penalty_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let d = decoded("glm_standardized");
    let m = at(&d, &["model", "Glm"]).unwrap();
    assert_eq!(
        at(m, &["cfg", "standardize"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );
    let means = at(m, &["x_mean"]).and_then(rmpv::Value::as_array).unwrap();
    assert!(means.iter().any(|v| v.as_f64().is_some_and(|f| f != 0.0)));
    let d = decoded("glm_raw_ridge");
    let m = at(&d, &["model", "Glm"]).unwrap();
    assert_eq!(
        at(m, &["cfg", "standardize"]).and_then(rmpv::Value::as_bool),
        Some(false)
    );
    assert!(at(m, &["x_mean"]).is_none());
    let d = decoded("glm_poisson");
    let m = at(&d, &["model", "Glm"]).unwrap();
    assert!(at(m, &["cfg", "standardize"]).is_none());
    assert!(at(m, &["x_mean"]).is_none());
}

/// `glm`'s solve cadence forms (docs/PLAN.md task 607): the settings and a
/// schedule whose targets each hold a block mid-period, its steps, its
/// information share, the last solve's factor and penalty; inside the first
/// period, its mark. A state without a cadence writes none of them.
#[test]
fn the_glm_cadence_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let d = decoded("glm_cadence");
    let m = at(&d, &["model", "Glm"]).unwrap();
    assert!(at(m, &["cfg", "solve_every"]).is_some());
    assert!(at(m, &["cfg", "max_rows_between_solves"]).is_some());
    let blocks = at(m, &["schedule", "held"])
        .and_then(rmpv::Value::as_array)
        .unwrap();
    assert_eq!(blocks.len(), 2);
    for h in blocks {
        assert!(held_layout(h), "a target off the cadence: {h:?}");
        assert!(at(h, &["factor"]).is_some_and(|v| held(v) > 0));
        assert!(at(h, &["pen"]).is_some_and(|v| held(v) > 0));
    }
    assert!(
        blocks
            .iter()
            .any(|h| at(h, &["score"]).is_some_and(|v| held(v) > 0)
                && at(h, &["info"]).is_some()
                && at(h, &["stale"]).and_then(rmpv::Value::as_bool) == Some(true))
    );
    let d = decoded("glm_cadence_first_period");
    assert_eq!(
        at(&d, &["model", "Glm", "schedule", "first_period"]).and_then(rmpv::Value::as_bool),
        Some(true)
    );
    let d = decoded("glm_poisson");
    let m = at(&d, &["model", "Glm"]).unwrap();
    for path in [
        &["schedule"][..],
        &["cfg", "solve_every"],
        &["cfg", "max_rows_between_solves"],
    ] {
        assert!(at(m, path).is_none(), "{path:?}");
    }
}

/// `glm`'s rows-share form (PLAN 873): a decayed model under a link defined
/// at 0 writes `rows_share` with values in `(0, 1)`; an undecayed model and a
/// link undefined at 0 omit the field.
#[test]
fn the_glm_rows_share_form_is_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let d = decoded("glm_poisson");
    let m = at(&d, &["model", "Glm"]).unwrap();
    let share = at(m, &["rows_share"])
        .and_then(rmpv::Value::as_array)
        .expect("decayed glm_poisson writes rows_share");
    assert!(!share.is_empty());
    assert!(
        share
            .iter()
            .all(|v| v.as_f64().is_some_and(|x| x > 0.0 && x < 1.0))
    );
    for omitted in ["glm_cap", "glm_identity", "glm_sqrt"] {
        let d = decoded(omitted);
        let m = at(&d, &["model", "Glm"]).unwrap();
        assert!(
            at(m, &["rows_share"]).is_none(),
            "{omitted} omits rows_share"
        );
    }
}

/// Whether a schedule's entry for a target is a block (a map), not `nil`.
fn held_layout(v: &rmpv::Value) -> bool {
    v.is_map()
}
