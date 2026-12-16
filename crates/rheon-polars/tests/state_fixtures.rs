//! Frozen state fixtures for the files a bank and its helpers write: a bank
//! file (several specs, a group closed and drained, rows held under an
//! `embargo`, a temporal clock, a window), a second bank file of the
//! diagnostics with a memory of their own (`bank_diagnosed`), a third of an autocorrelation's
//! lagged values (`bank_autocorr`), a `with_windows` state holding
//! rows for a window that looks ahead, a `refresh_time` state part-way
//! through an interval, and one holding the rest of a tick's pair points
//! that a slice left out (`refresh_time_held`), two states of a merge of
//! streams (`merge`, holding rows at a tie; `merge_by`, under `by` and a
//! restart) -- each embedded as its bytes beside the input that
//! follows it and the frames that input gave (docs/PLAN.md task 198; review
//! round 4, D1). The models' own states are `rheon-core`'s
//! `tests/state_fixtures.rs`, on the same three checks:
//!
//! 1. **it loads**;
//! 2. **it goes on to the bit**: the next input gives the frames it gave
//!    when the fixture was written -- to the bit on the platform that wrote
//!    it, to the golden pipeline's tolerance elsewhere (libm's last bit
//!    differs by platform); a null is a null, and every other value equal;
//! 3. **it saves its bytes again**.
//!
//! The inputs and outputs are frozen as Arrow IPC (a format polars reads
//! back however it writes), in hex, as the states are: no binary file
//! (CLAUDE.md hard rule 1). Regenerate with
//!
//! ```text
//! PRINT_STATE_FIXTURES=1 cargo test -p rheon-polars --test state_fixtures
//! ```
//!
//! whenever a layout or a number moves. The minimum schema stays at 1.0's,
//! as `rheon-core`'s does; since PLAN 542 a window run's state and a
//! pipeline checkpoint are kept with a loader like the rest.
//!
//! **From 1.0** a layout change keeps the fixtures of the schema before it
//! (docs/PLAN.md §18 D1; review round 5, D1 and D2), as `rheon-core`'s
//! harness does. The first 1.x layout change, from schema 44 to 45:
//!
//! 1. copy the kinds the promise covers -- every current file, since PLAN
//!    542 the window runs' and the checkpoint's too -- to
//!    `tests/state_fixtures/v44/`, the directory the kept set, which
//!    `build.rs` finds;
//! 2. raise `SCHEMA_VERSION` to 45 and write the loader;
//! 3. regenerate the current set.
//!
//! No index lists the files: `build.rs` discovers every `<kind>.rs` under
//! `tests/state_fixtures/`, and every one under each `v<N>/`, on each
//! build, so two branches that each add a kind add two files and edit no
//! shared list.
//!
//! Each kept set is held by `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`:
//! every fixture loads through the loader, goes on to the bit against its
//! own frozen frames, and -- loaded, then saved -- writes the current
//! schema's fixture bytes of the same kind, the two being the same stream
//! saved at the same row (the exact-conversion check).

/// The fixtures `build.rs` discovers (see the module docs).
mod frozen {
    use crate::Fixture;
    include!(concat!(env!("OUT_DIR"), "/state_fixtures_index.rs"));
}

use std::fmt::Write as _;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use polars::prelude::*;
use rheon_polars::rheon_core::SCHEMA_VERSION;
use rheon_polars::rheon_core::bars::BarKind;
use rheon_polars::{
    AggKind, AggSpec, Bank, BarThreshold, Bars, BarsConfig, MIN_BANK_SCHEMA_VERSION, Merge,
    MergeConfig, RefreshCols, RefreshTime, Spec, StateKind, WindowsConfig, WindowsRun,
    checkpoint_bytes, load_checkpoint,
};

/// One frozen fixture, as `tests/state_fixtures/<name>.rs` holds it.
pub struct Fixture {
    pub name: &'static str,
    /// The schema of the build that wrote it (`rheon_core::SCHEMA_VERSION`);
    /// a helper's state carries a version of its own in its bytes, which
    /// its loader checks.
    pub schema: u32,
    pub writer: &'static str,
    pub state: &'static str,
    /// The input the continuation is fed, as Arrow IPC in hex.
    pub input: &'static str,
    /// What it gave, each frame named, as Arrow IPC in hex.
    pub output: &'static [(&'static str, &'static str)],
}

const REGENERATE: &str = "PRINT_STATE_FIXTURES=1 cargo test -p rheon-polars --test state_fixtures";

/// The schemas before the current one whose fixtures are kept, each under
/// `tests/state_fixtures/v<N>/` and loaded by this build: `previous` lists
/// them, and `previous_sets` is each set as `build.rs` found it in its
/// directory. None before 1.0
/// (the module doc has the steps from 1.0). 61, 1.0's, kept since 62
/// (docs/PLAN.md task 257): the bank files and `refresh_time` states. 62
/// kept since 63 moved `huber`'s and `sgd`'s layout (docs/PLAN.md task
/// 271): no bank fixture holds either model, so each converts to the
/// current bytes exactly. The bank files that hold a window (`bank`,
/// `bank_diagnosed`) convert otherwise since the windows' running products
/// (schema 63 before its release, docs/PLAN.md task 275; the core's
/// `state_fixtures.rs` has why): their first output row is the old build's
/// to the bit, the rest to the golden tolerance, and the state they save is
/// not compared with the current fixture's. 63 kept since 64 gave `huber`
/// and `sgd(loss = "huber")` the refit of each target's first rows
/// (docs/PLAN.md task 277): no bank fixture holds either model, so each
/// converts to the current bytes exactly, the windowed ones as above.
/// Since task 278 a spec's `quantile` draws its band in the MAD and its
/// `min_weight` holds back no learning (D-Q, D10), and `bank_diagnosed`
/// holds a quantile fit: a kept one loads in the old form (the RMS, the
/// gate holding learning back) and goes on in it to the bit, so the current
/// fixture's fit is set to that form before its first row
/// ([`kept_quantile`]) and the kept ones convert to its bytes exactly.
/// Likewise, since task 278's batch 17 a stream a spec builds folds into its
/// residual spread each slot's own prediction on the rows a gate withholds,
/// and weighs its residual autocorrelation by the row's weight
/// (`Persisted::ungated_spread`, `Persisted::weighted_autocorr`); a kept
/// state loads with neither and goes on so to the bit, so the current
/// `bank`, `bank_diagnosed` and `bank_autocorr` streams are set to that form
/// before their first row ([`kept_rules`]), and `bank_gated` freezes the
/// form a spec builds. So too, since task 278, a spec's drift detector
/// folds each slot's own residual on the rows a gate withholds
/// (`Persisted::ungated_drift`), and a spec's `ewridge` with a `min_weight`
/// learns its residual variance and first solve at its own floor
/// (`min_weight_output_only`): [`kept_rules`] leaves both out of the kept
/// forms, `bank_reset` freezes the first, and `bank_gated` the second.
///
/// 64 kept since 65 stopped choosing a MAD sketch's anchor from the
/// residuals one pass sees (task 323): while a refit waits the MAD is read
/// exactly from the `|e|` its buffer keeps beside each row, and a sketch no
/// refit anchors keeps the grid fixed at 1. A kept bank's anchored sketches
/// are anchored at their first value, or await it, and its refit buffers
/// hold no `|e|`: each model's restore marks its anchored sketches to keep
/// that rule and reads its scale from the sketch until its refit, so it
/// goes on to the bit, but the rows before the save were scaled by the old
/// rule, so its state is not the current fixture's. A kind whose kept bank
/// holds an anchored sketch, or whose current one holds an `|e|` for a
/// refit (`bank_refit`), is held to its marks and to saving bytes that load
/// back to the same ([`kept_scale_rule`]).
///
/// 65 kept since 66 made two changes (tasks 327 and 328): `hmm` and
/// `ew_class` under `covariance_type = "diag"` keep their variances alone,
/// and `corrchange(kind = "window")` keeps the count of rows its ring has
/// taken (`ring_rows`). No bank file holds a diagonal `hmm` or `ew_class`
/// (the core's fixtures hold both conversions). `bank_diagnosed`'s
/// `corr_window`, ten rows a window over two columns, is read whole, as
/// before, so it goes on to the bit; a kept one has no count and is
/// numbered from its ring's oldest row, and that file holds a window, so
/// its state is held as above. Its spec leaves `permute_every_rows` unset,
/// whose default is now the window's rows: a kept state's config keeps the
/// 50 it was saved with, and goes on with it.
///
/// 66 kept since 67 made two changes (task 340). A stream keeps the
/// readiness notices a call that learned and then failed left in it
/// (`Notified::pending`), which a build before held in memory alone, so a
/// bank saved and loaded between such a call and its next never said them;
/// a 66 file holds none and loads with none, so every kept kind converts
/// to the current bytes exactly, the windowed ones as above. The kind that
/// holds some, `bank_notice_pending`, is new at 67 and has no kept file:
/// one the 66 build wrote would hold the flags that the notices were raised
/// and not their text, another stream than the current fixture's (the
/// loader of such a file is held by `bank/notices_tests.rs`). And
/// `marginal`'s mark `before_65` is cleared once its histogram is built,
/// which no bank file holds (the core's fixtures hold that conversion).
///
/// 67 kept since 68 let `kalman` hold its covariance as the square root's
/// factor (docs/PLAN.md task 281 (3)), written only where it is not the
/// covariance form; no bank file holds a `kalman`, and a 67 file loads as
/// it was, so every kept kind converts to the current bytes exactly.
///
/// And since review P1 (rule 5's twenty-first exception, the user's,
/// 2026-11-20), under `label_clock` a row of weight 0 is held and learned at
/// its label time, as `embargo` learns it, where a build before scored it
/// and held nothing. A state saved before holds none of its zero-weight
/// rows, so the two kinds whose frame has them, `bank_label_clock` and
/// `bank_conformal_auto`, continue by the new rule from the rows they hold,
/// not to their frozen frames nor to the current fixture's; no layout
/// changed. PLAN 539 then counts such a row in no clock, and holds it for
/// nothing ([`zero_weight_clock::ZERO_WEIGHT_CLOCK`]).
///
/// 69 kept since 70 put `hmm` under `"full"` and `"diag"` that learns under
/// a stabilized prior (rule 5's twenty-second exception, the user's,
/// 2026-11-20): its state gains the prior, and every `hmm` state writes its
/// factor list and its configuration's `prior_rows`, and a spec its
/// `prior_rows`. The bank files hold one `hmm`, under `"tied"`, which takes
/// no prior and goes on to the bit, so every kept kind converts to the
/// current bytes exactly. The 69 set was written by the build that held the
/// zero-weight rows, so its two label kinds converted exactly too, until
/// PLAN 539 ([`zero_weight_clock::ZERO_WEIGHT_CLOCK`]).
///
/// 70 kept since 71 ended a bank file and a window run's state (version 11)
/// with a checksum of their bytes (review P7). A kept file has none and
/// loads as it did, so every kept kind goes on to the bit and converts to
/// the current bytes exactly, the windows states included. No bank file
/// here holds a formula target; a 70 bank whose target's core is version 10
/// is held by `state_checksum.rs`.
///
/// 71 kept since 72 wrote every state file in one envelope (PLAN 542): its
/// first entries are `magic` (`"rheon-state"`), `kind` and `version`, its
/// last the checksum; a window run's state is version 12 and a
/// `refresh_time` state version 3, which gains the checksum and names its
/// clock's kind `clock_kind`. A kept file begins with its kind's old magic
/// and loads through its loader, so every kept kind goes on to the bit and
/// converts to the current bytes exactly. Two kinds are new at 72 and have
/// no kept file: `bank_formula`, a bank holding a formula target's window
/// core, the form a bank file embeds a window run's state in, and
/// `checkpoint`, a pipeline checkpoint of a `refresh_time` state, a window
/// run's and that bank's, and, from PLAN 541, a merge's too. A merge's
/// state is a kind of its own, version 1, new at 72 with `merge` and
/// `merge_by`; and, from PLAN 556, `merge_carry`, a merge carrying values
/// forward, and `refresh_time_age` and `refresh_time_age_held`, grids that
/// give each value's age, each new at 72 in a version that did not move,
/// since a state without either writes the bytes it did. The 71 set was written by the build that counts a
/// zero-weight row in no clock (PLAN 539), so [`zero_weight_clock::ZERO_WEIGHT_CLOCK`] is for
/// the sets before it.
///
/// 72 kept since 73 gave each row held for its label under a column
/// `coef_prior` its own row's prior (task 626), and `kalman` under
/// `calibrated_noise` the rows' EW count `wr` beside the instants' `wn`
/// (PLAN 633; `rheon-core`'s `kalman_tied`), which a 72 bank's `kalman`
/// loads seeded from `wn`; no kept bank has two rows at one instant. Every
/// kept kind but one converts to the current bytes exactly.
/// `v72/bank_held_prior` was written by rheon 2.1.0 itself: its held rows
/// keep no prior, the loader gives each NaN, and it is held to rule 5's
/// forty-fifth exception ([`held_prior::kept_rows_given_no_prior`]).
/// From 73 too a robust sandwich's bread folds every row the fit learns,
/// and keeps the coverage sums its meat is read over (PLAN 622): a kept
/// bank with `emit_robust_se` loads with them at 0, a scale of 1, and is
/// held to rule 5's forty-seventh exception ([`robust_cover::COVER_SEEDED`]).
///
/// 74 kept since 75 let a cross operator read a carried cross-section
/// (task 712): a window run's state is version 16, which a version-15
/// state is without a carried operator, so every kept kind goes on to the
/// bit and converts to the current bytes exactly.
/// `with_windows_cross_carry` is new at 75 and has no kept file.
///
/// The kept schemas, each a `v<N>/` directory found beside the current set.
fn previous() -> Vec<u32> {
    frozen::PREVIOUS_SETS.iter().map(|(s, _)| *s).collect()
}

/// Each kept schema's set, as `build.rs` found it on disk.
fn previous_sets() -> Vec<(u32, &'static [&'static Fixture])> {
    frozen::PREVIOUS_SETS.to_vec()
}

/// The golden pipeline's tolerance, off the writer's platform.
const TOL: f64 = 1e-12;

fn regenerating() -> bool {
    std::env::var("PRINT_STATE_FIXTURES").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The fixtures `PRINT_STATE_FIXTURES` names: `None` for `1`, every one;
/// otherwise its comma-separated names, so a change to one model rewrites
/// that model's files and no other.
fn named_fixtures() -> Option<Vec<String>> {
    let v = std::env::var("PRINT_STATE_FIXTURES").ok()?;
    (v != "1").then(|| v.split(',').map(|n| n.trim().to_owned()).collect())
}

fn writer() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    let s: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    s.chunks(2)
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}

fn ipc(df: &DataFrame) -> Vec<u8> {
    let mut out = Vec::new();
    IpcWriter::new(&mut out)
        .finish(&mut df.clone())
        .expect("a frame writes as IPC");
    out
}

fn from_ipc(hex_text: &str) -> DataFrame {
    IpcReader::new(Cursor::new(unhex(hex_text)))
        .finish()
        .expect("a frozen frame reads back")
}

// --- the streams ------------------------------------------------------------

/// The bank's specs: a temporal clock with duration parameters and a weight,
/// rows held under an `embargo`, groups closed as the key grows, a window,
/// and the integer clock's forms (task 200; review round 5, B1): an `Int64`
/// clock under a fractional `gap_cap` and `embargo` (rows held, each with
/// an integer stamp), saved right after a skipped row, so the removed and
/// pending ticks hold time and are written; a `UInt32`
/// clock that starts over at each session, under a `session_gap`, for the
/// width and the elapsed clock's removed ticks; a group closed on
/// session, whose PCA continuity is kept per group (`pca_prev_by_group`);
/// and a `min_weight` above the ceiling its half-life allows, saved inside
/// the wait its readiness notice counts (task 208, schema 46): the floor
/// and the noise gate have withheld every row since the stream was 95%
/// settled, a half-life not yet past, so the notice comes in the
/// continuation. And a windowed `ewridge` with its residual spread (task
/// 217, schema 52): the row counts its cross-moments keep, live and in its
/// window's snapshots, and the spread ring's own, per slot. The `audit`
/// is in the second file's specs ([`diagnosed_specs`]).
fn specs() -> Vec<Spec> {
    [
        r#"{"name": "dated", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "ts", "half_life": "10m", "gap_cap": "1h", "weight": "w"}"#,
        r#"{"name": "embargoed", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 40.0, "gap_cap": 50.0, "embargo": 3.0}"#,
        r#"{"name": "closing", "model": {"type": "ew_cov"}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g", "group_close": "monotone"}"#,
        r#"{"name": "windowed", "model": {"type": "ew_cov", "window_size": 12.0, "bias": true}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0}"#,
        r#"{"name": "int_clock", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "xi"], "clock": "ti", "half_life": 160.0, "gap_cap": 6.5, "embargo": 12.5, "weight": "w"}"#,
        r#"{"name": "uint_clock", "model": {"type": "ew_cov"}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "tu", "half_life": 80.0, "gap_cap": 6.5, "session": "s", "session_gap": 3.5}"#,
        r#"{"name": "sessioned", "model": {"type": "ew_cov", "pca": 1}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g", "session": "s", "group_close": "session"}"#,
        r#"{"name": "waiting", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 16.0, "min_weight": 30.0}"#,
        r#"{"name": "spread_window", "model": {"type": "ewridge", "window_size": 12.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "emit_sigma": true}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The specs of the second bank file, `bank_diagnosed`: the diagnostics
/// with a memory of their own (docs/PLAN.md task 221, schema 55), in a file
/// of their own so that neither file passes the 250 KB a source file is
/// held to. A half-life of 10 clock units settles the stream 95% well
/// before the save, from which the diagnostics fold (task 232 (1)). And an
/// `audit` with its pairs (task 223 (b), schema 54): a spec the bank's file
/// names, which reads every row. It moved here from the first file when the
/// fourth `withheld_reason` (task 239) took that file past the cap. And
/// the keys and words a spec took at 1.0 (task 244, schema 61), each in the
/// file's specs: `kmeans`' `n_clusters` and `init = "k-means++"`, `hmm`'s
/// `n_components` and `covariance_type = "tied"`, `bocpd`'s
/// `covariance_type = "full"` and its four priors, `corrchange`'s
/// `window_rows` and `change_action = "reset"`, and `ew_cov`'s
/// `max_rows_between_pcas` and `snapshot_every`.
fn diagnosed_specs() -> Vec<Spec> {
    [
        r#"{"name": "diagnosed", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "embargo": 2.0, "horizon_rows": 2, "emit_calibration": true, "calibration_half_life": 90.0, "emit_breaks": true, "emit_robust_se": true, "robust_se_lags": 2, "coef_every": 4.0, "emit_specification": true, "ljung_box_lags": 3, "emit_tails": true, "emit_influence": true, "emit_feature_health": true}"#,
        r#"{"name": "quantiled", "model": {"type": "quantile", "quantile": 0.8}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "embargo": 2.0, "horizon_rows": 2, "emit_calibration": true, "emit_breaks": true}"#,
        r#"{"name": "audited", "model": {"type": "audit", "pairs": true}, "targets": ["x0"], "features": ["x0", "x1", "y"], "clock": "t", "gap_cap": 50.0}"#,
        r#"{"name": "clustered", "model": {"type": "kmeans", "n_clusters": 2, "init": "k-means++", "warm_rows": 8}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0}"#,
        r#"{"name": "regimes", "model": {"type": "hmm", "n_components": 2, "covariance_type": "tied", "precision_prior": 0.01, "warm_rows": 8, "init": "first"}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0}"#,
        r#"{"name": "changing", "model": {"type": "bocpd", "covariance_type": "full", "mean_prior": [0.0, 0.0], "mean_precision_prior": 1.0, "degrees_of_freedom_prior": 5.0, "covariance_prior": [1.0], "max_run": 40}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0}"#,
        r#"{"name": "corr_window", "model": {"type": "corrchange", "kind": "window", "window_rows": 10, "change_action": "reset", "n_perm": 20}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0}"#,
        r#"{"name": "components", "model": {"type": "ew_cov", "pca": 1, "max_rows_between_pcas": 5, "window_size": 12.0, "snapshot_every": 3.0}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The spec of the third bank file, `bank_autocorr`: the residuals' EW
/// autocorrelation at a lag of 3, so that the values it keeps for the lag
/// are frozen non-empty (review round 9 of tasks 270 and 271, R3-3). In a
/// file of its own: a spec added to `bank_diagnosed` would change the
/// stream the kept schemas' `bank_diagnosed` files were written from, and
/// they could no longer convert to the current bytes; and that file is
/// near the 250 KB cap.
fn autocorr_specs() -> Vec<Spec> {
    [
        r#"{"name": "autocorrelated", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "emit_autocorr": true, "resid_autocorr_lag": 3}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The spec whose closed groups the continuation drains.
const CLOSING: usize = 2;

/// Rows of the bank's stream, and the row it is saved at.
const N: usize = 120;
const SPLIT: usize = 80;

/// A seeded generator in `[-1, 1)`, integer arithmetic alone.
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Nanoseconds since the Unix epoch of 2024-01-01T00:00:00.
const T0_NS: i64 = 1_704_067_200_000_000_000;

/// Features `x0`, `x1` (null now and then), a target `y`, weights `w` with
/// zeros among them, a drifting level `mid`, a number clock `t` in quarter
/// steps, the same instants as a `Datetime` `ts`, and a group key `g` that
/// only grows, blocks of 25. Beside them, for the integer clock (task 200):
/// the same clock in whole units, `ti = 4t` as `Int64`; a session `s` of 20
/// rows, and `tu` as `UInt32`, `ti` since the session began, so it steps
/// back at each session change; `xi`, `x1`'s value null on the last row of
/// each session, so the row before the save ([`SPLIT`]) is skipped; and a
/// running count `cum`, an integer input to `increment`. None of them
/// draws on the generator, so the other columns are what they were.
fn frame() -> DataFrame {
    let mut r = lcg(198);
    let (mut t, mut ts, mut g, mut x0, mut x1) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut y, mut w, mut mid) = (vec![], vec![], vec![]);
    let (mut ti, mut tu, mut s, mut xi, mut cum) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut clock, mut level) = (0.0f64, 100.0f64);
    let (mut session_start, mut count) = (0i64, 0i64);
    for i in 0..N {
        if i > 0 {
            clock += 0.25 * (1.0 + (4.0 * (r() + 1.0)).floor());
        }
        t.push(clock);
        ts.push(T0_NS + (clock * 1e9) as i64);
        g.push((i / 25) as i64);
        let (a, b) = (r(), r());
        x0.push((i % 17 != 5).then_some(a));
        x1.push((i % 23 != 9).then_some(b));
        y.push(2.0 * a - b + 0.1 * r());
        w.push(if i % 13 == 6 { 0.0 } else { 1.0 + 0.5 * r() });
        level += 0.1 * r();
        mid.push(level);
        let whole = (clock * 4.0) as i64;
        if i % 20 == 0 {
            session_start = whole;
        }
        ti.push(whole);
        tu.push((whole - session_start) as u32);
        s.push((i / 20) as i64);
        xi.push((i % 20 != 19).then_some(b));
        count += 1 + (i % 3) as i64;
        cum.push(count);
    }
    assert!(
        xi[SPLIT - 1].is_none(),
        "the row before the save is skipped, so the pending ticks hold its step"
    );
    let ts = Series::new("ts".into(), ts)
        .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
        .unwrap();
    df!("t" => t, "ts" => ts, "g" => g, "x0" => x0, "x1" => x1, "y" => y, "w" => w, "mid" => mid,
        "ti" => ti, "tu" => tu, "s" => s, "xi" => xi, "cum" => cum)
    .unwrap()
}

/// Three series ticking at their own pace on a number clock, long form.
fn ticks() -> DataFrame {
    let mut r = lcg(11);
    let (mut series, mut t, mut v) = (vec![], vec![], vec![]);
    let mut clock = 0.0;
    for _ in 0..120 {
        clock += 0.5 * (1.0 + (2.0 * (r() + 1.0)).floor());
        let pick = r();
        series.push(if pick < -0.2 {
            "a"
        } else if pick < 0.5 {
            "b"
        } else {
            "c"
        });
        t.push(clock);
        v.push(100.0 + r());
    }
    df!("series" => series, "t" => t, "v" => v).unwrap()
}

/// The same ticks on an integer clock: `t` doubled, as `Int64` (task 200).
fn ticks_int() -> DataFrame {
    let mut df = ticks();
    let t = (df.column("t").unwrap().as_materialized_series() * 2.0)
        .cast(&DataType::Int64)
        .unwrap();
    df.with_column(t.into()).unwrap();
    df
}

fn refresh_cols() -> RefreshCols<'static> {
    RefreshCols {
        series: "series",
        clock: "t",
        value: "v",
        group: None,
        keep: &[],
    }
}

fn refresh_names() -> Vec<String> {
    ["a", "b", "c"].map(str::to_string).to_vec()
}

/// A backward mean and a mean that looks ahead, so rows are held across the
/// save; a standard deviation on the mean's kernel, which makes its queue a
/// variance's, six wide, and a biased variance with no window, whose running
/// sums are six wide too (task 212).
fn windows_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "ahead", "tree": ["-", ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}], ["col", "mid"]]},
               {"name": "spread", "tree": ["ewm_std", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "var", "tree": ["ewm_var", ["col", "mid"], {"half_life": 5.0, "bias": true}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

fn window_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "mid"]).unwrap()
}

/// The quantile's three sketches (docs/PLAN.md task 272 (d), windows state
/// 10): a running one with no window, a windowed one, whose `front` rows
/// keep what their buckets held before them, and one looking ahead, so rows
/// are held across the save; each with its level.
fn windows_quantile_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "median", "tree": ["ewm_quantile", ["col", "mid"], {"half_life": 5.0, "quantile": 0.5}]},
               {"name": "high", "tree": ["ewm_quantile", ["abs", ["col", "mid"]], {"half_life": 5.0, "window_size": 10.0, "quantile": 0.9}]},
               {"name": "ahead", "tree": ["rewm_quantile", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0, "quantile": 0.25}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The moments operator (task 554): a skew under a window, whose model keeps
/// its ring of rows, and an autocorrelation at a lag of the clock, whose
/// model keeps its lag buffer, each a group's model in the state.
fn windows_moments_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "skew", "tree": ["ewm_moments", ["legs", ["col", "mid"]], {"half_life": 5.0, "window_size": 10.0, "powers": [3], "lags": [0.0], "kind": "standardized", "bias": true}]},
               {"name": "ac", "tree": ["ewm_moments", ["legs", ["col", "mid"], ["col", "mid"]], {"half_life": 5.0, "powers": [1, 1], "lags": [0.0, 2.0], "kind": "standardized", "bias": true}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The extrema (task 561, windows state 13): a windowed maximum and a
/// minimum under `"left"`, a maximum looking ahead, so rows are held across
/// the save, a running maximum since an event, and a windowed minimum since
/// one with its own `max_state_bytes`.
fn windows_extrema_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "hi", "tree": ["rolling_max", ["col", "mid"], {"window_size": 10.0}]},
               {"name": "lo", "tree": ["rolling_min", ["col", "mid"], {"window_size": 10.0, "closed": "left"}]},
               {"name": "ahead", "tree": ["rrolling_max", ["col", "mid"], {"window_size": 10.0}]},
               {"name": "peak", "tree": ["-", ["col", "mid"], ["rolling_max", ["col", "mid"], {"since": [">", ["col", "mid"], ["lit", 100.3]]}]]},
               {"name": "low", "tree": ["rolling_min", ["col", "mid"], {"window_size": 10.0, "since": [">", ["col", "mid"], ["lit", 100.3]], "max_state_bytes": 1000000}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// `ties = "prefix"` (task 675): a kernel's and a profile's `ties`, written
/// only where it is not the default, on a mean, a windowed extremum, a sum
/// looking ahead (so rows are held across the save) and a profile, each read
/// at its row.
fn windows_ties_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "mean", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "ties": "prefix"}]},
               {"name": "hi", "tree": ["rolling_max", ["col", "mid"], {"window_size": 10.0, "ties": "prefix"}]},
               {"name": "ahead", "tree": ["rewm_sum", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0, "closed": "left", "ties": "prefix"}]},
               {"name": "phase", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "bins": 3, "half_life": 5.0, "ties": "prefix"}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The row operators of task 564 (windows state 14): a run length exact
/// and under a `tol`, a clock lag and drift whose sums are open across the
/// save, a clock step's mean, corrected spread and count of repeats, beside
/// an increment and a window looking ahead, so rows are held. The arrival
/// is the clock, and the event a lag behind it that moves.
fn windows_rows_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "held", "tree": ["run_length", [">", ["col", "mid"], ["lit", 100.0]]]},
               {"name": "near", "tree": ["run_length", ["col", "mid"], {"abs_tol": 0.5}]},
               {"name": "lag", "tree": ["clock_lag", ["col", "t"], {"event": ["-", ["col", "t"], ["*", ["abs", ["col", "mid"]], ["lit", 0.001]]], "half_life": 5.0}]},
               {"name": "drift", "tree": ["clock_drift", ["col", "t"], {"event": ["-", ["col", "t"], ["*", ["abs", ["col", "mid"]], ["lit", 0.001]]], "half_life": 5.0}]},
               {"name": "step", "tree": ["increment", ["col", "mid"]]},
               {"name": "cadence", "tree": ["clock_step", ["col", "t"], {"half_life": 5.0, "stat": "mean"}]},
               {"name": "jitter", "tree": ["clock_step", ["col", "t"], {"half_life": 5.0, "stat": "std", "bias": false}]},
               {"name": "repeats", "tree": ["clock_step", ["col", "mid"], {"half_life": 5.0, "stat": "zeros"}]},
               {"name": "ahead", "tree": ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// Row operators alone (windows state 15, task 78): grouped `clock_step`,
/// `increment`, `run_length`, `clock_drift` and `tick_sign` with no window
/// operator, so the core carries zero kernels and zero outputs (no
/// placeholder sum kernel).
fn windows_row_only_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "held", "tree": ["run_length", [">", ["col", "mid"], ["lit", 100.0]]]},
               {"name": "drift", "tree": ["clock_drift", ["col", "t"], {"event": ["-", ["col", "t"], ["*", ["abs", ["col", "mid"]], ["lit", 0.001]]], "half_life": 5.0}]},
               {"name": "step", "tree": ["increment", ["col", "cum"]]},
               {"name": "sign", "tree": ["tick_sign", ["col", "mid"]]},
               {"name": "cadence", "tree": ["clock_step", ["col", "t"], {"half_life": 5.0, "stat": "mean"}]}
             ],
             "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    )
    .unwrap()
}

fn window_row_only_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "g", "mid", "cum"]).unwrap()
}

/// The invert node (PLAN 563, windows state 14): a root of the row beside
/// a mean looking ahead, so rows are held across the save, and a mean of
/// the roots, every parameter of the node written.
fn windows_invert_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "ahead", "tree": ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "root", "tree": ["invert", ["+", ["**", ["unknown"], ["lit", 3.0]], ["unknown"]], ["col", "mid"], ["lit", -10.0], ["lit", 10.0], {"increasing": true, "abs_tol": 1e-10, "rel_tol": 1e-12, "detail": false}]},
               {"name": "smooth", "tree": ["ewm_mean", ["invert", ["-", ["exp", ["unknown"]], ["lit", 1.0]], ["col", "mid"], ["lit", 0.0], ["lit", 10.0], {"increasing": true}], {"half_life": 5.0}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The same two means on the `Int64` clock, under a fractional `gap_cap`,
/// and an `increment` of an integer input (task 200; review round 5, B1):
/// the rows' `off` in the integer form, and the increment's previous value
/// kept as an integer.
fn windows_int_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 20.0, "window_size": 40.0}]},
               {"name": "ahead", "tree": ["-", ["rewm_mean", ["col", "mid"], {"half_life": 20.0, "window_size": 40.0}], ["col", "mid"]]},
               {"name": "step", "tree": ["increment", ["col", "cum"]]}
             ],
             "clock": "ti", "gap_cap": 200.5}"#,
    )
    .unwrap()
}

/// Two periodic profiles (PLAN 560) on a zoned clock: a weighted mean read
/// with the stamp's rows, so rows are held across the save, and a biased
/// variance read before them, from an offset; each group's buckets.
fn windows_profile_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_profile", ["col", "mid"], {"period": "10s", "bins": 5, "half_life": "20s", "weight": ["col", "w"]}]},
               {"name": "spread", "tree": ["ewm_profile", ["col", "mid"], {"period": "10s", "bins": 5, "half_life": "20s", "stat": "var", "bias": true, "closed": "left", "offset": "3s"}]},
               {"name": "median", "tree": ["ewm_profile", ["col", "mid"], {"period": "4s", "bins": 2, "half_life": "20s", "stat": "quantile", "quantile": 0.5, "window_size": "5s", "weight": ["col", "w"]}]},
               {"name": "high", "tree": ["ewm_profile", ["col", "mid"], {"period": "10s", "bins": 5, "half_life": "20s", "stat": "quantile", "quantile": 0.9}]}
             ],
             "clock": "ts", "gap_cap": "50s", "group": "g"}"#,
    )
    .unwrap()
}

/// Two tick signs and an increment. The first signs `mid` in
/// tenths, an integer input whose step is often 0, so the sign carried over
/// a step of 0 is read across the save; the second signs `mid` itself inside
/// a decayed sum, the signed flow. Each tick sign's carried sign rides in
/// its group's `prev` past the increments' previous values.
fn windows_tick_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "sign", "tree": ["tick_sign", ["cast", ["*", ["col", "mid"], ["lit", 10.0]], "Int64"]]},
               {"name": "flow", "tree": ["ewm_sum", ["*", ["tick_sign", ["col", "mid"]], ["col", "cum"]], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "step", "tree": ["increment", ["col", "cum"]]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The clock in Amsterdam's zone, the same instants.
fn window_profile_input(df: &DataFrame) -> DataFrame {
    let zone = TimeZone::opt_try_new(Some("Europe/Amsterdam")).unwrap();
    let ts = df
        .column("ts")
        .unwrap()
        .to_physical_repr()
        .as_materialized_series()
        .i64()
        .unwrap()
        .clone()
        .into_datetime(TimeUnit::Nanoseconds, zone.clone())
        .into_column();
    assert_eq!(
        ts.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, zone),
        "a zoned clock"
    );
    let mut out = df.select(["ts", "g", "mid", "w"]).unwrap();
    out.with_column(ts).unwrap();
    out
}

/// The same profiles' forms on a number clock: a period in clock units.
/// `shape` reads at least four rows, one more than its three terms: with
/// three, the fit passes through every row, so at the row's own phase the
/// variance is 0 in exact arithmetic and its rounding's sign decides
/// between a withheld read and one of `1e-19`. Apple's and Windows Server
/// 2022's `exp2` (in the decay) put that sign on either side.
fn windows_profile_units_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "bins": 3, "half_life": 12.0, "weight": ["col", "w"], "stat": "std"}]},
               {"name": "recent", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "bins": 3, "half_life": 12.0, "window_size": 20.0, "closed": "both", "min_samples": 2}]},
               {"name": "shape", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "harmonics": 1, "half_life": 12.0, "window_size": 4.0, "stat": "var", "weight": ["col", "w"], "min_samples": 4}]},
               {"name": "curve", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "harmonics": 2, "half_life": 12.0, "weight": ["col", "w"]}]}
             ],
             "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    )
    .unwrap()
}

/// The cross-group operators (PLAN 584, P1b-5): three groups at each stamp,
/// saved before the open stamp closes, so a `"right"` mean (past half its cap, so its
/// warning is raised), a `"right"` quantile's open rows, a `"left"` weighted
/// deviation's last value, a `"left"` rank's stamp before, a neighbors
/// mean of each side and a reference read whose row is seen are all held.
fn windows_cross_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "m", "tree": ["cross_mean", ["col", "mid"], {"closed": "right", "max_state_bytes": 200}]},
               {"name": "s", "tree": ["cross_std", ["col", "mid"], {"closed": "left", "weight": ["col", "w"]}]},
               {"name": "r", "tree": ["cross_rank", ["col", "mid"], {"closed": "left"}]},
               {"name": "q", "tree": ["cross_quantile", ["col", "mid"], {"closed": "right", "quantile": 0.5}]},
               {"name": "nr", "tree": ["cross_mean", ["col", "mid"], {"closed": "right", "neighbors": "nb"}]},
               {"name": "nl", "tree": ["cross_mean", ["col", "mid"], {"closed": "left", "neighbors": "nb"}]},
               {"name": "ref", "tree": ["cross_ref", ["col", "mid"], {"closed": "right", "where": ["==", ["col", "k"], ["lit", "a"]]}]}
             ],
             "clock": "tc", "gap_cap": 100.0, "group": "k"}"#,
    )
    .unwrap()
}

/// Three groups a stamp: a stamp every third row, the groups `a`, `b` and
/// `c`, each row's neighbors the other two groups.
fn window_cross_input(df: &DataFrame) -> DataFrame {
    let n = df.height();
    let keys = ["a", "b", "c"];
    // A stamp ends at the save (`SPLIT`), so the run resumes at the next
    // one with the last stamp's rows still open in the `"right"` operators.
    let tc: Vec<f64> = (0..n).map(|i| ((i + 1) / 3) as f64).collect();
    let k: Vec<&str> = (0..n).map(|i| keys[i % 3]).collect();
    let nb: Vec<Series> = (0..n)
        .map(|i| {
            let others: Vec<&str> = keys.iter().copied().filter(|g| *g != keys[i % 3]).collect();
            Series::new("".into(), others)
        })
        .collect();
    let mut out = df.select(["mid", "w"]).unwrap();
    out.with_column(Column::new("tc".into(), tc)).unwrap();
    out.with_column(Column::new("k".into(), k)).unwrap();
    out.with_column(Column::new("nb".into(), nb)).unwrap();
    out
}

fn windows_cross_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_cross_config(), window_cross_input(&frame()))
}

fn windows_cross_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_cross_config(), bytes, input)
}

/// Every form of a carried cross-section: each statistic, both `closed`,
/// weighted and not, with and without `max_age`, beside a minimum and a
/// maximum over the stamp's rows alone.
fn windows_cross_carry_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "cm", "tree": ["cross_mean", ["col", "x0"], {"closed": "right", "weight": ["col", "w"], "carry": true}]},
               {"name": "cs", "tree": ["cross_std", ["col", "x0"], {"closed": "left", "bias": false, "carry": true, "max_age": 3.0}]},
               {"name": "csw", "tree": ["cross_std", ["col", "x0"], {"closed": "right", "bias": true, "weight": ["col", "w"], "carry": true, "max_age": 2.5}]},
               {"name": "cr", "tree": ["cross_rank", ["col", "x0"], {"closed": "right", "method": "average", "descending": false, "carry": true}]},
               {"name": "crl", "tree": ["cross_rank", ["col", "x0"], {"closed": "left", "method": "dense", "descending": true, "carry": true, "max_age": 4.0}]},
               {"name": "cq", "tree": ["cross_quantile", ["col", "x0"], {"closed": "left", "quantile": 0.3, "interpolation": "linear", "carry": true, "max_age": 2.0}]},
               {"name": "cmin", "tree": ["cross_min", ["col", "x0"], {"closed": "right", "carry": true}]},
               {"name": "cmax", "tree": ["cross_max", ["col", "x0"], {"closed": "left", "carry": true, "max_age": 3.0}]},
               {"name": "min", "tree": ["cross_min", ["col", "x0"], {"closed": "right"}]},
               {"name": "max", "tree": ["cross_max", ["col", "x0"], {"closed": "left"}]}
             ],
             "clock": "tc", "gap_cap": 100.0, "group": "k"}"#,
    )
    .unwrap()
}

/// Two rows a stamp from five groups, so a group is missing from most
/// stamps and now and then has both of a stamp's rows, with a step of four
/// stamps every thirty rows so that values age out; `x0`'s nulls and `w`'s
/// zeros leave a group with nothing.
fn window_cross_carry_input(df: &DataFrame) -> DataFrame {
    let n = df.height();
    let keys = ["a", "b", "c", "d", "e"];
    // A stamp ends at the save (`SPLIT`), so the run resumes at the next
    // one with rows 78 and 79's stamp still open.
    let tc: Vec<f64> = (0..n).map(|i| (i / 2 + 3 * (i / 30)) as f64).collect();
    let k: Vec<&str> = (0..n).map(|i| keys[(3 * i + i / 7) % 5]).collect();
    let mut out = df.select(["x0", "w"]).unwrap();
    out.with_column(Column::new("tc".into(), tc)).unwrap();
    out.with_column(Column::new("k".into(), k)).unwrap();
    out
}

fn windows_cross_carry_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(
        windows_cross_carry_config(),
        window_cross_carry_input(&frame()),
    )
}

fn windows_cross_carry_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_cross_carry_config(), bytes, input)
}

fn window_tick_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "mid", "cum"]).unwrap()
}

fn window_int_input(df: &DataFrame) -> DataFrame {
    df.select(["ti", "mid", "cum"]).unwrap()
}

// --- the three kinds --------------------------------------------------------

/// A state loaded and continued: the bytes it saved before it went on, and
/// the frames the input gave, named; or why it did not load.
type Ran = Result<(Vec<u8>, Vec<(String, DataFrame)>), String>;

/// What a kind's state is: how it is made, loaded, saved and continued.
struct Kind {
    name: &'static str,
    /// The state after the first part, and the input of the continuation.
    first: fn() -> (Vec<u8>, DataFrame),
    /// The state loaded from bytes, continued on the input: the frames it
    /// gave, named, and the bytes the loaded state saved before it went on.
    run: fn(&[u8], &DataFrame) -> Ran,
}

fn bank_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_rules_bank(specs(), &df);
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    // A group closed before the save is drained, and the next is open
    // across it.
    let drained = bank.closed_groups(Some(CLOSING), true).unwrap();
    assert!(drained.height() > 0, "a group closed before the save");
    (
        kept_throughout(bank.save_bytes().unwrap()),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn bank_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    let closed = bank.closed_groups(Some(CLOSING), false)?;
    Ok((
        again,
        vec![
            ("fit_predict".into(), out),
            ("closed_groups".into(), closed),
        ],
    ))
}

fn diagnosed_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut fresh = kept_bank(diagnosed_specs()).unwrap();
    // An empty chunk makes each stream, its models unfed.
    fresh.fit_predict(&df.slice(0, 0)).unwrap();
    let mut bank = Bank::load_bytes(
        &kept_rules(&kept_quantile(&fresh.save_bytes().unwrap())),
        Some(&diagnosed_specs()),
    )
    .unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        kept_throughout(bank.save_bytes().unwrap()),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

/// The residual spread and autocorrelation's rules in the form a state
/// written before schema 64 holds (task 278, batch 17): the spread folding
/// only the residuals the bank reports, the autocorrelation weighing each
/// residual 1 -- the two flags a spec sets, `ungated_spread` and
/// `weighted_autocorr`, left out, as such a state leaves them; and the drift
/// detector's and `ewridge`'s `min_weight` rules (task 278), `ungated_drift`
/// and `min_weight_output_only`, likewise. So the kept
/// fixtures of these kinds, which load in that form, go on to this
/// fixture's numbers and convert to its bytes; the form since is frozen by
/// `bank_gated`.
fn kept_rules(bytes: &[u8]) -> Vec<u8> {
    use rmpv::Value;
    fn walk(v: &mut Value, found: &mut usize) {
        match v {
            Value::Map(m) => {
                let before = m.len();
                m.retain(|(k, _)| {
                    !matches!(
                        k.as_str(),
                        Some(
                            "ungated_spread"
                                | "weighted_autocorr"
                                | "ungated_drift"
                                | "min_weight_output_only"
                        )
                    )
                });
                *found += before - m.len();
                m.iter_mut().for_each(|(_, v)| walk(v, found));
            }
            Value::Array(a) => a.iter_mut().for_each(|v| walk(v, found)),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut found = 0;
    walk(&mut v, &mut found);
    assert!(
        found > 0,
        "a stream that forms a residual sets the spread's flag"
    );
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    // Edited on purpose, so sealed again (schema 71's checksum).
    rheon_polars::reseal(&out)
}

/// `bank_diagnosed`'s quantile fit in the form a state written before
/// schema 64 holds, set before its first row: its band drawn in the RMS
/// and `min_weight` holding its learning back (docs/PLAN.md task 278, D-Q
/// and D10), where a spec builds the MAD and a gate on the output alone,
/// its refit's buffers keeping no `|e|`, as the RMS's do.
/// So the kept fixtures of this kind, which load in that form, go on to
/// this fixture's numbers and convert to its bytes; the model's form since
/// is frozen by the core's `quantile_mad` fixture.
fn kept_quantile(bytes: &[u8]) -> Vec<u8> {
    use rmpv::Value;
    fn key<'a>(m: &'a mut [(Value, Value)], k: &str) -> Option<&'a mut Value> {
        m.iter_mut()
            .find(|(n, _)| n.as_str() == Some(k))
            .map(|(_, v)| v)
    }
    fn walk(v: &mut Value, found: &mut usize) {
        match v {
            Value::Map(m) => {
                if let Some(Value::Map(robust)) = key(m, "Robust") {
                    let Some(Value::Map(cfg)) = key(robust, "cfg") else {
                        panic!("a robust state without its cfg")
                    };
                    *key(cfg, "huber_scale").expect("huber_scale") = Value::from("rms");
                    *key(cfg, "min_weight_holds_learning").expect("the gate's form") =
                        Value::from(true);
                    *key(robust, "mad").expect("mad") = Value::Array(Vec::new());
                    // The RMS's buffers keep no `|e|` (task 323).
                    if let Some(Value::Array(bufs)) = key(robust, "refit") {
                        for b in bufs {
                            if let Value::Map(b) = b
                                && let Some(e) = key(b, "resid")
                            {
                                *e = Value::Nil;
                            }
                        }
                    }
                    *key(robust, "seen").expect("the floor's counts") = Value::Array(Vec::new());
                    *found += 1;
                    return;
                }
                m.iter_mut().for_each(|(_, v)| walk(v, found));
            }
            Value::Array(a) => a.iter_mut().for_each(|v| walk(v, found)),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut found = 0;
    walk(&mut v, &mut found);
    assert_eq!(found, 1, "bank_diagnosed holds one quantile fit");
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    // Edited on purpose, so sealed again (schema 71's checksum).
    rheon_polars::reseal(&out)
}

fn diagnosed_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&diagnosed_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

fn autocorr_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_rules_bank(autocorr_specs(), &df);
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        kept_throughout(bank.save_bytes().unwrap()),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

/// The spec of the sixth bank file, `bank_gated`: the residual spread and
/// autocorrelation in the form a spec builds (task 278, batch 17, schema
/// 64). An `ewridge` over a grid of two half-lives under a `min_weight` of
/// 18, which the half-life of 8 never meets on this stream (its weight
/// tops out near 16) and the half-life of 40 meets on row 23, with uneven
/// weights, an `embargo` holding rows across the save -- each held row's
/// record carrying the slot's own prediction the gate withheld, which the
/// release folds into the spread -- and the selection, the average, `sigma`
/// and the weighted autocorrelation that read it.
fn gated_specs() -> Vec<Spec> {
    [
        r#"{"name": "gated", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": [8.0, 40.0], "gap_cap": 50.0, "embargo": 2.0, "weight": "w", "min_weight": 18.0, "emit_selected": true, "emit_averaged": true, "emit_sigma": true, "emit_autocorr": true, "resid_autocorr_lag": 2}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn gated_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(gated_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn gated_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&gated_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

fn autocorr_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&autocorr_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

/// The spec of the fourth bank file, `bank_reset`: `rls` under
/// `drift_action = "reset"`, whose prior a step on the row after a reset
/// would decay (docs/PLAN.md tasks 278 and 277).
fn reset_specs() -> Vec<Spec> {
    [
        r#"{"name": "reset", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 100.0, "min_weight": 10.0, "emit_drift": true, "drift_threshold": 20.0, "drift_action": "reset"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// Rows of `bank_reset`'s stream: at its middle both slopes flip and the
/// level moves by 6 against noise of 0.1, which fires the detector.
const RESET_N: usize = 300;

fn reset_frame() -> DataFrame {
    let mut r = lcg(7);
    let (mut t, mut x0, mut x1, mut y) = (vec![], vec![], vec![], vec![]);
    let mut clock = 0.0;
    for i in 0..RESET_N {
        clock += 1.0 + 0.5 * r();
        let (a, b) = (r(), r());
        let (sign, level) = if i < RESET_N / 2 {
            (1.0, 0.3)
        } else {
            (-1.0, 6.3)
        };
        t.push(clock);
        x0.push(a);
        x1.push(b);
        y.push(level + sign * (2.0 * a - 1.5 * b) + 0.1 * r());
    }
    df!("t" => t, "x0" => x0, "x1" => x1, "y" => y).unwrap()
}

/// Saved on the row that fired: the rebuilt model has learned no row, and
/// the instance's restart mark is set, so the continuation's first row
/// reads a step of 0 from the state (schema 64, `Persisted::restarted`).
fn reset_first() -> (Vec<u8>, DataFrame) {
    let df = reset_frame();
    let mut probe = kept_bank(reset_specs()).unwrap();
    let cols = probe.fit_predict(&df).unwrap();
    let out = DataFrame::new(df.height(), cols).unwrap();
    let drift = out
        .column("reset")
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name("drift_y")
        .unwrap();
    let fired = (0..df.height())
        .find(|&i| drift.bool().unwrap().get(i) == Some(true))
        .expect("the detector fires");
    assert!(fired + 20 < RESET_N, "rows after the reset to continue on");
    let mut bank = kept_bank(reset_specs()).unwrap();
    bank.fit_predict(&df.slice(0, fired + 1)).unwrap();
    (bank.save_bytes().unwrap(), df.slice((fired + 1) as i64, 20))
}

/// The specs of `bank_drift_kinds` (PLAN 508): each drift detector other
/// than Page-Hinkley, which `bank_reset` and the others hold, on
/// `bank_reset`'s stream, whose break at its middle each flags. Each kind
/// is written under its name (`rheon_core::DriftDetector`): a CUSUM's sums,
/// an ADWIN's window of several levels, a DDM's and an EDDM's counts behind
/// their error cut, and a KSWIN's ring and generator, kept after a flag.
fn drift_kinds_specs() -> Vec<Spec> {
    [
        r#"{"name": "cusum", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 100.0, "emit_sigma": true, "emit_drift": true, "drift_kind": "cusum", "drift_delta": 0.25, "drift_threshold": 3.0}"#,
        r#"{"name": "adwin", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "adwin", "drift_action": "reset", "drift_options": {"scan_every_rows": 2, "max_buckets": 2, "max_width": 400}}"#,
        r#"{"name": "ddm", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "ddm", "drift_options": {"error_above": 0.15, "warm_start": 10}}"#,
        r#"{"name": "eddm", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "eddm", "drift_options": {"error_above": 0.15, "warm_start": 5, "beta": 0.95}}"#,
        r#"{"name": "kswin", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "kswin", "drift_options": {"window_rows": 40, "stat_size": 12, "alpha": 0.05, "seed": 7, "restart": false}}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// Saved at row 220, after the break each kind has flagged; the next 80
/// rows continue.
fn drift_kinds_first() -> (Vec<u8>, DataFrame) {
    let df = reset_frame();
    let mut bank = kept_bank(drift_kinds_specs()).unwrap();
    let cols = bank.fit_predict(&df.slice(0, 220)).unwrap();
    let out = DataFrame::new(220, cols).unwrap();
    for spec in drift_kinds_specs() {
        let drift = out
            .column(spec.name.as_str())
            .unwrap()
            .struct_()
            .unwrap()
            .field_by_name("drift_y")
            .unwrap();
        assert!(
            drift.bool().unwrap().sum().unwrap_or(0) > 0,
            "{} flags before the save",
            spec.name
        );
    }
    (bank.save_bytes().unwrap(), df.slice(220, RESET_N - 220))
}

fn drift_kinds_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&drift_kinds_specs(), bytes, input)
}

/// The specs of `bank_drift_ranges` (review 2026-11-23, DRIFT-1): ADWIN's
/// two forms of range other than river's 1, a number given and the
/// window's, whose state writes the range and each bucket's extent.
fn drift_ranges_specs() -> Vec<Spec> {
    [
        r#"{"name": "fixed", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "adwin", "drift_action": "reset", "drift_options": {"scan_every_rows": 2, "max_buckets": 2, "max_width": 400, "range": 0.5}}"#,
        r#"{"name": "window", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "adwin", "drift_options": {"scan_every_rows": 2, "max_buckets": 2, "max_width": 400, "range": "window", "restart": false}}"#,
        // A DDM's error in multiples of the scale (`in_sigma`, review 584 M18-12).
        r#"{"name": "ddm_sigma", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 100.0, "emit_drift": true, "drift_kind": "ddm", "drift_options": {"error_above_sigma": 1.0, "warm_start": 10}}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// Saved at row 220, after the break; the next rows continue.
fn drift_ranges_first() -> (Vec<u8>, DataFrame) {
    let df = reset_frame();
    let mut bank = kept_bank(drift_ranges_specs()).unwrap();
    bank.fit_predict(&df.slice(0, 220)).unwrap();
    (bank.save_bytes().unwrap(), df.slice(220, RESET_N - 220))
}

fn drift_ranges_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&drift_ranges_specs(), bytes, input)
}

/// The specs of `bank_refit_span` (PLAN 538): `glm` and `expectile`, each
/// refitting a target's first rows over a span of the clock, grouped on
/// `bank_refit`'s stream. Saved at its split, inside every group's span,
/// so each buffer holds rows and its first stamp; the continuation closes
/// the spans of `a` and `b`.
fn refit_span_specs() -> Vec<Spec> {
    [
        r#"{"name": "counts", "model": {"type": "glm", "refit_span": 60.0, "max_state_bytes": 200000}, "targets": ["c"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": "inf", "group": "g"}"#,
        r#"{"name": "upper", "model": {"type": "expectile", "expectile": 0.8, "refit_span": 60.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": "inf", "group": "g"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// `bank_refit`'s stream with a count beside its target, `|y|` rounded,
/// for the `glm`.
fn refit_span_frame() -> DataFrame {
    let df = refit_frame();
    let c: Vec<f64> = df
        .column("y")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .map(|v| v.abs().round())
        .collect();
    let mut df = df;
    df.with_column(Column::new("c".into(), c)).unwrap();
    df
}

fn refit_span_first() -> (Vec<u8>, DataFrame) {
    let df = refit_span_frame();
    let mut bank = kept_bank(refit_span_specs()).unwrap();
    bank.fit_predict(&df.slice(0, REFIT_SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(REFIT_SPLIT as i64, REFIT_N - REFIT_SPLIT),
    )
}

fn refit_span_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&refit_span_specs(), bytes, input)
}

/// The specs of `bank_since_2_0` (review 2026-11-23, CI-5): the kinds and
/// forms since 2.0 whose states no bank file held. `garch`, GJR with t
/// innovations, grouped: `a` has started before the save (its fit, its
/// curvature, its lags and its forecast) and `b`, on every eighth row, is
/// still in its start, holding its rows. `hawkes`, two nodes over two
/// kernels in a window of the clock. `kalman` holding its covariance's
/// square-root factor.
fn since_2_0_specs() -> Vec<Spec> {
    [
        r#"{"name": "vol", "model": {"type": "garch", "vol": "gjr", "dist": "t", "warm_rows": 50, "forecast_rows": [3]}, "targets": ["r"], "features": [], "group": "g"}"#,
        r#"{"name": "events", "model": {"type": "hawkes", "kernel_decays": [0.8, 4.0], "window_size": 40.0}, "targets": ["e0", "e1"], "features": [], "clock": "t", "half_life": "inf", "gap_cap": 1e9, "min_weight": 0.0}"#,
        r#"{"name": "state", "model": {"type": "kalman", "q": [0.01, 0.01, 0.01], "obs_var": 0.25, "covariance_form": "square_root"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": "inf"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

const SINCE_N: usize = 400;
const SINCE_SPLIT: usize = 280;

/// A GJR series with t(8) innovations at `(0.01, 0.20, 0.15, 0.70)`, whose
/// start's tries from 50 rows tell it from a constant variance, its shock
/// feedback from 0, by row 280; group `b` on every
/// eighth row; two event columns on a clock in quarters of a unit; a linear
/// target of two features whose coefficients drift.
fn since_2_0_frame() -> DataFrame {
    let mut r = lcg(23);
    // The `libm` crate's `log` and `cos`, not the platform's: the frame must
    // be the same bits on every OS, since the input is compared exactly and
    // `garch` continues to the bit from it. The platform's last bits once
    // moved the series, and with it `garch`'s fit, on Linux and Windows.
    let mut normal = {
        let mut r = lcg(29);
        move || {
            let (u, v) = ((r() + 1.0) / 2.0, (r() + 1.0) / 2.0);
            (-2.0 * libm::log(1.0 - u)).sqrt() * libm::cos(std::f64::consts::TAU * v)
        }
    };
    let (omega, alpha, gamma, beta, nu) = (0.01, 0.20, 0.15, 0.70, 8.0);
    let (mut var, mut prev, mut clock) = (omega / (1.0 - alpha - gamma / 2.0 - beta), 0.0f64, 0.0);
    let mut cols: [Vec<f64>; 7] = Default::default();
    let mut g = Vec::new();
    for i in 0..SINCE_N {
        var = omega + (alpha + if prev < 0.0 { gamma } else { 0.0 }) * prev * prev + beta * var;
        // A square as a product: `powi` is the C library's `pow` on
        // Windows, which once moved this frame there.
        let chi2: f64 = (0..nu as usize)
            .map(|_| {
                let n = normal();
                n * n
            })
            .sum();
        prev = var.sqrt() * normal() / (chi2 / nu).sqrt() * ((nu - 2.0) / nu).sqrt();
        clock += ((r() + 1.0) * 3.0).floor() * 0.25;
        let (x0, x1) = (r(), r());
        let drift = i as f64 / SINCE_N as f64;
        let row = [
            clock,
            prev,
            f64::from(u8::from(r() < 0.0)),
            f64::from(u8::from(r() < -0.3)),
            x0,
            x1,
            (1.0 + drift) * x0 - 0.5 * x1 + 0.2 * r(),
        ];
        for (c, v) in cols.iter_mut().zip(row) {
            c.push(v);
        }
        g.push(if i % 8 == 5 { "b" } else { "a" });
    }
    let [t, r_, e0, e1, x0, x1, y] = cols;
    df!("t" => t, "g" => g, "r" => r_, "e0" => e0, "e1" => e1, "x0" => x0, "x1" => x1, "y" => y)
        .unwrap()
}

/// Saved at row 280: `a` has started and steps its fit, `b` (35 rows) is
/// in its start; the next 120 rows start `b` too.
fn since_2_0_first() -> (Vec<u8>, DataFrame) {
    let df = since_2_0_frame();
    let mut bank = kept_bank(since_2_0_specs()).unwrap();
    let cols = bank.fit_predict(&df.slice(0, SINCE_SPLIT)).unwrap();
    let vol = cols[0].as_materialized_series().struct_().unwrap().clone();
    let reported = vol.field_by_name("var_r").unwrap();
    let reported = reported.f64().unwrap();
    let g = df.column("g").unwrap().str().unwrap();
    let started = |group: &str| {
        reported
            .iter()
            .zip(g.iter())
            .take(SINCE_SPLIT)
            .any(|(v, k)| k == Some(group) && v.is_some_and(f64::is_finite))
    };
    assert!(started("a") && !started("b"), "a has started and b has not");
    (
        bank.save_bytes().unwrap(),
        df.slice(SINCE_SPLIT as i64, SINCE_N - SINCE_SPLIT),
    )
}

fn since_2_0_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&since_2_0_specs(), bytes, input)
}

/// The specs of `bank_garch_default` (review 584, M3-6): `garch` and a
/// `dcc`'s GARCH margins as their default specs build them, no
/// `warm_rows`, so their starts double from 64 rows. Grouped: `a`, a
/// GARCH series, has started before the save; `b`, returns with no
/// conditional variance, has tried and waits, its buffer growing toward
/// its next try (the form the default writes mid-doubling).
fn garch_default_specs() -> Vec<Spec> {
    [
        r#"{"name": "vol", "model": {"type": "garch"}, "targets": ["r"], "features": [], "group": "g"}"#,
        r#"{"name": "corr", "model": {"type": "dcc", "margins": "garch"}, "targets": ["r", "s"], "features": [], "group": "g", "half_life": "inf"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

const DEFAULT_N: usize = 1600;
const DEFAULT_SPLIT: usize = 1500;

/// Rows of two groups, `a` on three rows in four: `a` two GARCH(1,1) series at `(0.05, 0.3,
/// 0.65)`, correlated through a shared innovation; `b` two of independent
/// normal returns. The normal draws are `libm`'s `log` and `cos`, so the
/// frame is the same bits on every OS.
fn garch_default_frame() -> DataFrame {
    let mut normal = {
        let mut r = lcg(31);
        move || {
            let (u, v) = ((r() + 1.0) / 2.0, (r() + 1.0) / 2.0);
            (-2.0 * libm::log(1.0 - u)).sqrt() * libm::cos(std::f64::consts::TAU * v)
        }
    };
    let (omega, alpha, beta) = (0.05, 0.3, 0.65);
    let mut var = [omega / (1.0 - alpha - beta); 2];
    let mut prev = [0.0f64; 2];
    let (mut g, mut r, mut s) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..DEFAULT_N {
        let (z0, z1, z2) = (normal(), normal(), normal());
        if i % 4 != 3 {
            for j in 0..2 {
                var[j] = omega + alpha * prev[j] * prev[j] + beta * var[j];
            }
            prev = [var[0].sqrt() * z0, var[1].sqrt() * (0.6 * z0 + 0.8 * z1)];
            g.push("a");
            r.push(prev[0]);
            s.push(prev[1]);
        } else {
            g.push("b");
            r.push(z1);
            s.push(z2);
        }
    }
    df!("g" => g, "r" => r, "s" => s).unwrap()
}

/// Saved at row 1,500: `a` (three rows in four) has started, `b` (375 rows)
/// has tried at 64 to 256 rows and waits, buffering toward its next try at
/// 512; the next 100 rows go on with it.
fn garch_default_first() -> (Vec<u8>, DataFrame) {
    let df = garch_default_frame();
    let mut bank = kept_bank(garch_default_specs()).unwrap();
    let cols = bank.fit_predict(&df.slice(0, DEFAULT_SPLIT)).unwrap();
    let vol = cols[0].as_materialized_series().struct_().unwrap().clone();
    let reported = vol.field_by_name("var_r").unwrap();
    let reported = reported.f64().unwrap();
    let reason = vol.field_by_name("withheld_reason").unwrap();
    let reason = reason.cast(&DataType::String).unwrap();
    let reason = reason.str().unwrap();
    let g = df.column("g").unwrap().str().unwrap();
    let last = |group: &str| {
        (0..DEFAULT_SPLIT)
            .rev()
            .find(|&i| g.get(i) == Some(group))
            .unwrap()
    };
    let (a, b) = (last("a"), last("b"));
    assert!(reported.get(a).is_some_and(f64::is_finite), "a has started");
    assert_eq!(
        reason.get(b),
        Some("not_identified"),
        "b has tried and waits"
    );
    (
        bank.save_bytes().unwrap(),
        df.slice(DEFAULT_SPLIT as i64, DEFAULT_N - DEFAULT_SPLIT),
    )
}

fn garch_default_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&garch_default_specs(), bytes, input)
}

/// The specs of `bank_audit_hll` (PLAN 509): `audit` with plain HLL++,
/// `distinct_window_rows`, and `distinct_window_size` (`closed = "both"`),
/// grouped on `frame()`.
fn audit_hll_specs() -> Vec<Spec> {
    [
        r#"{"name": "hll_plain", "model": {"type": "audit", "distinct_cap": 8, "distinct_precision": 8}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "hll_rows", "model": {"type": "audit", "distinct_cap": 8, "distinct_precision": 8, "distinct_window_rows": 20}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "hll_clock", "model": {"type": "audit", "distinct_cap": 8, "distinct_precision": 8, "distinct_window_size": 15.0, "closed": "both"}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn audit_hll_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(audit_hll_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn audit_hll_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&audit_hll_specs(), bytes, input)
}

/// The specs of `bank_krls` (schema 72 before release): every state form of
/// `krls` -- plain ALD (with `emit_n_atoms` and `emit_sigma`), decayed ALD
/// (`laplacian`, `half_life`), row sliding window (`window_rows`), and
/// clock sliding window (`window_size`, `closed = "both"`).
fn krls_specs() -> Vec<Spec> {
    [
        r#"{"name": "ald", "model": {"type": "krls", "max_atoms": 20, "emit_n_atoms": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "weight": "w", "emit_sigma": true}"#,
        r#"{"name": "ald_decayed", "model": {"type": "krls", "kernel": "laplacian", "max_atoms": 20}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w"}"#,
        r#"{"name": "win_rows", "model": {"type": "krls", "kernel": "poly", "degree": 2, "window_rows": 15, "emit_n_atoms": true}, "targets": ["y"], "features": ["x0", "x1"], "weight": "w"}"#,
        r#"{"name": "win_clock", "model": {"type": "krls", "window_size": 12.0, "closed": "both", "emit_n_atoms": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "weight": "w"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The specs of `bank_bandit_anomaly`: grouped contextual bandits (`linucb`,
/// `lints`, `epsilon_greedy`) and streaming anomaly detectors (`half_space_trees`,
/// `random_cut_forest` with shingling).
fn bandit_anomaly_specs() -> Vec<Spec> {
    [
        r#"{"name": "b_ucb", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "linucb", "alpha": 1.0, "ridge": 1.0, "seed": 7}, "targets": ["y", "arm"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "b_ts", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "lints", "alpha": 0.5, "ridge": 1.0, "seed": 11}, "targets": ["y", "arm"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "b_eps", "model": {"type": "bandit", "arms": ["a", "b"], "policy": "epsilon_greedy", "epsilon": 0.2, "ridge": 1.0, "seed": 13}, "targets": ["y", "arm"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "hst", "model": {"type": "half_space_trees", "n_trees": 3, "height": 3, "window_rows": 10, "limits": {"x0": [-3.0, 3.0], "x1": [-3.0, 3.0]}, "seed": 5}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "rcf", "model": {"type": "random_cut_forest", "n_trees": 3, "tree_size": 12, "shingle_size": 2, "seed": 9}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn krls_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(krls_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn bandit_anomaly_frame() -> DataFrame {
    let mut df = frame();
    let arms: Vec<&str> = (0..df.height())
        .map(|i| if i % 2 == 0 { "a" } else { "b" })
        .collect();
    df.with_column(Column::new("arm".into(), arms)).unwrap();
    df
}

fn bandit_anomaly_first() -> (Vec<u8>, DataFrame) {
    let df = bandit_anomaly_frame();
    let mut bank = kept_bank(bandit_anomaly_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn krls_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&krls_specs(), bytes, input)
}

fn bandit_anomaly_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&bandit_anomaly_specs(), bytes, input)
}

/// The specs of `bank_plan525`: `kmeans` given centers with `emit_distances`
/// and `emit_inertia`, `ew_class` with `priors` + `reg_param` and
/// `var_smoothing`, `holt` with `start = "known"` and `forecast_spans`,
/// `corrchange` with `alpha_adjust = "holm"` and `emit_n_flagged`, and
/// standalone `feature_ks_window_rows` / `feature_ks_recent_rows`.
fn plan525_specs() -> Vec<Spec> {
    [
        r#"{"name": "km_fixed", "model": {"type": "kmeans", "n_clusters": 2, "centers": [[-0.5, 0.0], [0.5, 0.0]], "learn": false, "standardize": false, "emit_distances": true, "emit_inertia": true}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "cls_reg", "model": {"type": "ew_class", "classes": ["0", "1"], "covariance_type": "full", "precision_prior": 0.0, "priors": [0.4, 0.6], "reg_param": 0.15}, "targets": ["lab"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "cls_vs", "model": {"type": "ew_class", "classes": ["0", "1"], "covariance_type": "diag", "precision_prior": 0.0, "priors": [0.3, 0.7], "var_smoothing": 0.01}, "targets": ["lab"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "holt_kh", "model": {"type": "holt", "start": "known", "initial_level": 0.0, "initial_trend": 0.05, "forecast_spans": [2.0, 5.0]}, "targets": ["y"], "features": [], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "min_weight": 0.0, "group": "g"}"#,
        r#"{"name": "cc_holm", "model": {"type": "corrchange", "kind": "monitor", "window_rows": 12, "alpha_adjust": "holm", "emit_n_flagged": true}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
        r#"{"name": "ks_health", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": "inf", "gap_cap": 50.0, "feature_ks_window_rows": 16, "feature_ks_recent_rows": 6, "group": "g"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn plan525_frame() -> DataFrame {
    let mut df = frame();
    let lab: Vec<&str> = df
        .column("y")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| if v.unwrap_or(0.0) >= 0.0 { "1" } else { "0" })
        .collect();
    df.with_column(Series::new("lab".into(), lab).into())
        .unwrap();
    df
}

fn plan525_first() -> (Vec<u8>, DataFrame) {
    let df = plan525_frame();
    let mut bank = kept_bank(plan525_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn plan525_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&plan525_specs(), bytes, input)
}

/// The specs of `bank_bocpd_hazard` (PLAN 547): `bocpd`'s two hazards,
/// grouped on `bank_refit`'s stream and number clock, the per-row count
/// `hazard_rows` and a number `hazard`, clock units, which a number clock
/// reads as the step's chance of a break before each row.
fn bocpd_hazard_specs() -> Vec<Spec> {
    [
        r#"{"name": "per_row", "model": {"type": "bocpd", "hazard_rows": 30.0, "mean_prior": [0.0, 0.0], "covariance_prior": [1.0]}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "group": "g", "min_weight": 0.0}"#,
        r#"{"name": "on_clock", "model": {"type": "bocpd", "hazard": 20.0, "mean_prior": [0.0, 0.0], "covariance_prior": [1.0]}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "group": "g", "min_weight": 0.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn bocpd_hazard_first() -> (Vec<u8>, DataFrame) {
    let df = refit_frame();
    let mut bank = kept_bank(bocpd_hazard_specs()).unwrap();
    bank.fit_predict(&df.slice(0, REFIT_SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(REFIT_SPLIT as i64, REFIT_N - REFIT_SPLIT),
    )
}

fn bocpd_hazard_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&bocpd_hazard_specs(), bytes, input)
}

/// The spec of the bank file `bank_target_weight`: `emit_target_weight`
/// (docs/PLAN.md task 568, at schema 72 before its release), which writes
/// the spec's switch and each stream's last row's `target_weight`, both
/// skipped when off. An `ewridge` over two targets, `y2` null on one row in
/// three and on the twenty rows before the save, on a grid of two
/// half-lives with uneven weights, so each instance's last row holds a
/// weight per target and `y2`'s is short of the shared one.
fn target_weight_specs() -> Vec<Spec> {
    [
        r#"{"name": "own_weights", "model": {"type": "ewridge"}, "targets": ["y", "y2"], "features": ["x0", "x1"], "clock": "t", "half_life": [8.0, 40.0], "gap_cap": 50.0, "weight": "w", "min_weight": 6.0, "emit_target_weight": true}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// [`frame`] with a second target, `y2`: `0.5 y + 1`, null on one row in
/// three and on rows 60-79, the last before [`SPLIT`].
fn target_weight_frame() -> DataFrame {
    let mut df = frame();
    let y = df.column("y").unwrap().f64().unwrap().clone();
    let y2: Vec<Option<f64>> = y
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v.filter(|_| i % 3 != 1 && !(60..SPLIT).contains(&i))
                .map(|v| 0.5 * v + 1.0)
        })
        .collect();
    df.with_column(Column::new("y2".into(), y2)).unwrap();
    df
}

fn target_weight_first() -> (Vec<u8>, DataFrame) {
    let df = target_weight_frame();
    let mut bank = kept_bank(target_weight_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn target_weight_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&target_weight_specs(), bytes, input)
}

/// The `bank_target_weight` fixture freezes the forms `emit_target_weight`
/// writes, each skipped when the switch is off: the spec's switch, and in
/// each stream's last row one weight a target for each instance, `y2`'s
/// below `y`'s (hard rule 5: a test holds the new forms non-empty).
#[test]
fn the_target_weight_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_target_weight")
        .expect("the target_weight fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".emit_target_weight") && v.as_bool() == Some(true)),
        "the spec's switch is not in the file"
    );
    let weights: Vec<f64> = all
        .iter()
        .filter(|(p, _)| p.contains(".last_row.target_weight."))
        .map(|(_, v)| v.as_f64().expect("a weight is a number"))
        .collect();
    // Two instances of two targets, laid out instance by instance.
    assert_eq!(weights.len(), 4, "{weights:?}");
    for pair in weights.chunks(2) {
        assert!(pair[1] > 0.0 && pair[1] < pair[0], "{weights:?}");
    }
}

/// The specs of the fifth bank file, `bank_refit`: `huber` and
/// `sgd(loss = "huber")` grouped, each refitting a target's first 20 rows
/// (docs/PLAN.md task 277, schema 64). `huber`'s `refit_budget` holds two
/// groups' buffers, so the third group to appear, and every later one, gives
/// its refit up: the bank keeps the spec's reservation and each such
/// stream's mark.
fn refit_specs() -> Vec<Spec> {
    [
        r#"{"name": "robust", "model": {"type": "huber", "huber_refit_rows": 20, "refit_budget": 0.008}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 60.0, "group": "g"}"#,
        r#"{"name": "stepped", "model": {"type": "sgd", "loss": "huber", "huber_refit_rows": 20}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 60.0, "group": "g"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// Rows of `bank_refit`'s stream: group `a` on every other row, `b` on every
/// fourth, `c` and `d` on every eighth, and `e` in `d`'s place from row 72,
/// so `e` first appears after the split. A wild row, 8 above, on every
/// seventh.
const REFIT_N: usize = 96;
const REFIT_SPLIT: usize = 48;

fn refit_frame() -> DataFrame {
    let mut r = lcg(11);
    let pattern = ["a", "b", "a", "c", "a", "b", "a", "d"];
    let (mut t, mut g, mut x0, mut x1, mut y) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..REFIT_N {
        let (a, b) = (r(), r());
        let key = match pattern[i % 8] {
            "d" if i >= 72 => "e",
            k => k,
        };
        t.push(i as f64);
        g.push(key);
        x0.push(a);
        x1.push(b);
        let wild = if i % 7 == 3 { 8.0 } else { 0.0 };
        y.push(1.0 + 2.0 * a - 1.5 * b + 0.1 * r() + wild);
    }
    df!("t" => t, "g" => g, "x0" => x0, "x1" => x1, "y" => y).unwrap()
}

/// Saved at the split: `a` has refit and freed its rows, `b` holds its 12,
/// and `c` and `d` gave their refits up to the budget; `e`, new after the
/// load, gives its up too.
fn refit_first() -> (Vec<u8>, DataFrame) {
    let df = refit_frame();
    let mut bank = kept_bank(refit_specs()).unwrap();
    bank.fit_predict(&df.slice(0, REFIT_SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(REFIT_SPLIT as i64, REFIT_N - REFIT_SPLIT),
    )
}

/// `bank_refit` as the build of schema 64 saved it (`v64/bank_refit.rs`),
/// loaded and saved by this build (task 323): each anchored MAD sketch
/// marked to keep anchoring at its first value, and `b`'s buffer, which
/// holds no `|e|`, read through the sketch it feeds until its refit, which
/// falls in the continuation. The forms a 64 bank takes in a bank this
/// build saves.
fn refit_64_first() -> (Vec<u8>, DataFrame) {
    let kept = previous_sets()
        .into_iter()
        .find(|(s, _)| *s == 64)
        .and_then(|(_, set)| set.iter().find(|f| f.name == "bank_refit"))
        .expect("the kept bank_refit of schema 64");
    let bank = Bank::load_bytes(&unhex(kept.state), Some(&refit_specs())).unwrap();
    (bank.save_bytes().unwrap(), from_ipc(kept.input))
}

fn refit_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&refit_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    let summary = bank.summary(0, None)?;
    Ok((
        again,
        vec![("fit_predict".into(), out), ("summary".into(), summary)],
    ))
}

fn reset_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&reset_specs(), bytes, input)
}

/// A bank of `specs` loaded from `bytes` and fed `input`.
fn bank_run_of(specs: &[Spec], bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(specs))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

/// The spec of the seventh bank file, `bank_reset_held`: `bank_reset`'s,
/// under an `embargo`, on a stream with skipped rows (review round 10,
/// S7-1 and S7-3): a held row after a skipped one carries the step it reads
/// as a fresh stream's first, and a chunk that ends on a skipped row keeps
/// the clock a fresh stream begun there would.
fn reset_held_specs() -> Vec<Spec> {
    [
        r#"{"name": "reset", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 100.0, "min_weight": 10.0, "emit_drift": true, "drift_threshold": 20.0, "drift_action": "reset", "embargo": 3.0, "emit_clocks": true}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// `bank_reset`'s stream with `x0` null on rows 20 and 23 of every 25.
fn reset_held_frame() -> DataFrame {
    let df = reset_frame();
    let x0: Vec<Option<f64>> = df
        .column("x0")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, v)| v.filter(|_| !matches!(i % 25, 20 | 23)))
        .collect();
    let mut out = df.clone();
    out.with_column(Series::new("x0".into(), x0).into())
        .unwrap();
    out
}

/// Saved on the first skipped row of the 23rd kind after the detection:
/// the rows held then include the one after row 20's skip.
fn reset_held_first() -> (Vec<u8>, DataFrame) {
    let df = reset_held_frame();
    let mut probe = kept_bank(reset_held_specs()).unwrap();
    let cols = probe.fit_predict(&df).unwrap();
    let out = DataFrame::new(df.height(), cols).unwrap();
    let drift = out
        .column("reset")
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name("drift_y")
        .unwrap();
    let fired = (0..df.height())
        .find(|&i| drift.bool().unwrap().get(i) == Some(true))
        .expect("the detector fires");
    let save = (fired..).find(|i| i % 25 == 23).unwrap();
    assert!(save + 20 < RESET_N, "rows after the save to continue on");
    let mut bank = kept_bank(reset_held_specs()).unwrap();
    bank.fit_predict(&df.slice(0, save + 1)).unwrap();
    (bank.save_bytes().unwrap(), df.slice((save + 1) as i64, 20))
}

fn reset_held_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&reset_held_specs(), bytes, input)
}

/// The spec of the eighth bank file, `bank_unstable`: an `sgd` at a
/// constant rate past the stability bound an uncapped step has, on two
/// features (task 278, D8). Its instance said so (`Notified::unstable`;
/// review round 10, S7-4) until the step was capped (review 584, M6-1): a
/// kept set's file holds the flag, which loads, and this build's holds none.
fn unstable_specs() -> Vec<Spec> {
    [
        r#"{"name": "unstable", "model": {"type": "sgd", "learning_rate": 0.5}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 60.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn unstable_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(unstable_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn unstable_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&unstable_specs(), bytes, input)
}

/// The spec of the tenth bank file, `bank_notice_pending`: a stream saved
/// holding readiness notices raised and not yet taken (`Notified::pending`,
/// schema 67, task 340). Every call that completes takes them before the
/// bank can be saved, so a stream holds some only after a call that learned
/// rows and then returned an error (an output it could not assemble, which
/// no input reaches: the bank's own hook makes one). Under `group_close =
/// "session"` a notice names its span, so the file holds both forms a
/// pending notice takes: group 1's span `"a"` raised its notice in the
/// call and was closed by span `"b"` in it, so span `"b"`'s stream holds
/// the notice named ` session "a"`; group 2 raised its own in its open
/// span, which is named only when the notice is taken. The continuation's
/// first call says both, in the groups' order, and the frame of what it
/// said is frozen beside its output.
fn notice_specs() -> Vec<Spec> {
    [
        r#"{"name": "noticed", "model": {"type": "ewridge", "ridge": 0.5}, "targets": ["y"], "features": ["x0", "x1", "x2"], "half_life": 4.0, "coef_every": 1, "group": "g", "session": "s", "group_close": "session"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// Rows `from..from + n` of group `g` in session `s`: under a ridge of 0.5
/// the duplicated feature `x2` reads a support below 0.5, and at a
/// half-life of 4 rows the span is 95% settled from its row 19 (0-based),
/// where the support notice is raised (`tests/notice_paths.rs`).
fn notice_rows(g: i64, s: &str, from: usize, n: usize) -> DataFrame {
    let x0: Vec<f64> = (from..from + n)
        .map(|i| ((i * 7) % 11) as f64 - 5.0)
        .collect();
    let x1: Vec<f64> = (from..from + n)
        .map(|i| ((i * 5) % 9) as f64 - 4.0)
        .collect();
    let y: Vec<f64> = (from..from + n)
        .map(|i| x0[i - from] - x1[i - from] + ((i * 3) % 7) as f64 * 0.1)
        .collect();
    df!("g" => vec![g; n], "s" => vec![s; n], "x0" => &x0, "x1" => &x1, "x2" => &x0, "y" => &y)
        .unwrap()
}

fn stacked(parts: &[DataFrame]) -> DataFrame {
    let mut out = parts[0].clone();
    for p in &parts[1..] {
        out.vstack_mut(p).unwrap();
    }
    out
}

fn notice_first() -> (Vec<u8>, DataFrame) {
    let mut bank = kept_bank(notice_specs()).unwrap();
    bank.fit_predict(&stacked(&[
        notice_rows(1, "a", 0, 19),
        notice_rows(2, "a", 0, 19),
    ]))
    .unwrap();
    assert!(
        bank.take_notices().is_empty(),
        "nothing raised before row 19"
    );
    // Group 1's span "a" raises its notice at its row 19 and is closed by
    // span "b", which carries it; group 2 raises its own; then the call
    // fails, leaving both in their streams.
    bank.fail_next_call_after_learning();
    assert!(
        bank.fit_predict(&stacked(&[
            notice_rows(1, "a", 19, 1),
            notice_rows(1, "b", 0, 2),
            notice_rows(2, "a", 19, 1),
        ]))
        .is_err(),
        "the call fails after learning"
    );
    assert!(
        bank.take_notices().is_empty(),
        "none taken by the failed call"
    );
    (
        bank.save_bytes().unwrap(),
        stacked(&[notice_rows(1, "b", 2, 4), notice_rows(2, "a", 20, 4)]),
    )
}

/// The specs of the eleventh bank file, `bank_label_clock` (schema 67,
/// task 341): rows held for their label times, on an integer clock and on
/// a `Datetime` one. The buffer is ordered by label time, so at the save it
/// holds a row released after one that arrived later; it holds rows past
/// the end of the first run, which the continuation learns; and the
/// counts of labels that never arrived (a null label time) and of rows a
/// full buffer dropped (`held_overflow = "drop_oldest"` at two rows) are
/// both above 0. The continuation's `summary()` is frozen beside its
/// output.
fn label_specs() -> Vec<Spec> {
    [
        r#"{"name": "labelled", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 30.0, "gap_cap": 50.0, "weight": "w", "label_clock": "avail", "max_held_rows": 2, "held_overflow": "drop_oldest", "conformal": 0.9, "emit_metrics": true, "emit_sigma": true}"#,
        r#"{"name": "labelled_ts", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0"], "clock": "ts", "half_life": "1m", "gap_cap": "10m", "label_clock": ["avail_ts"]}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

const LABEL_N: usize = 60;
const LABEL_SPLIT: usize = 40;

/// Rows two clock units apart, each label time its clock plus a delay of 0
/// to 20 by the row's place in a cycle of eight, null on every ninth row
/// from the fifth; a weight of 0 on every tenth from the eighth.
fn label_frame() -> DataFrame {
    let t: Vec<i64> = (0..LABEL_N as i64).map(|i| 2 * i).collect();
    let delay = |i: usize| [7i64, 1, 11, 3, 0, 20, 5, 2][i % 8];
    let avail: Vec<Option<i64>> = (0..LABEL_N)
        .map(|i| (i % 9 != 4).then(|| t[i] + delay(i)))
        .collect();
    let ts: Vec<i64> = t.iter().map(|v| T0_NS + v * 1_000_000_000).collect();
    let avail_ts: Vec<Option<i64>> = avail
        .iter()
        .map(|a| a.map(|v| T0_NS + v * 1_000_000_000))
        .collect();
    let datetime = |name: &str, v: Vec<Option<i64>>| {
        Series::new(name.into(), v)
            .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
            .unwrap()
    };
    let x0: Vec<f64> = (0..LABEL_N).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let x1: Vec<f64> = (0..LABEL_N).map(|i| ((i * 5) % 9) as f64 - 4.0).collect();
    let y: Vec<f64> = (0..LABEL_N)
        .map(|i| 0.5 * x0[i] - x1[i] + ((i * 3) % 7) as f64 * 0.1)
        .collect();
    let w: Vec<f64> = (0..LABEL_N)
        .map(|i| {
            if i % 10 == 7 {
                0.0
            } else {
                1.0 + (i % 3) as f64 * 0.5
            }
        })
        .collect();
    df!("t" => t, "avail" => avail, "ts" => datetime("ts", ts.into_iter().map(Some).collect()),
        "avail_ts" => datetime("avail_ts", avail_ts), "x0" => x0, "x1" => x1, "y" => y, "w" => w)
    .unwrap()
}

fn label_first() -> (Vec<u8>, DataFrame) {
    let df = label_frame();
    let mut bank = kept_bank(label_specs()).unwrap();
    bank.fit_predict(&df.slice(0, LABEL_SPLIT)).unwrap();
    let summary = bank.summary(0, None).unwrap();
    for name in ["labels_missing", "labels_dropped"] {
        let n = summary.column(name).unwrap().i64().unwrap().get(0).unwrap();
        assert!(n > 0, "{name} is {n} at the save");
    }
    (
        bank.save_bytes().unwrap(),
        df.slice(LABEL_SPLIT as i64, LABEL_N - LABEL_SPLIT),
    )
}

fn label_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&label_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    let summary = bank.summary(0, None)?;
    Ok((
        again,
        vec![("fit_predict".into(), out), ("summary".into(), summary)],
    ))
}

/// The specs of `bank_label_window` (schema 73, PLAN 670): windows under
/// `label_clock` on the rows of `bank_label_clock`, whose labels come 0 to
/// 20 after their rows, so rows are learned out of their own order all
/// through the stream. A running-sum window (`ewridge`) takes each late row
/// into the snapshots younger than it, and a row-keeping one (`krls`) keeps
/// it among them; under a window of 10 some labels come after their row
/// has left it, never learned, and counted (`labels_outside_window`, a
/// count the state keeps only above 0). A third, on a coarse cadence,
/// learns rows older than the newest learned but newer than the newest
/// snapshot, and keeps that stamp (`newest_learned`, PLAN 670's
/// follow-up), written only while it is past the newest snapshot's.
/// The `ewridge` windows take a ridge of 1 (see `label_window_bits`).
fn label_window_specs() -> Vec<Spec> {
    label_window_specs_at(30.0)
}

/// [`label_window_specs`] at the half-life `h`.
fn label_window_specs_at(h: f64) -> Vec<Spec> {
    [
        r#"{"name": "sums", "model": {"type": "ewridge", "window_size": 10.0, "ridge": 1.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": HALF_LIFE, "gap_cap": 50.0, "weight": "w", "label_clock": "avail", "emit_sigma": true}"#,
        r#"{"name": "rows", "model": {"type": "krls", "window_size": 16.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "label_clock": "avail"}"#,
        r#"{"name": "coarse", "model": {"type": "ewridge", "window_size": 10.0, "snapshot_every": 9.0, "max_rows_between_snapshots": 4, "ridge": 1.0}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": HALF_LIFE, "gap_cap": 50.0, "weight": "w", "label_clock": "avail"}"#,
    ]
    .iter()
    .map(|text| text.replace("HALF_LIFE", &format!("{h:?}")))
    .map(|text| serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn label_window_first() -> (Vec<u8>, DataFrame) {
    let df = label_frame();
    let mut bank = kept_bank(label_window_specs()).unwrap();
    bank.fit_predict(&df.slice(0, LABEL_SPLIT)).unwrap();
    let summary = bank.summary(0, None).unwrap();
    let outside = summary
        .column("labels_outside_window")
        .unwrap()
        .i64()
        .unwrap();
    assert!(
        outside.get(0).unwrap() > 0,
        "a label after its row left at the save"
    );
    (
        bank.save_bytes().unwrap(),
        df.slice(LABEL_SPLIT as i64, LABEL_N - LABEL_SPLIT),
    )
}

fn label_window_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&label_window_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    let summary = bank.summary(0, None)?;
    Ok((
        again,
        vec![("fit_predict".into(), out), ("summary".into(), summary)],
    ))
}

/// Hard rule 5: the count of labels that came after their row left the
/// window, kept only above 0, is frozen above 0 in `bank_label_window`.
#[test]
fn the_label_window_fixture_freezes_its_count() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_label_window")
        .expect("the fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter().any(
            |(p, v)| p.ends_with(".labels_outside_window") && v.as_u64().is_some_and(|n| n > 0)
        ),
        "bank_label_window holds no count above 0"
    );
    assert!(
        all.iter().any(|(p, _)| p.contains(".newest_learned")),
        "bank_label_window holds no newest_learned stamp"
    );
}

/// The specs of the twelfth bank file, `bank_conformal_auto` (schema 67,
/// task 342b): a conformal interval under `conformal_rate = "auto"` on rows
/// held for their label times, past its warm start at the save, so its
/// tracker writes the mean of the rows waiting at each release
/// (`held_mean`), which a tracker with nothing waiting does not write; and a
/// second whose predictions a `min_weight` held back until late, so at the
/// save its tracker still waits for its start and writes the count of rows
/// it has been given (`released`, task 368). The rows of
/// `bank_label_clock`, a buffer with no bound.
fn auto_specs() -> Vec<Spec> {
    [
        r#"{"name": "auto", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 30.0, "gap_cap": 50.0, "weight": "w", "label_clock": "avail", "conformal": 0.9, "conformal_rate": "auto", "emit_sigma": true}"#,
        r#"{"name": "waiting", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 30.0, "gap_cap": 50.0, "weight": "w", "label_clock": "avail", "conformal": 0.9, "conformal_rate": "auto", "min_weight": 19.0, "emit_sigma": true}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn auto_first() -> (Vec<u8>, DataFrame) {
    let df = label_frame();
    let mut bank = kept_bank(auto_specs()).unwrap();
    let cols = bank.fit_predict(&df.slice(0, LABEL_SPLIT)).unwrap();
    let out = DataFrame::new(LABEL_SPLIT, cols).unwrap();
    let lo = out.column("auto").unwrap().struct_().unwrap();
    let lo = lo.field_by_name("lo_y").unwrap();
    assert!(
        lo.f64().unwrap().iter().flatten().count() > 10,
        "past the warm start"
    );
    let bytes = bank.save_bytes().unwrap();
    assert!(
        bytes.windows(8).any(|b| b == b"released"),
        "a tracker still waits for its start"
    );
    (
        bank.save_bytes().unwrap(),
        df.slice(LABEL_SPLIT as i64, LABEL_N - LABEL_SPLIT),
    )
}

fn auto_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&auto_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

fn notice_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&notice_specs()))?;
    // Drain load-time moved-default notices (BANK-04); this fixture freezes
    // the stream's saved pending readiness notices emitted by `fit_predict`.
    let _ = bank.take_notices();
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    let said = df!("notice" => bank.take_notices()).map_err(|e| e.to_string())?;
    Ok((
        again,
        vec![("fit_predict".into(), out), ("notices".into(), said)],
    ))
}

fn windows_first_of(config: WindowsConfig, input: DataFrame) -> (Vec<u8>, DataFrame) {
    let mut run = WindowsRun::new(config, input.schema()).unwrap();
    run.feed(&input.slice(0, SPLIT), None).unwrap();
    assert!(run.held() > 0, "rows held across the save");
    (
        run.save_bytes().unwrap(),
        input.slice(SPLIT as i64, N - SPLIT),
    )
}

fn windows_run_of(config: WindowsConfig, bytes: &[u8], input: &DataFrame) -> Ran {
    let mut run = WindowsRun::load_bytes(bytes, config, input.schema())?;
    let again = run.save_bytes()?;
    let fed = run.feed(input, None).map_err(|e| e.to_string())?;
    let finished = run.finish().map_err(|e| e.to_string())?;
    Ok((
        again,
        vec![("feed".into(), fed), ("finish".into(), finished)],
    ))
}

fn windows_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_config(), window_input(&frame()))
}

fn windows_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_config(), bytes, input)
}

fn windows_profile_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_profile_config(), window_profile_input(&frame()))
}

fn windows_profile_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_profile_config(), bytes, input)
}

fn windows_profile_units_first() -> (Vec<u8>, DataFrame) {
    let df = frame().select(["t", "g", "mid", "w"]).unwrap();
    windows_first_of(windows_profile_units_config(), df)
}

fn windows_profile_units_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_profile_units_config(), bytes, input)
}

fn windows_quantile_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_quantile_config(), window_input(&frame()))
}

fn windows_quantile_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_quantile_config(), bytes, input)
}

fn windows_moments_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_moments_config(), window_input(&frame()))
}

fn windows_moments_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_moments_config(), bytes, input)
}

fn windows_extrema_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_extrema_config(), window_input(&frame()))
}

fn windows_extrema_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_extrema_config(), bytes, input)
}

fn windows_ties_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_ties_config(), window_input(&frame()))
}

fn windows_ties_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_ties_config(), bytes, input)
}

fn windows_exact_order_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "q_lin", "tree": ["rolling_quantile", ["col", "mid"], {"quantile": 0.4, "window_size": 10.0, "interpolation": "linear"}]},
               {"name": "q_fwd", "tree": ["rrolling_quantile", ["col", "mid"], {"quantile": 0.5, "window_size": 8.0, "interpolation": "midpoint"}]},
               {"name": "rk", "tree": ["rolling_rank", ["col", "mid"], {"window_size": 10.0, "method": "average"}]},
               {"name": "pt", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0, "adjust": true}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

fn windows_exact_order_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_exact_order_config(), window_input(&frame()))
}

fn windows_exact_order_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_exact_order_config(), bytes, input)
}

/// A windowed kernel's operators on two columns (PLAN 584 B4c, WIN-8): `x`
/// valued on the first 20 rows and null after, `y` on every row, a
/// half-life of a twentieth of a row apart, so `x`'s sums sit 1,200
/// half-lives from the newest row at the save. Each operator keeps its own
/// anchor on each held row: `x`'s at its last valued row, `y`'s at the row,
/// in both stacks (row 0 leaves at 71 and turns the rest over).
fn windows_anchors_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "xm", "tree": ["ewm_mean", ["col", "x"], {"half_life": 0.05, "window_size": 70.0}]},
               {"name": "xv", "tree": ["ewm_var", ["col", "x"], {"half_life": 0.05, "window_size": 70.0}]},
               {"name": "ym", "tree": ["ewm_mean", ["col", "y"], {"half_life": 0.05, "window_size": 70.0}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

fn windows_anchors_input() -> DataFrame {
    let mut r = lcg(584);
    let t: Vec<f64> = (0..N).map(|i| i as f64).collect();
    let x: Vec<Option<f64>> = (0..N)
        .map(|i| (i < 20).then(|| 40.0 + 10.0 * r()))
        .collect();
    let y: Vec<f64> = (0..N).map(|_| 5.0 * r()).collect();
    df!("t" => t, "x" => x, "y" => y).unwrap()
}

fn windows_anchors_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_anchors_config(), windows_anchors_input())
}

fn windows_anchors_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_anchors_config(), bytes, input)
}

fn diagnostics_ext_specs() -> Vec<Spec> {
    [
        r#"{"name": "ext_reg", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 12.0, "gap_cap": 50.0, "weight": "w", "emit_arch_lm": true, "arch_lm_lags": 4, "emit_white": true, "emit_cooks_distance": true, "emit_dfbetas": true}"#,
        r#"{"name": "ext_sq", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 12.0, "gap_cap": 50.0, "emit_white": true, "white_interaction_terms": false}"#,
        r#"{"name": "ext_clf", "model": {"type": "ftrl"}, "targets": ["yb"], "features": ["x0", "x1"], "clock": "t", "half_life": 12.0, "gap_cap": 50.0, "emit_spiegelhalter": true}"#,
        r#"{"name": "ext_cov", "model": {"type": "ew_cov", "stats": ["raw_cov", "loglik"], "precision_prior": 0.05}, "targets": ["x0"], "features": ["x0", "x1"], "clock": "t", "half_life": 12.0, "gap_cap": 50.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn diagnostics_ext_frame() -> DataFrame {
    let mut df = frame();
    let yb: Vec<f64> = df
        .column("y")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| if v.unwrap_or(0.0) > 0.0 { 1.0 } else { 0.0 })
        .collect();
    df.with_column(Series::new("yb".into(), yb).into()).unwrap();
    df
}

fn diagnostics_ext_first() -> (Vec<u8>, DataFrame) {
    let df = diagnostics_ext_frame();
    let mut bank = kept_bank(diagnostics_ext_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn diagnostics_ext_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&diagnostics_ext_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

fn windows_tick_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_tick_config(), window_tick_input(&frame()))
}

fn windows_tick_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_tick_config(), bytes, input)
}

fn windows_rows_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_rows_config(), window_input(&frame()))
}

fn windows_rows_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_rows_config(), bytes, input)
}

fn windows_row_only_first() -> (Vec<u8>, DataFrame) {
    let input = window_row_only_input(&frame());
    let mut run = WindowsRun::new(windows_row_only_config(), input.schema()).unwrap();
    run.feed(&input.slice(0, SPLIT), None).unwrap();
    assert_eq!(run.held(), 0, "a row-only run holds no rows");
    assert_eq!(run.queued(), 0, "a row-only run queues no placeholder rows");
    (
        run.save_bytes().unwrap(),
        input.slice(SPLIT as i64, N - SPLIT),
    )
}

fn windows_row_only_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut run = WindowsRun::load_bytes(bytes, windows_row_only_config(), input.schema())?;
    let again = run.save_bytes()?;
    let fed = run.feed(input, None).map_err(|e| e.to_string())?;
    let finished = run.finish().map_err(|e| e.to_string())?;
    assert_eq!(finished.height(), 0, "a row-only run holds no rows");
    Ok((again, vec![("feed".into(), fed)]))
}

fn windows_invert_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_invert_config(), window_input(&frame()))
}

fn windows_invert_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_invert_config(), bytes, input)
}

/// STL and MSTL (windows state 14): a ring of six learned rows a group,
/// with an operator looking ahead so rows are held across the save.
fn windows_stl_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "trend", "tree": ["stl", ["col", "mid"], {"period": 2, "seasonal": 3, "window_rows": 6, "lag": 1}]},
               {"name": "season", "tree": ["mstl", ["col", "mid"], {"periods": [2, 3], "windows": [3, 3], "window_rows": 7, "lag": 0, "closed": "right", "component": "seasonal", "season": 3}]},
               {"name": "ahead", "tree": ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 3.0}]}
             ],
             "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    )
    .unwrap()
}

/// Groups whose rings stand, at the save, in each form a ring takes: full
/// (six rows, its head back at 0), wrapped past six (its head at 2),
/// filling (three rows), empty (its rows' values all null), and emptied (a
/// gap past `gap_cap` started it over, at a row with no value).
fn window_stl_input() -> DataFrame {
    let mut g: Vec<&str> = Vec::with_capacity(N);
    let mut mid: Vec<Option<f64>> = Vec::with_capacity(N);
    let plan: [(&str, usize, bool); 6] = [
        ("cut", 5, true),
        ("full", 6, true),
        ("wrap", 8, true),
        ("fill", 3, true),
        ("empty", 3, false),
        ("bulk", 40, true),
    ];
    for (name, rows, valued) in plan {
        for _ in 0..rows {
            g.push(name);
            mid.push(valued.then_some(0.0));
        }
    }
    // The cut group's next row, past the gap cap, with no value.
    g.push("cut");
    mid.push(None);
    while g.len() < SPLIT {
        g.push("bulk");
        mid.push(Some(0.0));
    }
    let after = ["full", "wrap", "fill", "empty", "cut"];
    for i in SPLIT..N {
        g.push(after[i % after.len()]);
        mid.push(Some(0.0));
    }
    // Values of two seasons and a trend, from arithmetic alone.
    let mid: Vec<Option<f64>> = mid
        .iter()
        .enumerate()
        .map(|(i, v)| v.map(|_| [1.5, -0.5][i % 2] + [0.25, 0.0, -0.75][i % 3] + 0.03 * i as f64))
        .collect();
    let t: Vec<f64> = (0..N).map(|i| i as f64).collect();
    assert_eq!(g.len(), N);
    df!("t" => t, "g" => g, "mid" => mid).unwrap()
}

fn windows_stl_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_stl_config(), window_stl_input())
}

fn windows_stl_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_stl_config(), bytes, input)
}

fn windows_int_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_int_config(), window_int_input(&frame()))
}

fn windows_int_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_int_config(), bytes, input)
}

fn refresh_first_of(ticks: DataFrame) -> (Vec<u8>, DataFrame) {
    let half = ticks.height() / 2;
    let mut r = RefreshTime::new(refresh_names(), false).unwrap();
    r.feed(&ticks.slice(0, half), &refresh_cols()).unwrap();
    (
        r.save_bytes().unwrap(),
        ticks.slice(half as i64, ticks.height() - half),
    )
}

fn refresh_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut r = RefreshTime::load_bytes(bytes, refresh_names(), false, false)?;
    let again = r.save_bytes()?;
    let fed = r.feed(input, &refresh_cols()).map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

fn refresh_first() -> (Vec<u8>, DataFrame) {
    refresh_first_of(ticks())
}

fn refresh_int_first() -> (Vec<u8>, DataFrame) {
    refresh_first_of(ticks_int())
}

/// The ticks with a pair grid's columns: a group, a zoned clock, and a
/// `keep` column of each form a held row's value takes -- a boolean, a
/// signed and an unsigned integer, a float, a string, a null, a date, a
/// duration, a time of day, and a list, which is kept as Arrow IPC (task
/// 321).
fn ticks_held() -> DataFrame {
    let df = ticks();
    let n = df.height();
    let tz = TimeZone::opt_try_new(Some("Europe/Amsterdam")).unwrap();
    let row: Vec<i64> = (0..n as i64).collect();
    let t = (df.column("t").unwrap().as_materialized_series() * 1e6)
        .cast(&DataType::Int64)
        .unwrap()
        .into_datetime(TimeUnit::Microseconds, tz);
    let cols = vec![
        df.column("series").unwrap().clone(),
        t.into_column(),
        df.column("v").unwrap().clone(),
        Column::new(
            "g".into(),
            row.iter()
                .map(|r| ["p", "q"][(r % 2) as usize])
                .collect::<Vec<_>>(),
        ),
        Column::new("i".into(), row.clone()),
        Column::new(
            "flag".into(),
            row.iter().map(|r| r % 3 == 0).collect::<Vec<_>>(),
        ),
        Column::new(
            "u".into(),
            row.iter().map(|r| *r as u32 + 7).collect::<Vec<_>>(),
        ),
        Column::new(
            "x".into(),
            row.iter().map(|r| *r as f64 / 8.0).collect::<Vec<_>>(),
        ),
        Column::new(
            "label".into(),
            row.iter().map(|r| format!("row {r}")).collect::<Vec<_>>(),
        ),
        Column::full_null("none".into(), n, &DataType::Int64),
        Column::new(
            "day".into(),
            row.iter().map(|r| 19_000 + *r as i32).collect::<Vec<_>>(),
        )
        .cast(&DataType::Date)
        .unwrap(),
        Column::new(
            "wait".into(),
            row.iter().map(|r| r * 1_000).collect::<Vec<_>>(),
        )
        .cast(&DataType::Duration(TimeUnit::Milliseconds))
        .unwrap(),
        Column::new(
            "at".into(),
            row.iter().map(|r| r * 1_000_000_000).collect::<Vec<_>>(),
        )
        .cast(&DataType::Time)
        .unwrap(),
        Series::new(
            "list".into(),
            row.iter()
                .map(|r| Series::new("".into(), [*r, -r]))
                .collect::<Vec<_>>(),
        )
        .into_column(),
    ];
    DataFrame::new(n, cols).unwrap()
}

const HELD_KEEP: &[&str] = &[
    "i", "flag", "u", "x", "label", "none", "day", "wait", "at", "list",
];

fn held_keep() -> Vec<String> {
    HELD_KEEP.iter().map(|k| (*k).to_string()).collect()
}

fn held_cols(keep: &[String]) -> RefreshCols<'_> {
    RefreshCols {
        series: "series",
        clock: "t",
        value: "v",
        group: Some("g"),
        keep,
    }
}

/// A pair grid sliced among one tick's points (task 321): the state holds
/// the tick's point the slice left out, and the run loaded from it returns
/// that point first.
fn refresh_held_first() -> (Vec<u8>, DataFrame) {
    let df = ticks_held();
    let keep = held_keep();
    let whole = RefreshTime::new(refresh_names(), true)
        .unwrap()
        .feed(&df, &held_cols(&keep))
        .unwrap();
    let i = whole.column("i").unwrap().i64().unwrap();
    // A slice ending after the first point of a tick past the input's middle.
    let half = (df.height() / 2) as i64;
    let at = (1..i.len())
        .find(|&r| i.get(r) == i.get(r - 1) && i.get(r).unwrap() > half)
        .expect("a tick completing two pairs past the middle");
    let mut r = RefreshTime::new(refresh_names(), true).unwrap();
    r.feed_limited(&df, &held_cols(&keep), Some(at)).unwrap();
    let bytes = r.save_bytes().unwrap();
    let fed = i.get(at).unwrap() as usize + 1;
    (bytes, df.slice(fed as i64, df.height() - fed))
}

fn refresh_held_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let keep = held_keep();
    let mut r = RefreshTime::load_bytes(bytes, refresh_names(), true, true)?;
    let again = r.save_bytes()?;
    let fed = r
        .feed(input, &held_cols(&keep))
        .map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

/// A formula target, whose window looks ahead, so each group's window core
/// holds rows across the save; a bank file embeds that core as a window
/// run's state (PLAN 542's form of a bank holding one). Groups by `g`,
/// whose blocks of 25 rows only grow, so a core per group seen.
fn formula_specs() -> Vec<Spec> {
    [
        r#"{"name": "ahead", "model": {"type": "ewridge"}, "features": ["x0"], "group": "g",
            "targets": [{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "mid"],
                {"half_life": 2.0, "window_size": 4.0}], ["col", "mid"]]}],
            "clock": "t", "gap_cap": 50.0, "half_life": 20.0, "embargo": 4.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn formula_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "g", "x0", "mid"]).unwrap()
}

fn formula_first() -> (Vec<u8>, DataFrame) {
    let df = formula_input(&frame());
    let mut bank = kept_bank(formula_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn formula_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&formula_specs(), bytes, input)
}

// --- rp.stream.merge (PLAN 541) ---------------------------------------------

/// The column of a merge fixture's input that says which stream a row is
/// of: the continuation's streams travel as one frame.
const MERGE_INPUT: &str = "__input";

/// Three streams on a float clock, ties within and across them; `news` has
/// no row before the cut, so its state holds no clock.
fn merge_streams() -> Vec<(&'static str, DataFrame)> {
    let quotes = [0.0, 0.5, 1.0, 1.0, 2.0, 2.5, 3.0, 3.0, 4.0, 5.0, 5.5, 6.0];
    let trades = [0.25, 1.0, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 6.0];
    let news = [3.0, 5.0, 6.5];
    vec![
        (
            "quotes",
            df!(
                "t" => quotes,
                "bid" => quotes.iter().map(|t| 100.0 + t / 8.0).collect::<Vec<_>>(),
            )
            .unwrap(),
        ),
        (
            "trades",
            df!(
                "t" => trades,
                "price" => trades.iter().map(|t| 100.1 + t / 16.0).collect::<Vec<_>>(),
                "size" => (1..=trades.len() as i64).collect::<Vec<_>>(),
            )
            .unwrap(),
        ),
        (
            "news",
            df!("t" => news, "headline" => ["open", "halt", "close"]).unwrap(),
        ),
    ]
}

/// Two streams on a session clock (a `Duration` since each session's open)
/// grouped by a symbol, with a null one; each starts again at its second
/// session, a step back past `restart_after_step_back` = 10m.
fn merge_by_streams() -> Vec<(&'static str, DataFrame)> {
    let minutes = |m: &[i64]| {
        Series::new("t".into(), m.iter().map(|m| m * 60_000).collect::<Vec<_>>())
            .cast(&DataType::Duration(TimeUnit::Milliseconds))
            .unwrap()
            .into_column()
    };
    let bids = DataFrame::new(
        7,
        vec![
            Column::new(
                "sym".into(),
                [
                    Some("A"),
                    Some("B"),
                    None,
                    Some("A"),
                    Some("A"),
                    Some("B"),
                    Some("A"),
                ],
            ),
            minutes(&[0, 5, 10, 20, 2, 7, 15]),
            Column::new("bid".into(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        ],
    )
    .unwrap();
    let asks = DataFrame::new(
        5,
        vec![
            Column::new("sym".into(), ["B", "A", "B", "A", "B"]),
            minutes(&[3, 12, 25, 1, 9]),
            Column::new("ask".into(), [1.5, 2.5, 3.5, 4.5, 5.5]),
        ],
    )
    .unwrap();
    vec![("bids", bids), ("asks", asks)]
}

fn merge_cfg(by: bool) -> MergeConfig {
    MergeConfig {
        clock: "t".into(),
        source: "source".into(),
        group: by.then(|| "sym".into()),
        restart: by.then_some(rheon_polars::Restart::Int(600_000_000_000)),
        restart_text: by.then(|| "10m".into()),
        skip_step_back: false,
        monotone: false,
        carry: Vec::new(),
    }
}

fn merge_of(
    streams: &[(&'static str, DataFrame)],
    by: bool,
    state: Option<&[u8]>,
) -> Result<Merge, String> {
    let names = streams.iter().map(|(n, _)| (*n).to_owned()).collect();
    let schemas = streams
        .iter()
        .map(|(_, d)| d.schema().as_ref().clone())
        .collect();
    match state {
        None => Merge::new(names, schemas, merge_cfg(by)),
        Some(b) => Merge::load_bytes(b, names, schemas, merge_cfg(by)),
    }
    .map_err(|e| e.to_string())
}

/// Each stream fed two rows at a time, pulled as the Python source pulls,
/// up to `limit` rows; `hold` holds the rows at the last clock.
fn merge_drive(
    m: &mut Merge,
    parts: &[DataFrame],
    limit: Option<usize>,
    hold: bool,
) -> Result<DataFrame, String> {
    let e = |e: PolarsError| e.to_string();
    let mut next = vec![0usize; parts.len()];
    let mut out = DataFrame::empty_with_schema(m.schema());
    loop {
        let (df, want) = m.pull(limit.map(|l| l - out.height()), hold).map_err(e)?;
        out.vstack_mut(&df).map_err(e)?;
        if limit.is_some_and(|l| out.height() >= l) {
            return Ok(out);
        }
        let Some(i) = want else { return Ok(out) };
        if next[i] < parts[i].height() {
            m.push(i, parts[i].slice(next[i] as i64, 2)).map_err(e)?;
            next[i] += 2;
        } else {
            m.end(i);
        }
    }
}

/// The continuation's streams as one frame, each row tagged with its
/// stream's index, and back.
fn merge_join(parts: &[DataFrame]) -> DataFrame {
    let mut schema = Schema::default();
    for d in parts {
        for (n, t) in d.schema().iter() {
            if schema.get(n).is_none() {
                schema.insert(n.clone(), t.clone());
            }
        }
    }
    let mut out = DataFrame::empty_with_schema(&schema);
    out.with_column(Column::new_empty(MERGE_INPUT.into(), &DataType::UInt32))
        .unwrap();
    for (i, d) in parts.iter().enumerate() {
        let h = d.height();
        let mut cols: Vec<Column> = schema
            .iter()
            .map(|(n, t)| {
                d.column(n)
                    .cloned()
                    .unwrap_or_else(|_| Column::full_null(n.clone(), h, t))
            })
            .collect();
        cols.push(Column::new(MERGE_INPUT.into(), vec![i as u32; h]));
        out.vstack_mut(&DataFrame::new(h, cols).unwrap()).unwrap();
    }
    out.rechunk_mut();
    out
}

fn merge_split(
    streams: &[(&'static str, DataFrame)],
    input: &DataFrame,
) -> Result<Vec<DataFrame>, String> {
    let e = |e: PolarsError| e.to_string();
    let tag = input
        .column(MERGE_INPUT)
        .map_err(e)?
        .u32()
        .map_err(e)?
        .clone();
    streams
        .iter()
        .enumerate()
        .map(|(i, (_, d))| {
            let rows = input.filter(&tag.equal(i as u32)).map_err(e)?;
            rows.select(d.get_column_names_owned()).map_err(e)
        })
        .collect()
}

/// `merge`: the streams cut at 3.0, inside its tie -- `quotes`' first row
/// at 3.0 before the cut, its second and `trades`' after -- and the first
/// part merged to its end by a run that holds the tie: the state holds
/// `quotes`' row at 3.0, and `news` no clock.
fn merge_first() -> (Vec<u8>, DataFrame) {
    let streams = merge_streams();
    let before = [7usize, 4, 0];
    let mut m = merge_of(&streams, false, None).unwrap();
    let first: Vec<DataFrame> = streams
        .iter()
        .zip(before)
        .map(|((_, d), k)| d.head(Some(k)))
        .collect();
    merge_drive(&mut m, &first, None, true).unwrap();
    let rest: Vec<DataFrame> = streams
        .iter()
        .zip(before)
        .map(|((_, d), k)| d.slice(k as i64, d.height() - k))
        .collect();
    (m.save_bytes().unwrap(), merge_join(&rest))
}

fn merge_run_of(by: bool, bytes: &[u8], input: &DataFrame) -> Ran {
    let streams = if by {
        merge_by_streams()
    } else {
        merge_streams()
    };
    let mut m = merge_of(&streams, by, Some(bytes))?;
    let again = m.save_bytes()?;
    let parts = merge_split(&streams, input)?;
    let out = merge_drive(&mut m, &parts, None, false)?;
    Ok((again, vec![("merged".into(), out)]))
}

fn merge_run(bytes: &[u8], input: &DataFrame) -> Ran {
    merge_run_of(false, bytes, input)
}

/// `merge_by`: the session streams under `by` and a restart, sliced after
/// the merged stream's ninth row, inside the second session: each stream
/// has started again, every group has merged rows, the null one included,
/// and nothing is held.
fn merge_by_first() -> (Vec<u8>, DataFrame) {
    let streams = merge_by_streams();
    let parts: Vec<DataFrame> = streams.iter().map(|(_, d)| d.clone()).collect();
    let mut m = merge_of(&streams, true, None).unwrap();
    let head = merge_drive(&mut m, &parts, Some(9), false).unwrap();
    let src = head.column("source").unwrap().str().unwrap();
    let rest: Vec<DataFrame> = streams
        .iter()
        .map(|(n, d)| {
            let took = src.iter().filter(|s| *s == Some(*n)).count();
            d.slice(took as i64, d.height() - took)
        })
        .collect();
    (m.save_bytes().unwrap(), merge_join(&rest))
}

fn merge_by_run(bytes: &[u8], input: &DataFrame) -> Ran {
    merge_run_of(true, bytes, input)
}

/// The `merge_by` streams with a column of text, null now and then, for
/// `carry` (PLAN 556) to fill forward with the bids and asks.
fn merge_carry_streams() -> Vec<(&'static str, DataFrame)> {
    let mut streams = merge_by_streams();
    streams[0]
        .1
        .with_column(Column::new(
            "note".into(),
            [
                Some("open"),
                None,
                Some("odd"),
                None,
                None,
                Some("late"),
                None,
            ],
        ))
        .unwrap();
    streams
}

const MERGE_CARRY: [&str; 3] = ["bid", "ask", "note"];

fn merge_carry_of(state: Option<&[u8]>) -> Result<Merge, String> {
    let streams = merge_carry_streams();
    let names = streams.iter().map(|(n, _)| (*n).to_owned()).collect();
    let schemas = streams
        .iter()
        .map(|(_, d)| d.schema().as_ref().clone())
        .collect();
    let mut cfg = merge_cfg(true);
    cfg.carry = MERGE_CARRY.iter().map(|c| (*c).to_owned()).collect();
    match state {
        None => Merge::new(names, schemas, cfg),
        Some(b) => Merge::load_bytes(b, names, schemas, cfg),
    }
    .map_err(|e| e.to_string())
}

/// `merge_carry`: `merge_by`'s streams and cut, carrying the bid, the ask
/// and the note (PLAN 556): every group carries a value of the second
/// session, the null one included, and the note none in some.
fn merge_carry_first() -> (Vec<u8>, DataFrame) {
    let streams = merge_carry_streams();
    let parts: Vec<DataFrame> = streams.iter().map(|(_, d)| d.clone()).collect();
    let mut m = merge_carry_of(None).unwrap();
    let head = merge_drive(&mut m, &parts, Some(9), false).unwrap();
    let src = head.column("source").unwrap().str().unwrap();
    let rest: Vec<DataFrame> = streams
        .iter()
        .map(|(n, d)| {
            let took = src.iter().filter(|s| *s == Some(*n)).count();
            d.slice(took as i64, d.height() - took)
        })
        .collect();
    (m.save_bytes().unwrap(), merge_join(&rest))
}

fn merge_carry_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut m = merge_carry_of(Some(bytes))?;
    let again = m.save_bytes()?;
    let parts = merge_split(&merge_carry_streams(), input)?;
    let out = merge_drive(&mut m, &parts, None, false)?;
    Ok((again, vec![("merged".into(), out)]))
}

/// `refresh_time_age`: the `refresh_time` grid with each value's age (PLAN
/// 556), part-way through an interval, so the series seen hold their last
/// tick's clock.
fn refresh_age_first() -> (Vec<u8>, DataFrame) {
    let ticks = ticks();
    let half = ticks.height() / 2;
    let mut r = RefreshTime::new(refresh_names(), false)
        .unwrap()
        .with_age(true);
    r.feed(&ticks.slice(0, half), &refresh_cols()).unwrap();
    (
        r.save_bytes().unwrap(),
        ticks.slice(half as i64, ticks.height() - half),
    )
}

fn refresh_age_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut r = RefreshTime::load_bytes_with_age(bytes, refresh_names(), false, false, true)?;
    let again = r.save_bytes()?;
    let fed = r.feed(input, &refresh_cols()).map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

/// `refresh_time_age_held`: `refresh_time_held`'s pair grid and slice with
/// each value's age (PLAN 556): the held points keep their values' clocks,
/// on a zoned temporal clock.
fn refresh_age_held_first() -> (Vec<u8>, DataFrame) {
    let df = ticks_held();
    let keep = held_keep();
    let new = || {
        RefreshTime::new(refresh_names(), true)
            .unwrap()
            .with_age(true)
    };
    let whole = new().feed(&df, &held_cols(&keep)).unwrap();
    let i = whole.column("i").unwrap().i64().unwrap();
    let half = (df.height() / 2) as i64;
    let at = (1..i.len())
        .find(|&r| i.get(r) == i.get(r - 1) && i.get(r).unwrap() > half)
        .expect("a tick completing two pairs past the middle");
    let mut r = new();
    r.feed_limited(&df, &held_cols(&keep), Some(at)).unwrap();
    let bytes = r.save_bytes().unwrap();
    let fed = i.get(at).unwrap() as usize + 1;
    (bytes, df.slice(fed as i64, df.height() - fed))
}

fn refresh_age_held_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let keep = held_keep();
    let mut r = RefreshTime::load_bytes_with_age(bytes, refresh_names(), true, true, true)?;
    let again = r.save_bytes()?;
    let fed = r
        .feed(input, &held_cols(&keep))
        .map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

/// The stages of the `checkpoint` fixture, in order: a `refresh_time`
/// grid, a window run, a bank and a merge of streams (PLAN 541), each its
/// kind's fixture's state, and each continued on that fixture's input. The
/// bank's input is the fixture's own; the others are made from the same
/// generators.
const STAGES: [&str; 4] = ["grid", "windows", "bank", "merge"];

fn checkpoint_first() -> (Vec<u8>, DataFrame) {
    let (grid, _) = refresh_first();
    let (windows, _) = windows_first();
    let (bank, input) = formula_first();
    let (merge, _) = merge_first();
    let stages: Vec<(&str, &[u8])> = STAGES
        .into_iter()
        .zip([&grid[..], &windows, &bank, &merge])
        .collect();
    (checkpoint_bytes(&stages).unwrap(), input)
}

fn checkpoint_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let stages = load_checkpoint(bytes)?;
    let names: Vec<(&str, StateKind)> = stages.iter().map(|s| (s.name.as_str(), s.kind)).collect();
    if names
        != STAGES
            .into_iter()
            .zip([
                StateKind::RefreshTime,
                StateKind::Windows,
                StateKind::Bank,
                StateKind::Merge,
            ])
            .collect::<Vec<_>>()
    {
        return Err(format!("the checkpoint's stages are {names:?}"));
    }
    let ticks = ticks();
    let half = ticks.height() / 2;
    let runs = [
        refresh_run(
            &stages[0].state,
            &ticks.slice(half as i64, ticks.height() - half),
        )?,
        windows_run(
            &stages[1].state,
            &window_input(&frame()).slice(SPLIT as i64, N - SPLIT),
        )?,
        formula_run(&stages[2].state, input)?,
        merge_run(&stages[3].state, &merge_first().1)?,
    ];
    let again: Vec<(&str, &[u8])> = STAGES
        .into_iter()
        .zip(runs.iter().map(|(b, _)| &b[..]))
        .collect();
    let again = checkpoint_bytes(&again)?;
    let frames = STAGES
        .into_iter()
        .zip(runs)
        .flat_map(|(stage, (_, frames))| {
            frames
                .into_iter()
                .map(move |(name, df)| (format!("{stage}/{name}"), df))
        })
        .collect();
    Ok((again, frames))
}

// --- bars ---------------------------------------------------------------------

/// The aggregation `kind` of `column`, written as `name`.
fn bar_agg(kind: AggKind, column: Option<&str>, name: &str) -> AggSpec {
    AggSpec {
        kind,
        column: column.map(str::to_string),
        name: name.into(),
    }
}

/// The three calls of the bars fixtures: `bars`, ungrouped, `"sum"` on a
/// float clock; `bars_by`, grouped, `"imbalance"` of an integer past 2^53 on
/// an integer clock, with a threshold column, a weight, a session and the
/// clock's cuts; `bars_count`, `"count"` on a temporal clock under a
/// monotone close and `max_span`.
fn bars_cfg(name: &str) -> BarsConfig {
    let mut cfg = BarsConfig {
        kind: BarKind::Sum,
        clock: "t".into(),
        threshold: BarThreshold::Value(10.0),
        quantity: Some("q".into()),
        group: None,
        weight: None,
        session: None,
        gap_cap: None,
        max_span: None,
        restart_after_step_back: None,
        on_step_back: None,
        keep_partial: true,
        monotone: false,
        max_state_bytes: 256 * 1024,
        max_total_bytes: 1 << 30,
        aggregates: vec![
            bar_agg(AggKind::First, Some("p"), "open"),
            bar_agg(AggKind::Max, Some("p"), "high"),
            bar_agg(AggKind::Min, Some("x"), "low"),
            bar_agg(AggKind::Last, Some("p"), "close"),
            bar_agg(AggKind::Sum, Some("x"), "sx"),
            bar_agg(AggKind::Sum, Some("n"), "sn"),
            bar_agg(AggKind::Count, Some("p"), "np"),
            bar_agg(AggKind::Len, None, "rows"),
            bar_agg(AggKind::NanMax, Some("x"), "nhi"),
            bar_agg(AggKind::Sum, Some("big"), "sbig"),
        ],
        call: [("clock".to_string(), "t".to_string())]
            .into_iter()
            .collect(),
    };
    match name {
        "bars_by" => {
            cfg.kind = BarKind::Imbalance;
            cfg.quantity = Some("n".into());
            cfg.threshold = BarThreshold::Column("th".into());
            cfg.group = Some("g".into());
            cfg.weight = Some("w".into());
            cfg.session = Some("day".into());
            cfg.gap_cap = Some(6.0);
            cfg.restart_after_step_back = Some(100.0);
            cfg.aggregates = vec![
                bar_agg(AggKind::Last, Some("d"), "last_d"),
                bar_agg(AggKind::Min, Some("b"), "all_b"),
                bar_agg(AggKind::Sum, Some("b"), "n_b"),
                bar_agg(AggKind::Max, Some("u"), "max_u"),
            ];
        }
        "bars_count" => {
            cfg.kind = BarKind::Count;
            cfg.quantity = None;
            cfg.threshold = BarThreshold::Value(3.0);
            cfg.group = Some("day".into());
            cfg.monotone = true;
            cfg.keep_partial = false;
            cfg.max_span = Some(5e9);
            cfg.aggregates = vec![
                bar_agg(AggKind::First, Some("u"), "first_u"),
                bar_agg(AggKind::Sum, Some("u"), "sum_u"),
            ];
        }
        _ => {}
    }
    cfg
}

/// Each fixture's whole input, and the row its first part ends at.
fn bars_input(name: &str) -> (DataFrame, usize) {
    let tiny = 2f64.powi(-60);
    match name {
        "bars" => {
            // The open bar at the cut holds a total of 3 + 2^-60 + 1e-30
            // in three parts, a null first `p`, a NaN in `x` and a sum of
            // `x` in two parts.
            let t: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.5).collect();
            let q = [
                4.0,
                6.0,
                3.0,
                tiny,
                1e-30,
                9.0,
                0.5,
                25.0,
                f64::NAN,
                1.0,
                2.0,
                3.0,
            ];
            let p = [
                Some(1.0),
                Some(2.0),
                None,
                Some(1.5),
                Some(0.5),
                Some(3.0),
                None,
                Some(2.5),
                Some(2.0),
                None,
                Some(1.0),
                Some(4.0),
            ];
            let x = [
                1.0,
                -2.0,
                1e10,
                1e-10,
                f64::NAN,
                0.25,
                3.0,
                -1.0,
                2.0,
                f64::INFINITY,
                0.5,
                1.0,
            ];
            let n: Vec<i32> = (0..12).map(|i| i * 7 - 30).collect();
            // Past 2^1020 by the open bar's second row: a plain double.
            let big = [1.5e307; 12];
            let df = df!("t" => t, "q" => q, "p" => p, "x" => x, "n" => n, "big" => big).unwrap();
            (df, 5)
        }
        "bars_by" => {
            let big = (1i64 << 53) + 1;
            let t: Vec<i64> = vec![0, 1, 2, 3, 3, 4, 12, 13, 14, 15, 16, 17];
            let g = ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a", "b"];
            let n = [big, -5, -big, 7, 3, -4, big, 1, 2, -big, 5, 9];
            let th = [
                1e16, 6.0, 1e16, 6.0, 1e16, 6.0, 1e16, 6.0, 1e16, 6.0, 1e16, 6.0,
            ];
            let w = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
            let day = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2];
            let d: Vec<i64> = (0..12).map(|i| 1_700_000_000_000_000 + i * 1_000).collect();
            let b = [
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(true),
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(true),
                Some(false),
                Some(true),
            ];
            let u: Vec<u64> = (0..12).map(|i| u64::MAX - 100 * i).collect();
            let mut df = df!("t" => t, "g" => g, "n" => n, "th" => th, "w" => w, "day" => day,
                "d" => d, "b" => b, "u" => u)
            .unwrap();
            df.apply("d", |s| {
                s.cast(&DataType::Datetime(TimeUnit::Microseconds, None))
                    .unwrap()
            })
            .unwrap();
            (df, 6)
        }
        _ => {
            let t: Vec<i64> = (0..12)
                .map(|i| 1_700_000_000_000_000_000 + i * 2_000_000_000)
                .collect();
            let day: Vec<i64> = vec![1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3];
            let u: Vec<u64> = (0..12).map(|i| 3 * i + 1).collect();
            let mut df = df!("t" => t, "day" => day, "u" => u).unwrap();
            df.apply("t", |s| {
                s.cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                    .unwrap()
            })
            .unwrap();
            (df, 7)
        }
    }
}

fn bars_first_of(name: &str) -> (Vec<u8>, DataFrame) {
    let (df, cut) = bars_input(name);
    let mut b = Bars::new(bars_cfg(name), df.schema()).unwrap();
    b.feed(&df.head(Some(cut)), None).unwrap();
    (
        b.save_bytes().unwrap(),
        df.slice(cut as i64, df.height() - cut),
    )
}

fn bars_run_of(name: &str, bytes: &[u8], input: &DataFrame) -> Ran {
    let mut b = Bars::load_bytes(bytes, bars_cfg(name), input.schema())?;
    let again = b.save_bytes()?;
    let out = b.feed(input, None).map_err(|e| e.to_string())?;
    let open = b.finish(None).map_err(|e| e.to_string())?;
    Ok((again, vec![("bars".into(), out), ("open".into(), open)]))
}

fn bars_first() -> (Vec<u8>, DataFrame) {
    bars_first_of("bars")
}

fn bars_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bars_run_of("bars", bytes, input)
}

fn bars_by_first() -> (Vec<u8>, DataFrame) {
    bars_first_of("bars_by")
}

fn bars_by_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bars_run_of("bars_by", bytes, input)
}

fn bars_count_first() -> (Vec<u8>, DataFrame) {
    bars_first_of("bars_count")
}

fn bars_count_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bars_run_of("bars_count", bytes, input)
}

fn kinds() -> Vec<Kind> {
    vec![
        Kind {
            name: "bank",
            first: bank_first,
            run: bank_run,
        },
        Kind {
            name: "bank_diagnosed",
            first: diagnosed_first,
            run: diagnosed_run,
        },
        Kind {
            name: "bank_autocorr",
            first: autocorr_first,
            run: autocorr_run,
        },
        Kind {
            name: "bank_reset",
            first: reset_first,
            run: reset_run,
        },
        Kind {
            name: "bank_refit",
            first: refit_first,
            run: refit_run,
        },
        Kind {
            name: "bank_refit_64",
            first: refit_64_first,
            run: refit_run,
        },
        Kind {
            name: "bank_gated",
            first: gated_first,
            run: gated_run,
        },
        Kind {
            name: "bank_bound",
            first: warmup_kept::bound_first,
            run: warmup_kept::bound_run,
        },
        Kind {
            name: "bank_bound_events",
            first: warmup_kept::bound_events_first,
            run: warmup_kept::bound_events_run,
        },
        Kind {
            name: "bank_reset_held",
            first: reset_held_first,
            run: reset_held_run,
        },
        Kind {
            name: "bank_unstable",
            first: unstable_first,
            run: unstable_run,
        },
        Kind {
            name: "bank_notice_pending",
            first: notice_first,
            run: notice_run,
        },
        Kind {
            name: "bank_label_clock",
            first: label_first,
            run: label_run,
        },
        Kind {
            name: "bank_conformal_auto",
            first: auto_first,
            run: auto_run,
        },
        Kind {
            name: "bank_label_window",
            first: label_window_first,
            run: label_window_run,
        },
        Kind {
            name: "bank_drift_kinds",
            first: drift_kinds_first,
            run: drift_kinds_run,
        },
        Kind {
            name: "bank_drift_ranges",
            first: drift_ranges_first,
            run: drift_ranges_run,
        },
        Kind {
            name: "bank_refit_span",
            first: refit_span_first,
            run: refit_span_run,
        },
        Kind {
            name: "bank_bocpd_hazard",
            first: bocpd_hazard_first,
            run: bocpd_hazard_run,
        },
        Kind {
            name: "bank_target_weight",
            first: target_weight_first,
            run: target_weight_run,
        },
        Kind {
            name: "bank_since_2_0",
            first: since_2_0_first,
            run: since_2_0_run,
        },
        Kind {
            name: "bank_garch_default",
            first: garch_default_first,
            run: garch_default_run,
        },
        Kind {
            name: "bank_audit_hll",
            first: audit_hll_first,
            run: audit_hll_run,
        },
        Kind {
            name: "bank_krls",
            first: krls_first,
            run: krls_run,
        },
        Kind {
            name: "bank_bandit_anomaly",
            first: bandit_anomaly_first,
            run: bandit_anomaly_run,
        },
        Kind {
            name: "bank_plan525",
            first: plan525_first,
            run: plan525_run,
        },
        Kind {
            name: "with_windows",
            first: windows_first,
            run: windows_run,
        },
        Kind {
            name: "with_windows_int",
            first: windows_int_first,
            run: windows_int_run,
        },
        Kind {
            name: "with_windows_quantile",
            first: windows_quantile_first,
            run: windows_quantile_run,
        },
        Kind {
            name: "with_windows_quantile_center",
            first: quantile_center::windows_quantile_center_first,
            run: quantile_center::windows_quantile_center_run,
        },
        Kind {
            name: "with_windows_moments",
            first: windows_moments_first,
            run: windows_moments_run,
        },
        Kind {
            name: "with_windows_profile",
            first: windows_profile_first,
            run: windows_profile_run,
        },
        Kind {
            name: "with_windows_profile_units",
            first: windows_profile_units_first,
            run: windows_profile_units_run,
        },
        Kind {
            name: "with_windows_extrema",
            first: windows_extrema_first,
            run: windows_extrema_run,
        },
        Kind {
            name: "with_windows_ties",
            first: windows_ties_first,
            run: windows_ties_run,
        },
        Kind {
            name: "with_windows_cross",
            first: windows_cross_first,
            run: windows_cross_run,
        },
        Kind {
            name: "with_windows_cross_carry",
            first: windows_cross_carry_first,
            run: windows_cross_carry_run,
        },
        Kind {
            name: "with_windows_like_weight",
            first: like_weight::windows_like_weight_first,
            run: like_weight::windows_like_weight_run,
        },
        Kind {
            name: "with_windows_exact_order",
            first: windows_exact_order_first,
            run: windows_exact_order_run,
        },
        Kind {
            name: "with_windows_anchors",
            first: windows_anchors_first,
            run: windows_anchors_run,
        },
        Kind {
            name: "bank_diagnostics_ext",
            first: diagnostics_ext_first,
            run: diagnostics_ext_run,
        },
        Kind {
            name: "bank_hmm_bocpd_ext",
            first: hmm_bocpd_ext_first,
            run: hmm_bocpd_ext_run,
        },
        Kind {
            name: "with_windows_tick",
            first: windows_tick_first,
            run: windows_tick_run,
        },
        Kind {
            name: "with_windows_rows",
            first: windows_rows_first,
            run: windows_rows_run,
        },
        Kind {
            name: "with_windows_row_only",
            first: windows_row_only_first,
            run: windows_row_only_run,
        },
        Kind {
            name: "with_windows_invert",
            first: windows_invert_first,
            run: windows_invert_run,
        },
        Kind {
            name: "with_windows_stl",
            first: windows_stl_first,
            run: windows_stl_run,
        },
        Kind {
            name: "refresh_time",
            first: refresh_first,
            run: refresh_run,
        },
        Kind {
            name: "refresh_time_int",
            first: refresh_int_first,
            run: refresh_run,
        },
        Kind {
            name: "refresh_time_held",
            first: refresh_held_first,
            run: refresh_held_run,
        },
        Kind {
            name: "bank_formula",
            first: formula_first,
            run: formula_run,
        },
        Kind {
            name: "merge",
            first: merge_first,
            run: merge_run,
        },
        Kind {
            name: "merge_by",
            first: merge_by_first,
            run: merge_by_run,
        },
        Kind {
            name: "checkpoint",
            first: checkpoint_first,
            run: checkpoint_run,
        },
        Kind {
            name: "merge_carry",
            first: merge_carry_first,
            run: merge_carry_run,
        },
        Kind {
            name: "refresh_time_age",
            first: refresh_age_first,
            run: refresh_age_run,
        },
        Kind {
            name: "refresh_time_age_held",
            first: refresh_age_held_first,
            run: refresh_age_held_run,
        },
        Kind {
            name: "bars",
            first: bars_first,
            run: bars_run,
        },
        Kind {
            name: "bars_by",
            first: bars_by_first,
            run: bars_by_run,
        },
        Kind {
            name: "bars_count",
            first: bars_count_first,
            run: bars_count_run,
        },
        Kind {
            name: "bank_smoothed",
            first: smoothed_first,
            run: smoothed_run,
        },
        Kind {
            name: "bank_smoothed_embargo",
            first: smoothed_embargo_first,
            run: smoothed_embargo_run,
        },
        Kind {
            name: "bank_kalman_nonlinear",
            first: kalman_nonlinear_first,
            run: kalman_nonlinear_run,
        },
        Kind {
            name: "bank_kalman_extras",
            first: kalman_extras_first,
            run: kalman_extras_run,
        },
        Kind {
            name: "bank_dependence",
            first: dependence_first,
            run: dependence_run,
        },
        Kind {
            name: "bank_hoeffding_tree",
            first: hoeffding_tree_first,
            run: hoeffding_tree_run,
        },
        Kind {
            name: "bank_hoeffding_tree_leaves",
            first: tree_leaves::first,
            run: tree_leaves::run,
        },
        Kind {
            name: "bank_robust_se_types",
            first: robust_se_types_first,
            run: robust_se_types_run,
        },
        Kind {
            name: "bank_robust_se_warming",
            first: robust_cover::first,
            run: robust_cover::run,
        },
        Kind {
            name: "bank_constrained",
            first: constrained_first,
            run: constrained_run,
        },
        Kind {
            name: "bank_ewridge_bounded",
            first: ewridge_bounded_first,
            run: ewridge_bounded_run,
        },
        Kind {
            name: "bank_parent_prior",
            first: parent_prior_first,
            run: parent_prior_run,
        },
        Kind {
            name: "bank_held_prior",
            first: held_prior::first,
            run: held_prior::run,
        },
        Kind {
            name: "bank_stale_prior",
            first: held_prior::stale_first,
            run: held_prior::stale_run,
        },
        Kind {
            name: "bank_conformal_scores",
            first: conformal_scores_first,
            run: conformal_scores_run,
        },
        Kind {
            name: "bank_regression_variants",
            first: regression_variants_first,
            run: regression_variants_run,
        },
        Kind {
            name: "bank_step_back_skip",
            first: step_back_fixtures::bank_step_back_skip_first,
            run: step_back_fixtures::bank_step_back_skip_run,
        },
        Kind {
            name: "with_windows_step_back_skip",
            first: step_back_fixtures::windows_step_back_skip_first,
            run: step_back_fixtures::windows_step_back_skip_run,
        },
        Kind {
            name: "merge_step_back_skip",
            first: step_back_fixtures::merge_step_back_skip_first,
            run: step_back_fixtures::merge_step_back_skip_run,
        },
        Kind {
            name: "merge_monotone",
            first: step_back_fixtures::merge_monotone_first,
            run: step_back_fixtures::merge_monotone_run,
        },
        Kind {
            name: "refresh_time_step_back_skip",
            first: step_back_fixtures::refresh_time_step_back_skip_first,
            run: step_back_fixtures::refresh_time_step_back_skip_run,
        },
        Kind {
            name: "bars_step_back_skip",
            first: step_back_fixtures::bars_step_back_skip_first,
            run: step_back_fixtures::bars_step_back_skip_run,
        },
    ]
    .into_iter()
    .chain(extra::kinds())
    .collect()
}

fn hoeffding_tree_frame() -> DataFrame {
    let mut r = lcg(503);
    let n = 220usize;
    let (mut g, mut x0, mut x1, mut y, mut w, mut lab) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for i in 0..n {
        g.push((i % 2) as i64);
        let a = r() * 2.0;
        let b = r() * 2.0;
        x0.push((i % 29 != 7).then_some(a));
        x1.push((i % 31 != 11).then_some(b));
        let sig = 1.8 * a - 0.9 * b + 0.1 * r();
        y.push((i % 19 != 5).then_some(sig));
        w.push(if i % 13 == 4 { 0.0 } else { 1.0 + 0.5 * r() });
        lab.push((i % 17 != 3).then_some(if sig < -0.5 {
            "a"
        } else if sig < 0.5 {
            "b"
        } else {
            "c"
        }));
    }
    df!("g" => g, "x0" => x0, "x1" => x1, "y" => y, "w" => w, "lab" => lab).unwrap()
}

fn hoeffding_tree_specs() -> Vec<Spec> {
    [
        r#"{"name": "clf", "model": {"type": "hoeffding_tree_classifier", "classes": ["a", "b", "c"], "grace_period": 15.0, "delta": 0.01}, "targets": ["lab"], "features": ["x0", "x1"], "group": "g", "weight": "w"}"#,
        r#"{"name": "reg", "model": {"type": "hoeffding_tree_regressor", "grace_period": 15.0, "delta": 0.01, "max_slots": 16}, "targets": ["y"], "features": ["x0", "x1"], "group": "g", "weight": "w"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The specs of `bank_conformal_scores` (schema 72, before any release):
/// multi-level asymmetric conformal with `conformal_rate = "auto"` and
/// `embargo`, paired with `emit_metrics` (`ic`, `mae`, `pinball`, `coverage`,
/// `width`, `winkler`) and `metric_quantiles`; a binary logistic `ftrl` with
/// `log_loss`; and standalone `emit_conformal_p` under both a row window and a
/// clock-span window with `max_state_bytes`.
fn conformal_scores_specs() -> Vec<Spec> {
    [
        r#"{"name": "multi_asym", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 30.0, "weight": "w", "embargo": 2.0, "conformal": [0.8, 0.9], "conformal_symmetric": false, "conformal_rate": "auto", "emit_metrics": ["ic", "mae", "pinball", "coverage", "width", "winkler"], "metric_quantiles": [0.1, 0.9], "emit_sigma": true}"#,
        r#"{"name": "binary_ll", "model": {"type": "ftrl", "loss": "logistic"}, "targets": ["b"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 30.0, "emit_metrics": ["r2", "hit_rate", "log_loss"]}"#,
        r#"{"name": "p_rows", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 30.0, "weight": "w", "emit_conformal_p": true, "conformal_p_window_rows": 20, "max_state_bytes": 131072}"#,
        r#"{"name": "p_clock", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 30.0, "embargo": 2.0, "emit_conformal_p": true, "conformal_p_window_size": 15.0, "max_state_bytes": 131072}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The spec of `bank_robust_se_types`: both members, `hc0` (2.0.0's
/// out-of-sample meat) and `hc2` (each residual over the row's error
/// inflation), with HAC lags and a top-level `max_state_bytes` budget
/// (schema 72, PLAN 512; review 584, M10-4, M10-5).
fn robust_se_types_specs() -> Vec<Spec> {
    [
        r#"{"name": "robust_se_hc", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "max_error_inflation": "inf", "coef_every": 0.0, "emit_robust_se": true, "robust_se_types": ["hc0", "hc2"], "robust_se_lags": 2, "max_state_bytes": 131072}"#,
        r#"{"name": "robust_se_quantile", "model": {"type": "quantile", "quantile": 0.4}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 10.0, "gap_cap": 50.0, "session": "s", "session_gap": 1.0, "coef_every": 0.0, "emit_robust_se": true, "robust_se_types": ["hc0", "cluster"]}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn hoeffding_tree_first() -> (Vec<u8>, DataFrame) {
    let df = hoeffding_tree_frame();
    let split = 180usize;
    let mut bank = kept_bank(hoeffding_tree_specs()).unwrap();
    bank.fit_predict(&df.slice(0, split)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(split as i64, df.height() - split),
    )
}

fn hoeffding_tree_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&hoeffding_tree_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

fn robust_se_types_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(robust_se_types_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

/// [`frame`] with a binary target `b` (`1.0` where `y > 0`, else `0.0`).
fn conformal_scores_frame() -> DataFrame {
    let mut df = frame();
    let b: Vec<Option<f64>> = df
        .column("y")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| v.map(|y| if y > 0.0 { 1.0 } else { 0.0 }))
        .collect();
    df.with_column(Column::new("b".into(), b)).unwrap();
    df
}

fn conformal_scores_first() -> (Vec<u8>, DataFrame) {
    let df = conformal_scores_frame();
    let mut bank = kept_bank(conformal_scores_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn robust_se_types_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&robust_se_types_specs(), bytes, input)
}

/// The `bank_robust_se_types` fixture freezes `robust_se_types`,
/// `max_state_bytes`, the `hc2` meat (`variants`), the cluster member's sums
/// and a quantile fit's density (`more`), and `LastRow`'s `se_coef_hc2` and
/// `se_coef_cluster` fields (hard rule 5: new forms held non-empty).
#[test]
fn the_robust_se_types_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_robust_se_types")
        .expect("the robust_se_types fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".robust_se_types.") && v.as_str() == Some("hc2")),
        "robust_se_types is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".max_state_bytes") && v.as_u64() == Some(131072)),
        "max_state_bytes is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".variants.") && v.as_f64().is_some_and(|x| x != 0.0)),
        "Sandwich variants are empty in the file"
    );
    // The cluster member's sums and a quantile fit's density (review 584,
    // M10-3).
    for part in [
        ".cluster.closed.",
        ".cluster.open.",
        ".density.kde",
        ".density.pos.",
    ] {
        assert!(
            all.iter()
                .any(|(p, v)| p.contains(part) && v.as_f64().is_some_and(|x| x != 0.0)),
            "{part} is empty in the file"
        );
    }
    for col in [
        ".last_row.se_coef_hc0.",
        ".last_row.se_coef_hc2.",
        ".last_row.se_coef_cluster.",
    ] {
        assert!(
            all.iter()
                .any(|(p, v)| p.contains(col) && v.as_f64().is_some_and(f64::is_finite)),
            "{col} is empty in the file"
        );
    }
}

/// The specs of `bank_constrained`: linear equality constraints `R beta = r` on
/// both `ewridge` and `rls` with `emit_se_coef` and `emit_error_inflation`
/// (schema 72, PLAN 516).
fn constrained_specs() -> Vec<Spec> {
    [
        r#"{"name": "ew_con", "model": {"type": "ewridge", "constraints": {"matrix": [[1.0, 1.0]], "rhs": [1.0]}, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "coef_every": 0.0, "emit_se_coef": true, "emit_error_inflation": true}"#,
        r#"{"name": "rls_con", "model": {"type": "rls", "delta": 0.5, "constraints": {"matrix": [[1.0, 1.0]], "rhs": [1.0]}}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "coef_every": 0.0, "emit_se_coef": true, "emit_error_inflation": true}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn constrained_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(constrained_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn constrained_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&constrained_specs(), bytes, input)
}

/// The specs of `bank_ewridge_bounded`: slope box bounds and fixed sum on
/// `ewridge` (unstandardized and standardized, with `coef_every = 0`).
fn ewridge_bounded_specs() -> Vec<Spec> {
    [
        r#"{"name": "ew_simplex", "model": {"type": "ewridge", "coef_min": 0.0, "coef_sum": 1.0, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "coef_every": 0.0}"#,
        r#"{"name": "ew_box_std", "model": {"type": "ewridge", "standardize": true, "coef_min": -0.5, "coef_max": [0.8, 0.6], "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "coef_every": 0.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn ewridge_bounded_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(ewridge_bounded_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn ewridge_bounded_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&ewridge_bounded_specs(), bytes, input)
}

/// The `bank_ewridge_bounded` fixture freezes `coef_min`, `coef_max`,
/// `coef_sum`, and the model's `constraint` form non-empty.
#[test]
fn the_ewridge_bounded_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_ewridge_bounded")
        .expect("the bank_ewridge_bounded fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".constraint.sum") && v.as_f64() == Some(1.0)),
        "constraint.sum is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".constraint.hi.") && v.as_f64() == Some(0.6)),
        "constraint.hi is not in the file"
    );
}

/// The specs of `bank_parent_prior`: hierarchical parent prior via `prior_from`
/// (with `prior_include_intercept = true` and `false`) and dynamic `coef_prior`
/// column mode on `ewridge`.
fn parent_prior_specs() -> Vec<Spec> {
    [
        r#"{"name": "parent", "model": {"type": "ewridge", "ridge": 0.05, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "coef_every": 0.0}"#,
        r#"{"name": "child_all", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 5.0, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "group": "g", "coef_every": 0.0, "emit_se_coef": true}"#,
        r#"{"name": "child_slopes", "model": {"type": "ewridge", "ridge": 0.05, "standardize": true, "prior_from": "parent", "prior_weight": 4.0, "prior_include_intercept": false, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "group": "g", "coef_every": 0.0}"#,
        r#"{"name": "child_col", "model": {"type": "ewridge", "ridge": 0.05, "coef_prior": "p_col", "prior_weight": 3.0, "solve_every": 0.0, "max_rows_between_solves": 1}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "group": "g", "coef_every": 0.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn parent_prior_frame() -> DataFrame {
    let mut df = frame();
    let n = df.height();
    let lists: Vec<Series> = (0..n)
        .map(|i| {
            let drift = 0.005 * i as f64;
            Series::new("".into(), &[0.1 + drift, 1.8 - drift, -0.9 + 0.5 * drift])
        })
        .collect();
    let p_col = Series::new("p_col".into(), lists).into_column();
    df.with_column(p_col).unwrap();
    df
}

fn parent_prior_first() -> (Vec<u8>, DataFrame) {
    let df = parent_prior_frame();
    let mut bank = kept_bank(parent_prior_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn parent_prior_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&parent_prior_specs(), bytes, input)
}

/// The `bank_parent_prior` fixture freezes `prior_from`, `prior_weight`,
/// `prior_include_intercept = false`, column-mode `coef_prior`, and each
/// child's `dynamic_prior` non-empty.
#[test]
fn the_parent_prior_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_parent_prior")
        .expect("the bank_parent_prior fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".model.prior_from") && v.as_str() == Some("parent")),
        "model.prior_from is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".model.prior_weight") && v.as_f64() == Some(5.0)),
        "model.prior_weight is not in the file"
    );
    assert!(
        all.iter().any(|(p, v)| {
            p.ends_with(".model.prior_include_intercept") && v.as_bool() == Some(false)
        }),
        "model.prior_include_intercept=false is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".model.coef_prior") && v.as_str() == Some("p_col")),
        "model.coef_prior column is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".dynamic_prior.") && v.as_f64().is_some_and(f64::is_finite)),
        "dynamic_prior is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".fit_age") && v.as_str().is_some()),
        "fit_age is not in the file"
    );
    assert!(
        all.iter().any(|(p, v)| {
            p.contains(".prior_clock.solved_w.") && v.as_f64().is_some_and(|w| w > 0.0)
        }),
        "prior_clock.solved_w is not in the file"
    );
    assert!(
        all.iter().any(|(p, _)| p.contains(".prior_clock.newest.")),
        "prior_clock.newest is not in the file"
    );
}

/// The `bank_constrained` fixture freezes `constraints` on both `ewridge` and
/// `rls` specs and model states (hard rule 5: new forms held non-empty).
#[test]
fn the_constrained_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_constrained")
        .expect("the constrained fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".constraints.matrix.") && v.as_f64() == Some(1.0)),
        "constraints.matrix is not in the file"
    );
    assert!(
        all.iter()
            .any(|(p, v)| p.contains(".constraints.rhs.") && v.as_f64() == Some(1.0)),
        "constraints.rhs is not in the file"
    );
}

fn conformal_scores_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&conformal_scores_specs(), bytes, input)
}

/// The `bank_conformal_scores` fixture freezes every state form added for
/// streaming loss/interval scores, multi-level asymmetric conformal intervals,
/// and standalone conformal p-value rings (hard rule 5: non-empty forms).
#[test]
fn the_conformal_scores_fixture_freezes_its_forms() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_conformal_scores")
        .expect("the bank_conformal_scores fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for (form, holds) in [
        (
            "multi-level asymmetric conformal trackers",
            (|p: &str, v: &rmpv::Value| {
                p.contains(".conformal_multi.")
                    && p.contains(".Asymmetric.")
                    && p.ends_with(".m_lo")
                    && v.as_f64().is_some_and(f64::is_finite)
            }) as fn(&str, &rmpv::Value) -> bool,
        ),
        ("streaming point scores (mae/pinball)", |p, v| {
            p.contains(".scores.") && p.ends_with(".mae") && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("streaming pinball scores", |p, v| {
            p.contains(".scores.") && p.contains(".pinball.") && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("streaming log_loss", |p, v| {
            p.contains(".scores.")
                && p.ends_with(".log_loss")
                && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("streaming interval scores (width/winkler)", |p, v| {
            p.contains(".interval_scores.")
                && p.contains(".winkler.")
                && v.as_f64().is_some_and(|x| x > 0.0)
        }),
        ("row-window conformal p-value ring", |p, v| {
            p.contains(".conformal_p.") && p.ends_with(".window.Rows") && v.as_u64() == Some(20)
        }),
        ("clock-window conformal p-value ring", |p, v| {
            p.contains(".conformal_p.")
                && p.contains(".entries.")
                && p.ends_with(".score")
                && v.as_f64().is_some_and(|x| x >= 0.0)
        }),
        ("top-level max_state_bytes", |p, v| {
            p.ends_with(".max_state_bytes") && v.as_u64() == Some(131_072)
        }),
    ] {
        assert!(all.iter().any(|(p, v)| holds(p, v)), "no leaf holds {form}");
    }
}

fn hmm_bocpd_ext_specs() -> Vec<Spec> {
    [
        r#"{"name": "hmm_smooth", "model": {"type": "hmm", "n_components": 2, "covariance_type": "spherical", "precision_prior": 0.1, "warm_rows": 10, "smooth_lag": 4}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 20.0, "weight": "w"}"#,
        r#"{"name": "hmm_priors", "model": {"type": "hmm", "n_components": 2, "covariance_type": "diag", "precision_prior": 0.1, "means": [0.0, 0.0, 2.0, 2.0], "covs": [0.5, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 1.0], "means_weight": 2.0, "covariance_prior": [0.25], "covariance_weight": 3.0, "params": "mc"}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "half_life": 20.0}"#,
        r#"{"name": "bocpd_nb_kv", "model": {"type": "bocpd", "hazard_kind": "neg_binomial", "hazard_k": 3, "hazard_p": 0.1, "obs_var": [0.5, 1.0], "mean_prior": [0.0, 0.0], "covariance_prior": [1.0, 2.0], "max_state_bytes": 131072}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 50.0, "min_weight": 0.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn hmm_bocpd_ext_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(hmm_bocpd_ext_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn hmm_bocpd_ext_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&hmm_bocpd_ext_specs(), bytes, input)
}

/// The spec of `bank_smoothed`: `kalman`'s fixed-lag smoother with its
/// standard errors (schema 72, before any release), two targets, a weight
/// column whose zeros take no slot, and a `min_weight` that withholds `y`
/// past the split and lets `mid` stand, so the file holds each
/// covariance's ring, the clock labels, the held marks and the last row's
/// smoothed fields.
fn smoothed_specs() -> Vec<Spec> {
    [
        r#"{"name": "smoothed", "model": {"type": "kalman", "coef_half_life": 40.0, "smooth_lag": 6, "emit_smoothed_se": true}, "targets": ["y", "mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w", "min_weight": [80.0, 1.0]}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn smoothed_gain(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoother.rings.") && p.contains(".g.") && v.as_f64().is_some_and(|f| f != 0.0)
}

fn smoothed_label(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoother.rings.") && p.ends_with(".label.F64") && v.as_f64().is_some()
}

fn smoothed_held(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoother.rings.") && p.contains(".held.") && v.as_u64() == Some(1)
}

fn smoothed_last(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoothed_coef.") && v.as_f64().is_some_and(f64::is_finite)
}

/// The state `bank_smoothed` saves holds each of the smoother's forms
/// before any file is written: what its frozen file will freeze.
#[test]
fn the_smoothed_bank_holds_each_form_when_saved() {
    let (bytes, _) = smoothed_first();
    let v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for (form, holds) in [
        ("a gain", smoothed_gain as fn(&str, &rmpv::Value) -> bool),
        ("a clock label", smoothed_label),
        ("a held row", smoothed_held),
        ("the last row's fields", smoothed_last),
    ] {
        assert!(all.iter().any(|(p, v)| holds(p, v)), "no leaf holds {form}");
    }
}

fn smoothed_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(smoothed_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn smoothed_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&smoothed_specs()))?;
    let again = bank.save_bytes()?;
    let tail_before = bank.smoothed_tail(0, None)?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((
        again,
        vec![
            ("smoothed_tail".into(), tail_before),
            ("fit_predict".into(), out),
        ],
    ))
}

/// Uneven-clock frame for `bank_smoothed_embargo`: bursts of 0.5-unit steps
/// followed by 3.5-unit jumps (including at `SPLIT - 1`) so the saved state's
/// `LastRow` freezes multi-element `smoothed_coef_list`, `smoothed_se_list`,
/// `smoothed_state_list`, and `smoothed_for_list`, while `pending` still holds
/// unreleased rows across the save boundary.
fn smoothed_embargo_frame() -> DataFrame {
    let mut r = lcg(2759);
    let mut t_acc = 0.0;
    let mut t = Vec::with_capacity(N);
    let mut x0 = Vec::with_capacity(N);
    let mut x1 = Vec::with_capacity(N);
    let mut y = Vec::with_capacity(N);
    let mut mid = Vec::with_capacity(N);
    let mut w = Vec::with_capacity(N);
    for i in 0..N {
        let step = if i == SPLIT - 1 {
            3.5
        } else {
            [0.5, 0.5, 0.5, 3.25, 0.5, 0.5, 3.5][i % 7]
        };
        t_acc += step;
        let a = r() * 2.0 - 1.0;
        let b = r() * 2.0 - 1.0;
        let regime = if (i / 14) % 2 == 0 { -1.2 } else { 1.2 };
        let fa = regime + 0.4 * a;
        let fb = regime + 0.4 * b;
        t.push(t_acc);
        x0.push(fa);
        x1.push(fb);
        y.push(if i % 11 == 3 {
            None
        } else {
            Some(1.0 + 1.4 * fa - 0.8 * fb + 0.15 * (r() - 0.5))
        });
        mid.push(Some(2.0 + 0.5 * (fa * fa + fb * fb) + 0.2 * r()));
        w.push(if i % 13 == 5 && i != SPLIT - 1 {
            0.0
        } else {
            0.8 + 0.4 * r()
        });
    }
    df!("t" => t, "x0" => x0, "x1" => x1, "y" => y, "mid" => mid, "w" => w).unwrap()
}

/// The specs of `bank_smoothed_embargo`: multi-target `kalman` with `embargo`,
/// `emit_smoothed_se`, and per-target `min_weight`, nonlinear EKF `kalman` with
/// `embargo` and `emit_smoothed_se`, and spherical `hmm` with `embargo` and
/// `smooth_lag`.
fn smoothed_embargo_specs() -> Vec<Spec> {
    [
        r#"{"name": "kalman_emb", "model": {"type": "kalman", "coef_half_life": 40.0, "smooth_lag": 4, "emit_smoothed_se": true}, "targets": ["y", "mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 15.0, "embargo": 3.0, "half_life": 50.0, "weight": "w", "min_weight": [30.0, 1.0]}"#,
        r#"{"name": "kalman_ekf_emb", "model": {"type": "kalman", "family": "poisson", "filter": "ekf", "q": [0.0001, 0.0001, 0.0001], "smooth_lag": 3, "emit_smoothed_se": true}, "targets": ["mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 15.0, "embargo": 3.0, "half_life": 50.0, "weight": "w", "min_weight": 2.0}"#,
        r#"{"name": "hmm_emb", "model": {"type": "hmm", "n_components": 2, "covariance_type": "spherical", "precision_prior": 0.1, "warm_rows": 10, "smooth_lag": 3}, "features": ["x0", "x1"], "clock": "t", "gap_cap": 15.0, "embargo": 3.0, "half_life": 20.0, "weight": "w"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn smoothed_coef_list_last(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoothed_coef_list.") && v.as_f64().is_some_and(f64::is_finite)
}

fn smoothed_se_list_last(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoothed_se_list.") && v.as_f64().is_some_and(f64::is_finite)
}

fn smoothed_state_list_last(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoothed_state_list.") && v.as_f64().is_some_and(f64::is_finite)
}

fn smoothed_for_list_last(p: &str, v: &rmpv::Value) -> bool {
    p.contains(".smoothed_for_list.") && p.ends_with(".F64") && v.as_f64().is_some()
}

#[test]
fn the_smoothed_embargo_bank_holds_each_form_when_saved() {
    let (bytes, _) = smoothed_embargo_first();
    let v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for (form, holds) in [
        (
            "smoothed_coef_list in LastRow",
            smoothed_coef_list_last as fn(&str, &rmpv::Value) -> bool,
        ),
        ("smoothed_se_list in LastRow", smoothed_se_list_last),
        ("smoothed_state_list in LastRow", smoothed_state_list_last),
        ("smoothed_for_list in LastRow", smoothed_for_list_last),
    ] {
        assert!(all.iter().any(|(p, v)| holds(p, v)), "no leaf holds {form}");
    }
}

fn smoothed_embargo_first() -> (Vec<u8>, DataFrame) {
    let df = smoothed_embargo_frame();
    let mut bank = kept_bank(smoothed_embargo_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn smoothed_embargo_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&smoothed_embargo_specs()))?;
    let again = bank.save_bytes()?;
    let tail_before = bank.smoothed_tail(0, None)?;
    let (_, last_k) = bank.last_row(0, None)?;
    let (_, last_h) = bank.last_row(2, None)?;
    let last_frame =
        DataFrame::new(last_k.len(), vec![last_k, last_h]).map_err(|e| e.to_string())?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((
        again,
        vec![
            ("smoothed_tail".into(), tail_before),
            ("last_row".into(), last_frame),
            ("fit_predict".into(), out),
        ],
    ))
}

/// The specs of `bank_kalman_nonlinear`: EKF Poisson, UKF scalar_index Gamma
/// inverse, and UKF merwe Gaussian log (plugin noise), all on the strictly
/// positive `mid` column of `frame()`.
fn kalman_nonlinear_specs() -> Vec<Spec> {
    [
        r#"{"name": "ekf_pois", "model": {"type": "kalman", "family": "poisson", "filter": "ekf", "q": [0.0001, 0.0001, 0.0001]}, "targets": ["mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w", "min_weight": 2.0}"#,
        r#"{"name": "ukf_gamma", "model": {"type": "kalman", "family": "gamma", "link": "inverse", "dispersion": 0.5, "filter": "ukf", "ukf_rule": "scalar_index", "p0": 0.05, "q": [0.0001, 0.0001, 0.0001]}, "targets": ["mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w", "min_weight": 2.0}"#,
        r#"{"name": "ukf_merwe", "model": {"type": "kalman", "family": "gaussian", "link": "log", "obs_var": 1.0, "filter": "ukf", "ukf_rule": "merwe", "ukf_alpha": 0.8, "ukf_noise": "plugin", "q": [0.0001, 0.0001, 0.0001]}, "targets": ["mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w", "min_weight": 2.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn kalman_nonlinear_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(kalman_nonlinear_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn kalman_nonlinear_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&kalman_nonlinear_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

/// The specs of `bank_regression_variants`: all regression variants in one
/// schema-72 bank (`ewridge` evidence with `pred_std`, `lasso` `positive`,
/// `huber` redescending Tukey norm, averaged `pa`, and `sgd` with `l1`,
/// `optimal`, `average` and `invariant`).
fn regression_variants_specs() -> Vec<Spec> {
    [
        r#"{"name": "ev", "model": {"type": "ewridge", "evidence": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w"}"#,
        r#"{"name": "lpos", "model": {"type": "lasso", "penalties": [0.2, 0.05], "positive": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w"}"#,
        r#"{"name": "tukey", "model": {"type": "huber", "norm": "tukey", "huber_refit_rows": 30}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w"}"#,
        r#"{"name": "pa_avg", "model": {"type": "pa", "mode": "pa1", "average": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w"}"#,
        r#"{"name": "sgd_var", "model": {"type": "sgd", "schedule": "optimal", "l1": 0.01, "l2": 0.05, "average": true, "invariant": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn regression_variants_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(regression_variants_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn regression_variants_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&regression_variants_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

/// The specs of `bank_kalman_extras`: linear `kalman` with `coef_prior`,
/// `emit_loglik` and `emit_mahal`; EKF Poisson with `coef_prior`; and UKF
/// Gamma inverse with `coef_prior`.
fn kalman_extras_specs() -> Vec<Spec> {
    [
        r#"{"name": "lin_extras", "model": {"type": "kalman", "coef_half_life": 40.0, "obs_var": 0.25, "standardize": false, "coef_prior": [[0.5, 1.0, -0.5]], "emit_loglik": true, "emit_mahal": true}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w", "min_weight": 2.0}"#,
        r#"{"name": "ekf_prior", "model": {"type": "kalman", "family": "poisson", "filter": "ekf", "q": [0.0001, 0.0001, 0.0001], "coef_prior": [[0.3, 0.2, -0.1]]}, "targets": ["mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w", "min_weight": 2.0}"#,
        r#"{"name": "ukf_prior", "model": {"type": "kalman", "family": "gamma", "link": "inverse", "dispersion": 0.5, "filter": "ukf", "ukf_rule": "scalar_index", "p0": 0.05, "q": [0.0001, 0.0001, 0.0001], "coef_prior": [[1.5, 0.1, -0.1]]}, "targets": ["mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w", "min_weight": 2.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn kalman_extras_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(kalman_extras_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn kalman_extras_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&kalman_extras_specs()))?;
    let again = bank.save_bytes()?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    Ok((again, vec![("fit_predict".into(), out)]))
}

/// The specs of `bank_dependence`: decayed MI, row-windowed MI + Miller-Madow
/// + all three rank measures, and a clock window with nanosecond/numeric clock.
fn dependence_specs() -> Vec<Spec> {
    [
        r#"{"name": "dep_decay", "model": {"type": "dependence", "measures": ["mi"], "bins": 6, "bin_warm_rows": 15}, "targets": ["y", "mid"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0, "weight": "w"}"#,
        r#"{"name": "dep_rows", "model": {"type": "dependence", "measures": ["mi", "mi_mm", "spearman", "kendall", "xi"], "bins": 6, "bin_warm_rows": 12, "window_rows": 25, "rank_every_rows": 3}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0}"#,
        r#"{"name": "dep_clock", "model": {"type": "dependence", "measures": ["mi", "spearman", "kendall", "xi"], "bins": 6, "bin_warm_rows": 12, "window_size": 15.0, "closed": "both", "rank_every": 4.0}, "targets": ["y"], "features": ["x0"], "clock": "t", "gap_cap": 10.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

fn dependence_first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(dependence_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

fn dependence_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut bank = Bank::load_bytes(bytes, Some(&dependence_specs()))?;
    let again = bank.save_bytes()?;
    let table_before = bank.dependence(1, None)?;
    let cols = bank.fit_predict(input).map_err(|e| e.to_string())?;
    let out = DataFrame::new(input.height(), cols).map_err(|e| e.to_string())?;
    let table_after = bank.dependence(1, None)?;
    Ok((
        again,
        vec![
            ("dependence_before".into(), table_before),
            ("fit_predict".into(), out),
            ("dependence_after".into(), table_after),
        ],
    ))
}

fn kind_of(f: &Fixture) -> Kind {
    kinds()
        .into_iter()
        .find(|k| k.name == f.name)
        .unwrap_or_else(|| panic!("{}: no such kind; regenerate with `{REGENERATE}`", f.name))
}

// --- comparison -------------------------------------------------------------

/// Every column of `got` against `want`: the nulls in the same rows, the
/// numbers within `tol` of each other relative to `1 + |want|` (the same
/// bits at 0; a NaN on both sides agrees), and every other value equal.
fn same(what: &str, got: &DataFrame, want: &DataFrame, tol: f64) {
    same_within(what, got, want, tol, &[]);
}

/// A [`CONTINUES_WITHIN`] entry: the column, the prefixes of the struct
/// fields that move (none: the whole column), and the bound.
type Within = (&'static str, &'static [&'static str], f64);

/// A withheld reason renamed since a set was frozen, by its old name and its
/// new one (PLAN 589). The code a state's last row keeps is a name's
/// position, which a rename leaves where it was, so a frozen output's old
/// name reads as the new one.
const RENAMED_REASONS: &[(&str, &str)] = &[("input_negative", "feature_negative")];

fn current_reason(name: &str) -> &str {
    RENAMED_REASONS
        .iter()
        .find(|(old, _)| *old == name)
        .map_or(name, |&(_, new)| new)
}

fn same_series(what: &str, got: &Series, want: &Series, tol: f64) {
    // `withheld_reason`'s names only ever grow at the end -- the code a
    // state's last row keeps is a name's position, so a new reason takes
    // the next one (`WITHHELD_REASONS`; `ill_conditioned`, task 278 (d4)).
    // So a frozen output's enum is a prefix of today's, and its values are
    // compared by name.
    if let (DataType::Enum(g, _), DataType::Enum(w, _)) = (got.dtype(), want.dtype()) {
        let gc: Vec<&str> = g.categories().values_iter().collect();
        let wc: Vec<&str> = w.categories().values_iter().map(current_reason).collect();
        assert!(
            wc.len() <= gc.len() && gc[..wc.len()] == wc[..],
            "{what}: the frozen names {wc:?} are not the start of {gc:?}"
        );
        let (gs, ws) = (
            got.cast(&DataType::String).unwrap(),
            want.cast(&DataType::String).unwrap(),
        );
        let names = |s: &Series| -> Vec<Option<String>> {
            s.str()
                .unwrap()
                .iter()
                .map(|v| v.map(|v| current_reason(v).to_owned()))
                .collect()
        };
        assert!(names(&gs) == names(&ws), "{what}: {gs:?} against {ws:?}");
        return;
    }
    // A reason column is a `Categorical` from this release on (review 584,
    // X1-5): a frozen output's `Enum`, or `Categorical`, is compared with it
    // by name, as above.
    if matches!(got.dtype(), DataType::Categorical(..))
        && matches!(want.dtype(), DataType::Enum(..) | DataType::Categorical(..))
    {
        let names = |s: &Series| -> Vec<Option<String>> {
            s.cast(&DataType::String)
                .unwrap()
                .str()
                .unwrap()
                .iter()
                .map(|v| v.map(|v| current_reason(v).to_owned()))
                .collect()
        };
        assert!(
            names(got) == names(want),
            "{what}: {got:?} against {want:?}"
        );
        return;
    }
    // A struct by its fields' names, each field then by its own dtype, so
    // that an enum inside one is read by the rule above.
    if let (DataType::Struct(gf), DataType::Struct(wf)) = (got.dtype(), want.dtype()) {
        // A kept output has no `known_clock` (task 672).
        let new = |f: &PlSmallStr| f == "known_clock" && !wf.iter().any(|w| w.name() == f);
        let names = |f: &[Field]| -> Vec<PlSmallStr> {
            f.iter()
                .map(|f| f.name().clone())
                .filter(|n| !new(n))
                .collect()
        };
        assert_eq!(names(gf), names(wf), "{what}: fields");
        assert_eq!(got.len(), want.len(), "{what}: length");
        let (g, w) = (got.struct_().unwrap(), want.struct_().unwrap());
        let kept = g.fields_as_series().into_iter().filter(|f| !new(f.name()));
        for (gf, wf) in kept.zip(w.fields_as_series()) {
            same_series(&format!("{what}.{}", wf.name()), &gf, &wf, tol);
        }
        return;
    }
    assert_eq!(got.dtype(), want.dtype(), "{what}: dtype");
    assert_eq!(got.len(), want.len(), "{what}: length");
    match want.dtype() {
        DataType::List(_) => {
            let (g, w) = (got.list().unwrap(), want.list().unwrap());
            for i in 0..want.len() {
                match (g.get_as_series(i), w.get_as_series(i)) {
                    (Some(a), Some(b)) => same_series(&format!("{what}[{i}]"), &a, &b, tol),
                    (None, None) => {}
                    (a, b) => panic!("{what}, row {i}: {a:?} against {b:?}"),
                }
            }
        }
        DataType::Float64 => {
            let (g, w) = (got.f64().unwrap(), want.f64().unwrap());
            for (i, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                let ok = match (a, b) {
                    (None, None) => true,
                    (Some(a), Some(b)) if a.is_nan() || b.is_nan() => a.is_nan() && b.is_nan(),
                    (Some(a), Some(b)) if tol == 0.0 => a.to_bits() == b.to_bits(),
                    // an infinity the same on both sides: their difference is NaN
                    (Some(a), Some(b)) if a == b => true,
                    (Some(a), Some(b)) => (a - b).abs() <= tol * (1.0 + b.abs()),
                    _ => false,
                };
                assert!(ok, "{what}, row {i}: got {a:?}, frozen {b:?}");
            }
        }
        _ => assert!(got.equals_missing(want), "{what}: {got:?} against {want:?}"),
    }
}

// --- the checks -------------------------------------------------------------

#[test]
fn every_fixture_loads_goes_on_to_the_bit_and_saves_its_bytes_again() {
    if regenerating() {
        return;
    }
    // The fixtures are discovered in file-name order and the kinds are in
    // file order: compared as sets, and counted, so a discovery that found
    // nothing fails here too.
    let mut names: Vec<&str> = frozen::ALL.iter().map(|f| f.name).collect();
    let mut kinds_named: Vec<&str> = kinds().iter().map(|k| k.name).collect();
    names.sort_unstable();
    kinds_named.sort_unstable();
    assert!(!kinds_named.is_empty(), "no kind to freeze");
    assert_eq!(
        names, kinds_named,
        "the frozen fixtures are not the kinds: regenerate with `{REGENERATE}`"
    );
    assert_eq!(
        fixtures_on_disk(&dir()),
        Ok(frozen::ALL.len()),
        "the current set compiled in is not the files on disk: rebuild the test"
    );
    for f in frozen::ALL {
        let kind = kind_of(f);
        let bytes = unhex(f.state);
        let input = from_ipc(f.input);
        let (again, frames) = (kind.run)(&bytes, &input).unwrap_or_else(|e| {
            panic!(
                "{}: the frozen state does not load: {e}\n(a layout or version change ships \
                 its fixtures: before 1.0, regenerate with `{REGENERATE}`)",
                f.name
            )
        });
        assert!(
            again == bytes,
            "{}: the loaded state saves other bytes",
            f.name
        );
        let tol = if f.writer == writer() { 0.0 } else { TOL };
        assert_eq!(frames.len(), f.output.len(), "{}", f.name);
        for ((name, got), (frozen_name, want)) in frames.iter().zip(f.output) {
            assert_eq!(name, frozen_name, "{}", f.name);
            let want = from_ipc(want);
            // Every frame has rows to compare: a group closes in the
            // continuation, the held rows are released, the grid has points.
            assert!(want.height() > 0, "{}: {name} is empty", f.name);
            same(&format!("{}: {name}", f.name), got, &want, tol);
        }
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

/// Every schema a bank file loads from has its fixtures: the bank's minimum
/// cannot sit below the oldest set kept, nor the schema move without one.
/// A kept schema's set is on disk, under `v<N>/`, holds a bank file, every
/// fixture in it of schema `N`, and each set compiled in holds every file
/// its directory does (review round 5, D2; discovery, task 281 (4)).
#[test]
fn the_bank_fixtures_cover_the_schemas_a_bank_loads() {
    if regenerating() {
        return;
    }
    let bank = frozen::ALL
        .iter()
        .find(|f| f.name == "bank")
        .expect("a bank fixture");
    assert_eq!(
        bank.schema, SCHEMA_VERSION,
        "SCHEMA_VERSION is {SCHEMA_VERSION} and the frozen bank file is of {}: before 1.0, \
         regenerate with `{REGENERATE}` and raise MIN_BANK_SCHEMA_VERSION with it; from 1.0, \
         keep this set as the previous schema's (the module doc), write its loader, then \
         regenerate",
        bank.schema
    );
    let previous = previous();
    let covered: Vec<u32> = previous.iter().copied().chain([bank.schema]).collect();
    let claimed: Vec<u32> = (MIN_BANK_SCHEMA_VERSION..=SCHEMA_VERSION).collect();
    assert_eq!(
        claimed, covered,
        "a bank loads schemas {MIN_BANK_SCHEMA_VERSION}..={SCHEMA_VERSION} and fixtures cover \
         {covered:?}: each needs a frozen file, held to its loader"
    );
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
        assert!(
            set.iter().any(|f| f.name == "bank"),
            "schema {schema}: the kept set has no bank file, the kind the minimum is about"
        );
    }
}

/// How many files each kept schema's set holds, frozen when the set was
/// copied (review S4). The kept sets are the only test of an old schema's
/// loader, and the check above holds only that a set has a bank file and
/// that what was compiled in is what is on disk, so a deleted file or a
/// partial copy passed. A new kept set adds its line here, with the count
/// of the current set it was copied from.
const KEPT_COUNTS: &[(u32, usize)] = &[
    (61, 4),
    (62, 6),
    (63, 8),
    (64, 11),
    (65, 12),
    (66, 15),
    (67, 18),
    (68, 18),
    (69, 18),
    (70, 18),
    (71, 19),
    (72, 72),
    (73, 81),
    (74, 87),
];

/// The one place a set lacks a case of the set before it: the window
/// runs' fixtures were not copied into `v64/` and `v65/` when those sets
/// were kept, so `v63/`'s three are not in `v64/`; `v66/` has them again.
/// Found by review S4's check; the states of schemas 64 and 65 cannot be
/// written now, so the gap is named rather than filled.
const KNOWN_GAPS: &[(&str, &str)] = &[
    ("v63", "with_windows"),
    ("v63", "with_windows_int"),
    ("v63", "with_windows_quantile"),
];

/// The names one set holds that the next does not, each set given as a
/// label and its fixtures' names, oldest first, less [`KNOWN_GAPS`]: a
/// later set is copied from the current one, which only gains cases.
fn names_dropped(sets: &[(String, Vec<&str>)], known: &[(&str, &str)]) -> Vec<String> {
    let mut out = Vec::new();
    for pair in sets.windows(2) {
        let (old, new) = (&pair[0], &pair[1]);
        for name in &old.1 {
            if !new.1.contains(name) && !known.contains(&(old.0.as_str(), *name)) {
                out.push(format!("{}/{name}.rs is not in {}", old.0, new.0));
            }
        }
    }
    out
}

/// Each kept set is whole: its count is the one frozen in [`KEPT_COUNTS`],
/// and its names hold every name of the set before it (less
/// [`KNOWN_GAPS`]), the current set every name of the newest kept one
/// (review S4).
#[test]
fn every_kept_set_is_whole() {
    if regenerating() {
        return;
    }
    let sets = previous_sets();
    let counts: Vec<(u32, usize)> = sets.iter().map(|(s, set)| (*s, set.len())).collect();
    assert_eq!(
        counts, KEPT_COUNTS,
        "the kept sets' counts of files (schema, count) are not the frozen ones: a kept file \
         was deleted or added. A new kept set adds its line to KEPT_COUNTS"
    );
    let names = |set: &[&Fixture]| set.iter().map(|f| f.name).collect::<Vec<&str>>();
    let mut chain: Vec<(String, Vec<&str>)> = sets
        .iter()
        .map(|(s, set)| (format!("v{s}"), names(set)))
        .collect();
    chain.push(("the current set".to_owned(), names(frozen::ALL)));
    let dropped = names_dropped(&chain, KNOWN_GAPS);
    assert!(
        dropped.is_empty(),
        "each set holds every case of the set before it:\n{}",
        dropped.join("\n")
    );
}

/// The chain check on its own: a name the next set lacks is named, unless
/// it is a known gap.
#[test]
fn a_set_missing_a_case_of_the_one_before_is_named() {
    let set = |label: &str, names: &[&'static str]| (label.to_owned(), names.to_vec());
    let partial = [
        set("v1", &["a", "b"]),
        set("v2", &["a", "c"]),
        set("now", &["a", "c"]),
    ];
    assert_eq!(names_dropped(&partial, &[]), ["v1/b.rs is not in v2"]);
    assert!(names_dropped(&partial, &[("v1", "b")]).is_empty());
}

/// The on-disk check behind the coverage test, proven on a directory of
/// its own (review round 5, D2): a schema with no set, or an empty one, is
/// refused; a set with fixtures passes and is counted.
#[test]
fn a_kept_schema_without_its_set_on_disk_is_refused() {
    let root = std::env::temp_dir().join(format!("rheon-bank-fixture-sets-{}", std::process::id()));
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
    std::fs::write(set.join("bank.rs"), "// a fixture\n").unwrap();
    assert_eq!(set_on_disk(&root, 44), Ok(1));
    std::fs::write(set.join("refresh_time.rs"), "// a fixture\n").unwrap();
    assert_eq!(set_on_disk(&root, 44), Ok(2));
    assert!(set_on_disk(&root, 43).is_err(), "another schema has no set");
    std::fs::remove_dir_all(&root).unwrap();
}

/// The envelope's head (PLAN 542): `magic`, `kind` and `version` as the
/// file's first three entries, read from its first bytes as the loaders
/// read them, or `None`.
fn envelope_head(bytes: &[u8]) -> Option<(String, String, u64)> {
    let v = rmpv::decode::read_value(&mut &bytes[..]).ok()?;
    let m = v.as_map()?;
    let entry = |i: usize, key: &str| m.get(i).filter(|(k, _)| k.as_str() == Some(key));
    Some((
        entry(0, "magic")?.1.as_str()?.to_owned(),
        entry(1, "kind")?.1.as_str()?.to_owned(),
        entry(2, "version")?.1.as_u64()?,
    ))
}

/// Each kept schema's fixtures, held to the loader the change after it
/// shipped (the module doc; review round 5, D1 and D2): every one loads,
/// goes on to the bit against its own frozen frames -- as it did when
/// written -- and, loaded then saved, writes the current schema's fixture
/// bytes of the same kind: the same stream saved at the same row, so the
/// converted state is the one this build writes (the exact-conversion
/// check). The sets must share a writer, since a libm bit in a decayed
/// sum differs by platform. Nothing to run before 1.0, where no set
/// is kept.
///
/// What it cannot see (review 8, E-7; recorded by the user's decision,
/// 2026-10-16): a previous fixture whose map *key* is corrupted, when the
/// field it named defaults to the value the fixture froze. The persisted
/// state structs do not `deny_unknown_fields`, so the unknown key is
/// skipped, the field takes its `#[serde(default)]`, and the state loads,
/// goes on and converts to the current bytes as if nothing were wrong
/// (one hex digit of `v61/bank.rs`'s `prev_session` key passed all six
/// tests). A corrupted *value*, or any byte of a current fixture, fails.
/// The structs stay open on purpose: a field removed since a previous
/// schema is an unknown key in that schema's files, and denying unknown
/// fields would refuse every one of them.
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
            let kind = kind_of(f);
            // Review 584, P4a-11 (rule 5's forty-second exception, the
            // user's, 2026-12-02, a widening of the twenty-fifth): a late label's row is
            // dated by its arrival, so the two label kinds' kept states of
            // schema 71 continue by the new rule too, held to the bound.
            let late_label = schema == 71 && zero_weight_clock::LATE_LABEL_DATED.contains(&f.name);
            if (schema <= 70 || late_label)
                && zero_weight_clock::ZERO_WEIGHT_CLOCK
                    .iter()
                    .any(|z| z.0 == f.name)
            {
                zero_weight_clock::zero_weight_clock_rule(&kind, f, &what);
                continue;
            }
            if held_prior::given_none(schema, f.name) {
                held_prior::kept_rows_given_no_prior(f, &what);
                continue;
            }
            let (again, frames) =
                (kind.run)(&unhex(f.state), &from_ipc(f.input)).unwrap_or_else(|e| {
                    panic!("{what}: the state does not load through this build's loader: {e}")
                });
            let current = frozen::ALL
                .iter()
                .find(|c| c.name == f.name)
                .unwrap_or_else(|| {
                    panic!("{what}: the current set has no fixture of that kind; a kept kind stays")
                });
            assert_eq!(
                current.writer, f.writer,
                "{what}: written on {}, the current set on {}: the sets are written on one \
                 platform, or their bytes differ in libm's last bit",
                f.writer, current.writer
            );
            // A window's snapshots from before task 275 carry no running
            // products (the doc above `previous`): its continuation goes on
            // from the saved state's reads, the first to the bit, and parts
            // from the old build's in the last bits once a snapshot taken
            // after the load is the boundary, as a fresh run's reads do; the
            // state it saves is then not the current fixture's, whose window
            // read its products from the first row.
            let windowed = holds_a_window(&unhex(f.state));
            let kept = rmpv::decode::read_value(&mut &unhex(f.state)[..]).unwrap();
            let old_scale = schema <= 64
                && (sketches(&kept, "anchor") > 0 || holds_for_a_refit(&unhex(current.state)));
            if old_scale {
                kept_scale_rule(&kind, &kept, &again, &from_ipc(f.input), &what);
            } else if moved_by_the_held_mass(f.name)
                || started_fresh(f.name, schema)
                || old_form_kept(f.name, schema)
                || moved_by_the_mean_weight(schema, f.name)
                || rules_before_584(schema, f.name)
                || quantile_warm_kept(schema, f.name)
                || quantile_count_kept(schema, f.name)
                || moments_seeded::kept(schema, f.name)
            {
                if quantile_count_kept(schema, f.name) || moments_seeded::kept(schema, f.name) {
                    assert!(
                        again != unhex(current.state),
                        "{what}: now converts exactly"
                    );
                }
                if moments_seeded::kept(schema, f.name) {
                    let ours = rmpv::decode::read_value(&mut &again[..]).unwrap();
                    moments_seeded::seeded_from_the_sums(&kept, &ours, &what);
                }
                // Rule 5's fifteenth exception: the queue's sums hold the old
                // form's bits for the rows before the save, so the state this
                // build saves after the continued rows is not the current
                // fixture's (the same bytes where no row after the load has a
                // gap of a hundredth of a half-life): it saves bytes that load
                // back the same.
                let (resaved, _) = (kind.run)(&again, &from_ipc(f.input))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    again == unhex(current.state) || resaved == again,
                    "{what}: saved, loaded, saved"
                );
            } else if let Some((_, keys)) = kept_as_stored::CASES
                .iter()
                .find(|(name, _)| schema == 72 && *name == f.name)
            {
                // Rule 5's fifty-first exception: the file keeps what 2.1.0
                // stored, and is held to it alone.
                assert!(
                    again != unhex(current.state),
                    "{what}: now converts exactly"
                );
                let (resaved, _) = (kind.run)(&again, &from_ipc(f.input))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(resaved == again, "{what}: saved, loaded, saved");
                let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
                let encode = |v: &rmpv::Value| {
                    let mut out = Vec::new();
                    rmpv::encode::write_value(&mut out, v).unwrap();
                    out
                };
                let theirs = decode(&unhex(current.state));
                assert!(
                    encode(&kept_as_stored::rest(&decode(&again), &theirs, keys))
                        == encode(&theirs),
                    "{what}: converted, but for {keys:?}"
                );
            } else if w2_seeded::kept(schema, f.name) {
                assert!(
                    again != unhex(current.state),
                    "{what}: now converts exactly"
                );
                let ours = rmpv::decode::read_value(&mut &again[..]).unwrap();
                assert!(w2_seeded::seeded(&ours, &what) > 0, "{what}: no w2 seeded");
                let (resaved, _) = (kind.run)(&again, &from_ipc(f.input))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(resaved == again, "{what}: saved, loaded, saved");
            } else if w2_seeded::kept_73(schema, f.name) {
                w2_seeded::tier_a_73(&kind, &again, current, f, &what);
            } else if robust_cover::seeded(schema, f.name) {
                robust_cover::rule(&kind, &again, current, f, &what);
            } else if pit_seeded::kept(schema, f.name) {
                // Rule 5's sixty-second exception: tier (a) alone for the
                // bytes.
                pit_seeded::tier_a(&kind, &again, current, f, &what);
            } else if factor_restarted::kept(schema, f.name) {
                // Rule 5's sixty-third exception.
                factor_restarted::tier_a(&kind, &again, current, f, &what);
            } else if extra::ftrl_sgd_defaults::kept_bytes(schema, f.name) {
                extra::ftrl_sgd_defaults::tier_a(&kind, &again, current, f, &what);
            } else if extra::kalman_discount::kept_bytes(schema, f.name) {
                extra::kalman_discount::tier_a(&kind, &again, current, f, &what);
            } else if hac_review::kept(schema, f.name) {
                hac_review::tier_a(&kind, &again, current, f, &what);
            } else if glm_first_rows::kept(schema, f.name) {
                glm_first_rows::tier_a(&kind, &again, current, f, &what);
            } else if prior_at_read::kept(schema, f.name) {
                prior_at_read::tier_a(&kind, &again, current, f, &what);
            } else if !windowed {
                assert!(
                    again == unhex(current.state),
                    "{what}: loaded, the state does not save the current schema's fixture bytes \
                     of the same kind: the loader converts it to another state than this build \
                     reaches from the same stream"
                );
            }
            if seeded_lag0(schema, f.name) {
                // Rule 5's thirty-first exception: the kept state has no lag
                // 0 of its own, so it is not the current fixture's; it saves
                // bytes that load back the same.
                let (resaved, _) = (kind.run)(&again, &from_ipc(f.input))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(resaved == again, "{what}: saved, loaded, saved");
            }
            let tol = if f.writer == writer() { 0.0 } else { TOL };
            assert_eq!(frames.len(), f.output.len(), "{what}");
            assert_eq!(current.output.len(), f.output.len(), "{what}");
            for (((name, got), (frozen_name, want)), (_, now)) in
                frames.iter().zip(f.output).zip(current.output)
            {
                assert_eq!(name, frozen_name, "{what}");
                let kept_frame = from_ipc(want);
                // A kept `quantile` goes on under its old warm-up, so the
                // fields moved since are not the current fixture's, whose fit
                // the new warm-up made: they are not held.
                let since = if quantile_warm_kept(schema, f.name) {
                    got.clone()
                } else {
                    from_ipc(now)
                };
                let want = moved_since(&kept_frame, &since);
                let want = if seeded_lag0(schema, f.name) {
                    fallback_cells(&kept_frame, &want, got)
                } else {
                    want
                };
                let want = whole_at_the_end_of_the_input(f.name, name, &want, &from_ipc(now));
                let want = untested_flags(&want, got);
                // A group new after the load is admitted to its refit under
                // this build's rule, whatever the kept schema: from 72 a
                // finished refit returns its reservation (PLAN 584-tr).
                let want = if old_scale || (schema < 72 && name == "summary") {
                    extra::ftrl_sgd_defaults::new_after_load(
                        schema,
                        f.name,
                        name,
                        &from_ipc(f.input),
                        &want,
                        &from_ipc(now),
                    )
                } else {
                    want
                };
                let centred: Vec<Within>;
                let within = if moved_by_the_centred_mean(schema, f.name) {
                    centred = [CONTINUES_WITHIN, CENTRED_MEAN].concat();
                    &centred[..]
                } else if moments_seeded::kept(schema, f.name) {
                    centred = [CONTINUES_WITHIN, moments_seeded::WITHIN].concat();
                    &centred[..]
                } else if w2_seeded::kept(schema, f.name) {
                    centred = [CONTINUES_WITHIN, w2_seeded::WITHIN].concat();
                    &centred[..]
                } else if w2_seeded::kept_73(schema, f.name) {
                    centred = [CONTINUES_WITHIN, w2_seeded::WITHIN_73].concat();
                    &centred[..]
                } else if pit_seeded::kept(schema, f.name) {
                    centred = [CONTINUES_WITHIN, pit_seeded::WITHIN].concat();
                    &centred[..]
                } else if factor_restarted::kept(schema, f.name) {
                    centred = [CONTINUES_WITHIN, factor_restarted::WITHIN].concat();
                    &centred[..]
                } else if extra::ftrl_sgd_defaults::kept_ftrl(schema, f.name) {
                    centred = [CONTINUES_WITHIN, extra::ftrl_sgd_defaults::WITHIN].concat();
                    &centred[..]
                } else if extra::kalman_discount::kept_kalman(schema, f.name) {
                    centred = [CONTINUES_WITHIN, extra::kalman_discount::WITHIN].concat();
                    &centred[..]
                } else {
                    CONTINUES_WITHIN
                };
                let within = &[within, &hac_review::within(schema, f.name)].concat();
                // Rule 5's fifty-ninth exception.
                let (got, want) = if w2_seeded::kept(schema, f.name) {
                    w2_seeded::brier_restarted(got, &want, &format!("{what}: {name}"))
                } else {
                    (got.clone(), want)
                };
                let want = factor_restarted::leading_nulls(schema, f.name, &got, want);
                let want = glm_first_rows::cut_withheld(schema, f, name, &got, want, now);
                let want = extra::smooth_v73(schema, f.name, name, want, &got, &what);
                // Exceptions 61 and 57 of rule 5.
                let (got, want) = &cut_at_read::split_identified(
                    schema, f.name, name, &got, want, now, f.input, &what,
                );
                let (got, want) = &prior_at_read::split(
                    schema,
                    f.name,
                    name,
                    got,
                    want,
                    tol,
                    &format!("{what}: {name}"),
                );
                if windowed {
                    same_within(
                        &format!("{what}: {name}, the first row"),
                        &got.slice(0, 1),
                        &want.slice(0, 1),
                        tol,
                        within,
                    );
                }
                let tol = if windowed
                    || moved_by_the_held_mass(f.name)
                    || moved_by_the_mean_weight(schema, f.name)
                {
                    tol.max(TOL)
                } else {
                    tol
                };
                same_within(&format!("{what}: {name}"), got, want, tol, within);
            }
        }
    }
}

/// How far `got` parts from `want`: the largest `|a − b| / (1 + |b|)` over
/// the numbers both hold, and the count of other cells that differ (a null
/// on one side, a NaN, a flag, a count, a label), a struct by its fields.
fn parted_by(got: &Series, want: &Series) -> (f64, usize) {
    if let (DataType::Struct(_), DataType::Struct(_)) = (got.dtype(), want.dtype()) {
        let (g, w) = (got.struct_().unwrap(), want.struct_().unwrap());
        return g
            .fields_as_series()
            .iter()
            .zip(w.fields_as_series())
            .map(|(a, b)| parted_by(a, &b))
            .fold((0.0, 0), |(m, o), (a, b)| (m.max(a), o + b));
    }
    match (got.dtype(), want.dtype()) {
        (DataType::Float64, DataType::Float64) => {
            let (g, w) = (got.f64().unwrap(), want.f64().unwrap());
            g.iter()
                .zip(w.iter())
                .fold((0.0, 0), |(m, o), (a, b)| match (a, b) {
                    (Some(a), Some(b)) if a.is_finite() && b.is_finite() => {
                        (m.max((a - b).abs() / (1.0 + b.abs())), o)
                    }
                    (Some(a), Some(b)) if a.to_bits() == b.to_bits() => (m, o),
                    (Some(a), Some(b)) if a.is_nan() && b.is_nan() => (m, o),
                    (None, None) => (m, o),
                    _ => (m, o + 1),
                })
        }
        (DataType::List(_), DataType::List(_)) => {
            let (g, w) = (got.list().unwrap(), want.list().unwrap());
            (0..want.len().min(got.len())).fold((0.0, 0), |(m, o), i| {
                match (g.get_as_series(i), w.get_as_series(i)) {
                    (Some(a), Some(b)) if a.len() == b.len() => {
                        let (x, y) = parted_by(&a, &b);
                        (m.max(x), o + y)
                    }
                    (None, None) => (m, o),
                    _ => (m, o + 1),
                }
            })
        }
        _ => {
            let (g, w) = (
                got.cast(&DataType::String).unwrap(),
                want.cast(&DataType::String).unwrap(),
            );
            let o = g
                .str()
                .unwrap()
                .iter()
                .zip(w.str().unwrap().iter())
                .filter(|(a, b)| a != b)
                .count();
            (0.0, o)
        }
    }
}

/// The window-run fixtures whose continuation a later change moved within the
/// golden tolerance (rule 5's fifteenth exception, the user's, 2026-11-17,
/// task 457): a row's held mass is taken from the discount's `exp2` from a
/// hundredth of a half-life up, so a kept state continues, after its load,
/// within about 1e-13 relative of the frames it was frozen with, not to the
/// bit. The current set is held to the bit as ever.
/// The kinds whose banks hold a `huber` or `quantile` under `standardize`
/// (rule 5's twenty-ninth exception, the user's "Exception 29: start
/// fresh", 2026-11-23; review 2026-11-23, REG-18). The model now keeps each
/// target's features' moments over every row, which a state of 71 or
/// earlier holds none of: it starts them at its first row after the load,
/// its scales the band's until they give one. So the state it saves after
/// its continuation is not the current fixture's: it is held to saving
/// bytes that load back the same. Its frames go on to the bit of its frozen
/// ones (measured 2026-11-23 on macOS arm64: the fresh start moves no cell
/// of these frames over their rows). The current fixtures were
/// regenerated.
const STARTED_FRESH: &[&str] = &["bank_diagnosed", "bank_refit", "bank_refit_64"];

fn started_fresh(name: &str, schema: u32) -> bool {
    schema < 72 && STARTED_FRESH.contains(&name)
}

/// The kinds whose banks hold a diagnostic a review 584 fix moved, which a
/// state of 71 or earlier goes on under the form it was written under, by a
/// loader flag, so its frames go on to the bit of its frozen ones: the
/// residual autocorrelation's pair means (M22-2, DIAG-9), Ljung and Box's
/// and RESET's moving origins (M22-2, DIAG-7 and DIAG-3) and the coverage
/// test's ratio form (M18-3). Such a state saves its flag off, not the
/// current fixture's bytes: it is held to saving bytes that load back the
/// same (`bank_drift_kinds`: a kept ADWIN keeps the range it was built at).
/// Rule 5's fortieth exception, the user's, 2026-12-01.
const OLD_FORM_KEPT: &[&str] = &["bank_autocorr", "bank_gated", "bank_drift_kinds"];

fn old_form_kept(name: &str, schema: u32) -> bool {
    schema < 72 && OLD_FORM_KEPT.contains(&name)
}

fn moved_by_the_held_mass(name: &str) -> bool {
    name.starts_with("with_windows")
}

/// The fixtures of schema 71 or earlier whose conformal band's mean weight
/// a later change moved (rule 5's thirtieth exception, the user's,
/// 2026-11-23: "Exception 30, full fix"): the band's mean weight is taken
/// at the old mean's and the row's shares, `(R/R')·w̄ + (1/R')·w`, where the
/// Welford step `w̄ + (w − w̄)/R'` cancelled, so a kept state's mean weight
/// holds the old step's last bits. It saves bytes that load back the same,
/// and its continuation is held within [`TOL`] (1e-12 relative) of the
/// frames it was frozen with, not to the bit. The current set is held to
/// the bit as ever. The kinds are [`MEAN_WEIGHT_MOVED`]'s, the kept ones
/// whose band's rows have uneven weights.
const MEAN_WEIGHT_MOVED: &[&str] = &["bank_conformal_auto", "bank_label_clock"];

/// The fixtures of schema 71 or earlier whose breaks or coverage under a
/// horizon read a long-run variance (rule 5's thirty-first exception, the
/// user's, 2026-11-23): where the null's lag 0 left that variance at or below
/// 0, the old build read `None`, and this build reads the fallback, the
/// terms' own lag 0, which a kept state starts at the null's `Σ ω²` and then
/// decays. Every row whose frozen value is a number reads it to the bit, as
/// the null's form is unchanged; a row the old build left `None` in
/// [`FALLBACK_FIELDS`] is held only to a finite number
/// ([`fallback_cells`]).
fn seeded_lag0(schema: u32, name: &str) -> bool {
    schema <= 71 && name == "bank_diagnosed"
}

/// The fields a long-run variance divides: the CUSUM (not the CUSUM of
/// squares, whose lag 0 is the measured fourth moment's), the break Wald
/// distance, and a quantile fit's coverage Wald.
const FALLBACK_FIELDS: &[&str] = &["cusum_", "break_wald_", "calibration_wald_"];

/// `want` with each [`FALLBACK_FIELDS`] cell that `kept`, the kept fixture's
/// own frozen frame, left null taken from `got` where that is a finite
/// number: the rows where the old build read no variance.
fn fallback_cells(kept: &DataFrame, want: &DataFrame, got: &DataFrame) -> DataFrame {
    let falls_back =
        |n: &str| FALLBACK_FIELDS.iter().any(|p| n.starts_with(p)) && !n.starts_with("cusum_sq_");
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|w| {
            let ws = w.as_materialized_series();
            let (DataType::Struct(_), Ok(k), Ok(g)) =
                (ws.dtype(), kept.column(w.name()), got.column(w.name()))
            else {
                return w.clone();
            };
            let (wst, kst, gst) = (
                ws.struct_().unwrap(),
                k.as_materialized_series().struct_().unwrap().clone(),
                g.as_materialized_series().struct_().unwrap().clone(),
            );
            let fields: Vec<Series> = wst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    let (Some(kf), Some(gf)) = (
                        kst.field_by_name(f.name()).ok(),
                        gst.field_by_name(f.name()).ok(),
                    ) else {
                        return f;
                    };
                    if !falls_back(f.name()) || kf.len() != f.len() || gf.len() != f.len() {
                        return f;
                    }
                    let finite = gf
                        .f64()
                        .map(|c| c.is_not_nan() & c.is_not_null())
                        .unwrap_or_else(|_| gf.is_not_null());
                    let take = kf.is_null() & finite;
                    gf.zip_with(&take, &f).unwrap()
                })
                .collect();
            StructChunked::from_series(ws.name().clone(), ws.len(), fields.iter())
                .unwrap()
                .with_outer_validity(wst.rechunk_validity())
                .into_series()
                .into_column()
        })
        .collect();
    DataFrame::new(want.height(), columns).unwrap()
}

/// The kept bank fixture whose frozen frame a spread over a window read
/// with the uncentred truncated mean (rule 5's thirty-fourth exception, the
/// user's, 2026-11-24: "No concern for continuing differently here"; review
/// 2026-11-23, CWIN-3). The window's mean is now `m + r (m − m_old)`, `r =
/// f w_old / w`, which keeps the digits of the spread where `(w_now m − f
/// w_old m_old) / w` lost those of the level, so the `spread_window`
/// spec's `sigma_y` reads one ulp apart from the frozen frame on the first
/// row after the load (`0.06739974994500426` where it froze
/// `0.06739974994500428`). The state's bytes do not move: it converts to
/// the current fixture's exactly, and every other field goes on to the bit.
fn moved_by_the_centred_mean(schema: u32, name: &str) -> bool {
    schema <= 71 && name == "bank"
}

/// [`moved_by_the_centred_mean`]'s field and bound, relative to `1 +
/// |frozen|`: one ulp of the measured value is 1.4e-17 of it.
const CENTRED_MEAN: &[Within] = &[("spread_window", &["sigma_y"], 1e-15)];

/// The kept bank fixtures whose `sgd`, `pa` or standardizing `ftrl`
/// instances were saved before review 584's rules (the step's cap, one
/// row's weight as the scaler's mean weight, the warm-up's switch on known
/// scales, the level's gains compared as gains, the refit's relative ridge):
/// each such model goes on under the rules it was saved under, to the bit
/// of the frozen frames, and keeps them when saved, so the bank saves bytes
/// that load back the same, not the current fixture's, which this build
/// writes under its own (`rheon_core`'s `Sgd::legacy` and `Warmup`).
fn rules_before_584(schema: u32, name: &str) -> bool {
    schema <= 71
        && [
            "bank_unstable",
            "bank_regression_variants",
            "bank_refit",
            "bank_refit_64",
        ]
        .contains(&name)
}

/// The kept bank fixtures with a `quantile` instance saved before review
/// 584's warm-up (X2-1), which ends where the fit's predictions are known
/// to within the noise rather than at three rows a coefficient: each such
/// fit goes on under the rule it was saved under (`warm_by_variance`
/// false), to the bit of the frozen frames, and keeps it when saved, so the
/// bank saves bytes that load back the same, not the current fixture's.
/// The fields [`MOVED_SINCE`] takes from the current fixture read that
/// fixture's other fit, so they are not held for these.
fn quantile_warm_kept(schema: u32, name: &str) -> bool {
    schema <= 71
        && [
            "bank_diagnosed",
            "bank_robust_se_types",
            "bank_calibration_clock_embargo",
        ]
        .contains(&name)
}

/// The kept bank fixture of schema 72 with a weighted `quantile` instance
/// (PLAN 651; review 2026-12-05, THY-25; rule 5's forty-ninth exception,
/// the user's, 2026-12-06): from schema 73 a quantile fit's warm-up reads
/// Kish's size of its rows' weights, from their squared weights, which a
/// kept state holds none of. It loads without them and goes on under the
/// rule it was saved under, its warm-up reading the rows' count: to the bit
/// of its frozen frames, saving bytes that load back the same. The current
/// fixture's fit, whose warm-up read Kish's size of the same weighted rows
/// from the first, is another, so the kept one is not held to its bytes.
/// `bank_diagnosed`'s quantile holds a window and is held to no current
/// bytes already; `bank_robust_se_types`'s converts but for its robust
/// sandwiches and its quantile's squared weights (`robust_cover`).
fn quantile_count_kept(schema: u32, name: &str) -> bool {
    schema == 72 && ["bank_calibration_clock_embargo"].contains(&name)
}

fn moved_by_the_mean_weight(schema: u32, name: &str) -> bool {
    schema <= 71 && MEAN_WEIGHT_MOVED.contains(&name)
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

/// Whether a bank's refit buffers keep each row's `|e|` (`resid`, a list)
/// or a histogram holds its deviations (`held`, with its `pending` decay):
/// the forms a bank of schema 64 has none of.
fn holds_for_a_refit(bytes: &[u8]) -> bool {
    fn any(v: &rmpv::Value) -> bool {
        match v {
            rmpv::Value::Map(m) => m.iter().any(|(k, v)| {
                // A refit buffer's: beside its `learned` count.
                (k.as_str() == Some("resid")
                    && v.is_array()
                    && m.iter().any(|(k, _)| k.as_str() == Some("learned")))
                    || (k.as_str() == Some("held")
                        && v.as_map()
                            .is_some_and(|h| h.iter().any(|(k, _)| k.as_str() == Some("pending"))))
                    || any(v)
            }),
            rmpv::Value::Array(a) => a.iter().any(any),
            _ => false,
        }
    }
    any(&rmpv::decode::read_value(&mut &bytes[..]).unwrap())
}

/// A kept bank of schema 64, `kept`, converted to `saved`, whose scales the
/// old rule kept (the doc above `previous`): every anchored sketch is
/// marked to keep anchoring at its first value and nothing else is; no
/// buffer or histogram holds an `|e|` or deviations for a refit; and the
/// bank saves bytes that load back to the same.
fn kept_scale_rule(kind: &Kind, kept: &rmpv::Value, saved: &[u8], input: &DataFrame, what: &str) {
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
        "{what}: a kept bank carries no mark"
    );
    assert!(
        !holds_for_a_refit(saved),
        "{what}: held for a refit by the new rule"
    );
    let (again, _) = (kind.run)(saved, input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(again == saved, "{what}: saved, loaded, saved");
}

/// The fields whose numbers a fix moved after a kept schema's fixtures were
/// written, each a declared output change: a kept fixture goes on to the
/// current fixture's numbers in them -- the same stream, saved at the same
/// row, fed the same input -- and to its own frozen numbers in every other
/// field. A field is named by its prefix. `cusum_<t>` and `cusum_sq_<t>`
/// (task 278, D-B5): the windowed CUSUMs' null share is read as far as
/// their sums have filled, where it was the filled share from the first
/// row. A grid's selection and average (review STR-03, schema 74): ranked
/// among the slots that predict, where a slot a gate withheld could win.
const MOVED_SINCE: &[&str] = &[
    "cusum_",
    "pred_y__selected",
    "pred_y__averaged",
    "selected_y",
];

/// The specs whose outputs a later change moved within a bound while their
/// state converts exactly, each with the bound, by the golden measure
/// `|got − frozen| ≤ bound·(1 + |frozen|)`: the kept bank fixtures' `ew_cov`
/// specs (rule 5's sixth exception, the user's, 2026-11-01, task 294). The
/// co-moment matrix is kept as its lower triangle, so a covariance or
/// correlation of pair `(i, j)`, `i < j`, reads entry `(j, i)`, where the
/// frozen frames read entry `(i, j)`, rounded apart from it; the state
/// loads as its lower triangle mirrored, the triangle every build computed
/// alike, and saves the current fixture's bytes. Only the fields that read
/// an upper entry are held to the bound; every other field, the
/// predictions among them, goes on to the bit (task 316, review 11's
/// S2-2): an `ew_cov` spec's `corr_` and `cov_` fields (its means,
/// standard deviations and component read the lower triangle only), a
/// closed group's `comoments`, the matrix's upper triangle row by row
/// (1.3e-17 here), and the `diagnosed` spec's specification
/// (`ljung_box_`, `breusch_pagan_`, `ramsey_reset_`), calibration
/// (`calibration_`), break (`break_wald_`) and `ic_` statistics, which
/// solve from one triangle of such a matrix and read their cross terms
/// from the other: held to the golden tolerance, as the rule says
/// (`breusch_pagan_y` moved by 4.4e-16 and `ramsey_reset_y` by 7.7e-17
/// on the first row, measured 2026-11-01; the rows after it are the
/// window's, held to the golden tolerance already).
///
/// And the `corr_window` spec's `crit` in the kept `bank_diagnosed` files
/// (rule 5's seventeenth exception, the user's, 2026-11-17): the permutation
/// critical value is drawn by Lemire's multiply-shift reduction in place of
/// a remainder, so a kept state's redraws, from its saved generator, give
/// other values than the frozen frames', by 0.063 of `1 + |crit|` at most
/// over the rows after the save (measured 2026-11-18, `v65/` and `v66/`
/// alike, as the kept set against the regenerated one). The bound, 0.25, is
/// under the 0.5 a flipped `flag` would read (a field not named here, so
/// held to the bit): every other field of the spec goes on to the bit.
const CONTINUES_WITHIN: &[Within] = &[
    ("comoments", &[], 1e-15),
    (
        "diagnosed",
        &[
            "ljung_box_",
            "breusch_pagan_",
            "ramsey_reset_",
            "calibration_",
            "break_wald_",
            "ic_",
        ],
        TOL,
    ),
    // Rule 5's eighteenth exception (the user's, 2026-11-18, task 469): the
    // break distance is formed from the difference of the fits' inverse
    // Grams, so every kept fixture's continuation parts from its frozen
    // `break_wald_` by rounding (5.5e-16 relative here, on rows well past
    // the `2k` wait), held to the golden tolerance.
    ("quantiled", &["break_wald_"], TOL),
    ("closing", COV_FIELDS, 1e-15),
    ("windowed", COV_FIELDS, 1e-15),
    ("uint_clock", COV_FIELDS, 1e-15),
    ("sessioned", COV_FIELDS, 1e-15),
    ("components", COV_FIELDS, 1e-15),
    ("corr_window", &["crit"], 0.25),
];

/// The fields of an `ew_cov` spec that read an upper entry of its
/// co-moment matrix ([`CONTINUES_WITHIN`]).
const COV_FIELDS: &[&str] = &["corr_", "cov_"];

/// The columns a frozen frame has gained since a kept schema: `summary()`'s
/// counts of labels missing and dropped (schema 67, task 341), of labels
/// that came after their row left the window (PLAN 670), `label_max_age`
/// (task 672) and `label_window_inherited` (PLAN 670's transition), which a kept
/// fixture's frame was written without. A kept frame takes each from the
/// current fixture's frame of the same name, where that has it.
const ADDED_SINCE: &[&str] = &[
    "labels_missing",
    "labels_dropped",
    "labels_outside_window",
    "label_max_age",
    "label_window_inherited",
];

/// `want` with a `corrchange` spec's `flag` (and `n_flagged`) null on every
/// row where `got`'s `stat` or `crit` is: no verdict where nothing was
/// tested (PLAN 584 M15-10), where the kept frames read false. Every other
/// field, and every other struct, as it is.
fn untested_flags(want: &DataFrame, got: &DataFrame) -> DataFrame {
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|w| {
            let ws = w.as_materialized_series();
            let Ok(g) = got.column(w.name()) else {
                return w.clone();
            };
            let gs = g.as_materialized_series();
            let (DataType::Struct(_), DataType::Struct(_)) = (ws.dtype(), gs.dtype()) else {
                return w.clone();
            };
            let (wst, gst) = (ws.struct_().unwrap(), gs.struct_().unwrap());
            let (Ok(stat), Ok(crit)) = (gst.field_by_name("stat"), gst.field_by_name("crit"))
            else {
                return w.clone();
            };
            if wst.field_by_name("flag").is_err() || ws.len() != stat.len() {
                return w.clone();
            }
            let untested: Vec<bool> = stat
                .f64()
                .unwrap()
                .iter()
                .zip(crit.f64().unwrap().iter())
                .map(|(s, c)| !matches!((s, c), (Some(s), Some(c)) if s.is_finite() && c.is_finite()))
                .collect();
            let fields: Vec<Series> = wst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    if f.name().as_str() != "flag" && f.name().as_str() != "n_flagged" {
                        return f;
                    }
                    let mask = BooleanChunked::from_slice("m".into(), &untested);
                    let nulls = Series::full_null(f.name().clone(), f.len(), f.dtype());
                    f.zip_with(&!&mask, &nulls).unwrap()
                })
                .collect();
            StructChunked::from_series(ws.name().clone(), ws.len(), fields.iter())
                .unwrap()
                .into_series()
                .into()
        })
        .collect();
    DataFrame::new(want.height(), columns).unwrap()
}

/// `kept`, a kept fixture's frozen frame, with the struct fields that
/// [`MOVED_SINCE`] names taken from `now`, the current fixture's frame of
/// the same name, and the columns [`ADDED_SINCE`] names that it lacks
/// taken from `now` at their place there.
fn moved_since(kept: &DataFrame, now: &DataFrame) -> DataFrame {
    let kept = &added_since(kept, now);
    let moved = |name: &str| MOVED_SINCE.iter().any(|p| name.starts_with(p));
    let columns: Vec<Column> = kept
        .columns()
        .iter()
        .map(|k| {
            let ks = k.as_materialized_series();
            let (DataType::Struct(_), Some(ns)) = (
                ks.dtype(),
                now.column(k.name())
                    .ok()
                    .map(|c| c.as_materialized_series()),
            ) else {
                return k.clone();
            };
            let (kst, nst) = (ks.struct_().unwrap(), ns.struct_().unwrap());
            let fields: Vec<Series> = kst
                .fields_as_series()
                .into_iter()
                .map(|f| {
                    if moved(f.name()) {
                        nst.field_by_name(f.name()).unwrap_or(f)
                    } else {
                        f
                    }
                })
                .collect();
            StructChunked::from_series(ks.name().clone(), ks.len(), fields.iter())
                .unwrap()
                .with_outer_validity(kst.rechunk_validity())
                .into_series()
                .into_column()
        })
        .collect();
    DataFrame::new(kept.height(), columns).unwrap()
}

/// [`moved_since`]'s columns gained: `kept` with each column
/// [`ADDED_SINCE`] names that `now` has and `kept` lacks, in `now`'s order.
fn added_since(kept: &DataFrame, now: &DataFrame) -> DataFrame {
    let lacks = |n: &str| ADDED_SINCE.contains(&n) && kept.column(n).is_err();
    if !now.columns().iter().any(|c| lacks(c.name())) || now.height() != kept.height() {
        return kept.clone();
    }
    let columns: Vec<Column> = now
        .columns()
        .iter()
        .filter_map(|c| {
            if lacks(c.name()) {
                Some(c.clone())
            } else {
                kept.column(c.name()).ok().cloned()
            }
        })
        .collect();
    DataFrame::new(kept.height(), columns).unwrap()
}

/// The window runs' `finish` frames, in which a window that looks ahead
/// whose far edge is the input's last row is whole since PLAN 565 and was
/// null before it. The windows' state is the same bytes, so a kept state
/// continues to the same numbers but for those cells: `kept` (a kept
/// fixture's frame `frame` of kind `kind`) takes `now`'s value, the
/// current fixture's, in each cell it holds null where `now` holds a value,
/// in the column `ahead`, and is the same everywhere else.
fn whole_at_the_end_of_the_input(
    kind: &str,
    frame: &str,
    kept: &DataFrame,
    now: &DataFrame,
) -> DataFrame {
    if !kind.starts_with("with_windows") || frame != "finish" || kept.height() != now.height() {
        return kept.clone();
    }
    let (Ok(k), Ok(n)) = (kept.column("ahead"), now.column("ahead")) else {
        return kept.clone();
    };
    let (Ok(k), Ok(n)) = (
        k.as_materialized_series().f64(),
        n.as_materialized_series().f64(),
    ) else {
        return kept.clone();
    };
    let taken: Float64Chunked = k
        .iter()
        .zip(n.iter())
        .map(|(k, n)| if k.is_none() { n } else { k })
        .collect_ca(k.name().clone());
    let mut out = kept.clone();
    out.replace("ahead", taken.into_column()).unwrap();
    out
}

/// Whether a saved state holds a window's snapshots: a non-empty `ring`
/// under a `snaps` anywhere in it.
fn holds_a_window(bytes: &[u8]) -> bool {
    fn find(v: &rmpv::Value) -> bool {
        match v {
            rmpv::Value::Map(m) => m.iter().any(|(k, v)| {
                (k.as_str() == Some("snaps")
                    && v.as_map().is_some_and(|m| {
                        m.iter().any(|(k, r)| {
                            k.as_str() == Some("ring")
                                && r.as_array().is_some_and(|r| !r.is_empty())
                        })
                    }))
                    || find(v)
            }),
            rmpv::Value::Array(a) => a.iter().any(find),
            _ => false,
        }
    }
    find(&rmpv::decode::read_value(&mut &bytes[..]).unwrap())
}

/// Every leaf of a msgpack value: its dotted path and its value.
fn leaves(v: &rmpv::Value, path: &str, out: &mut Vec<(String, rmpv::Value)>) {
    match v {
        rmpv::Value::Map(m) => {
            for (k, v) in m {
                let key = k.as_str().map_or_else(|| k.to_string(), str::to_string);
                leaves(v, &format!("{path}.{key}"), out);
            }
        }
        rmpv::Value::Array(a) => {
            for (i, v) in a.iter().enumerate() {
                leaves(v, &format!("{path}.{i}"), out);
            }
        }
        _ => out.push((path.to_string(), v.clone())),
    }
}

#[path = "state_fixtures_extra/calibration_kept.rs"]
mod calibration_kept;
#[path = "state_fixtures_extra/conformal_rate_kept.rs"]
mod conformal_rate_kept;
#[path = "state_fixtures_extra/cut_at_read.rs"]
mod cut_at_read;
#[path = "state_fixtures_extra/envelope.rs"]
mod envelope;
#[path = "state_fixtures_extra/mod.rs"]
mod extra;
#[path = "state_fixtures_extra/factor_restarted.rs"]
mod factor_restarted;
#[path = "state_fixtures_extra/glm_first_rows.rs"]
mod glm_first_rows;
#[path = "state_fixtures_extra/hac_review.rs"]
mod hac_review;
#[path = "state_fixtures_extra/held_prior.rs"]
mod held_prior;
#[path = "state_fixtures_extra/kept_as_stored.rs"]
mod kept_as_stored;
#[path = "state_fixtures_extra/label_window_bits.rs"]
mod label_window_bits;
#[path = "state_fixtures_extra/like_weight.rs"]
mod like_weight;
#[path = "state_fixtures_extra/moments_seeded.rs"]
mod moments_seeded;
#[path = "state_fixtures_extra/old_horizon.rs"]
mod old_horizon;
#[path = "state_fixtures_extra/pit_seeded.rs"]
mod pit_seeded;
#[path = "state_fixtures_extra/prior_at_read.rs"]
mod prior_at_read;
#[path = "state_fixtures_extra/quantile_center.rs"]
mod quantile_center;
#[path = "state_fixtures_extra/robust_cover.rs"]
mod robust_cover;
#[path = "state_fixtures_extra/warmup_kept.rs"]
mod warmup_kept;
pub(crate) use warmup_kept::{kept_bank, kept_rules_bank, kept_throughout, kept_warmup};
#[path = "state_fixtures_extra/step_back.rs"]
mod step_back_fixtures;
#[path = "state_fixtures_extra/tree_leaves.rs"]
mod tree_leaves;
#[path = "state_fixtures_extra/w2_seeded.rs"]
mod w2_seeded;
#[path = "state_fixtures_extra/zero_weight_clock.rs"]
mod zero_weight_clock;
use extra::{dir, same_within};

/// The `with_windows_profile_units` fixture freezes the harmonic form's
/// sums (hard rule 5: each form held non-empty): a windowed variance's `s`,
/// `s2` to three harmonics (seven entries) and `u`, and an unwindowed mean
/// of two harmonics (`s2` of nine entries, no `u`).
#[test]
fn the_profile_units_fixture_freezes_the_harmonic_sums() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "with_windows_profile_units")
        .expect("the with_windows_profile_units fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    let harm: Vec<_> = all.iter().filter(|(p, _)| p.contains(".harm.")).collect();
    let nonzero = |end: &str| {
        harm.iter()
            .any(|(p, v)| p.ends_with(end) && v.as_f64().is_some_and(|x| x != 0.0))
    };
    assert!(nonzero(".s2.6"), "no variance's sums to 3K in the file");
    assert!(
        nonzero(".s2.8"),
        "no mean's sums of two harmonics in the file"
    );
    assert!(
        harm.iter().any(|(p, _)| p.contains(".u.")),
        "no variance's squared sums in the file"
    );
}

/// The `with_windows_ties` fixture freezes `ties = "prefix"` (task 675) in
/// each place it is written: three kernels', a profile's and the call's
/// formulas', and nowhere in a fixture of the default.
#[test]
fn the_ties_fixture_freezes_the_prefix_kernels() {
    if regenerating() {
        return;
    }
    let ties_of = |name: &str| {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("the {name} fixture"));
        let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
        let mut all = Vec::new();
        leaves(&v, "", &mut all);
        all.iter()
            .filter(|(p, v)| p.ends_with(".ties") && v.as_str() == Some("prefix"))
            .map(|(p, _)| p.clone())
            .collect::<Vec<String>>()
    };
    let held = ties_of("with_windows_ties");
    assert_eq!(
        held.iter().filter(|p| p.contains("kernels.")).count(),
        3,
        "{held:?}"
    );
    assert_eq!(
        held.iter().filter(|p| p.contains("profiles.")).count(),
        1,
        "{held:?}"
    );
    assert!(
        held.iter().any(|p| p.contains("formulas.")),
        "no formula's ties in the file: {held:?}"
    );
    assert_eq!(ties_of("with_windows_extrema").len(), 0);
}

/// The `with_windows_anchors` fixture freezes a windowed queue's anchors
/// per operator (PLAN 584 B4c, WIN-8): in each stack, a row whose operators'
/// sums are anchored at different times.
#[test]
fn the_anchors_fixture_freezes_operators_apart_on_a_row() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "with_windows_anchors")
        .expect("the with_windows_anchors fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for stack in [".front.", ".back."] {
        // A stack's `n` and its anchors, by the path before them.
        let n = all
            .iter()
            .find(|(p, _)| p.contains(stack) && p.ends_with(&format!("{stack}n")))
            .and_then(|(_, v)| v.as_u64())
            .expect("a stack's operator count") as usize;
        assert_eq!(n, 3, "{stack}");
        let at: Vec<f64> = all
            .iter()
            .filter(|(p, _)| p.contains(&format!("{stack}at.")))
            .filter_map(|(_, v)| v.as_f64())
            .collect();
        assert!(
            !at.is_empty() && at.len().is_multiple_of(n),
            "{stack}: {}",
            at.len()
        );
        assert!(
            at.chunks(n).any(|row| row[0] != row[2]),
            "no row of {stack} with its operators anchored apart"
        );
    }
}

/// The `with_windows_cross` fixture freezes every form of a cross
/// operator's state (P1b-5): the open stamp's rows, the rank's stamp
/// before, the neighbors' rows of each side, a reference row seen, and the
/// half-cap warning.
#[test]
fn the_cross_fixture_freezes_every_form_of_its_state() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "with_windows_cross")
        .expect("the with_windows_cross fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for part in [
        ".open_rows.",
        ".prev_rows.",
        ".nb_open.",
        ".nb_prev.",
        ".refs.",
    ] {
        assert!(
            all.iter().any(|(p, v)| p.contains(part) && !v.is_nil()),
            "no {part} held in the file"
        );
    }
    assert!(
        all.iter()
            .any(|(p, v)| p.ends_with(".warned") && v.as_bool() == Some(true)),
        "no warning raised in the file"
    );
}

/// The `with_windows_cross_carry` fixture freezes every form of a carried
/// cross-section's state (task 712): each carried operator's living
/// entries, the open stamp's rows not yet taken under `"left"` and for a
/// rank under `"right"`, and the definitions' `carry`, `max_age` and the
/// new statistics.
#[test]
fn the_carried_cross_fixture_freezes_every_form_of_its_state() {
    if regenerating() {
        return;
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "with_windows_cross_carry")
        .expect("the with_windows_cross_carry fixture");
    let v = rmpv::decode::read_value(&mut unhex(f.state).as_slice()).unwrap();
    let mut all = Vec::new();
    leaves(&v, "", &mut all);
    for part in [".carry.", ".entries.", ".pending.", ".max_age"] {
        assert!(
            all.iter().any(|(p, v)| p.contains(part) && !v.is_nil()),
            "no {part} held in the file"
        );
    }
    for stat in ["min", "max"] {
        assert!(
            all.iter().any(|(_, v)| v.as_str() == Some(stat)),
            "no {stat} statistic in the file"
        );
    }
    // Every carried operator keeps entries: eight, the stamp's own two
    // minima and maxima keeping none.
    let carried = all
        .iter()
        .filter(|(p, _)| p.contains(".carry.") && p.ends_with(".entries.0.0"))
        .count();
    assert_eq!(carried, 8, "{all:?}");
}
