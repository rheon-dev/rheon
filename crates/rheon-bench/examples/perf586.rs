//! PLAN 586's measuring harness (scratch, branch `perf-586`; never merged).
//!
//! One binary, built at each of the round's shas (v2.0.0 `5122b435e`, the
//! head before review 584 `3d174eac1`, v2.1.0 `143eb1f23`) and in two code
//! layouts, from this one file copied into that sha's checkout. It reaches
//! the library only through public entry points that exist at all three:
//! `rheon_bench`'s budget setups and blocks, and `rheon_polars`'s
//! `build_models`, `AnyModel::step_into`, `Bank`. The v2.0.0 build passes
//! `--cfg perf586_<name>` (`v200`, `pre584`, `v210`): 2.0.0 has no bars,
//! poll or state accountant, and pre584 no `held_state` or
//! `state_row_bytes`, which those cfgs leave out. A case's spec that a sha spells otherwise
//! (589's renames) is retried in the old spelling, and the proof says so.
//!
//! ```text
//! perf586 <reps> <suite|ids> [filter...]   = time (ab_583.py's --mode bin calls this form)
//! perf586 time <reps> <suite|ids> [filter...]
//! perf586 loop <case> <seconds>            for Instruments: blocks back to back
//! perf586 allocs <case>                    allocations per row: warm-up and block
//! perf586 state <case> [rows]              state bytes once the case has run `rows` rows
//! perf586 proof <suite|ids>                the reading that shows a case reached its path
//! perf586 list [suite]                     the ids of a suite, one a line
//! ```
//!
//! A suite is `v2` (the 48 cases of 2.0.0), `budget` (every instruction
//! case this sha has), `new` (every case this file adds), `all`, a part
//! (`P1`..`P13`, PLAN 586 section 3's lists) or a comma list of ids. A
//! filter keeps the ids that contain it.
//!
//! The block of a case this file adds runs in `perf586_model_rows` or
//! `perf586_bank_rows`, unmangled so Callgrind's `--toggle-collect` finds
//! them; a budget case runs in its own `rheon_budget_*_rows`.
#![allow(unexpected_cfgs)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use polars::prelude::*;
use rheon_bench::scaling::{BENCH_CELLS, bench_id, rheon_budget_scale_rows, scale_setup};
use rheon_bench::{
    BANK_CASES, CLOCK_CASES, MODEL_CASES, ROWS, WIDE_CASES, WIDE_ROWS, WINDOW_CASES, bank_setup,
    clock_setup, model_setup, rheon_budget_bank_rows, rheon_budget_clock_rows,
    rheon_budget_model_rows, rheon_budget_windows_rows, windows_setup,
};
use rheon_polars::rheon_core::Step;
use rheon_polars::{AnyModel, Bank, Spec, build_models};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// A counting allocator: counts only while `COUNTING` is set, so the timing
// modes pay one relaxed load an allocation.

struct Counting;
static COUNTING: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            CALLS.fetch_add(1, Relaxed);
            BYTES.fetch_add(l.size() as u64, Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            CALLS.fetch_add(1, Relaxed);
            BYTES.fetch_add(l.size() as u64, Relaxed);
        }
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            CALLS.fetch_add(1, Relaxed);
            BYTES.fetch_add(n as u64, Relaxed);
        }
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn count<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    let (c0, b0) = (CALLS.load(Relaxed), BYTES.load(Relaxed));
    COUNTING.store(true, Relaxed);
    let r = f();
    COUNTING.store(false, Relaxed);
    (r, CALLS.load(Relaxed) - c0, BYTES.load(Relaxed) - b0)
}

/// Retired instructions of this process (macOS); 0 elsewhere.
#[cfg(target_os = "macos")]
fn instructions() -> u64 {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as i32,
            libc::RUSAGE_INFO_V4,
            &mut info as *mut _ as *mut libc::rusage_info_t,
        )
    };
    if rc == 0 { info.ri_instructions } else { 0 }
}
#[cfg(not(target_os = "macos"))]
fn instructions() -> u64 {
    0
}

// ---------------------------------------------------------------------------
// The rows of a case this file adds: rheon_bench's generator (Knuth's MMIX
// LCG, integer arithmetic, the same bits everywhere), with the shapes the
// new models need, streamed so a long run never holds its rows.

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        2.0 * self.next() - 1.0
    }
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.next()).sum::<f64>() - 6.0
    }
}

fn step_of(draw: f64) -> f64 {
    0.5 * (1.0 + (4.0 * draw).floor().min(3.0))
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    /// `k` features in `[-1, 1)`, each target linear in them plus noise.
    Linear,
    /// Features around one of three centres six apart (clustering).
    Blobs,
    /// Features around one of `c` centres two apart, the centre's number the target.
    Classes(usize),
    /// Each target a GARCH(1,1) return at `(0.05, 0.15, 0.8)`.
    Garch,
    /// `[reward, arm]` over `arms` arms: the logged arm uniform, the reward
    /// linear in the features plus the arm's offset.
    Bandit(usize),
    /// A positive target, `exp(0.3 fit)` times a uniform on `[0.5, 1.5)`.
    Positive,
    /// A positive target with a season of this many rows: `10 + 2 sin + noise`.
    Seasonal(usize),
    /// `Linear` with each feature on a grid of this many values.
    Grid(usize),
    /// Features uniform in `[-1, 1)`, the label a checkerboard of the first
    /// four over `c` classes (each feature cut in 4), a tenth of the labels
    /// uniform: a tree keeps finding splits.
    Checker(usize),
}

struct Gen {
    shape: Shape,
    k: usize,
    m: usize,
    g: Lcg,
    i: usize,
    clock: f64,
    garch: Vec<(f64, f64)>,
    /// Each target's value missing with this probability.
    miss: f64,
    /// Each row's weight 0 with this probability (a `w` column).
    zero_weight: f64,
    /// A session column `s`, a new session every this many rows (0: none).
    session_rows: usize,
    /// The spec names no clock: a model case steps each row 1 after the
    /// last (0 for the first), as the bank steps a row clock. The frame
    /// still carries `t`, unread.
    row_clock: bool,
}

#[derive(Default)]
struct Rows {
    k: usize,
    m: usize,
    x: Vec<f64>,
    y: Vec<Option<f64>>,
    d: Vec<f64>,
    t: Vec<f64>,
    w: Vec<f64>,
    s: Vec<i64>,
}

impl Rows {
    fn len(&self) -> usize {
        self.d.len()
    }
    fn row(&self, i: usize) -> (&[f64], &[Option<f64>], f64, f64) {
        (
            &self.x[i * self.k..(i + 1) * self.k],
            &self.y[i * self.m..(i + 1) * self.m],
            self.d[i],
            self.w[i],
        )
    }
    fn frame(&self, c: &Case) -> DataFrame {
        let n = self.len();
        let mut cols: Vec<Column> = (0..self.k)
            .map(|j| {
                let v: Vec<f64> = (0..n).map(|i| self.x[i * self.k + j]).collect();
                Column::new(format!("x{j}").into(), v)
            })
            .collect();
        cols.extend((0..self.m).map(|j| {
            let v: Vec<Option<f64>> = (0..n).map(|i| self.y[i * self.m + j]).collect();
            let name = if matches!(c.shape, Shape::Bandit(_)) {
                ["reward", "arm"][j].to_string()
            } else {
                format!("y{j}")
            };
            Column::new(name.into(), v)
        }));
        cols.push(Column::new("t".into(), self.t.clone()));
        if c.weighted {
            cols.push(Column::new("w".into(), self.w.clone()));
        }
        if !self.s.is_empty() {
            cols.push(Column::new("s".into(), self.s.clone()));
        }
        DataFrame::new_infer_height(cols).expect("columns of one length")
    }
}

impl Gen {
    fn new(c: &Case, k: usize, m: usize) -> Self {
        Gen {
            shape: c.shape,
            k,
            m,
            g: Lcg(7),
            i: 0,
            clock: 1_000.0,
            garch: vec![(1.0, 0.0); m],
            miss: c.miss,
            zero_weight: c.zero_weight,
            session_rows: c.session_rows,
            row_clock: c.spec.get("clock").is_none(),
        }
    }

    fn rows(&mut self, n: usize) -> Rows {
        let (k, m) = (self.k, self.m);
        let mut r = Rows {
            k,
            m,
            ..Rows::default()
        };
        let g = &mut self.g;
        for _ in 0..n {
            let row = r.x.len();
            let mut ys: Vec<f64> = Vec::with_capacity(m);
            match self.shape {
                Shape::Linear | Shape::Positive | Shape::Seasonal(_) => {
                    r.x.extend((0..k).map(|_| g.signed()))
                }
                Shape::Grid(levels) => r.x.extend(
                    (0..k).map(|_| 2.0 * (levels as f64 * g.next()).floor() / levels as f64 - 1.0),
                ),
                Shape::Blobs => {
                    let label = (3.0 * g.next()).floor() as usize;
                    r.x.extend((0..k).map(|j| g.signed() + if j % 3 == label { 6.0 } else { 0.0 }));
                }
                Shape::Classes(c) => {
                    let label = ((c as f64 * g.next()).floor() as usize).min(c - 1);
                    r.x.extend((0..k).map(|j| g.signed() + if j % c == label { 2.0 } else { 0.0 }));
                    ys.extend((0..m).map(|_| label as f64));
                }
                Shape::Checker(c) => {
                    r.x.extend((0..k).map(|_| g.signed()));
                    let cell: usize = r.x[row..row + k.min(4)]
                        .iter()
                        .map(|v| ((v + 1.0) * 2.0).floor() as usize)
                        .sum();
                    let noisy = g.next() < 0.1;
                    let draw = ((c as f64 * g.next()).floor() as usize).min(c - 1);
                    let label = if noisy { draw } else { cell % c };
                    ys.extend((0..m).map(|_| label as f64));
                }
                Shape::Garch => {
                    r.x.extend((0..k).map(|_| g.signed()));
                    for (s, e) in self.garch.iter_mut() {
                        *s = 0.05 + 0.15 * *e * *e + 0.8 * *s;
                        *e = (*s).sqrt() * g.normal();
                        ys.push(*e);
                    }
                }
                Shape::Bandit(arms) => {
                    r.x.extend((0..k).map(|_| g.signed()));
                    let arm = ((arms as f64 * g.next()).floor() as usize).min(arms - 1);
                    let fit: f64 = r.x[row..]
                        .iter()
                        .enumerate()
                        .map(|(j, v)| v / (j + 1) as f64)
                        .sum();
                    ys.push(fit + 0.5 * arm as f64 + 0.3 * g.signed());
                    ys.push(arm as f64);
                }
            }
            let fit: f64 = r.x[row..]
                .iter()
                .enumerate()
                .map(|(j, v)| v / (j + 1) as f64)
                .sum();
            match self.shape {
                Shape::Linear | Shape::Grid(_) => {
                    let (level, noise) = if k == 0 { (0.05, 1.0) } else { (0.5, 0.3) };
                    ys.extend((0..m).map(|j| level + fit + j as f64 + noise * g.signed()));
                }
                Shape::Blobs => {
                    ys.extend((0..m).map(|j| 0.5 + fit + j as f64 + 0.3 * g.signed()));
                }
                Shape::Positive => {
                    ys.extend((0..m).map(|_| (0.3 * fit).exp() * (0.5 + g.next())));
                }
                Shape::Seasonal(p) => {
                    let phase = 2.0 * std::f64::consts::PI * (self.i % p) as f64 / p as f64;
                    ys.extend(
                        (0..m).map(|j| 10.0 + j as f64 + 2.0 * phase.sin() + 0.3 * g.signed()),
                    );
                }
                _ => {}
            }
            for v in ys {
                let missing = self.miss > 0.0 && g.next() < self.miss;
                r.y.push((!missing).then_some(v));
            }
            let w = if self.zero_weight > 0.0 && g.next() < self.zero_weight {
                0.0
            } else {
                1.0
            };
            r.w.push(w);
            let drawn = if self.i == 0 { 0.0 } else { step_of(g.next()) };
            let step = match (self.row_clock, self.i) {
                (false, _) => drawn,
                (true, 0) => 0.0,
                (true, _) => 1.0,
            };
            self.clock += step;
            r.d.push(step);
            r.t.push(self.clock);
            if let Some(session) = self.i.checked_div(self.session_rows) {
                r.s.push(session as i64);
            }
            self.i += 1;
        }
        r
    }
}

// ---------------------------------------------------------------------------
// The cases this file adds.

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    /// `AnyModel::step_into`, a row at a time, as the bank steps a model.
    Model,
    /// `Bank::fit_predict` of the block as one frame: the spec-level outputs
    /// (standard errors, scores, conformal, drift, tests) live in the bank's
    /// stream, not in the model.
    Bank,
}

struct Case {
    id: &'static str,
    part: &'static str,
    mode: Mode,
    spec: Value,
    shape: Shape,
    warm: usize,
    block: usize,
    miss: f64,
    zero_weight: f64,
    weighted: bool,
    session_rows: usize,
    /// What the case is beside: its plain case (a budget id or another of these).
    beside: &'static str,
}

fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|j| format!("{prefix}{j}")).collect()
}

/// `rheon_bench`'s `fit`: one target, `k` features, a decay of 1,000 on the clock.
fn fit(model: Value, k: usize) -> Value {
    json!({
        "name": "m",
        "model": model,
        "targets": ["y0"],
        "features": names("x", k),
        "clock": "t",
        "half_life": 1000.0,
        "gap_cap": 100.0,
        "min_weight": k as f64,
    })
}

fn without(mut v: Value, keys: &[&str]) -> Value {
    let o = v.as_object_mut().expect("an object");
    for k in keys {
        o.remove(*k);
    }
    v
}

/// No decay: `half_life` infinite.
fn inf(mut v: Value) -> Value {
    v["half_life"] = json!("inf");
    v
}

fn untargeted(model: Value, k: usize) -> Value {
    without(fit(model, k), &["targets", "min_weight"])
}

/// `rheon_bench`'s `four`: four features, no target, a decay where asked.
fn four(model: Value, decays: bool) -> Value {
    let mut s = json!({
        "name": "m",
        "model": model,
        "features": names("x", 4),
        "clock": "t",
        "gap_cap": 100.0,
    });
    if decays {
        s["half_life"] = json!(1000.0);
    }
    s
}

fn with(mut v: Value, extra: Value) -> Value {
    for (k, x) in extra.as_object().expect("an object") {
        v[k] = x.clone();
    }
    v
}

fn case(id: &'static str, part: &'static str, mode: Mode, spec: Value, shape: Shape) -> Case {
    Case {
        id,
        part,
        mode,
        spec,
        shape,
        warm: 2_000,
        block: ROWS,
        miss: 0.0,
        zero_weight: 0.0,
        weighted: false,
        session_rows: 0,
        beside: "",
    }
}

impl Case {
    fn warm(mut self, n: usize) -> Self {
        self.warm = n;
        self
    }
    fn beside(mut self, b: &'static str) -> Self {
        self.beside = b;
        self
    }
}

/// Every case this file adds, by PLAN 586's id.
const NEW_IDS: &[&str] = &[
    // P1 glm
    "glm_poisson_k4",
    "glm_poisson_k9",
    "glm_gamma_inverse_k20",
    "glm_tweedie15_k20",
    "glm_binomial_k20",
    // P2 change points
    "bocpd_nb_hazard",
    "bocpd_clock_hazard",
    "bocpd_noprune",
    "bref_ewridge_k5",
    "drift_page_hinkley",
    "drift_cusum",
    "drift_adwin",
    "drift_ddm",
    "drift_eddm",
    "drift_kswin",
    "corrchange_window_clock",
    // P3 state space
    "kalman_prior_loglik_mahal_k20",
    // P4 decisions, trees, forests
    "bandit_linucb_k4",
    "bandit_linucb_k4_nodecay",
    "bandit_linucb_k21",
    "bandit_linucb_k21_nodecay",
    "bandit_thompson_k21",
    "bandit_thompson_k21_nodecay",
    "bandit_eps_greedy_k21",
    "bandit_eps_greedy_k21_nodecay",
    "htc_at_cap",
    "hst",
    "rcf",
    "krls_sliding",
    // P5 time series
    "holt_seasonal_add",
    "holt_seasonal_mul_damped",
    "holt_h5",
    "holt_3targets_misses",
    "spectral_lombscargle",
    // P7 latent classes
    "hmm_k20",
    "hmm_smooth_lag",
    "hmm_spherical",
    "gmm_diag_k4",
    "gmm_full_k4",
    "kmeans_fixed_centers",
    "ew_class_priors",
    "dist_fit_normal",
    "dist_fit_t",
    "dist_fit_skewt",
    "dist_fit_ged",
    "dist_fit_jsu",
    "dist_fit_nig",
    // P8 multivariate
    "dep_mi",
    "dep_spearman",
    "dep_kendall",
    "dep_xi",
    "dep_decay",
    "ew_cov_oas",
    "ew_cov_fixed_shrink",
    "ew_class_lw",
    "ew_cov_raw_loglik",
    "pca_oja",
    "pca_ccipca",
    "deco_bounded",
    "deco_blocks",
    // P9 volatility and events
    "garch_egarch",
    "garch_gjr",
    "garch_skewt",
    "garch_start",
    "garch_h5",
    "realized_kernel",
    "realized_tsrv",
    "hawkes_window_events10",
    // P11b bank inputs
    "bank_zero_weight_10pct",
    "bank_null_target_10pct",
    // P12a linear-model features (model level)
    "ewridge_constraints_k20",
    "rls_constraints",
    "ewridge_qp_bounds_k20",
    "ewridge_evidence",
    "lasso_positive",
    "lasso_window",
    "huber_tukey",
    "pa_averaged",
    "sgd_l1",
    "ftrl_standardize",
    // P12a (bank level), each beside its bank reference
    "bref_ewridge_k5_inf",
    "bref_ewridge_k20",
    "bref_huber_k20",
    "bref_quantile_k20",
    "ewridge_hc2_k20",
    "huber_se_k20",
    "quantile_hs_se_k20",
    "ewridge_cluster_se",
    "ewridge_scores_k20",
    "ewridge_conformal_multi",
    "ewridge_arch_lm",
    "ewridge_white",
    "ewridge_influence",
    // P13 sketches
    "ddsketch_at_cap",
    "audit_hll",
    "audit_hll_window_rows",
    "audit_hll_window_clock",
    "isotonic_values_100",
    "isotonic_values_1000",
    "isotonic_values_6000",
    "isotonic_values_8000",
];

fn new_case(id: &str) -> Option<Case> {
    use Mode::{Bank as B, Model as M};
    let lin = Shape::Linear;
    let id: &'static str = NEW_IDS.iter().find(|&&c| c == id)?;
    let c = match id {
        // ---- P1: glm's families and the exact step's curve in k
        "glm_poisson_k4" => case(id, "P1", M, fit(json!({"type": "glm"}), 4), Shape::Classes(3)),
        "glm_poisson_k9" => case(id, "P1", M, fit(json!({"type": "glm"}), 9), Shape::Classes(3)),
        "glm_gamma_inverse_k20" => case(
            id,
            "P1",
            M,
            fit(json!({"type": "glm", "family": "gamma", "link": "inverse"}), 20),
            Shape::Positive,
        ),
        "glm_tweedie15_k20" => case(
            id,
            "P1",
            M,
            fit(json!({"type": "glm", "family": "tweedie", "var_power": 1.5}), 20),
            Shape::Classes(3),
        ),
        "glm_binomial_k20" => case(
            id,
            "P1",
            M,
            fit(json!({"type": "glm", "family": "binomial"}), 20),
            Shape::Classes(2),
        ),
        // ---- P2: bocpd's hazards, the drift detectors, corrchange on a clock
        "bocpd_nb_hazard" => case(
            id,
            "P2",
            M,
            four(
                json!({"type": "bocpd", "prune_below": 1e-6, "max_run": 200,
                       "hazard_kind": "neg_binomial", "hazard_k": 2, "hazard_p": 0.01}),
                false,
            ),
            Shape::Blobs,
        )
        .beside("bocpd"),
        "bocpd_clock_hazard" => case(
            id,
            "P2",
            M,
            four(
                json!({"type": "bocpd", "prune_below": 1e-6, "max_run": 200, "hazard": 250.0}),
                false,
            ),
            Shape::Blobs,
        )
        .beside("bocpd"),
        "bocpd_noprune" => case(
            id,
            "P2",
            M,
            four(json!({"type": "bocpd", "prune_below": 0.0, "max_run": 200}), false),
            Shape::Blobs,
        )
        .beside("bocpd"),
        "bref_ewridge_k5" => case(id, "P2", B, fit(json!({"type": "ewridge"}), 5), lin),
        "drift_page_hinkley" | "drift_cusum" | "drift_adwin" | "drift_ddm" | "drift_eddm"
        | "drift_kswin" => {
            let kind = &id["drift_".len()..];
            let mut s = with(
                fit(json!({"type": "ewridge"}), 5),
                json!({"emit_drift": true, "drift_kind": kind}),
            );
            if matches!(kind, "page_hinkley" | "cusum") {
                // the clocked detectors sum excess times the clock step:
                // their threshold is in clock units
                s["drift_threshold"] = json!(50.0);
            }
            if matches!(kind, "ddm" | "eddm") {
                // the binary detectors read an error: a residual past 0.2 in the
                // target's units (about a third of rows; the noise is 0.3
                // uniform). `error_above_sigma` came with review 584, and
                // pre584's default (infinity) counts no errors at all.
                s["drift_options"] = json!({"error_above": 0.2});
            }
            case(id, "P2", B, s, lin).beside("bref_ewridge_k5")
        }
        "corrchange_window_clock" => case(
            id,
            "P2",
            M,
            four(
                json!({"type": "corrchange", "kind": "window", "window_size": 125.0,
                       "n_perm": 100, "permute_every": 312.5}),
                false,
            ),
            lin,
        )
        .beside("corrchange_window_w100"),
        // ---- P3
        "kalman_prior_loglik_mahal_k20" => case(
            id,
            "P3",
            M,
            fit(
                json!({"type": "kalman", "coef_half_life": 2000.0,
                       "coef_prior": [vec![0.0; 21]], "emit_loglik": true, "emit_mahal": true}),
                20,
            ),
            lin,
        )
        .beside("kalman"),
        // ---- P4: the bandit (each policy; under a decay and without), trees, forests, krls
        "bandit_linucb_k4" | "bandit_linucb_k4_nodecay" | "bandit_linucb_k21"
        | "bandit_linucb_k21_nodecay" | "bandit_thompson_k21" | "bandit_thompson_k21_nodecay"
        | "bandit_eps_greedy_k21" | "bandit_eps_greedy_k21_nodecay" => {
            let k = if id.contains("_k4") { 4 } else { 21 };
            let policy = if id.contains("linucb") {
                "linucb"
            } else if id.contains("thompson") {
                "lints"
            } else {
                "epsilon_greedy"
            };
            let mut s = fit(
                json!({"type": "bandit", "arms": ["a", "b", "c"], "policy": policy, "seed": 7}),
                k,
            );
            s["targets"] = json!(["reward", "arm"]);
            s["min_weight"] = json!(0.0);
            if id.ends_with("_nodecay") {
                s["half_life"] = json!("inf");
            }
            case(id, "P4", M, s, Shape::Bandit(3)).beside("rls")
        }
        // The classifier's tree grown to its default cap of 256 KiB in the
        // warm-up: a short grace period, a loose split bound, 50,000 rows.
        "htc_at_cap" => {
            let s = without(
                fit(
                    json!({"type": "hoeffding_tree_classifier", "classes": ["0", "1", "2"],
                           "grace_period": 20.0, "delta": 0.01, "tau": 0.25}),
                    8,
                ),
                &["half_life", "min_weight"],
            );
            case(id, "P4", M, s, Shape::Checker(3))
                .warm(50_000)
                .beside("hoeffding_tree_classifier")
        }
        "hst" => case(
            id,
            "P4",
            M,
            without(untargeted(json!({"type": "half_space_trees", "seed": 7}), 4), &["half_life"]),
            lin,
        ),
        "rcf" => case(
            id,
            "P4",
            M,
            without(untargeted(json!({"type": "random_cut_forest", "seed": 7}), 4), &["half_life"]),
            lin,
        ),
        "krls_sliding" => {
            let s = with(
                fit(json!({"type": "krls", "window_rows": 200}), 5),
                json!({"half_life": "inf"}),
            );
            case(id, "P4", M, without(s, &["min_weight"]), lin).beside("krls")
        }
        // ---- P5: holt's season, damping, horizons and missing targets; Lomb-Scargle
        // A season on an irregular clock never starts (2.1.0: below_min_weight on
        // all 3,000 rows, its heuristic start reads a season of rows on the
        // grid), so the seasonal cases run on a row clock.
        "holt_seasonal_add" => case(
            id,
            "P5",
            M,
            without(
                fit(json!({"type": "holt", "seasonal": "add", "seasonal_periods": 24, "start": "heuristic"}), 0),
                &["min_weight", "clock", "gap_cap"],
            ),
            Shape::Seasonal(24),
        )
        .beside("holt"),
        "holt_seasonal_mul_damped" => case(
            id,
            "P5",
            M,
            without(
                fit(
                    json!({"type": "holt", "seasonal": "mul", "seasonal_periods": 24,
                           "damping_half_life": 50.0, "start": "heuristic"}),
                    0,
                ),
                &["min_weight", "clock", "gap_cap"],
            ),
            Shape::Seasonal(24),
        )
        .beside("holt"),
        "holt_h5" => case(
            id,
            "P5",
            M,
            without(
                fit(json!({"type": "holt", "forecast_spans": [1.0, 2.0, 3.0, 4.0, 5.0]}), 0),
                &["min_weight"],
            ),
            lin,
        )
        .beside("holt"),
        "holt_3targets_misses" => {
            let mut s = without(fit(json!({"type": "holt"}), 0), &["min_weight"]);
            s["targets"] = json!(["y0", "y1", "y2"]);
            let mut c = case(id, "P5", M, s, lin).beside("holt");
            c.miss = 0.1;
            c
        }
        "spectral_lombscargle" => {
            let periods: Vec<f64> = (0..16).map(|k| 2.0 + k as f64).collect();
            let s = without(
                fit(
                    json!({"type": "spectral", "periods": periods, "method": "lomb_scargle"}),
                    0,
                ),
                &["min_weight"],
            );
            case(id, "P5", M, s, lin).beside("spectral")
        }
        // ---- P7: hmm's options, gmm, kmeans' fixed centres, ew_class' priors, dist_fit
        "hmm_k20" => {
            let mut s = four(
                json!({"type": "hmm", "n_components": 2, "precision_prior": 1.0}),
                true,
            );
            s["features"] = json!(names("x", 20));
            case(id, "P7", M, s, Shape::Blobs).beside("hmm")
        }
        "hmm_smooth_lag" => case(
            id,
            "P7",
            M,
            four(
                json!({"type": "hmm", "n_components": 2, "precision_prior": 1.0, "smooth_lag": 10}),
                true,
            ),
            Shape::Blobs,
        )
        .beside("hmm"),
        "hmm_spherical" => case(
            id,
            "P7",
            M,
            four(
                json!({"type": "hmm", "n_components": 2, "precision_prior": 1.0,
                       "covariance_type": "spherical"}),
                true,
            ),
            Shape::Blobs,
        )
        .beside("hmm"),
        "gmm_diag_k4" | "gmm_full_k4" => {
            let cov = if id == "gmm_diag_k4" { "diag" } else { "full" };
            case(
                id,
                "P7",
                M,
                four(
                    json!({"type": "gmm", "n_components": 3, "covariance_type": cov, "seed": 7}),
                    true,
                ),
                Shape::Blobs,
            )
            .beside("kmeans")
        }
        "kmeans_fixed_centers" => case(
            id,
            "P7",
            M,
            four(
                json!({"type": "kmeans", "n_clusters": 3,
                       "centers": [[6.0, 0.0, 0.0, 6.0], [0.0, 6.0, 0.0, 0.0], [0.0, 0.0, 6.0, 0.0]],
                       "emit_distances": true, "emit_inertia": true}),
                true,
            ),
            Shape::Blobs,
        )
        .beside("kmeans"),
        "ew_class_priors" => {
            let s = without(
                fit(
                    json!({"type": "ew_class", "classes": ["0", "1", "2"], "precision_prior": 1.0,
                           "priors": [0.2, 0.3, 0.5]}),
                    20,
                ),
                &["min_weight"],
            );
            case(id, "P7", M, s, Shape::Classes(3)).beside("ew_class")
        }
        "dist_fit_normal" | "dist_fit_t" | "dist_fit_skewt" | "dist_fit_ged" | "dist_fit_jsu"
        | "dist_fit_nig" => {
            let family = match &id["dist_fit_".len()..] {
                "jsu" => "johnsonsu",
                f => f,
            };
            let s = json!({
                "name": "m",
                "model": {"type": "dist_fit", "family": family},
                "targets": ["y0"],
                "features": [],
                "clock": "t",
                "half_life": 1000.0,
                "gap_cap": 100.0,
            });
            case(id, "P7", M, s, Shape::Garch)
        }
        // ---- P8: dependence one measure at a time, shrinkage, pca's methods, deco's options
        "dep_mi" | "dep_spearman" | "dep_kendall" | "dep_xi" | "dep_decay" => {
            // each measure with the settings it takes: the bins for the mutual
            // informations, the rank cadence for spearman and xi; a decay (no
            // window) only for the informations, which take one
            let measure = &id["dep_".len()..];
            let mut model = match measure {
                "mi" => json!({"type": "dependence", "measures": ["mi", "mi_mm"],
                               "bins": 16, "bin_warm_rows": 50}),
                // under a decay "mi" alone: pre584 refuses Miller-Madow with a decay
                "decay" => json!({"type": "dependence", "measures": ["mi"],
                                  "bins": 16, "bin_warm_rows": 50}),
                "spearman" | "xi" => json!({"type": "dependence", "measures": [measure],
                                            "rank_every_rows": 10}),
                _ => json!({"type": "dependence", "measures": [measure]}),
            };
            let mut s = fit(Value::Null, 10);
            if measure != "decay" {
                model["window_rows"] = json!(200);
                s["half_life"] = json!("inf");
            }
            s["model"] = model;
            case(id, "P8", M, without(s, &["min_weight"]), lin).beside("dependence")
        }
        "ew_cov_oas" | "ew_cov_fixed_shrink" | "ew_cov_raw_loglik" => {
            let model = match id {
                "ew_cov_oas" => json!({"type": "ew_cov", "shrinkage": "oas"}),
                "ew_cov_fixed_shrink" => json!({"type": "ew_cov", "shrinkage": 0.1}),
                _ => json!({"type": "ew_cov", "stats": ["raw_cov", "loglik"], "precision_prior": 1e-6}),
            };
            case(id, "P8", M, untargeted(model, 5), lin).beside("ew_cov_k5")
        }
        "ew_class_lw" => {
            let s = without(
                fit(
                    json!({"type": "ew_class", "classes": ["0", "1", "2"], "precision_prior": 1.0,
                           "shrinkage": "ledoit_wolf"}),
                    20,
                ),
                &["min_weight"],
            );
            case(id, "P8", M, s, Shape::Classes(3)).beside("ew_class")
        }
        "pca_oja" | "pca_ccipca" => {
            let method = &id["pca_".len()..];
            case(
                id,
                "P8",
                M,
                untargeted(json!({"type": "pca", "n_components": 1, "method": method}), 20),
                Shape::Classes(2),
            )
            .beside("pca")
        }
        "deco_bounded" => case(
            id,
            "P8",
            M,
            untargeted(json!({"type": "deco", "level": "bounded"}), 20),
            lin,
        )
        .beside("deco"),
        "deco_blocks" => {
            let blocks = json!([["a", names("x", 20)[..10].to_vec()], ["b", names("x", 20)[10..].to_vec()]]);
            case(
                id,
                "P8",
                M,
                untargeted(json!({"type": "deco", "blocks": blocks}), 20),
                lin,
            )
            .beside("deco")
        }
        // ---- P9: garch's processes, innovations, start and horizons; the realized terms
        "garch_egarch" | "garch_gjr" | "garch_skewt" | "garch_start" | "garch_h5" => {
            let mut model = json!({"type": "garch", "warm_rows": 500});
            match id {
                "garch_egarch" => model["vol"] = json!("egarch"),
                "garch_gjr" => model["vol"] = json!("gjr"),
                "garch_skewt" => model["dist"] = json!("skewt"),
                "garch_h5" => model["forecast_rows"] = json!([1, 2, 3, 4, 5]),
                _ => {}
            }
            let s = json!({"name": "m", "model": model, "targets": ["y0"], "features": []});
            let c = case(id, "P9", M, s, Shape::Garch).beside("garch");
            // The start's cost: no warm-up, so the block holds the start's 500
            // rows, its fit, and 500 rows after it.
            if id == "garch_start" { c.warm(0) } else { c }
        }
        "realized_kernel" | "realized_tsrv" => {
            let terms = if id == "realized_kernel" {
                json!([{"name": "rk", "kernel": "parzen", "bandwidth": 20, "flat_top": true}])
            } else {
                // two-scale: the 1-step term and the 10-step one it is composed from
                json!([{"name": "rv", "powers": [2.0]}, {"name": "sub", "powers": [2.0], "scale": 10}])
            };
            let s = json!({
                "name": "m",
                "model": {"type": "power_variation", "terms": terms},
                "targets": ["y0", "y1"],
                "features": [],
                "clock": "t",
                "half_life": 1000.0,
                "gap_cap": 100.0,
            });
            case(id, "P9", M, s, lin).beside("power_variation")
        }
        "hawkes_window_events10" => {
            let s = json!({
                "name": "m",
                "model": {"type": "hawkes", "kernel_decays": [0.5, 2.0, 8.0], "window_events": 10},
                "targets": ["y0"],
                "features": [],
                "clock": "t",
                "half_life": "inf",
                "gap_cap": 100.0,
            });
            case(id, "P9", M, s, lin).beside("hawkes")
        }
        // ---- P11b: the bank's inputs: 10% zero-weight rows, 10% null targets
        "bank_zero_weight_10pct" => {
            let s = with(fit(json!({"type": "ewridge"}), 5), json!({"weight": "w"}));
            let mut c = case(id, "P11b", B, s, lin).beside("bref_ewridge_k5");
            c.zero_weight = 0.1;
            c.weighted = true;
            c
        }
        "bank_null_target_10pct" => {
            let mut c = case(id, "P11b", B, fit(json!({"type": "ewridge"}), 5), lin)
                .beside("bref_ewridge_k5");
            c.miss = 0.1;
            c
        }
        // ---- P12a, model level: each beside its 2.0.0 case
        "ewridge_constraints_k20" => {
            let mut row = vec![0.0; 20];
            row[0] = 1.0;
            row[1] = 1.0;
            case(
                id,
                "P12a",
                M,
                fit(json!({"type": "ewridge", "constraints": {"matrix": [row], "rhs": [1.5]}}), 20),
                lin,
            )
            .beside("ewridge_k20")
        }
        "rls_constraints" => {
            let mut row = vec![0.0; 20];
            row[0] = 1.0;
            row[1] = 1.0;
            case(
                id,
                "P12a",
                M,
                fit(
                    json!({"type": "rls", "delta": 1.0, "constraints": {"matrix": [row], "rhs": [1.5]}}),
                    20,
                ),
                lin,
            )
            .beside("rls")
        }
        // The first slope (1.0) past its bound: an active set of one.
        "ewridge_qp_bounds_k20" => case(
            id,
            "P12a",
            M,
            fit(json!({"type": "ewridge", "coef_min": -0.5, "coef_max": 0.5}), 20),
            lin,
        )
        .beside("ewridge_k20"),
        "ewridge_evidence" => case(
            id,
            "P12a",
            M,
            fit(json!({"type": "ewridge", "evidence": true}), 20),
            lin,
        )
        .beside("ewridge_k20"),
        "lasso_positive" => case(
            id,
            "P12a",
            M,
            fit(json!({"type": "lasso", "penalties": [0.1, 0.01, 0.0], "positive": true}), 20),
            lin,
        )
        .beside("lasso_k20"),
        "lasso_window" => case(
            id,
            "P12a",
            M,
            fit(
                json!({"type": "lasso", "penalties": [0.1, 0.01, 0.0], "window_size": 1250.0}),
                20,
            ),
            lin,
        )
        .beside("lasso_k20"),
        "huber_tukey" => case(
            id,
            "P12a",
            M,
            fit(json!({"type": "huber", "norm": "tukey"}), 20),
            lin,
        )
        .beside("huber_k20"),
        "pa_averaged" => case(
            id,
            "P12a",
            M,
            fit(json!({"type": "pa", "average": true}), 20),
            lin,
        )
        .beside("pa"),
        "sgd_l1" => case(
            id,
            "P12a",
            M,
            fit(json!({"type": "sgd", "learning_rate": 0.01, "l1": 0.001}), 20),
            lin,
        )
        .beside("sgd"),
        "ftrl_standardize" => case(
            id,
            "P12a",
            M,
            fit(json!({"type": "ftrl", "standardize": true}), 20),
            lin,
        )
        .beside("ftrl"),
        // ---- P12a, bank level: the stream's outputs, each beside a plain bank
        // case of the same spec. All without a decay: under a half-life of
        // 1,000 the robust SEs, ARCH LM, White and influence are null on every
        // row (2.1.0 wheel and this harness alike; P0's note for P12a), so a
        // decayed case would time a path that writes nothing.
        "bref_ewridge_k5_inf" => case(id, "P12a", B, inf(fit(json!({"type": "ewridge"}), 5)), lin),
        "bref_ewridge_k20" => case(id, "P12a", B, inf(fit(json!({"type": "ewridge"}), 20)), lin),
        "bref_huber_k20" => case(id, "P12a", B, inf(fit(json!({"type": "huber"}), 20)), lin),
        "bref_quantile_k20" => case(
            id,
            "P12a",
            B,
            inf(fit(json!({"type": "quantile", "quantile": 0.5}), 20)),
            lin,
        ),
        "ewridge_hc2_k20" => case(
            id,
            "P12a",
            B,
            inf(with(
                fit(json!({"type": "ewridge"}), 20),
                json!({"emit_robust_se": true, "robust_se_types": ["hc0", "hc2"]}),
            )),
            lin,
        )
        .beside("bref_ewridge_k20"),
        // huber's M-estimator sandwich and quantile's Hall-Sheather SE are
        // their `emit_robust_se` (se_coef_hc0)
        "huber_se_k20" => case(
            id,
            "P12a",
            B,
            inf(with(fit(json!({"type": "huber"}), 20), json!({"emit_robust_se": true}))),
            lin,
        )
        .beside("bref_huber_k20"),
        "quantile_hs_se_k20" => case(
            id,
            "P12a",
            B,
            inf(with(
                fit(json!({"type": "quantile", "quantile": 0.5}), 20),
                json!({"emit_robust_se": true}),
            )),
            lin,
        )
        .beside("bref_quantile_k20"),
        // Each session a cluster: a new session every 50 rows, a clock step
        // of 1 at each change.
        "ewridge_cluster_se" => {
            let s = inf(with(
                fit(json!({"type": "ewridge"}), 20),
                json!({"emit_robust_se": true, "robust_se_types": ["cluster"], "session": "s",
                       "session_gap": 1.0}),
            ));
            let mut c = case(id, "P12a", B, s, lin).beside("bref_ewridge_k20");
            c.session_rows = 50;
            c
        }
        "ewridge_scores_k20" => case(
            id,
            "P12a",
            B,
            inf(with(
                fit(json!({"type": "ewridge"}), 20),
                json!({"emit_metrics": ["ic", "r2", "hit_rate", "mae", "pinball"],
                       "metric_quantiles": [0.1, 0.5, 0.9]}),
            )),
            lin,
        )
        .beside("bref_ewridge_k20"),
        "ewridge_conformal_multi" => case(
            id,
            "P12a",
            B,
            inf(with(
                fit(json!({"type": "ewridge"}), 20),
                json!({"conformal": [0.8, 0.9, 0.95], "conformal_symmetric": false,
                       "emit_conformal_p": true}),
            )),
            lin,
        )
        .beside("bref_ewridge_k20"),
        "ewridge_arch_lm" => case(
            id,
            "P12a",
            B,
            inf(with(fit(json!({"type": "ewridge"}), 5), json!({"emit_arch_lm": true}))),
            lin,
        )
        .beside("bref_ewridge_k5_inf"),
        "ewridge_white" => case(
            id,
            "P12a",
            B,
            inf(with(fit(json!({"type": "ewridge"}), 5), json!({"emit_white": true}))),
            lin,
        )
        .beside("bref_ewridge_k5_inf"),
        "ewridge_influence" => case(
            id,
            "P12a",
            B,
            inf(with(
                fit(json!({"type": "ewridge"}), 5),
                json!({"emit_cooks_distance": true, "emit_dfbetas": true}),
            )),
            lin,
        )
        .beside("bref_ewridge_k5_inf"),
        // ---- P13: ddsketch collapsing at its cap, HyperLogLog++, isotonic's growth
        // At 8 KiB the sketch sits at its cap (8,184 bytes held) and collapses its
        // lowest buckets: the 5% level is withheld every row, the others read. At
        // 4 KiB every level collapsed and the case predicted nothing.
        "ddsketch_at_cap" => {
            let s = json!({
                "name": "m",
                "model": {"type": "ddsketch", "quantiles": [0.05, 0.25, 0.95],
                          "relative_accuracy": 0.0005, "max_state_bytes": 8192},
                "targets": ["y0"],
                "features": [],
            });
            case(id, "P13", M, s, Shape::Garch).beside("ddsketch")
        }
        "audit_hll" | "audit_hll_window_rows" | "audit_hll_window_clock" => {
            let mut model = json!({"type": "audit", "distinct_precision": 12});
            match id {
                "audit_hll_window_rows" => model["distinct_window_rows"] = json!(500),
                "audit_hll_window_clock" => model["distinct_window_size"] = json!(625.0),
                _ => {}
            }
            let s = json!({
                "name": "m",
                "model": model,
                "features": ["x0"],
                "clock": "t",
                "gap_cap": 100.0,
            });
            case(id, "P13", M, s, lin).beside("audit_continuous")
        }
        // One feature on a grid of n values, no window: every value learned,
        // so each row's pass is over n pools. 6,000 values (about 240 KB) sit
        // under the default cap of 256 KiB; 8,000 pass it, and the model
        // refuses its rows there (its proof shows state_over_cap): that case
        // times the refusal, not the pass.
        "isotonic_values_100" | "isotonic_values_1000" | "isotonic_values_6000"
        | "isotonic_values_8000" => {
            let n: usize = id["isotonic_values_".len()..].parse().expect("a count");
            let s = without(
                fit(json!({"type": "isotonic", "out_of_bounds": "clip"}), 1),
                &["min_weight"],
            );
            case(id, "P13", M, s, Shape::Grid(n))
                .warm(2_000 + 5 * n)
                .beside("isotonic")
        }
        _ => return None,
    };
    Some(c)
}

// ---------------------------------------------------------------------------
// 589's renames: a case that a sha refuses is retried in the old spelling.

fn old_spelling(v: &Value) -> Value {
    let mut v = v.clone();
    let m = &mut v["model"];
    let ty = m["type"].as_str().unwrap_or("").to_string();
    let o = m.as_object_mut().expect("a model object");
    let mut rename = |from: &str, to: &str| {
        if let Some(x) = o.remove(from) {
            o.insert(to.into(), x);
        }
    };
    match ty.as_str() {
        "garch" | "dcc" => {
            rename("warm_rows", "start_rows");
            rename("warm_span", "start_span");
            rename("margin_warm_rows", "margin_start_rows");
            rename("max_forecast_work", "max_horizon_work");
            rename("forecast_rows", "horizons");
        }
        "ddsketch" => rename("relative_accuracy", "alpha"),
        "holt" | "kalman" => rename("forecast_spans", "horizons"),
        "glm" => rename("max_step", "step_cap"),
        "bandit" => {
            rename("ridge", "l2");
            if o.get("policy").and_then(Value::as_str) == Some("epsilon_greedy") {
                o.insert("policy".into(), json!("eps_greedy"));
            }
        }
        _ => {}
    }
    v
}

fn parse_spec(v: &Value) -> Result<Spec, String> {
    let mut spec: Spec = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
    spec.check().map_err(|e| e.to_string())?;
    Ok(spec)
}

/// The case's spec at this sha, and whether it took the old spelling.
fn spec_of(c: &Case) -> Result<(Spec, bool), String> {
    match parse_spec(&c.spec) {
        Ok(s) => Ok((s, false)),
        Err(e) => {
            let old = old_spelling(&c.spec);
            if old != c.spec {
                parse_spec(&old)
                    .map(|s| (s, true))
                    .map_err(|e2| format!("{e} / old spelling: {e2}"))
            } else {
                Err(e)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Runs.

pub struct NewModelRun {
    model: AnyModel,
    rows: Rows,
    step: Step,
    src: Gen,
}

pub struct NewBankRun {
    bank: Bank,
    frame: DataFrame,
    src: Gen,
}

/// The measured block of a model case this file adds: the block's rows of
/// `AnyModel::step_into`, each with its weight, into the one `Step` kept.
#[unsafe(no_mangle)]
#[inline(never)]
pub fn perf586_model_rows(run: &mut NewModelRun) -> (f64, usize) {
    let (mut sum, mut predicted) = (0.0, 0usize);
    for i in 0..run.rows.len() {
        let (x, y, d, w) = run.rows.row(i);
        run.model.step_into(x, y, d, w, &mut run.step);
        let step = &run.step;
        sum += step.pred.iter().filter(|p| p.is_finite()).sum::<f64>() + step.n_eff;
        predicted += usize::from(step.pred.iter().any(|p| p.is_finite()));
    }
    (sum, predicted)
}

/// The measured block of a bank case this file adds: one `fit_predict`.
#[unsafe(no_mangle)]
#[inline(never)]
pub fn perf586_bank_rows(run: &mut NewBankRun) -> Vec<Column> {
    run.bank
        .fit_predict(&run.frame)
        .unwrap_or_else(|e| panic!("{e}"))
}

fn new_model_setup(c: &Case) -> Result<(NewModelRun, u64, u64, bool), String> {
    let (spec, old) = spec_of(c)?;
    let mut built = build_models(&spec)?;
    if built.len() != 1 {
        return Err(format!("{} instances", built.len()));
    }
    let (_, model) = built.pop().expect("one");
    let mut src = Gen::new(c, spec.k(), spec.m());
    let mut run = NewModelRun {
        model,
        rows: Rows::default(),
        step: Step::default(),
        src: Gen::new(c, 0, 0),
    };
    let mut calls = 0;
    let mut bytes = 0;
    // the warm-up in pieces of 10,000 rows, its allocations counted
    let mut left = c.warm;
    while left > 0 {
        let n = left.min(10_000);
        let rows = src.rows(n);
        let ((), a, b) = count(|| {
            for i in 0..rows.len() {
                let (x, y, d, w) = rows.row(i);
                run.model.step_into(x, y, d, w, &mut run.step);
            }
        });
        calls += a;
        bytes += b;
        left -= n;
    }
    rayon::current_num_threads();
    run.rows = src.rows(c.block);
    run.src = src;
    Ok((run, calls, bytes, old))
}

fn new_bank_setup(c: &Case) -> Result<(NewBankRun, u64, u64, bool), String> {
    let (spec, old) = spec_of(c)?;
    let mut src = Gen::new(c, spec.k(), spec.m());
    let mut bank = Bank::new(vec![spec]).map_err(|e| e.to_string())?;
    let warm = src.rows(c.warm).frame(c);
    let pool = rheon_polars::pool().map_err(|e| e.to_string())?;
    let (r, calls, bytes) = count(|| pool.install(|| bank.fit_predict(&warm)));
    r.map_err(|e| e.to_string())?;
    let frame = src.rows(c.block).frame(c);
    Ok((NewBankRun { bank, frame, src }, calls, bytes, old))
}

impl NewModelRun {
    /// The next block's rows, continuing the stream (for `loop`).
    fn advance(&mut self, n: usize) {
        self.rows = self.src.rows(n);
    }
}

impl NewBankRun {
    fn advance(&mut self, c: &Case) {
        self.frame = self.src.rows(c.block).frame(c);
    }
}

// ---------------------------------------------------------------------------
// The budget cases: by the kind of their setup.

#[derive(Clone, Copy, PartialEq, Debug)]
enum Budget {
    Model,
    Clock,
    Bank,
    Wide,
    Window,
    #[cfg(not(perf586_v200))]
    Bars,
    #[cfg(not(perf586_v200))]
    Poll,
    Scale,
}

fn budget_kind(id: &str) -> Option<Budget> {
    if MODEL_CASES.contains(&id) {
        return Some(Budget::Model);
    }
    if CLOCK_CASES.contains(&id) {
        return Some(Budget::Clock);
    }
    if BANK_CASES.contains(&id) {
        return Some(Budget::Bank);
    }
    if WIDE_CASES.contains(&id) {
        return Some(Budget::Wide);
    }
    if WINDOW_CASES.contains(&id) {
        return Some(Budget::Window);
    }
    #[cfg(not(perf586_v200))]
    {
        if rheon_bench::BAR_CASES.contains(&id) {
            return Some(Budget::Bars);
        }
        if rheon_bench::poll::POLL_CASES.contains(&id) {
            return Some(Budget::Poll);
        }
    }
    if scale_arg(id).is_some() {
        return Some(Budget::Scale);
    }
    None
}

/// `scale_<cell>_<size>` as `scale_setup`'s `<cell>:<size>`.
fn scale_arg(id: &str) -> Option<String> {
    for cell in BENCH_CELLS {
        for size in ["small", "large"] {
            if bench_id(cell, size) == id {
                return Some(format!("{cell}:{size}"));
            }
        }
    }
    None
}

fn budget_ids() -> Vec<String> {
    let mut v: Vec<String> = MODEL_CASES
        .iter()
        .chain(CLOCK_CASES)
        .chain(BANK_CASES)
        .chain(WIDE_CASES)
        .chain(WINDOW_CASES)
        .map(|s| s.to_string())
        .collect();
    #[cfg(not(perf586_v200))]
    {
        v.extend(rheon_bench::BAR_CASES.iter().map(|s| s.to_string()));
        v.extend(rheon_bench::poll::POLL_CASES.iter().map(|s| s.to_string()));
    }
    for cell in BENCH_CELLS {
        for size in ["small", "large"] {
            v.push(bench_id(cell, size));
        }
    }
    v
}

/// One measured block of a budget case from a fresh setup: (ns, rows,
/// instructions, digest).
fn budget_block(id: &str, kind: Budget) -> (f64, usize, u64, u64) {
    macro_rules! timed {
        ($e:expr) => {{
            let i0 = instructions();
            let t0 = Instant::now();
            let r = black_box($e);
            (t0.elapsed().as_nanos() as f64, instructions() - i0, r)
        }};
    }
    match kind {
        Budget::Model => {
            let mut run = model_setup(id);
            let (ns, ins, b) = timed!(rheon_budget_model_rows(black_box(&mut run)));
            (
                ns,
                ROWS,
                ins,
                b.checksum.to_bits() ^ (b.predicted as u64).rotate_left(17),
            )
        }
        Budget::Clock => {
            let mut run = clock_setup(id);
            let (ns, ins, b) = timed!(rheon_budget_clock_rows(black_box(&mut run)));
            (
                ns,
                ROWS,
                ins,
                b.checksum.to_bits() ^ (b.predicted as u64).rotate_left(17),
            )
        }
        Budget::Bank | Budget::Wide => {
            let mut run = bank_setup(id);
            let pool = rheon_polars::pool().expect("bank pool");
            let (ns, ins, cols) =
                timed!(pool.install(|| rheon_budget_bank_rows(black_box(&mut run))));
            let rows = if kind == Budget::Wide {
                WIDE_ROWS
            } else {
                ROWS
            };
            (ns, rows, ins, digest_cols(&cols))
        }
        Budget::Window => {
            let mut run = windows_setup(id);
            let (ns, ins, df) = timed!(rheon_budget_windows_rows(black_box(&mut run)));
            (ns, ROWS, ins, digest_cols(df.columns()))
        }
        #[cfg(not(perf586_v200))]
        Budget::Bars => {
            let mut run = rheon_bench::bars_setup(id);
            let (ns, ins, df) = timed!(rheon_bench::rheon_budget_bars_rows(black_box(&mut run)));
            (ns, ROWS, ins, digest_cols(df.columns()))
        }
        #[cfg(not(perf586_v200))]
        Budget::Poll => {
            let mut run = rheon_bench::poll::poll_setup(id);
            let (ns, ins, r) = timed!(rheon_bench::poll::rheon_budget_poll_rows(black_box(
                &mut run
            )));
            (ns, ROWS, ins, std::mem::size_of_val(&r) as u64)
        }
        Budget::Scale => {
            let arg = scale_arg(id).expect("a scale id");
            let mut run = scale_setup(&arg);
            let rows = run.block_rows;
            let (ns, ins, s) = timed!(rheon_budget_scale_rows(black_box(&mut run)));
            (ns, rows, ins, s.to_bits())
        }
    }
}

/// The output's digest: every float's bits (structs by field, lists
/// flattened), every column's length and nulls.
fn digest_cols(cols: &[Column]) -> u64 {
    let mut h: u64 = cols.len() as u64;
    for c in cols {
        digest_series(c.as_materialized_series(), &mut h);
    }
    h
}

fn digest_series(s: &Series, h: &mut u64) {
    let mut mix = |x: u64| *h = h.wrapping_mul(1_000_003) ^ x;
    mix(s.len() as u64);
    mix(s.null_count() as u64);
    match s.dtype() {
        DataType::Struct(_) => {
            if let Ok(st) = s.struct_() {
                for f in st.fields_as_series() {
                    digest_series(&f, h);
                }
            }
        }
        DataType::List(_) => {
            let opts = ExplodeOptions {
                empty_as_null: true,
                keep_nulls: true,
            };
            if let Ok(e) = s.explode(opts) {
                digest_series(&e, h);
            }
        }
        DataType::Float64 => {
            if let Ok(f) = s.drop_nulls().f64() {
                for v in f.into_no_null_iter() {
                    mix(v.to_bits());
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Suites.

/// The 48 cases of v2.0.0 (abba_583's list).
const V2: &[&str] = &[
    "ewridge_k5",
    "ewridge_k20",
    "ewridge_k200",
    "ewridge_gram_t10",
    "huber_k20",
    "huber_k20_sets",
    "huber_k20_sum",
    "huber_k20_refit",
    "sgd",
    "sgd_huber",
    "sgd_huber_refit",
    "pa",
    "seqtest",
    "bocpd",
    "kmeans",
    "micro",
    "kalman",
    "ew_cov",
    "lasso_k20",
    "rls",
    "quantile",
    "quantile_refit",
    "ftrl",
    "holt",
    "marginal",
    "marginal_bins_huber",
    "ew_class",
    "deco",
    "hmm",
    "rcov",
    "audit_continuous",
    "bocpd_full",
    "ew_cov_lags",
    "corrchange_monitor_w2500",
    "corrchange_window_w100",
    "clock_float",
    "clock_temporal",
    "bank_seqtest",
    "bank_ewridge_k5",
    "bank_seqtest_groups",
    "bank_ewridge_k5_groups",
    "formula_target_held1k",
    "bank_ew_cov_wide_t1",
    "window_ewm_mean_w10k",
    "window_ewm_sum_w10k",
    "window_ewm_quantile_w10k",
    "window_ewm_quantile_running",
    "window_ewm_sum_groups10k",
];

/// The budget cases each part times beside its new ones (PLAN 586 section 3).
const PART_BUDGET: &[(&str, &[&str])] = &[
    (
        "P1",
        &[
            "glm_k20",
            "expectile_k20",
            "expectile_window",
            "ewridge_k20",
        ],
    ),
    (
        "P2",
        &[
            "bocpd",
            "bocpd_full",
            "corrchange_monitor_w2500",
            "corrchange_window_w100",
            "seqtest",
        ],
    ),
    (
        "P3",
        &[
            "kalman",
            "kalman_smooth_k5",
            "kalman_smooth_k20",
            "kalman_ekf_k5",
            "kalman_ekf_k20",
            "kalman_ukf_scalar_k5",
            "kalman_ukf_scalar_k20",
            "kalman_ukf_merwe_k5",
            "kalman_ukf_merwe_k20",
        ],
    ),
    (
        "P4",
        &[
            "hoeffding_tree_classifier",
            "hoeffding_tree_regressor",
            "krls",
            "rls",
        ],
    ),
    ("P5", &["ar", "sarima", "holt", "spectral", "vector_ar"]),
    (
        "P6",
        &[
            "ewridge_k5",
            "ewridge_k20",
            "ewridge_k200",
            "ewridge_gram_t10",
            "huber_k20",
            "huber_k20_sets",
            "huber_k20_sum",
            "huber_k20_refit",
            "sgd",
            "sgd_huber",
            "sgd_huber_refit",
            "pa",
            "lasso_k20",
            "rls",
            "quantile",
            "quantile_refit",
            "ftrl",
            "marginal",
            "marginal_bins_huber",
            "seqtest",
            "kmeans",
            "micro",
            "deco",
            "rcov",
            "audit_continuous",
            "ew_cov",
            "ew_cov_lags",
            "ew_class",
            "clock_float",
            "clock_temporal",
            "bank_seqtest",
            "bank_ewridge_k5",
            "bank_seqtest_groups",
            "bank_ewridge_k5_groups",
            "bank_ew_cov_wide_t1",
            "formula_target_held1k",
            "poll_plain_12",
            "poll_arrow_12",
        ],
    ),
    ("P7", &["hmm", "kmeans", "micro", "ew_class"]),
    (
        "P8",
        &[
            "dependence",
            "deco",
            "ew_cov_k5",
            "ew_cov_lw_k5",
            "ew_cov_lw",
            "pca",
            "rcov",
            "ew_cov_lags",
        ],
    ),
    (
        "P9",
        &[
            "garch",
            "garch_figarch",
            "dcc",
            "dcc_margins",
            "realized",
            "power_variation",
            "hawkes",
        ],
    ),
    (
        "P10",
        &[
            "window_ewm_mean_w10k",
            "window_ewm_sum_w10k",
            "window_ewm_quantile_w10k",
            "window_ewm_quantile_running",
            "window_ewm_sum_groups10k",
            "window_ewm_mean_running",
            "window_invert_cubic",
            "window_clock_step_running",
        ],
    ),
    ("P11a", &["formula_target_held1k"]),
    (
        "P11b",
        &[
            "bars_volume",
            "bars_volume_groups100",
            "poll_plain_12",
            "poll_arrow_12",
            "bank_ewridge_k5",
        ],
    ),
    (
        "P12a",
        &[
            "ewridge_k20",
            "ewridge_k5",
            "huber_k20",
            "quantile",
            "lasso_k20",
            "pa",
            "sgd",
            "ftrl",
            "rls",
        ],
    ),
    (
        "P13",
        &["ddsketch", "tdigest", "audit_continuous", "isotonic"],
    ),
];

/// Scaling cells by part: the `scale_<model>_by_<dim>_*` cells of a part's models.
const PART_SCALE: &[(&str, &[&str])] = &[
    ("P1", &["glm", "expectile"]),
    ("P9", &["garch", "hawkes"]),
    ("P11a", &["bank_by_embargo", "bank_by_label_clock"]),
    ("P11b", &["refresh"]),
];

fn is_suite(w: &str) -> bool {
    matches!(w, "v2" | "budget" | "new" | "all") || PART_BUDGET.iter().any(|(q, _)| *q == w)
}

fn suite(arg: &str) -> Vec<String> {
    let mut ids: Vec<String> = match arg {
        "v2" => V2.iter().map(|s| s.to_string()).collect(),
        "budget" => budget_ids(),
        "new" => NEW_IDS.iter().map(|s| s.to_string()).collect(),
        "all" => {
            let mut v = budget_ids();
            v.extend(NEW_IDS.iter().map(|s| s.to_string()));
            v
        }
        p if PART_BUDGET.iter().any(|(q, _)| *q == p) => {
            let mut v: Vec<String> = PART_BUDGET
                .iter()
                .find(|(q, _)| *q == p)
                .map(|(_, l)| l.iter().map(|s| s.to_string()).collect())
                .unwrap_or_default();
            if let Some((_, models)) = PART_SCALE.iter().find(|(q, _)| *q == p) {
                for id in budget_ids() {
                    if id.starts_with("scale_")
                        && models
                            .iter()
                            .any(|m| id.starts_with(&format!("scale_{m}_")))
                    {
                        v.push(id);
                    }
                }
            }
            v.extend(
                NEW_IDS
                    .iter()
                    .filter(|id| new_case(id).is_some_and(|c| c.part == p))
                    .map(|s| s.to_string()),
            );
            v
        }
        list => list.split(',').map(str::to_string).collect(),
    };
    let have = budget_ids();
    ids.retain(|id| {
        let ok = have.contains(id) || NEW_IDS.contains(&id.as_str());
        if !ok {
            eprintln!("{id}: no such case at this sha (skipped)");
        }
        ok
    });
    ids
}

// ---------------------------------------------------------------------------
// Modes.

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// One block from a fresh setup: (ns, rows, instructions, digest).
fn one_block(id: &str) -> Result<(f64, usize, u64, u64), String> {
    if let Some(kind) = budget_kind(id) {
        return Ok(budget_block(id, kind));
    }
    let c = new_case(id).ok_or_else(|| format!("no case {id:?}"))?;
    match c.mode {
        Mode::Model => {
            let (mut run, _, _, _) = new_model_setup(&c)?;
            let i0 = instructions();
            let t0 = Instant::now();
            let (sum, pred) = black_box(perf586_model_rows(black_box(&mut run)));
            let ns = t0.elapsed().as_nanos() as f64;
            let ins = instructions() - i0;
            Ok((
                ns,
                c.block,
                ins,
                sum.to_bits() ^ (pred as u64).rotate_left(17),
            ))
        }
        Mode::Bank => {
            let (mut run, _, _, _) = new_bank_setup(&c)?;
            let pool = rheon_polars::pool().map_err(|e| e.to_string())?;
            let i0 = instructions();
            let t0 = Instant::now();
            let cols = black_box(pool.install(|| perf586_bank_rows(black_box(&mut run))));
            let ns = t0.elapsed().as_nanos() as f64;
            let ins = instructions() - i0;
            Ok((ns, c.block, ins, digest_cols(&cols)))
        }
    }
}

fn time(reps: usize, ids: &[String]) {
    for id in ids {
        let mut ns = Vec::with_capacity(reps);
        let mut ins = u64::MAX;
        let mut digest = 0u64;
        let mut rows = 0usize;
        let mut failed = None;
        for _ in 0..reps {
            match one_block(id) {
                Ok((t, n, i, d)) => {
                    ns.push(t / n as f64);
                    ins = ins.min(i);
                    digest = d;
                    rows = n;
                }
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = failed {
            println!("{id:<36} n/a  {e}");
            continue;
        }
        let best = percentile(&mut ns, 0.0);
        let p25 = percentile(&mut ns, 0.25);
        let ipr = ins as f64 / rows as f64;
        println!(
            "{id:<36} best {best:10.2} ns/row  p25 {p25:10.2} ns/row  ins {ipr:10.1}/row  digest {digest:016x}"
        );
    }
}

fn run_loop(id: &str, seconds: f64) {
    let t = Instant::now();
    let mut blocks = 0usize;
    let mut best = f64::INFINITY;
    let mut rows = 0usize;
    if let Some(kind) = budget_kind(id) {
        if kind == Budget::Model {
            // one warmed-up state, its block replayed (perf-harness's way)
            let mut run = model_setup(id);
            while t.elapsed().as_secs_f64() < seconds {
                let s = Instant::now();
                black_box(rheon_budget_model_rows(&mut run));
                best = best.min(s.elapsed().as_nanos() as f64);
                blocks += 1;
            }
            rows = ROWS;
        } else {
            // a fresh setup a block: the setup shows in a recording, outside
            // the `rheon_budget_*` frames
            while t.elapsed().as_secs_f64() < seconds {
                let (ns, n, _, _) = budget_block(id, kind);
                best = best.min(ns);
                rows = n;
                blocks += 1;
            }
        }
    } else {
        let c = new_case(id).unwrap_or_else(|| panic!("no case {id:?}"));
        rows = c.block;
        match c.mode {
            Mode::Model => {
                let (mut run, _, _, _) =
                    new_model_setup(&c).unwrap_or_else(|e| panic!("{id}: {e}"));
                while t.elapsed().as_secs_f64() < seconds {
                    let s = Instant::now();
                    black_box(perf586_model_rows(&mut run));
                    best = best.min(s.elapsed().as_nanos() as f64);
                    blocks += 1;
                    run.advance(c.block);
                }
            }
            Mode::Bank => {
                let (mut run, _, _, _) = new_bank_setup(&c).unwrap_or_else(|e| panic!("{id}: {e}"));
                let pool = rheon_polars::pool().expect("pool");
                while t.elapsed().as_secs_f64() < seconds {
                    let s = Instant::now();
                    black_box(pool.install(|| perf586_bank_rows(&mut run)));
                    best = best.min(s.elapsed().as_nanos() as f64);
                    blocks += 1;
                    run.advance(&c);
                }
            }
        }
    }
    eprintln!(
        "{id}: {blocks} blocks ({} rows) in {:.2?}, best {:.2} ns/row",
        blocks * rows,
        t.elapsed(),
        best / rows as f64
    );
}

fn allocs(id: &str) {
    if let Some(kind) = budget_kind(id) {
        let ((_, rows, _, _), calls, bytes) = count(|| budget_block(id, kind));
        // the setup is inside: count it alone and take it off
        let (_, sc, sb) = count(|| match kind {
            Budget::Model => drop(model_setup(id)),
            Budget::Clock => drop(clock_setup(id)),
            Budget::Bank | Budget::Wide => drop(bank_setup(id)),
            Budget::Window => drop(windows_setup(id)),
            #[cfg(not(perf586_v200))]
            Budget::Bars => drop(rheon_bench::bars_setup(id)),
            #[cfg(not(perf586_v200))]
            Budget::Poll => drop(rheon_bench::poll::poll_setup(id)),
            Budget::Scale => drop(scale_setup(&scale_arg(id).expect("scale"))),
        });
        let (c, b) = (calls.saturating_sub(sc), bytes.saturating_sub(sb));
        println!(
            "{id:<36} block {:.3} calls/row {:.1} bytes/row (setup+block minus a second setup)  setup {sc} calls {sb} bytes",
            c as f64 / rows as f64,
            b as f64 / rows as f64
        );
        return;
    }
    let c = new_case(id).unwrap_or_else(|| panic!("no case {id:?}"));
    let (wc, wb, bc, bb) = match c.mode {
        Mode::Model => {
            let (mut run, wc, wb, _) = new_model_setup(&c).unwrap_or_else(|e| panic!("{id}: {e}"));
            let (_, bc, bb) = count(|| black_box(perf586_model_rows(&mut run)));
            (wc, wb, bc, bb)
        }
        Mode::Bank => {
            let (mut run, wc, wb, _) = new_bank_setup(&c).unwrap_or_else(|e| panic!("{id}: {e}"));
            let pool = rheon_polars::pool().expect("pool");
            let (_, bc, bb) = count(|| black_box(pool.install(|| perf586_bank_rows(&mut run))));
            (wc, wb, bc, bb)
        }
    };
    let id = c.id;
    let w = c.warm.max(1) as f64;
    let n = c.block as f64;
    println!(
        "{id:<36} block {:.3} calls/row {:.1} bytes/row  warm-up {:.3} calls/row {:.1} bytes/row ({} rows, {wc} calls)",
        bc as f64 / n,
        bb as f64 / n,
        wc as f64 / w,
        wb as f64 / w,
        c.warm
    );
}

fn model_state(model: &mut AnyModel) -> String {
    let named = rmp_serde::to_vec_named(&*model)
        .map(|v| v.len())
        .unwrap_or(0);
    // 2.1's accountant: the bytes held against the cap, and the most a row adds
    #[cfg(not(any(perf586_v200, perf586_pre584)))]
    let held = format!(
        "held_state {:?}  state_row_bytes {:?}  ",
        model.held_state(),
        model.state_row_bytes()
    );
    #[cfg(any(perf586_v200, perf586_pre584))]
    let held = String::new();
    // past half the cap, and a row past it (pre584 and 2.1)
    #[cfg(not(perf586_v200))]
    let cap = format!(
        "state_over_cap {:?}  state_warning {:?}",
        model.state_over_cap(),
        model.take_state_warning()
    );
    #[cfg(perf586_v200)]
    let cap = String::from("(no accountant at 2.0.0)");
    // the tree's own packed bytes against its cap (its accountant)
    #[cfg(not(perf586_v200))]
    let tree = match &*model {
        AnyModel::HoeffdingTreeClassifier(m) => format!(
            "  tree: packed {} B, reserved {} B, {} leaves, {} active",
            m.state_bytes(),
            m.reserved_bytes(),
            m.n_leaves(),
            m.n_active_leaves()
        ),
        _ => String::new(),
    };
    #[cfg(perf586_v200)]
    let tree = String::new();
    format!("msgpack {named} B  {held}{cap}{tree}")
}

fn state(id: &str, rows: Option<usize>) {
    if let Some(kind) = budget_kind(id) {
        match kind {
            Budget::Model => {
                let mut run = model_setup(id);
                rheon_budget_model_rows(&mut run);
                println!(
                    "{id:<36} after warm-up + block: {}",
                    model_state(&mut run.model)
                );
            }
            Budget::Bank | Budget::Wide => {
                let mut run = bank_setup(id);
                rheon_budget_bank_rows(&mut run);
                let b = run.bank.save_bytes().map(|v| v.len()).unwrap_or(0);
                println!("{id:<36} after warm-up + block: bank save {b} B");
            }
            _ => println!("{id:<36} state: not read for a {kind:?} case"),
        }
        return;
    }
    let c = new_case(id).unwrap_or_else(|| panic!("no case {id:?}"));
    match c.mode {
        Mode::Model => {
            let (mut run, _, _, _) = new_model_setup(&c).unwrap_or_else(|e| panic!("{id}: {e}"));
            let mut done = c.warm;
            let want = rows.unwrap_or(c.warm + c.block);
            loop {
                perf586_model_rows(&mut run);
                done += run.rows.len();
                if done >= want {
                    break;
                }
                run.advance(c.block.min(want - done));
            }
            println!(
                "{id:<36} after {done} rows: {}",
                model_state(&mut run.model)
            );
        }
        Mode::Bank => {
            let (mut run, _, _, _) = new_bank_setup(&c).unwrap_or_else(|e| panic!("{id}: {e}"));
            perf586_bank_rows(&mut run);
            let b = run.bank.save_bytes().map(|v| v.len()).unwrap_or(0);
            println!("{id:<36} after {} rows: bank save {b} B", c.warm + c.block);
        }
    }
}

fn proof(id: &str) {
    if let Some(kind) = budget_kind(id) {
        let (ns, rows, _, d) = budget_block(id, kind);
        match kind {
            Budget::Model => {
                let mut run = model_setup(id);
                let b = rheon_budget_model_rows(&mut run);
                println!(
                    "{id:<36} budget model: predicted {}/{ROWS}  checksum {:e}  {}",
                    b.predicted,
                    b.checksum,
                    model_state(&mut run.model)
                );
            }
            _ => println!(
                "{id:<36} budget {kind:?}: {rows} rows, {:.1} ns/row, digest {d:016x} (its own test in tests/workloads.rs holds the path)",
                ns / rows as f64
            ),
        }
        return;
    }
    let Some(c) = new_case(id) else {
        println!("{id:<36} no such case");
        return;
    };
    match c.mode {
        Mode::Model => match new_model_setup(&c) {
            Err(e) => println!("{id:<36} REFUSED at this sha: {e}"),
            Ok((mut run, _, _, old)) => {
                let mut withheld = std::collections::BTreeMap::<String, usize>::new();
                let (mut predicted, mut extras) = (0usize, 0usize);
                for i in 0..run.rows.len() {
                    let (x, y, d, w) = run.rows.row(i);
                    run.model.step_into(x, y, d, w, &mut run.step);
                    predicted += usize::from(run.step.pred.iter().any(|p| p.is_finite()));
                    extras += usize::from(run.step.extra.is_some());
                    // `Step::withheld` came with review 584
                    #[cfg(not(any(perf586_v200, perf586_pre584)))]
                    let reason = format!("{:?}", run.step.withheld);
                    #[cfg(any(perf586_v200, perf586_pre584))]
                    let reason = String::from("(no Step::withheld before 584)");
                    *withheld.entry(reason).or_default() += 1;
                }
                println!(
                    "{id:<36} model{}: predicted {predicted}/{}  extra {extras}/{}  n_eff {:.1}  withheld {withheld:?}  {}",
                    if old { " (old spelling)" } else { "" },
                    c.block,
                    c.block,
                    run.step.n_eff,
                    model_state(&mut run.model)
                );
            }
        },
        Mode::Bank => match new_bank_setup(&c) {
            Err(e) => println!("{id:<36} REFUSED at this sha: {e}"),
            Ok((mut run, _, _, old)) => {
                let pool = rheon_polars::pool().expect("pool");
                let cols = pool.install(|| perf586_bank_rows(&mut run));
                let mut parts = Vec::new();
                for col in &cols {
                    let s = col.as_materialized_series();
                    if let Ok(fields) = s.struct_().map(|st| st.fields_as_series()) {
                        for f in fields {
                            parts.push(format!("{}={}", f.name(), f.len() - f.null_count()));
                        }
                    } else {
                        parts.push(format!("{}={}", s.name(), s.len() - s.null_count()));
                    }
                }
                println!(
                    "{id:<36} bank{}: non-null per output of {} rows: {}",
                    if old { " (old spelling)" } else { "" },
                    c.block,
                    parts.join(" ")
                );
            }
        },
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(first) = args.first() else {
        eprintln!(
            "usage: perf586 <reps> <suite|ids> [filter..] | time|loop|allocs|state|proof|list ..."
        );
        std::process::exit(2);
    };
    // `<suite> [filter...]` (ab_583.py's form: substrings of ids), or a list
    // of ids and suites (ab_586.py's and counts.py's form) when every word
    // is one.
    let filtered = |s: &str, filters: &[String]| -> Vec<String> {
        let known = |w: &str| new_case(w).is_some() || budget_kind(w).is_some() || is_suite(w);
        if !filters.is_empty() && known(s) && filters.iter().all(|w| known(w)) {
            let mut ids: Vec<String> = Vec::new();
            for w in std::iter::once(s).chain(filters.iter().map(String::as_str)) {
                for id in suite(w) {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
            return ids;
        }
        suite(s)
            .into_iter()
            .filter(|id| filters.is_empty() || filters.iter().any(|f| id.contains(f.as_str())))
            .collect()
    };
    if let Ok(reps) = first.parse::<usize>() {
        let s = args.get(1).map_or("v2", String::as_str);
        time(reps, &filtered(s, &args[2.min(args.len())..]));
        return;
    }
    let rest = &args[1..];
    match first.as_str() {
        "time" => {
            let reps = rest.first().and_then(|r| r.parse().ok()).unwrap_or(5);
            let s = rest.get(1).map_or("v2", String::as_str);
            time(reps, &filtered(s, &rest[2.min(rest.len())..]));
        }
        "loop" => run_loop(
            &rest[0],
            rest.get(1).and_then(|s| s.parse().ok()).unwrap_or(30.0),
        ),
        "allocs" => {
            for id in suite(&rest[0]) {
                allocs(&id);
            }
        }
        "state" => {
            let rows = rest.get(1).and_then(|s| s.parse().ok());
            for id in suite(&rest[0]) {
                state(&id, rows);
            }
        }
        "proof" => {
            for id in filtered(
                rest.first().map_or("new", String::as_str),
                &rest[1.min(rest.len())..],
            ) {
                proof(&id);
            }
        }
        "list" => {
            for id in suite(rest.first().map_or("all", String::as_str)) {
                let note = new_case(&id).map_or_else(String::new, |c| {
                    format!("  {} {:?} beside {}", c.part, c.mode, c.beside)
                });
                println!("{id}{note}");
            }
        }
        other => {
            eprintln!("unknown mode {other:?}");
            std::process::exit(2);
        }
    }
}
