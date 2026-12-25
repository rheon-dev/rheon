//! `ewm_moments`' settings, state checks, window stacks, clock caps and
//! reads, each held at both sides of its threshold (the survivors of a
//! mutation sweep, 2026-12-24). The scale and the merge of the summaries
//! are in `mutants_scale.rs`.

use super::*;
use crate::ewm_moments::layout::{COPIED, UNSCALED};
use crate::model::OnlineModel;
use crate::{Reason, Stamp};

fn one_leg(name: &str, col: usize, lag: f64, power: u32) -> MomentTerm {
    MomentTerm {
        name: name.into(),
        powers: vec![(Leg::lagged(col, lag), power)],
        kind: MomentKind::Central,
        bias: true,
    }
}

fn two_legs(name: &str, p: (Leg, u32), q: (Leg, u32), bias: bool) -> MomentTerm {
    MomentTerm {
        name: name.into(),
        powers: vec![p, q],
        kind: MomentKind::Central,
        bias,
    }
}

fn refusal(c: EwmMomentsCfg) -> String {
    c.validate().expect_err("refused")
}

/// The weight and one summary `W`, the two means' pairs, the moments `keep`
/// and the `r_k`, in bytes.
fn bytes_of(legs: u64, keep: u64, r: u64) -> u64 {
    8 * (1 + (1 + 2 * legs + keep + r))
}

/// A term keeps every moment below its powers and no more: an unbiased
/// central cross-moment of order 2 keeps (1,1) alone, and one of (2,1) the
/// three below it. The pairs a fourth-order polarised `μ_2²` reads are not
/// added to any other order.
#[test]
fn an_unbiased_term_keeps_only_the_moments_below_it() {
    let x = Leg::of(0);
    let y = Leg::of(1);
    let c = cfg(
        Decay::Lam(0.9),
        vec![two_legs("cov", (x, 1), (y, 1), false)],
    );
    assert_eq!(c.state_bytes(), bytes_of(2, 1, 1));
    let c = cfg(
        Decay::Lam(0.9),
        vec![two_legs("c21", (x, 2), (y, 1), false)],
    );
    assert_eq!(c.state_bytes(), bytes_of(2, 3, 2));
}

/// Under `emit_se` a plug-in term keeps the sums of pairs of its influence
/// function's monomials: for the cross-moment (1,1), those below (2,2). The
/// spreads `2e_j` are a standardized term's alone, whose error is finite:
/// the correlation's is `(1 − ρ²) / √n` under joint Gaussian influence,
/// and the variance's is read from its fourth moment.
#[test]
fn a_standard_errors_moments_are_those_of_its_influence() {
    let x = Leg::of(0);
    let y = Leg::of(1);
    let mut c = cfg(Decay::Lam(1.0), vec![two_legs("cov", (x, 1), (y, 1), true)]);
    c.emit_se = true;
    assert_eq!(c.state_bytes(), bytes_of(2, 6, 1));
    // The correlation: its influence reaches the two variances, so its error
    // reads moments to (4,0) and (0,4).
    let mut t = two_legs("corr", (x, 1), (y, 1), true);
    t.kind = MomentKind::Standardized;
    let mut c = cfg(Decay::Lam(1.0), vec![t]);
    c.emit_se = true;
    let mut m = EwmMoments::new(c).unwrap();
    let mut s = 3u64;
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for _ in 0..200 {
        let (u, v) = (lcg(&mut s), lcg(&mut s));
        xs.push(u);
        ys.push(u + v);
        m.step(&[u, u + v], &[], 1.0, 1.0);
    }
    let se = m.read()[1].expect("a standard error");
    // The delta method's variance of Pearson's r, from the influence function
    // r·(x̃ỹ/r − (x̃² + ỹ²)/2) of standardized x̃, ỹ (Devlin et al. 1975).
    let n = xs.len() as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let (mx, my) = (mean(&xs), mean(&ys));
    let sd = |v: &[f64], m: f64| (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n).sqrt();
    let (sx, sy) = (sd(&xs, mx), sd(&ys, my));
    let std: Vec<(f64, f64)> = xs
        .iter()
        .zip(&ys)
        .map(|(x, y)| ((x - mx) / sx, (y - my) / sy))
        .collect();
    let r = std.iter().map(|(a, b)| a * b).sum::<f64>() / n;
    let var_if = std
        .iter()
        .map(|(a, b)| {
            let i = a * b - r * (a * a + b * b) / 2.0;
            i * i
        })
        .sum::<f64>()
        / n;
    let want = (var_if / n).sqrt();
    assert!((se - want).abs() < 1e-10 * want, "{se} {want}");
}

/// A clock lag's buffer keeps a row while a later one can still pair with
/// it, which is up to the lag plus its tolerance behind (the lag's own
/// length by default): at lag 5 a row 12 units after the last is 2 past the
/// reach of 10, and the old row is dropped.
#[test]
fn a_clock_lags_buffer_drops_rows_past_the_lag_plus_its_tolerance() {
    let c = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 5.0, 2)]);
    let mut c = c;
    c.clocked = true;
    let mut m = EwmMoments::new(c).unwrap();
    m.step(&[1.0], &[], 0.0, 1.0);
    m.step(&[2.0], &[], 12.0, 1.0);
    assert_eq!(m.bufs[0].stamps.len(), 1, "the row at 0 is past the reach");
    // A row 6 units on is within the reach of 10 and stays.
    let mut c = m.cfg.clone();
    c.lag_tolerance = Some(5.0);
    let mut m = EwmMoments::new(c).unwrap();
    m.step(&[1.0], &[], 0.0, 1.0);
    m.step(&[2.0], &[], 6.0, 1.0);
    assert_eq!(m.bufs[0].stamps.len(), 2);
}

/// One past the highest column the terms name is the model's feature count.
#[test]
fn the_column_count_is_one_past_the_highest_column() {
    let c = cfg(
        Decay::Lam(0.9),
        vec![one_leg("a", 2, 0.0, 2), one_leg("b", 0, 0.0, 2)],
    );
    assert_eq!(c.n_columns(), 3);
    assert_eq!(EwmMoments::new(c).unwrap().n_features(), 3);
}

/// Each setting is refused outside its range and taken at its edge.
#[test]
fn the_settings_are_refused_outside_their_range() {
    let t = || vec![one_leg("v", 0, 0.0, 2)];
    let base = || cfg(Decay::Lam(0.9), t());
    // `max_state_bytes` of 0 is refused by name, `u64::MAX` (the window
    // operator's) taken.
    let mut c = base();
    c.max_state_bytes = Some(0);
    assert!(refusal(c).contains("max_state_bytes must be above 0"));
    let mut c = base();
    c.max_state_bytes = Some(u64::MAX);
    assert!(c.validate().is_ok());
    // A clock window: finite and above 0.
    let clock = |w: f64| {
        let mut c = base();
        c.clocked = true;
        c.window_clock = Some(w);
        c
    };
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(
            refusal(clock(bad)).contains("window_clock must be a finite span above 0"),
            "{bad}"
        );
    }
    assert!(clock(1.0).validate().is_ok());
    // A lag tolerance: finite and at least 0.
    let tol = |v: f64| {
        let mut c = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 1.0, 2)]);
        c.clocked = true;
        c.lag_tolerance = Some(v);
        c
    };
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(
            refusal(tol(bad)).contains("lag_tolerance must be a finite span"),
            "{bad}"
        );
    }
    assert!(tol(0.0).validate().is_ok());
}

/// A lag of rows stops at [`crate::lag_most`], a lag of clock units does
/// not: the refusal names the lag of rows past it, never one at it or one on
/// a clock. (The state's own cap refuses such a lag too, in other words.)
#[test]
fn a_lag_of_rows_is_held_to_the_most_a_lag_may_be() {
    let most = crate::lag_most(None) as f64;
    let at = |lag: f64, clocked: bool| {
        let mut c = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, lag, 2)]);
        c.clocked = clocked;
        c.validate().err().unwrap_or_default()
    };
    const WORDS: &str = "past the most a lag of rows may be";
    assert!(!at(most, false).contains(WORDS), "{}", at(most, false));
    assert!(at(most + 1.0, false).contains(WORDS));
    assert!(!at(most + 1.0, true).contains(WORDS));
}

/// A term keeps at least `Π (a_j + 1)` moments (`Π (2a_j + 1)` under
/// `emit_se`), and one whose count alone passes the cap is refused before
/// the layout is built, at one byte under the count and not at it.
#[test]
fn a_term_too_large_on_its_moment_count_alone_is_refused_first() {
    const WORDS: &str = "keeps at least";
    let refused = |t: MomentTerm, emit_se: bool, cap: u64| {
        let mut c = cfg(Decay::Lam(0.9), vec![t]);
        c.emit_se = emit_se;
        c.max_state_bytes = Some(cap);
        c.validate().err().unwrap_or_default()
    };
    // Legs of powers 2 and 3: 3 · 4 = 12 moments, 96 bytes.
    let t = || two_legs("t", (Leg::of(0), 2), (Leg::of(1), 3), true);
    assert!(!refused(t(), false, 96).contains(WORDS));
    let e = refused(t(), false, 95);
    assert!(e.contains("keeps at least 12 moments, 96 bytes"), "{e}");
    // One leg of power 3 under `emit_se`: 7 moments, 56 bytes.
    let t = || one_leg("t", 0, 0.0, 3);
    assert!(!refused(t(), true, 56).contains(WORDS));
    let e = refused(t(), true, 55);
    assert!(e.contains("keeps at least 7 moments, 56 bytes"), "{e}");
}

/// A clock lag model: `x` against its own value 2 units back.
fn lag_model(cap_rows: Option<usize>) -> EwmMoments {
    let t = two_legs("cov", (Leg::of(0), 1), (Leg::lagged(0, 2.0), 1), true);
    let mut c = cfg(Decay::Halflife(10.0), vec![t]);
    c.clocked = true;
    if let Some(n) = cap_rows {
        let probe = EwmMoments::new(c.clone()).unwrap();
        c.max_state_bytes = Some(probe.bytes_for(n, 0));
    }
    EwmMoments::new(c).unwrap()
}

/// A clock window of 10 units.
fn window_model(cap_rows: Option<usize>) -> EwmMoments {
    let mut c = cfg(Decay::Halflife(10.0), vec![one_leg("v", 0, 0.0, 2)]);
    c.clocked = true;
    c.window_clock = Some(10.0);
    if let Some(n) = cap_rows {
        let probe = EwmMoments::new(c.clone()).unwrap();
        c.max_state_bytes = Some(probe.bytes_for(0, n));
    }
    EwmMoments::new(c).unwrap()
}

/// Only a clock span holds rows the data numbers: a clocked lag or a clock
/// window. A row lag, a clock with neither, and a plain model report no held
/// state and no bytes per row.
#[test]
fn only_a_clock_span_reports_a_held_state() {
    let plain = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 0.0, 2)]);
    let row_lag = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 1.0, 2)]);
    let mut clocked = plain.clone();
    clocked.clocked = true;
    for c in [plain, row_lag, clocked] {
        let m = EwmMoments::new(c.clone()).unwrap();
        assert_eq!(m.held_state(), None, "{c:?}");
        assert_eq!(m.state_row_bytes(), None, "{c:?}");
    }
    for m in [lag_model(None), window_model(None)] {
        assert_eq!(
            m.held_state(),
            Some((m.state_bytes(), crate::clock_span::DEFAULT_STATE_BYTES))
        );
    }
}

/// The bytes per row are the growth of the state on the next row that drops
/// none: with two lagged columns a row adds to both buffers, and a clock
/// window a row to its ring and its stacks.
#[test]
fn the_bytes_per_row_are_the_states_growth_on_one_row() {
    let terms = vec![
        two_legs("a", (Leg::of(0), 1), (Leg::lagged(0, 4.0), 1), true),
        two_legs("b", (Leg::of(1), 1), (Leg::lagged(1, 4.0), 1), true),
    ];
    let mut c = cfg(Decay::Halflife(10.0), terms);
    c.clocked = true;
    let lagged = EwmMoments::new(c).unwrap();
    for mut m in [lagged, window_model(None)] {
        let cols = m.cfg.n_columns();
        for i in 0..3 {
            m.step(&vec![f64::from(i); cols], &[], 1.0, 1.0);
        }
        let want = m.state_row_bytes().expect("a clock span");
        let before = m.state_bytes();
        m.step(&vec![1.0; cols], &[], 1.0, 1.0);
        assert_eq!(m.state_bytes() - before, want);
    }
}

/// The warning flag, the cap and the output counts are the model's own.
#[test]
fn the_trait_reports_the_models_own_shape_and_state() {
    let mut m = lag_model(None);
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
    m.set_state_cap(Some(99_999));
    assert_eq!(m.held_state().map(|(_, cap)| cap), Some(99_999));
    let terms = vec![
        one_leg("a", 0, 0.0, 2),
        one_leg("b", 1, 0.0, 2),
        one_leg("c", 0, 0.0, 3),
    ];
    let mut c = cfg(Decay::Lam(0.9), terms);
    for (se, n) in [(false, 3), (true, 6)] {
        c.emit_se = se;
        let m = EwmMoments::new(c.clone()).unwrap();
        assert_eq!((m.n_targets(), m.n_features(), m.n_outputs()), (0, 2, n));
    }
}

/// A null the model writes is named as not identified.
#[test]
fn a_withheld_term_names_its_reason() {
    let t = term("s", 3, MomentKind::Standardized, true);
    let mut m = EwmMoments::new(cfg(Decay::Lam(0.9), vec![t])).unwrap();
    m.step(&[1.0], &[], 1.0, 1.0);
    let out = m.step(&[2.0], &[], 1.0, 1.0);
    assert!(out.pred[0].is_nan());
    assert_eq!(out.withheld, Reason::NotIdentified);
}

/// The settings' shape is checked as a state file is loaded: each damaged
/// vector is refused.
#[test]
fn a_damaged_states_vectors_are_refused() {
    let damaged = |m: &EwmMoments, what: &str| {
        assert!(m.clone().checked().is_err(), "{what} loaded");
    };
    let fed = |mut m: EwmMoments| {
        let cols = m.cfg.n_columns();
        for i in 0..40 {
            m.step(&vec![f64::from(i); cols], &[], 0.5, 1.0);
        }
        assert!(m.clone().checked().is_ok());
        m
    };
    // Buffers: their number, their columns, their lengths.
    let m = fed(lag_model(None));
    let mut bad = m.clone();
    bad.bufs.push(bad.bufs[0].clone());
    damaged(&bad, "an extra buffer");
    let mut bad = m.clone();
    bad.bufs[0].col = 7;
    damaged(&bad, "a buffer of another column");
    let mut bad = m.clone();
    bad.bufs[0].stamps.pop_front();
    damaged(&bad, "a buffer with a stamp short");
    let row_lag = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 1.0, 2)]);
    let m = fed(EwmMoments::new(row_lag).unwrap());
    let mut bad = m.clone();
    bad.bufs[0].vals.extend([1.0, 2.0]);
    damaged(&bad, "a row buffer past its lag");
    // A ring of rows: 16 rows in blocks of 4.
    let mut c = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 0.0, 2)]);
    c.window_rows = Some(16);
    let m = fed(EwmMoments::new(c).unwrap());
    let edit = |f: &dyn Fn(&mut Ring, usize)| {
        let mut bad = m.clone();
        let stride = bad.stride();
        f(bad.ring.as_mut().unwrap(), stride);
        bad
    };
    damaged(&edit(&|r, _| r.flip = 1_000_000), "a flip past the ring");
    // Release 2.2.0 saved numbers off a boundary up to the oldest row's, and
    // those load (`tests/ewm_moments_late_state.rs`); none after it.
    assert_eq!(m.ring.as_ref().unwrap().first, 24);
    damaged(
        &edit(&|r, _| r.flip = r.first + 1),
        "a flip inside a block after the oldest row",
    );
    damaged(
        &edit(&|r, stride| r.vals.extend(vec![1.0; 3 * stride])),
        "more rows than the window holds",
    );
    damaged(
        &edit(&|r, _| r.stamps.push_back(Stamp::from(1.0))),
        "a stamp on a ring of rows",
    );
    damaged(&edit(&|r, _| r.vals.push_back(1.0)), "half a row");
    // A clock ring holds a stamp a row.
    let m = fed(window_model(None));
    let mut bad = m.clone();
    bad.ring.as_mut().unwrap().stamps.pop_back();
    damaged(&bad, "a clock ring with a stamp short");
}

/// The cap is checked only as a row of weight joins a clock span: a row of
/// weight 0 is never refused, and a model that holds no rows is not checked
/// at all.
#[test]
fn only_a_weighted_row_of_a_clock_span_is_held_to_the_cap() {
    let mut m = lag_model(Some(4));
    for i in 0..4 {
        m.step(&[f64::from(i)], &[], 0.5, 1.0);
    }
    assert_eq!(m.state_over_cap(), None);
    let mut zero = m.clone();
    zero.step(&[9.0], &[], 0.1, 0.0);
    assert_eq!(zero.state_over_cap(), None, "a row of weight 0");
    m.step(&[9.0], &[], 0.1, 1.0);
    assert!(m.state_over_cap().is_some(), "a fifth row");
    let c = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 0.0, 2)]);
    let mut m = EwmMoments::new(c).unwrap();
    m.set_state_cap(Some(1));
    m.step(&[1.0], &[], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), None);
    assert_eq!(m.n_eff(), 1.0);
}

/// The cap counts the rows the state would hold with the new one: a row that
/// drops rows as it arrives is admitted at the cap, one that drops none is
/// refused, for a lag's buffer and for a window's ring.
#[test]
fn a_clock_spans_cap_counts_the_rows_after_the_drops() {
    // A lag of 2: four rows 0.5 apart, then one 3.5 on (which drops three).
    let mut m = lag_model(Some(4));
    for i in 0..4 {
        m.step(&[f64::from(i)], &[], 0.5, 1.0);
    }
    let mut drops = m.clone();
    drops.step(&[5.0], &[], 3.5, 1.0);
    assert_eq!(drops.state_over_cap(), None);
    assert_eq!(drops.bufs[0].stamps.len(), 2);
    // A window of 10: rows at 1, 2, 3 and 4 fill the cap of four.
    let mut m = window_model(Some(4));
    for _ in 0..4 {
        m.step(&[1.0], &[], 1.0, 1.0);
    }
    assert_eq!(m.state_over_cap(), None);
    // At 11.5 the row at 1 has left: the new row keeps the ring at four.
    let mut drops = m.clone();
    drops.step(&[2.0], &[], 7.5, 1.0);
    assert_eq!(drops.state_over_cap(), None);
    assert_eq!(drops.ring.as_ref().unwrap().stamps.len(), 4);
    // At 5 nothing leaves, and the fifth row is past the cap.
    let mut none = m.clone();
    none.step(&[2.0], &[], 1.0, 1.0);
    assert!(none.state_over_cap().is_some());
}

/// The rows of a late-row stream, `(stamp, value, weight, d_clock)`, stepped
/// through `learn_at`: a row whose stamp precedes the last joins the window
/// at its own place and takes no decay from its arrival. `zero` marks rows
/// of weight 0, whose step decays the window.
struct Late {
    m: EwmMoments,
    /// `(stamp, value, weight)`, the weights as the window holds them now.
    held: Vec<(f64, f64, f64)>,
    decay: Decay,
}

impl Late {
    fn new(window: f64) -> Self {
        let decay = Decay::Halflife(1.0);
        let mut c = cfg(decay, vec![one_leg("v", 0, 0.0, 2)]);
        c.clocked = true;
        c.window_clock = Some(window);
        c.max_state_bytes = Some(1 << 20);
        Self {
            m: EwmMoments::new(c).unwrap(),
            held: Vec::new(),
            decay,
        }
    }

    fn row(&mut self, t: f64, x: f64, w: f64, d: f64) {
        let late = self.held.iter().any(|&(s, _, _)| s > t);
        self.m.learn_at(&[x], d, w, Stamp::Raw(t, 0.0));
        if !late {
            let lam = self.decay.factor(d);
            for h in &mut self.held {
                h.2 *= lam;
            }
        }
        if w > 0.0 {
            self.held.push((t, x, w));
        }
    }

    /// The model's `W` and variance against the held rows'.
    fn check(&self) {
        let w: f64 = self.held.iter().map(|h| h.2).sum();
        let mean = self.held.iter().map(|h| h.2 * h.1).sum::<f64>() / w;
        let var = self
            .held
            .iter()
            .map(|h| h.2 * (h.1 - mean) * (h.1 - mean))
            .sum::<f64>()
            / w;
        assert!(gap(self.m.n_eff(), w) < 1e-12, "W {} {w}", self.m.n_eff());
        let got = self.m.read()[0].unwrap();
        assert!(gap(got, var) < 1e-12, "{got} {var}");
    }
}

/// A row learned after rows younger than it sits among them by its stamp,
/// its weight that of its arrival, and leaves by its own time.
#[test]
fn a_late_row_joins_the_window_at_its_own_stamp() {
    let mut s = Late::new(100.0);
    for i in 1..=6 {
        s.row(f64::from(i), f64::from(i * i % 7), 1.0, 0.25 * f64::from(i));
    }
    // A row of weight 0 between them: its decay is pending when the late row
    // is learned.
    s.row(7.0, 0.0, 0.0, 0.75);
    s.row(2.5, 4.0, 1.0, 1.0);
    s.check();
    s.row(5.5, -3.0, 0.5, 0.0);
    s.check();
    s.row(8.0, 1.0, 1.0, 0.5);
    s.check();
    // The window's edge at 103: the rows before 3 leave, the late one at 2.5
    // with them.
    s.held.retain(|&(t, _, _)| 103.0 - t < 100.0);
    let mut ring = s.m.clone();
    ring.learn_at(&[2.0], 1.0, 1.0, Stamp::Raw(103.0, 0.0));
    assert_eq!(
        ring.ring.as_ref().unwrap().stamps.len(),
        s.held.len() + 1,
        "the late rows left by their own stamps"
    );
}

/// A late row behind a gap that decayed it past a double's range is left
/// out: its weight in the window would be infinite.
#[test]
fn a_late_row_beyond_a_doubles_range_is_left_out() {
    let mut s = Late::new(1e9);
    s.row(1.0, 1.0, 1.0, 0.0);
    s.row(2000.0, 2.0, 1.0, 1060.0);
    s.row(1.5, 3.0, 1.0, 0.0);
    assert!(s.m.n_eff().is_finite(), "{}", s.m.n_eff());
    assert_eq!(s.m.ring.as_ref().unwrap().stamps.len(), 2);
}

/// The window's two stacks on `m`'s ring, checked as [`Stacks`] describes
/// them after a read of the rows from its oldest: `F` moves only when that
/// row reaches it and a block has filled since; the head holds the sums from
/// the window's first row to `F`, and the front each later block's.
fn check_stacks(m: &mut EwmMoments) {
    let (lo, hi) = m.window_span(None);
    let b = m.cfg.block_rows();
    let flip = m.ring.as_ref().unwrap().flip;
    let f = hi / b * b;
    let want_flip = if lo >= flip && f > lo { f } else { flip };
    m.slide(None);
    let flip = m.ring.as_ref().unwrap().flip;
    assert_eq!(flip, want_flip, "F at rows {lo}..{hi}");
    assert_eq!(
        m.stacks_ready(flip, lo),
        lo < flip,
        "ready at {lo}, F {flip}"
    );
    if lo >= flip {
        return;
    }
    let st = &m.stacks;
    let jh = lo / b;
    assert_eq!(st.head_block, Some(jh));
    assert_eq!(st.head_lo, lo, "the head starts at the window's first row");
    assert_eq!(st.head.len() as u64, (jh + 1) * b - lo);
    assert_eq!(st.front.len() as u64, (flip / b).saturating_sub(jh + 2));
    if !st.front.is_empty() {
        assert_eq!(st.front_lo, jh + 2);
    }
    let same = |a: &Part, c: &Part, what: &str| {
        for (s, t) in a.sums.iter().zip(&c.sums) {
            assert!(gap(s.w, t.w) < 1e-12, "{what}: W {} {}", s.w, t.w);
            for (x, y) in s.m.iter().zip(&t.m).chain(s.c.iter().zip(&t.c)) {
                assert!(gap(*x, *y) < 1e-10, "{what}: {x} {y}");
            }
        }
        assert!(gap(a.lp, c.lp) < 1e-12, "{what}: decay");
    };
    for (i, p) in st.head.iter().enumerate() {
        same(p, &m.fold(st.head_lo + i as u64, flip), "head");
    }
    for (k, p) in st.front.iter().enumerate() {
        same(p, &m.fold((st.front_lo + k as u64) * b, flip), "front");
    }
}

/// Over windows of rows and of a clock, with gaps that take several blocks
/// out at once, the stacks hold what they say after every row.
#[test]
fn the_stacks_hold_the_rows_they_say_after_every_row() {
    let windows: [(Option<usize>, Option<f64>); 4] = [
        (Some(5), None),
        (Some(50), None),
        (None, Some(100.0)),
        (None, Some(9.0)),
    ];
    for (rows, clock) in windows {
        let mut c = cfg(Decay::Halflife(30.0), vec![one_leg("v", 0, 0.0, 4)]);
        c.window_rows = rows;
        c.clocked = clock.is_some();
        c.window_clock = clock;
        c.max_state_bytes = Some(1 << 24);
        let mut m = EwmMoments::new(c).unwrap();
        let mut s = 11u64;
        for i in 0..600 {
            let d = match (i % 97, i % 143) {
                (96, _) => 40.0,
                (_, 142) => 70.0,
                _ => 1.0,
            };
            m.step(&[lcg(&mut s)], &[], d, 1.0);
            check_stacks(&mut m);
        }
    }
}

/// A clock gap that leaves several whole blocks behind while the front still
/// holds them: every gap from two to nine blocks, at every place in the
/// window's flip, and the stacks still hold what they say.
#[test]
fn the_stacks_hold_their_rows_across_a_gap_of_several_blocks() {
    for gap in [33.0, 50.0, 90.0, 150.0] {
        for period in [29, 41, 61] {
            let mut c = cfg(Decay::Halflife(30.0), vec![one_leg("v", 0, 0.0, 2)]);
            c.clocked = true;
            c.window_clock = Some(200.0);
            c.max_state_bytes = Some(1 << 24);
            let mut m = EwmMoments::new(c).unwrap();
            let mut s = 13u64;
            for i in 0..900 {
                let d = if i % period == period - 1 { gap } else { 1.0 };
                m.step(&[lcg(&mut s)], &[], d, 1.0);
                check_stacks(&mut m);
            }
        }
    }
}

/// The rows folded into the stacks' parts for `n` rows of a window, with a
/// gap every `gap` rows.
fn rows_folded(rows: Option<usize>, clock: Option<f64>, n: usize, gap: usize) -> usize {
    let mut c = cfg(Decay::Halflife(30.0), vec![one_leg("v", 0, 0.0, 2)]);
    c.window_rows = rows;
    c.clocked = clock.is_some();
    c.window_clock = clock;
    c.max_state_bytes = Some(1 << 24);
    let mut m = EwmMoments::new(c).unwrap();
    let before = ROWS_LEARNED.with(std::cell::Cell::get);
    for i in 0..n {
        let d = if gap > 0 && i % gap == gap - 1 {
            40.0
        } else {
            1.0
        };
        m.step(&[(i % 7) as f64], &[], d, 1.0);
    }
    ROWS_LEARNED.with(std::cell::Cell::get) - before
}

/// Each row is folded into the back once, into its block once and into the
/// head once: the folds over a stream grow with the rows, not with the
/// window, and a window that lies inside one block keeps no back to fold
/// into.
#[test]
fn the_stacks_fold_each_row_a_few_times() {
    let n = 2000;
    for (rows, clock, gap, most) in [
        // Measured 2026-12-24: 5687, 5288 and 7122 folds for 2000 rows.
        (Some(50), None, 0, 5800),
        (None, Some(100.0), 97, 5400),
        (None, Some(5.0), 0, 7200),
        (None, Some(5.0), 20, 6300),
    ] {
        let got = rows_folded(rows, clock, n, gap);
        println!("{rows:?} {clock:?}: {got}");
        assert!(got <= most, "{rows:?} {clock:?}: {got} folds");
    }
}

/// A loaded state has its back stack again: the rows from `F` to the end.
#[test]
fn a_loaded_state_has_its_back_stack() {
    let mut c = cfg(Decay::Halflife(30.0), vec![one_leg("v", 0, 0.0, 2)]);
    c.window_rows = Some(50);
    let mut m = EwmMoments::new(c).unwrap();
    let mut s = 1u64;
    for _ in 0..123 {
        m.step(&[lcg(&mut s)], &[], 1.0, 1.0);
    }
    // Through a state file, which saves no stack.
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state: crate::State = rmp_serde::from_slice(&bytes).unwrap();
    let m = EwmMoments::restore(&state).unwrap();
    let r = m.ring.as_ref().unwrap();
    let end = r.first + (r.vals.len() / m.stride()) as u64;
    assert!(r.flip < end, "rows past F");
    let back = m.stacks.back.as_ref().expect("a back stack");
    let want = m.fold(r.flip, end);
    assert_eq!(back.sums[0].w, want.sums[0].w);
    assert_eq!(back.sums[0].c, want.sums[0].c);
}

/// A clock window's edge is the reader's stamp: the rows with their clock in
/// `(t − window, t]`, read at a stamp past the last row's.
#[test]
fn a_read_at_a_stamp_takes_the_windows_rows() {
    let mean = MomentTerm {
        name: "mean".into(),
        powers: vec![(Leg::of(0), 1)],
        kind: MomentKind::Raw,
        bias: true,
    };
    let mut c = cfg(Decay::Lam(1.0), vec![mean]);
    c.clocked = true;
    c.window_clock = Some(5.0);
    let mut m = EwmMoments::new(c).unwrap();
    for t in 0..5 {
        m.learn_at(&[f64::from(t + 1)], 1.0, 1.0, Stamp::Raw(f64::from(t), 0.0));
    }
    let at = Stamp::Raw(6.0, 0.0);
    // Rows at 2, 3 and 4 hold 3, 4 and 5.
    assert_eq!(m.read_at(at), [Ok(4.0)]);
    assert_eq!(m.predict_at(&[0.0], 1.0, at).pred, [4.0]);
    assert_eq!(m.predict_at(&[0.0], 1.0, at).n_eff, 3.0);
}

/// `learn_at` learns what `step` learns, `predict_at` reads what `step`
/// reports, `read_at` reads what `read` does.
#[test]
fn the_stamped_reads_and_learns_are_steps() {
    let c = cfg(Decay::Lam(0.9), vec![one_leg("v", 0, 0.0, 2)]);
    let mut a = EwmMoments::new(c.clone()).unwrap();
    let mut b = EwmMoments::new(c).unwrap();
    for (i, x) in [1.0, 4.0, 2.0, 9.0].into_iter().enumerate() {
        let at = Stamp::Raw(i as f64, 0.0);
        let out = a.step(&[x], &[], 1.0, 1.0);
        assert_eq!(
            format!("{:?}", b.predict_at(&[x], 1.0, at).pred),
            format!("{:?}", out.pred)
        );
        b.learn_at(&[x], 1.0, 1.0, at);
        assert_eq!(a, b);
        assert_eq!(b.read_at(at), a.read());
    }
    assert!(a.read()[0].is_ok());
}

/// Under a window, a row's `n_eff` is the window's weight decayed by the
/// rows of weight 0 since the last: 0.5 after one row of weight 0 four units
/// on at a half-life of 4.
#[test]
fn a_windows_step_reports_the_decayed_weight() {
    let mut c = cfg(Decay::Halflife(4.0), vec![one_leg("v", 0, 0.0, 2)]);
    c.window_rows = Some(8);
    let mut m = EwmMoments::new(c).unwrap();
    m.step(&[1.0], &[], 1.0, 1.0);
    m.step(&[2.0], &[], 4.0, 0.0);
    let out = m.step(&[3.0], &[], 1.0, 1.0);
    assert!((out.n_eff - 0.5).abs() < 1e-15, "{}", out.n_eff);
}

/// The degenerate orders: a central moment of order 1 is 0 and a cumulant of
/// order 1 is the mean, unbiased or not.
#[test]
fn the_first_order_is_zero_about_the_mean_and_the_mean_as_a_cumulant() {
    use MomentKind::*;
    let terms = vec![
        term("c1", 1, Central, true),
        term("c1u", 1, Central, false),
        term("k1", 1, Cumulant, true),
        term("k1u", 1, Cumulant, false),
    ];
    let mut m = EwmMoments::new(cfg(Decay::Lam(1.0), terms)).unwrap();
    for x in [1.0, 2.0, 6.0] {
        m.update(x, 1.0, 1.0);
    }
    assert_eq!(m.read(), [Ok(0.0), Ok(0.0), Ok(3.0), Ok(3.0)]);
}

/// A statistic is read from the moments at scale 0 with no copy of them.
#[test]
fn a_moment_that_fits_is_read_without_rescaling() {
    let c = cfg(
        Decay::Lam(0.9),
        vec![term("r", 3, MomentKind::Raw, true), one_leg("v", 0, 0.0, 2)],
    );
    let mut m = EwmMoments::new(c).unwrap();
    for x in [1.0, 4.0, 2.0] {
        m.update(x, 1.0, 1.0);
    }
    let before = UNSCALED.with(std::cell::Cell::get);
    assert!(m.read().iter().all(Result::is_ok));
    assert_eq!(UNSCALED.with(std::cell::Cell::get), before);
}

/// A fourth cumulant whose moments pass a double's range but whose value
/// does not is reported: for `x` at `−a`, `0` (four times) and `a` it is
/// `μ_4 − 3μ_2² = a⁴/3 − a⁴/3`, 0 to the rounding of `a⁴` at `a = 1e80`,
/// read at the summary's scale. Its moments overflow at scale 0.
#[test]
fn a_cumulant_whose_moments_overflow_is_read_at_their_scale() {
    let c = cfg(
        Decay::Lam(1.0),
        vec![term("k4", 4, MomentKind::Cumulant, true)],
    );
    let mut m = EwmMoments::new(c).unwrap();
    let a = 1e80;
    for x in [-a, 0.0, 0.0, 0.0, 0.0, a] {
        m.update(x, 1.0, 1.0);
    }
    assert!(m.sums[0].e > 0, "the moments are held at a scale");
    let got = m.read()[0].expect("a finite cumulant");
    assert!(got.abs() < 1e-12 * a * a * a * a, "{got:e}");
}

/// A correlation of two rows is exactly ±1, so its standard error keeps no
/// digit: withheld, whatever rounding leaves of the variance.
#[test]
fn the_standard_error_of_two_rows_correlation_is_withheld() {
    let mut t = two_legs("corr", (Leg::of(0), 1), (Leg::of(1), 1), true);
    t.kind = MomentKind::Standardized;
    let mut c = cfg(Decay::Lam(1.0), vec![t]);
    c.emit_se = true;
    let mut s = 5u64;
    for trial in 0..200 {
        let mut m = EwmMoments::new(c.clone()).unwrap();
        for _ in 0..2 {
            let (x, y) = (lcg(&mut s) * 10.0 - 5.0, lcg(&mut s) * 10.0 - 5.0);
            m.update_row(&[x, y], 1.0, 1.0 + lcg(&mut s));
        }
        let read = m.read();
        assert_eq!(read[1], Err(Withheld::NoStandardError), "trial {trial}");
    }
}

/// An unbiased form is withheld where its denominator keeps no digit of the
/// terms it is formed from: `den ≤ 64 ε Σ|terms|`. Two equal rows and a
/// third of weight `ε` give a third-moment denominator near `1.5ε`, three and
/// a fourth a fourth-moment determinant near `ε`, swept through the edge.
#[test]
fn an_unbiased_forms_denominator_is_held_to_the_digits_it_keeps() {
    let sweep = |rows: usize, order: u32| {
        let c = cfg(
            Decay::Lam(1.0),
            vec![term("t", order, MomentKind::Central, false)],
        );
        let mut eps = 1e-16f64;
        let (mut kept_some, mut lost_some) = (false, false);
        while eps < 1e-10 {
            let mut m = EwmMoments::new(c.clone()).unwrap();
            for i in 0..rows - 1 {
                m.update((i * i) as f64, 1.0, 1.0);
            }
            m.update((rows * rows) as f64, 1.0, eps);
            let s = &m.sums[0];
            let g = &m.derived.groups[0];
            let (r2, r3) = (s.r[0], s.r(g, 3));
            let want = if order == 3 {
                let den = 1.0 - 3.0 * r2 + 2.0 * r3;
                den > 64.0 * f64::EPSILON * (1.0 + 3.0 * r2 + 2.0 * r3)
            } else {
                let r4 = s.r(g, 4);
                let a1 = 1.0 - 4.0 * r2 + 6.0 * r3 - 3.0 * r4;
                let a2 = 6.0 * r2 - 6.0 * r3 + 9.0 * r4 - 9.0 * r2 * r2;
                let b1 = r2 - 2.0 * r3 + r4;
                let b2 = 1.0 - 3.0 * r2 + 2.0 * r3 - 3.0 * r4 + 3.0 * r2 * r2;
                let det = a1 * b2 - a2 * b1;
                det > 64.0 * f64::EPSILON * ((a1 * b2).abs() + (a2 * b1).abs())
            };
            assert_eq!(m.read()[0].is_ok(), want, "order {order}, eps {eps:e}");
            kept_some |= want;
            lost_some |= !want;
            eps *= 1.01;
        }
        assert!(
            kept_some && lost_some,
            "order {order}: the edge was crossed"
        );
    };
    sweep(3, 3);
    sweep(4, 4);
}

/// `C(n, k)` past the integers a `u128` holds is the floating-point
/// recurrence's: `C(200, 100)`.
#[test]
fn a_binomial_past_the_integers_is_the_recurrences() {
    let want = 9.054_851_465_610_329e58;
    let got = binomial(200, 100);
    assert!((got - want).abs() < 1e-12 * want, "{got:e}");
}

/// The seventh and eighth cumulants' closed forms, whose repeated monomials
/// add their coefficients.
#[test]
fn the_cumulants_of_orders_7_and_8_are_the_closed_forms() {
    let sorted = |p: u32| {
        let mut v = cumulant_poly(p);
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    };
    let want = |v: &[(&[u32], f64)]| {
        let mut w: Vec<(Vec<u32>, f64)> = v.iter().map(|(m, c)| (m.to_vec(), *c)).collect();
        w.sort_by(|a, b| a.0.cmp(&b.0));
        w
    };
    assert_eq!(
        sorted(7),
        want(&[
            (&[7], 1.0),
            (&[2, 5], -21.0),
            (&[3, 4], -35.0),
            (&[2, 2, 3], 210.0),
        ])
    );
    assert_eq!(
        sorted(8),
        want(&[
            (&[8], 1.0),
            (&[2, 6], -28.0),
            (&[3, 5], -56.0),
            (&[4, 4], -35.0),
            (&[2, 2, 4], 420.0),
            (&[2, 3, 3], 560.0),
            (&[2, 2, 2, 2], -630.0),
        ])
    );
}

/// An update whose moments stay below the bound is formed in place: under a
/// held scale, a row at the mean (no deviation) takes no copy of the moments.
#[test]
fn a_row_at_the_held_scale_is_formed_in_place() {
    let c = cfg(
        Decay::Lam(0.99),
        vec![term("c4", 4, MomentKind::Central, true)],
    );
    let mut m = EwmMoments::new(c).unwrap();
    let mut s = 9u64;
    for _ in 0..20 {
        m.update(1e100 * (lcg(&mut s) - 0.5), 1.0, 1.0);
    }
    assert!(m.sums[0].e > 0);
    let before = COPIED.with(std::cell::Cell::get);
    for _ in 0..20 {
        m.update(m.mean(), 1.0, 1.0);
    }
    assert_eq!(COPIED.with(std::cell::Cell::get), before);
}
