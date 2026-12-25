//! Lee and Mykland's flag where a tail is below the doubles' range: a small
//! `lm_alpha`, and a count of returns just above 1 (PLAN 1041). Each `edge`
//! is the `|L|` at which `2 P(t_ν > c |L|)` equals the per-row level `p_n =
//! 2 Φ̄(c (C_n + S_n β*))`, both logs in 60-digit mpmath (the t's tail by
//! `2F1`, the normal's by `erfc`, the edge by bisection).

use super::*;

/// Returns of `±1` in turn, `n` of them at the weights `w` gives: every
/// product is 1, so `σ_i` is 1 and `L_i` is the return.
fn learned(c: RealizedCfg, n: usize, w: impl Fn(usize) -> f64) -> Realized {
    let mut m = Realized::new(c).unwrap();
    for i in 0..n {
        let r = if i % 2 == 0 { 1.0 } else { -1.0 };
        m.step(&[], &[Some(r)], 1.0, w(i));
    }
    m
}

fn cfg(lm_alpha: f64) -> RealizedCfg {
    RealizedCfg {
        n_targets: 1,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        lm_window_rows: None,
        lm_alpha,
        max_state_bytes: None,
    }
}

/// The flag of a return `l`, on the row after those `m` learned.
fn flag(m: &Realized, l: f64) -> f64 {
    let out = m.predict_with(&[], &[Some(l)], 1.0);
    assert!(
        (out.pred[5] - l).abs() <= 1e-15 * l.abs(),
        "{}",
        out.pred[5]
    );
    out.pred[6]
}

/// A flag stands past the edge and not short of it, on either side of 0.
fn parts_at(m: &Realized, edge: f64, what: &str) {
    for sign in [1.0, -1.0] {
        assert_eq!(flag(m, sign * edge * (1.0 + 1e-9)), 1.0, "past {what}");
        assert_eq!(flag(m, sign * edge * (1.0 - 1e-9)), 0.0, "short of {what}");
    }
}

/// After 1,001 returns, 1,000 products, the edge is where the paper's
/// significance puts it down to the least double above 0. `1 − α` is 1 for
/// an `α` under 5.6e-17, which made the threshold infinite, and is off by a
/// tenth of `α` at 1e-16.
#[test]
fn a_small_significance_has_the_edge_it_names() {
    for (alpha, edge) in [
        (1e-2, 5.731_380_341_229_591_3),
        (1e-16, 17.557_426_779_649_286),
        (1e-17, 18.485_239_308_264_216),
        (1e-300, 472_711_402_128.780_87),
        (5e-324, 19_081_771_217_773.378),
    ] {
        let m = learned(cfg(alpha), 1_001, |_| 1.0);
        parts_at(&m, edge, &format!("the edge at alpha {alpha:e}"));
    }
}

/// Kish's count of the returns is 1.0097 under a half-life of 0.13 rows,
/// while Lee and Mykland's window holds 1,000 products: the normal level is
/// `e^-1052`, which underflowed, and a return of 1,000 deviations was no
/// jump. Its edge is 131.75.
#[test]
fn a_count_just_above_one_has_an_edge() {
    let mut c = cfg(DEFAULT_LM_ALPHA);
    c.decay = Decay::Halflife(0.13);
    c.lm_window_rows = Some(1_002);
    let m = learned(c, 1_200, |_| 1.0);
    assert_eq!(flag(&m, 1_000.0), 1.0);
    parts_at(&m, 131.751_583_196_326_45, "the edge at n 1.0097");
}

/// The same in a window of two rows, one of weight 0.004, whose count is
/// 1.008: its edge, at 504 products, is 731.
#[test]
fn a_window_of_one_heavy_row_has_an_edge() {
    let mut c = cfg(DEFAULT_LM_ALPHA);
    c.window_rows = Some(2);
    c.lm_window_rows = Some(1_002);
    let m = learned(c, 1_200, |i| if i % 2 == 0 { 1.0 } else { 0.004 });
    parts_at(&m, 731.362_926_465_988, "the edge at n 1.008");
}

/// With the volatility known the flag is the paper's, `|L| > C_n + S_n β*`,
/// to the last bit: the double after the threshold is a jump and the
/// threshold is not, among them the counts at which `c |L|` rounds onto `c`
/// times the threshold and the two tails tie.
#[test]
fn with_a_known_volatility_the_flag_parts_at_the_threshold() {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let ln_pi = libm::log(std::f64::consts::PI);
    for alpha in [1e-2, 1e-17, 1e-300] {
        let mut ties = 0;
        for n in 2..200 {
            let n = f64::from(n);
            let g = (2.0 * libm::log(n)).sqrt();
            let c_n = g / c - (ln_pi + libm::log(libm::log(n))) / (2.0 * c * g);
            let edge = c_n + 1.0 / (c * g) * -libm::log(-libm::log1p(-alpha));
            let past = edge.next_up();
            ties += usize::from(c * past == c * edge);
            let flag = |l| series::lm_jump(l, n, f64::INFINITY, alpha);
            assert_eq!(
                (flag(edge), flag(past)),
                (0.0, 1.0),
                "n {n} alpha {alpha:e}"
            );
        }
        assert!(ties > 0, "alpha {alpha:e}");
    }
}
