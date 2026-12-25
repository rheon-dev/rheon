//! The KS health monitor's asymptotic p-value, sizes, shape checks and row
//! admission, each held to its definition (the survivors of a mutation
//! sweep, 2026-12-24).

use super::*;

/// Kolmogorov's distribution: `Q(z) = 2 Σ_{k≥1} (−1)^{k−1} e^{−2k²z²}`, the
/// series itself, which converges for the `z` used here (its theta transform
/// is a second way to the same number).
fn kolmogorov_q(z: f64) -> f64 {
    let mut sum = 0.0;
    for k in 1..=400 {
        let term = (-2.0 * f64::from(k * k) * z * z).exp();
        sum += if k % 2 == 1 { term } else { -term };
    }
    2.0 * sum
}

/// Stephens' (1970) continuity correction: `z = (√(n1 n2/(n1+n2)) + 0.12 +
/// 0.11/√(…)) d`.
fn stephens_z(n1: usize, n2: usize, d: f64) -> f64 {
    let (a, b) = (n1 as f64, n2 as f64);
    let en = (a * b / (a + b)).sqrt();
    (en + 0.12 + 0.11 / en) * d
}

/// The asymptotic two-sided p-value is Kolmogorov's distribution at
/// Stephens' corrected `z`, on both sides of the switch of series at 0.7 and
/// near it.
#[test]
fn the_asymptotic_p_value_is_kolmogorovs_distribution() {
    let (n1, n2) = (900, 400);
    for z in [0.3, 0.5, 0.55, 0.62, 0.66, 0.69, 0.7, 0.75, 1.0, 1.5, 2.5] {
        let d = z / stephens_z(n1, n2, 1.0);
        let want = kolmogorov_q(stephens_z(n1, n2, d));
        let got = asymptotic_two_sided_p(n1, n2, d);
        assert!((got - want).abs() <= 1e-13, "z {z}: {got} against {want}");
    }
}

/// Past the exact path's work, the p-value is the asymptotic one at
/// `d = h / lcm`.
#[test]
fn a_lopsided_statistic_past_the_exact_work_takes_the_asymptotic_at_h_over_lcm() {
    let (n1, n2) = (100_000, 99_999);
    let lcm = 100_000u64 * 99_999;
    let h = lcm / 100_000 * 600;
    let d = h as f64 / lcm as f64;
    assert!(exact_unequal_work(n1, n2, h) > EXACT_WORK_LIMIT);
    let want = kolmogorov_q(stephens_z(n1, n2, d));
    assert!(want > 0.01 && want < 0.9, "{want}");
    let (mut row, mut nxt) = (Vec::new(), Vec::new());
    let got = ks_2samp_pvalue_in(n1, n2, h, lcm, &mut row, &mut nxt);
    assert!((got - want).abs() <= 1e-13, "{got} against {want}");
}

/// The rings take 8 bytes a value, saturating.
#[test]
fn the_rings_bytes_are_eight_a_value() {
    assert_eq!(feature_ks_state_bytes(3, 10), 240);
    assert_eq!(feature_ks_state_bytes(usize::MAX, 2), u64::MAX);
}

/// A monitor of 3 features keeping the newest 2 of 6 rows, fed 9 rows.
fn fed() -> FeatureHealthKs {
    let mut m = FeatureHealthKs::new(3, 6, 2);
    for i in 0..9 {
        let v = f64::from(i);
        m.update(&[v, -v, v * v], 1.0);
    }
    m
}

#[test]
fn the_sizes_are_the_settings() {
    let m = fed();
    assert_eq!((m.window(), m.recent(), m.n_features()), (6, 2, 3));
}

/// A restored monitor must match its settings in every part.
#[test]
fn a_monitor_of_another_shape_is_refused() {
    let cap = feature_ks_state_bytes(3, 6);
    let m = fed();
    assert!(m.has_shape(3, 6, 2, cap));
    assert!(!m.has_shape(3, 6, 2, cap - 1), "past the cap");
    assert!(!m.has_shape(2, 6, 2, cap), "another feature count");
    assert!(!m.has_shape(3, 7, 2, cap), "another window");
    assert!(!m.has_shape(3, 6, 3, cap), "another recent");
    let damaged = |what: &str, edit: &dyn Fn(&mut FeatureHealthKs), k, window, recent| {
        let mut bad = m.clone();
        edit(&mut bad);
        assert!(!bad.has_shape(k, window, recent, cap), "{what}");
    };
    damaged("recent 0", &|b| b.recent = 0, 3, 6, 0);
    // Empty rings, so that only the window's size is at fault.
    damaged(
        "a window no longer than the recent",
        &|b| {
            b.window = 2;
            b.rings.iter_mut().for_each(VecDeque::clear);
        },
        3,
        2,
        2,
    );
    damaged(
        "a ring past the window",
        &|b| b.rings[1].push_back(1.0),
        3,
        6,
        2,
    );
    damaged(
        "a value not a number",
        &|b| b.rings[2][0] = f64::NAN,
        3,
        6,
        2,
    );
}

/// A row with a value that is not finite, of the wrong width or of a weight
/// not positive and finite enters no ring.
#[test]
fn only_a_whole_row_of_weight_enters_the_rings() {
    let base = fed();
    for (x, w) in [
        (vec![1.0, f64::NAN, 2.0], 1.0),
        (vec![1.0, f64::INFINITY, 2.0], 1.0),
        (vec![1.0, 2.0], 1.0),
        (vec![1.0, 2.0, 3.0], 0.0),
        (vec![1.0, 2.0, 3.0], f64::INFINITY),
        (vec![1.0, 2.0, 3.0], f64::NAN),
    ] {
        let mut m = base.clone();
        m.update(&x, w);
        assert_eq!(m, base, "{x:?} of weight {w}");
    }
    let mut m = base.clone();
    m.update(&[1.0, 2.0, 3.0], 0.5);
    assert_ne!(m, base);
}
