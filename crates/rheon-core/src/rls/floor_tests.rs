//! The floor on one step's decay (the module doc, *A long step*): what the
//! fit holds after it, against faer's LU on the rows summed by hand, and
//! the error of the rows after it, against the truth that made them.

use super::*;
use crate::OnlineModel;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    (-2.0 * lcg(s).ln()).sqrt() * (std::f64::consts::TAU * lcg(s)).cos()
}

fn cfg(k: usize, hl: f64) -> RlsCfg {
    RlsCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(hl),
        delta: 1.0,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    }
}

/// The rows of a stream as the definition weighs them: a step decays them
/// by `λ^d`, or by `L / n` where that would take the count `n` of the rows
/// held, itself the sum of their decays, through `L = min(c, (κ − 1) / 2)`,
/// `κ` Kish's size of their decayed weights.
struct ByHand {
    c: f64,
    hl: f64,
    /// `(decay, weight, z, y)` a row learned.
    rows: Vec<(f64, f64, Vec<f64>, f64)>,
    faded: f64,
    w_sum: f64,
}

impl ByHand {
    fn new(k: usize, hl: f64) -> Self {
        Self {
            c: (k + 1) as f64 / 4.0,
            hl,
            rows: Vec::new(),
            faded: 1.0,
            w_sum: 0.0,
        }
    }

    fn count(&self) -> f64 {
        self.rows.iter().map(|r| r.0).sum()
    }

    /// Kish's size of the rows at their decayed weights.
    fn kish(&self) -> f64 {
        let s1: f64 = self.rows.iter().map(|r| r.0 * r.1).sum();
        s1 * s1 / self.rows.iter().map(|r| (r.0 * r.1).powi(2)).sum::<f64>()
    }

    fn step(&mut self, x: &[f64], y: Option<f64>, d: f64, w: f64) -> f64 {
        let n = self.count();
        let learns = y.is_some() && w > 0.0;
        let mut lam = 0.5f64.powf(d / self.hl);
        if n > 0.0 {
            let line = self.c.min((self.kish() - 1.0) / 2.0);
            if line > lam * n * (1.0 + 1e-9) {
                lam = (line / n).min(1.0);
            }
        }
        for r in &mut self.rows {
            r.0 *= lam;
        }
        self.faded *= lam;
        let held: f64 = self.rows.iter().map(|r| r.0 * r.1).sum();
        self.w_sum = (0.5f64.powf(d / self.hl) * self.w_sum).max(held) + w;
        if learns {
            let z = std::iter::once(1.0).chain(x.iter().copied()).collect();
            self.rows.push((1.0, w, z, y.unwrap()));
        }
        lam
    }

    /// The system the rows make, `δ T m` on its diagonal, and its solution
    /// by faer's LU.
    fn fit(&self, delta: f64) -> (Vec<f64>, Vec<f64>) {
        let k = self.rows[0].2.len();
        let weight: f64 = self.rows.iter().map(|r| r.0 * r.1).sum();
        let prior = delta * self.faded * weight / self.count();
        let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
        for i in 0..k {
            a[i * k + i] = prior;
        }
        for (decay, w, z, y) in &self.rows {
            for i in 0..k {
                b[i] += decay * w * z[i] * y;
                for j in 0..k {
                    a[i * k + j] += decay * w * z[i] * z[j];
                }
            }
        }
        let beta = crate::oracle::solve(&a, &b);
        (a, beta)
    }
}

fn row(k: usize, s: &mut u64) -> (Vec<f64>, f64) {
    let x: Vec<f64> = (0..k).map(|_| normal(s)).collect();
    let y = 0.3 + x.iter().sum::<f64>() + normal(s);
    (x, y)
}

/// Every sum of the fit across long steps, null runs and rows of weight 0
/// is the rows' at the floored decay, by faer's LU: the coefficients, the
/// weight, the weight reported and a row's leverage, at equal weights in
/// three units, whatever the size of the step.
#[test]
fn the_fit_is_the_rows_at_the_floored_decay_by_faers_lu() {
    for k in [2usize, 4, 10] {
        for (unit, spread, delta) in [
            (1.0, 0.0, 1.0),
            (1e-3, 0.0, 1.0),
            (1e5, 0.0, 1.0),
            // The prior's size is re-read lazily at uneven weights, so it is
            // too light here to show.
            (1.0, 1.0, 1e-9),
        ] {
            let hl = 20.0;
            let mut c = cfg(k, hl);
            c.delta = delta;
            let mut m = Rls::new(c).unwrap();
            let mut hand = ByHand::new(k, hl);
            let mut s = 31 + k as u64;
            let mut floored = 0;
            for i in 0..220usize {
                let (x, y) = row(k, &mut s);
                let d = match i {
                    0 => 0.0,
                    // Before there are `c` rows, on a settled fit, on rows
                    // that teach nothing, on two rows running, and past
                    // where the decay is 0 in doubles.
                    3 | 90 | 131 | 140 | 141 => 400.0,
                    60 => 45.0,
                    170 => 1e5,
                    _ => 1.0,
                };
                let y = (!(130..133).contains(&i)).then_some(y);
                let w = if i == 141 {
                    0.0
                } else {
                    unit * (spread * normal(&mut s)).exp()
                };
                let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
                m.row_gram_leverage_into(&x, d, true, &mut h, &mut g, &mut dg);
                let lam = hand.step(&x, y, d, w);
                floored += u32::from(lam > 0.5f64.powf(d / hl) * (1.0 + 1e-9));
                m.step(&x, &[y], d, w);
                let what = format!("k {k} unit {unit} spread {spread} row {i}");
                assert!((m.n_eff() / hand.w_sum - 1.0).abs() < 1e-10, "{what}");
                let held: f64 = hand.rows.iter().map(|r| r.0 * r.1).sum();
                assert!((m.w_target[0] / held - 1.0).abs() < 1e-10, "{what}");
                assert!((m.held_rows() / hand.kish() - 1.0).abs() < 1e-9, "{what}");
                let (a, beta) = hand.fit(delta);
                if i <= 2 * k && spread > 0.0 {
                    // Next to no prior and about as many rows as
                    // coefficients: the system is near singular.
                    continue;
                }
                for (got, want) in m.coefficients()[0].iter().zip(&beta) {
                    assert!((got - want).abs() < 1e-8, "{what}: {got} against {want}");
                }
                if y.is_some() && w > 0.0 && i > 0 {
                    // The leverage is of the row against the rows before it
                    // at this step's decay: the system less the row's own.
                    let z: Vec<f64> = std::iter::once(1.0).chain(x).collect();
                    let n = z.len();
                    let mut before = a;
                    for r in 0..n {
                        for c in 0..n {
                            before[r * n + c] -= w * z[r] * z[c];
                        }
                    }
                    let want = crate::oracle::quad_form(&before, &z);
                    assert!(
                        (h[0] / want - 1.0).abs() < 1e-6,
                        "{what}: {} against {want}",
                        h[0]
                    );
                }
            }
            assert!(floored >= 5, "k {k}: {floored} steps floored");
        }
    }
}

/// The line itself, from either side. A settled fit keeps the count
/// `λ^d n`, to the bit the plain decay's, down to `c`, and `c` at every
/// longer step. Four rows a clock brought together are worth
/// `(4 − 1) / 2` where that is under `c`, the most a step can leave of so
/// few.
#[test]
fn a_step_stops_at_a_quarter_row_a_coefficient_and_not_before() {
    let (k, hl) = (10usize, 20.0);
    let warm = |rows: usize, step: f64| {
        let mut m = Rls::new(cfg(k, hl)).unwrap();
        let mut s = 3u64;
        for i in 0..rows {
            let (x, y) = row(k, &mut s);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { step }, 1.0);
        }
        m
    };
    let (x, y) = row(k, &mut 5u64);
    for (warm, line) in [(warm(200, 1.0), 11.0 / 4.0), (warm(4, 0.0), 1.5)] {
        let n = warm.w_target[0];
        let tie = hl * (n / line).log2();
        for (d, floored) in [
            (tie - 1.0, false),
            (tie * (1.0 - 1e-9), false),
            (tie * (1.0 + 1e-9), true),
            (tie + 1.0, true),
            (1e3 * tie, true),
        ] {
            let mut m = warm.clone();
            m.step(&x, &[Some(y)], d, 1.0);
            let plain = Decay::Halflife(hl).factor_at_run_time(d) * n + 1.0;
            if floored {
                assert!((m.w_target[0] - (line + 1.0)).abs() < 1e-12, "{d}");
                assert!(m.w_target[0] > plain, "{d}");
            } else {
                assert_eq!(m.w_target[0].to_bits(), plain.to_bits(), "{d}");
            }
        }
        // Rows that teach nothing leave the same, however many long steps
        // they come at: a memory on the line stays there.
        let mut null = warm.clone();
        for _ in 0..50 {
            null.step(&x, &[None], 1e3 * tie, 1.0);
            assert!((null.w_target[0] - line).abs() < 1e-12);
        }
    }
}

/// A run of null targets on an even clock holds the fit at the line, and
/// `weight_sum`, which counts those rows, stays where an even clock puts it.
#[test]
fn null_rows_do_not_pile_up_in_the_weight_reported() {
    let (k, hl) = (4usize, 5.0);
    let mut m = Rls::new(cfg(k, hl)).unwrap();
    let mut s = 13u64;
    let (lam, mut want) = (Decay::Halflife(hl).factor_at_run_time(1.0), 0.0);
    for i in 0..300 {
        let (x, y) = row(k, &mut s);
        let (d, l) = if i == 0 { (0.0, 1.0) } else { (1.0, lam) };
        m.step(&x, &[(i < 60).then_some(y)], d, 1.0);
        want = l * want + 1.0;
        assert_eq!(m.n_eff().to_bits(), f64::to_bits(want), "row {i}");
    }
    assert!((m.w_target[0] - 1.25).abs() < 1e-12, "{}", m.w_target[0]);
}

/// A memory already under the line, as a state saved before there was one
/// can hold, decays as the spec says: the line keeps what a step would
/// take, and returns nothing.
#[test]
fn a_memory_under_the_line_decays_as_the_spec_says() {
    let mut m = Rls::new(cfg(4, 20.0)).unwrap();
    let mut s = 11u64;
    for i in 0..100 {
        let (x, y) = row(4, &mut s);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    for (share, plain) in [(0.999, true), (1.001, false)] {
        let mut m = m.clone();
        let to = share * 1.25 / m.w_target[0];
        m.w_target[0] *= to;
        m.s2 *= to * to;
        let n = m.w_target[0];
        m.step(&[0.0; 4], &[None], 7.0, 1.0);
        let want = Decay::Halflife(20.0).factor_at_run_time(7.0) * n;
        if plain {
            assert_eq!(m.w_target[0].to_bits(), want.to_bits());
        } else {
            assert!((m.w_target[0] - 1.25).abs() < 1e-12);
        }
    }
}

/// A clock that steps evenly under equal weights never reaches it, however
/// short the half-life: `(κ − 1) / 2` is then the count one more step
/// leaves. Uneven weights reach it only at a half-life whose own memory,
/// a step on, is under the line. Everywhere else the weights are the plain
/// recursion's to the bit on every row.
#[test]
fn an_even_clock_decays_as_the_spec_says_at_any_half_life() {
    let mut uneven = 0;
    for k in [2usize, 4, 20, 40] {
        for hl in [0.3, 0.5, 1.0, 2.0, 3.0, 7.0, 20.0] {
            for spread in [0.0, 1.5] {
                let mut m = Rls::new(cfg(k, hl)).unwrap();
                let lam = Decay::Halflife(hl).factor(1.0);
                let c = (k + 1) as f64 / 4.0;
                // `t` rows of any weights: Kish's size is at most `t`.
                let clear = (1..500).all(|t| {
                    let left = lam * (1.0 - lam.powi(t)) / (1.0 - lam);
                    left >= c.min(f64::from(t - 1) / 2.0)
                });
                if spread > 0.0 && !clear {
                    continue;
                }
                uneven += u32::from(spread > 0.0);
                let mut s = 77 + k as u64;
                let mut want = 0.0;
                for i in 0..500 {
                    let (x, y) = row(k, &mut s);
                    let w = (spread * normal(&mut s)).exp();
                    let (d, l) = if i == 0 { (0.0, 1.0) } else { (1.0, lam) };
                    m.step(&x, &[Some(y)], d, w);
                    want = l * want + w;
                    assert_eq!(
                        m.w_target[0].to_bits(),
                        want.to_bits(),
                        "k {k} half-life {hl} spread {spread} row {i}"
                    );
                    assert_eq!(m.n_eff().to_bits(), want.to_bits());
                }
            }
        }
    }
    assert!(uneven >= 12, "{uneven}");
}

/// The error of the rows after a gap of 20 half-lives, over 300 streams of
/// 10 features and noise of variance 1, against the truth: the decay
/// carried through left the rows after it to be fitted exactly, 584 noise
/// variances at the worst of them, where the floor leaves the estimate's
/// variance under the noise's on every row; so do weights spread over
/// decades. Where the truth moved over the gap, the old fit is gone as
/// soon as the plain decay's is.
#[test]
fn the_rows_after_a_gap_are_not_fitted_exactly() {
    let (k, before, after) = (10usize, 120usize, 140usize);
    // The error at each row after the gap, over the streams.
    let run = |moved: bool, spread: f64, null_run: bool| -> Vec<f64> {
        let streams = 300;
        let mut sq = vec![0.0; after];
        for g in 0..streams {
            let mut s = 1000 + 7919 * g as u64;
            let mut truth: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
            let mut m = Rls::new(cfg(k, 20.0)).unwrap();
            for i in 0..before + after {
                if i == before && moved {
                    truth.fill_with(|| normal(&mut s));
                }
                if i == before && null_run {
                    for _ in 0..400 {
                        m.step(&vec![0.5; k], &[None], 1.0, 1.0);
                    }
                }
                let x: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
                let mean = 0.3 + x.iter().zip(&truth).map(|(a, b)| a * b).sum::<f64>();
                let w = (spread * normal(&mut s)).exp();
                let d = match i {
                    0 => 0.0,
                    _ if i == before && !null_run => 400.0,
                    _ => 1.0,
                };
                let step = m.step(&x, &[Some(mean + normal(&mut s))], d, w);
                if i >= before {
                    sq[i - before] += (step.pred[0] - mean).powi(2) / streams as f64;
                }
            }
        }
        sq
    };
    let worst = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let still = run(false, 0.0, false);
    assert!(worst(&still) < 1.2, "{}", worst(&still));
    let spread = run(false, 1.0, false);
    assert!(worst(&spread) < 1.6, "{}", worst(&spread));
    let nulls = run(false, 0.0, true);
    assert!(worst(&nulls) < 1.3, "{}", worst(&nulls));
    let moved = run(true, 0.0, false);
    // The truth's own move on the first row, 20 variances, falling.
    assert!(worst(&moved[1..]) < 21.0, "{}", worst(&moved[1..]));
    let settled = moved[100..].iter().sum::<f64>() / 40.0;
    let as_still = still[100..].iter().sum::<f64>() / 40.0;
    assert!(settled < 1.15 * as_still, "{settled} against {as_still}");
}

/// Fixed coefficients hold no direction the rows must pin: under equality
/// constraints `c` is a quarter row a free coefficient.
#[test]
fn constraints_leave_a_quarter_row_a_free_coefficient() {
    let mut c = cfg(10, 20.0);
    let mut matrix = vec![vec![0.0; 10]; 3];
    for (i, r) in matrix.iter_mut().enumerate() {
        r[i] = 1.0;
    }
    c.constraints = Some(LinearConstraints {
        matrix,
        rhs: vec![0.5; 3],
    });
    let mut m = Rls::new(c).unwrap();
    let mut s = 9u64;
    for i in 0..100 {
        let (x, y) = row(10, &mut s);
        m.step(&x, &[Some(y)], if i == 60 { 400.0 } else { 1.0 }, 1.0);
        if i == 60 {
            assert!(
                (m.w_target[0] - (2.0 + 1.0)).abs() < 1e-12,
                "{}",
                m.w_target[0]
            );
        }
    }
}
