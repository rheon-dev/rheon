//! PLAN 584 (review M8): the penalty in the features' units, the centred
//! one pass, and the adaptive refit's conditions read from the weights the
//! fit uses and from the decay.

use super::tests::{cfg_of, stream_of};
use super::*;

fn adaptive(k: usize, tau: f64) -> ExpectileCfg {
    ExpectileCfg {
        adaptive_refit: true,
        ridge: 1e-6,
        ..cfg_of(k, tau)
    }
}

/// M8-1: **a feature's units do not change the fit.** Under a ridge that
/// matters (0.1), the same stream with its features multiplied by 0.001 and
/// by 1000, and shifted by 1e4: every prediction is the same to rounding,
/// since each slope's penalty is `r (W/S)` times its feature's spread
/// about its mean and the one pass keeps the centred moments. Under the
/// former absolute ridge a feature of spread 0.001 read a slope of 0.67
/// of its truth.
#[test]
fn m8_1_a_features_units_do_not_change_the_fit() {
    let rows = stream_of(2, 1500, 3);
    let run = |scale: f64, shift: f64, refit: bool| {
        let mut c = cfg_of(2, 0.8);
        c.ridge = 0.1;
        c.adaptive_refit = refit;
        let mut m = Expectile::new(c).unwrap();
        rows.iter()
            .map(|(x, y)| {
                let xs: Vec<f64> = x.iter().map(|v| v * scale + shift).collect();
                m.step(&xs, &[Some(*y)], 1.0, 1.0).pred[0]
            })
            .collect::<Vec<f64>>()
    };
    for refit in [false, true] {
        let unit = run(1.0, 0.0, refit);
        for (scale, shift) in [(1e-3, 0.0), (1e3, 0.0), (1.0, 1e4)] {
            let got = run(scale, shift, refit);
            for (i, (a, b)) in got.iter().zip(&unit).enumerate().skip(2) {
                assert!(
                    (a - b).abs() <= 1e-7 * (1.0 + b.abs()),
                    "refit {refit} scale {scale} shift {shift} row {i}: {a} vs {b}"
                );
            }
        }
    }
}

/// M8-5: **at a tail level the fit's effective sample is that of the
/// weights it uses.** The same 128 rows checked at levels 0.5 and 0.99:
/// at 1/2 every row weighs alike and the Kish count, 128, passes sixteen
/// times the fit's degrees of freedom; at 0.99 the few rows above the fit
/// weigh 99 times the rest, and the Kish count of `v a` is far under it, so
/// the check does not commit there (the raw weights' count, 128, passed it,
/// with half a dozen rows above the fit).
#[test]
fn m8_5_a_tail_levels_count_is_the_heavy_sides() {
    let rows = stream_of(2, 128, 6);
    for (tau, passes) in [(0.5, true), (0.99, false)] {
        let mut fit = Fit {
            ridge: 1e-6,
            icpt: true,
            ..Fit::default()
        };
        for (x, y) in &rows {
            fit.z.push(1.0);
            fit.z.extend_from_slice(x);
            fit.y.push(*y);
            fit.v.push(1.0);
        }
        let got = fit.refit(3, tau, None).unwrap();
        let check = leverage_check(&fit, &got.beta, 3, tau).unwrap();
        let need = check.edf / crate::refit_rule::H_CUT;
        assert_eq!(
            check.n_kish >= need,
            passes,
            "tau {tau}: Kish {} against {need}",
            check.n_kish
        );
    }
}

/// M8-5: **at the 0.99 expectile the default fit is the exact one's.**
/// 2,100 rows of three coefficients and exponential noise, no decay (the
/// replay commits at 2,048, the one pass 1.25 standard errors from the
/// batch fit at 1,024, PLAN 815): the
/// default model's fitted values at its rows are within the exact batch
/// expectile's own yardstick, `RMS · √(p/n)`, of the exact fit of every row
/// (the review measured 1.9 yardsticks with the raw weights' count deciding
/// the commit, 0.6 with the fit's).
#[test]
fn m8_5_the_default_tail_fit_is_the_exact_ones() {
    let rows = stream_of(2, 2100, 12);
    let mut m = Expectile::new(adaptive(2, 0.99)).unwrap();
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.refit_status()[0].done);
    let mut fit = Fit {
        ridge: 1e-6,
        icpt: true,
        ..Fit::default()
    };
    for (x, y) in &rows {
        fit.z.push(1.0);
        fit.z.extend_from_slice(x);
        fit.y.push(*y);
        fit.v.push(1.0);
    }
    let exact = fit.refit(3, 0.99, None).unwrap().beta;
    let got = &m.coefficients()[0];
    let n = rows.len() as f64;
    let (mut gap, mut rss) = (0.0, 0.0);
    for (x, y) in &rows {
        let e = exact[0] + exact[1] * x[0] + exact[2] * x[1];
        let g = got[0] + got[1] * x[0] + got[2] * x[1];
        gap += (g - e) * (g - e);
        rss += (y - e) * (y - e);
    }
    let yardstick = (rss / n).sqrt() * (3.0 / n).sqrt();
    let gap = (gap / n).sqrt();
    assert!(gap <= yardstick, "{gap} against {yardstick}");
}

/// M8-5: **a check that does not commit installs its fit.** After the
/// first check of a tail stream it does not commit, the coefficients are
/// the exact fit of the buffer's rows, and the sums the one pass goes on
/// from solve to it.
#[test]
fn m8_5_a_check_that_does_not_commit_installs_its_fit() {
    let rows = stream_of(2, 16, 9);
    let mut m = Expectile::new(adaptive(2, 0.95)).unwrap();
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let st = m.refit_status()[0];
    assert_eq!((st.learned, st.done), (16, false), "{st:?}");
    let mut fit = Fit {
        ridge: 1e-6,
        icpt: true,
        ..Fit::default()
    };
    for (x, y) in &rows {
        fit.z.push(1.0);
        fit.z.extend_from_slice(x);
        fit.y.push(*y);
        fit.v.push(1.0);
    }
    let want = fit.refit(3, 0.95, None).unwrap().beta;
    let got = m.coefficients()[0].clone();
    for (a, b) in got.iter().zip(&want) {
        assert!(
            (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
            "{got:?} vs {want:?}"
        );
    }
}

/// M8-4: **the plateau is the decay's.** With no decay the share the rows
/// of the last check keep stays 1 whatever the weights; under a half-life it
/// is the product of the decay factors since the check, and it starts again
/// at each check.
#[test]
fn m8_4_the_plateau_is_the_decays_alone() {
    let rows = stream_of(2, 40, 2);
    let mut m = Expectile::new(adaptive(2, 0.9)).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, if i % 3 == 0 { 50.0 } else { 0.01 });
        assert_eq!(m.refit[0].kept, 1.0);
    }
    let mut c = adaptive(2, 0.9);
    c.decay = Decay::Halflife(10.0);
    let lam = c.decay.factor(1.0);
    let mut m = Expectile::new(c).unwrap();
    for (i, (x, y)) in rows.iter().take(20).enumerate() {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if i == 15 {
            assert_eq!(m.refit[0].tried, 16);
            assert_eq!(m.refit[0].kept, 1.0);
        }
    }
    if !m.refit[0].done {
        let want = lam.powi(4);
        assert!(
            (m.refit[0].kept - want).abs() <= 1e-15,
            "{}",
            m.refit[0].kept
        );
    }
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// A stream whose leverage does not settle on a few rows (the feature 30
/// on every eighth row and 0 on the rest), through the try at 256 learned
/// rows, row `i` a clock step of `d(i)`: whether the try committed. No
/// earlier try does.
fn done_at_256(half: f64, d: impl Fn(usize) -> f64, seed: u64) -> bool {
    let mut s = seed;
    let mut m = Expectile::new(ExpectileCfg {
        decay: Decay::Halflife(half),
        ..adaptive(1, 0.5)
    })
    .unwrap();
    for i in 0..256 {
        let x = if i % 8 == 7 { 30.0 } else { 0.0 };
        let y = (-(lcg(&mut s).ln())) * 2.0;
        m.step(&[x], &[Some(y)], d(i), 1.0);
        assert!(!m.refit[0].done || i == 255, "seed {seed}: done at {i}");
    }
    assert_eq!(m.refit[0].tried, 256, "seed {seed}: the try at 256");
    m.refit[0].done
}

/// **A single clock gap is no plateau** (review 2.2 A, B4; PLAN 781). A
/// gap of 20 half-lives eight rows before the try at 256 rows fades the
/// rows of the try at 128 at once, under 7.5% of their weight, and the
/// plateau committed on the eight rows after the gap, whatever they were.
/// The fade must be spread over the rows since the last try: the row
/// midway through them (the 193rd) keeps at least the square root of what
/// the last try's row keeps. After the gap it keeps as little, and the try
/// waits for the leverage rule, as a fresh start's does.
#[test]
fn a_gap_before_a_try_is_no_plateau() {
    let half = 400.0;
    for seed in 1..=6 {
        let gap = |i: usize| if i == 247 { 20.0 * half } else { 1.0 };
        assert!(!done_at_256(half, gap, seed), "seed {seed}");
    }
}

/// **A steady fade is a plateau** (the other side of the gap's rule). A
/// half-life of 20 rows, no gap: at the try of 256 rows the rows of the
/// try at 128 keep `2^(−128/20)` of their weight and the midway row
/// `2^(−63/20)`, more than its square root, so the plateau commits where
/// the leverage rule, on a Kish count of about 58 rows, does not.
#[test]
fn a_steady_fade_is_a_plateau() {
    for seed in 1..=6 {
        assert!(done_at_256(20.0, |_| 1.0, seed), "seed {seed}");
    }
}
