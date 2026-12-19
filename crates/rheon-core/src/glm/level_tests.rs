//! The level's wait (the module docs, *The level*; review 584, B1c): with no
//! refit, a target's level waits, withheld and named, until its rows
//! identify it, and the fit then starts from it. Each test holds one side
//! of the condition and its other side.

use super::tests::cfg_of;
use super::*;

fn no_refit(family: GlmFamily, nf: usize) -> GlmCfg {
    GlmCfg {
        max_step: f64::INFINITY,
        ..cfg_of(family, nf, 0)
    }
}

/// **A Poisson level waits for 17 events.** Under the trigamma variance
/// `1 / (m - 0.5) <= (1/4)^2`, identification needs `m >= 16.5`, so 17 unit
/// events: a stream of zeros waits on every row, and the rows of 1 after it
/// are withheld through the 16th event and give a mean after the 17th; the
/// row that identifies the level is withheld as well (its prediction is
/// the fit before it), the model saying so before the row.
#[test]
fn a_poisson_level_waits_for_sixteen_events() {
    let mut m = Glm::new(no_refit(GlmFamily::Poisson, 1)).unwrap();
    for i in 0..50 {
        assert!(m.level_waits(), "zero row {i}");
        let s = m.step(&[0.1 * f64::from(i % 7)], &[Some(0.0)], 1.0, 1.0);
        assert!(s.pred[0].is_nan(), "zero row {i}");
    }
    assert_eq!(m.beta[0], vec![0.0, 0.0], "a level at −∞ starts no fit");
    for event in 1..=17 {
        assert!(m.level_waits(), "event {event}");
        let s = m.step(&[0.3], &[Some(1.0)], 1.0, 1.0);
        assert!(s.pred[0].is_nan(), "event {event}");
        assert_eq!(m.waits(0), event < 17, "event {event}");
    }
    assert!(!m.level_waits());
    let s = m.step(&[0.3], &[Some(1.0)], 1.0, 1.0);
    assert!(s.pred[0].is_finite());
    assert!(m.level.is_empty(), "the list empties once no level waits");
    // The fit starts from `ȳ = 17/67`.
    assert!((m.beta[0][0] - (17.0_f64 / 67.0).ln()).abs() < 1.0);
}

/// **A binomial level waits while every target is 0 or every one is 1**,
/// and until `1/(m₁ - 0.5) + 1/(m₀ - 0.5) <= 1/16`: 64 alternating rows give
/// `2/31.5 > 1/16`, short of it; 66 rows give `2/32.5 <= 1/16`.
#[test]
fn a_binomial_level_waits_for_both_outcomes() {
    let mut m = Glm::new(no_refit(GlmFamily::Binomial, 1)).unwrap();
    for _ in 0..40 {
        m.step(&[0.2], &[Some(1.0)], 1.0, 1.0);
    }
    assert!(m.waits(0), "every target 1");
    let mut m = Glm::new(no_refit(GlmFamily::Binomial, 1)).unwrap();
    for i in 0..66 {
        assert!(m.waits(0), "row {i}");
        m.step(&[0.2], &[Some(f64::from(i % 2))], 1.0, 1.0);
        if i == 63 {
            assert!(m.waits(0), "64 rows, 2 / 31.5 > 1/16");
        }
    }
    assert!(!m.waits(0), "66 rows, 2 / 32.5 <= 1/16");
}

/// **An estimated dispersion is held to its bound.** Two Gamma amounts of
/// nearly one value (the Tweedie seed's 0.00252 and 0.00257) put `ȳ`'s
/// plain standard error at 0.01, far under the cut, and the level still
/// waits: one degree of freedom says little of the spread. The same pair
/// repeated, a spread the rows have now shown many times over, is
/// identified.
#[test]
fn an_estimated_dispersion_is_held_to_its_bound() {
    let mut m = Glm::new(no_refit(GlmFamily::Gamma, 1)).unwrap();
    m.step(&[0.1], &[Some(0.00252)], 1.0, 1.0);
    m.step(&[-0.2], &[Some(0.00257)], 1.0, 1.0);
    assert!(m.waits(0), "two near values identified the level");
    let lv = m.level[0].as_ref().unwrap();
    let (sw, swy) = (m.gram[0][0], lv.xy[0]);
    let ybar = swy / sw;
    let plain = ((lv.wy2 - swy * ybar) / (sw - lv.w2 / sw) * lv.w2).sqrt() / sw / ybar;
    assert!(plain < 0.02, "{plain}");
    for i in 0..10 {
        let y = if i % 2 == 0 { 0.00252 } else { 0.00257 };
        m.step(&[0.1], &[Some(y)], 1.0, 1.0);
    }
    assert!(!m.waits(0), "twelve rows of a 1% spread");
}

/// **The Gamma's bound, either side of it, against scipy's form of the
/// test**: the level waits while `P(χ²_ν ≤ ν s²/s*²) > α`, `α = 0.05 ·
/// 6/(π² k²)`, `k = 1 + log₂ n`. Two rows `1 ± d` have `ȳ = 1`, `s² =
/// 2d²`, `ν = 1` and `k = 2` (`α = 0.0076`), and the cut puts `s*² =
/// (ȳ/4)² · 2 = 1/8`, so the bound is `16 d² ≤ q`, `q` the `χ²_1`
/// quantile at `α`, 9.071018e-5 by `scipy.stats.chi2.ppf(6 * 0.05 /
/// (pi**2 * 4), 1)`: `d = 0.0023810`. A hair under it is identified at
/// the second row; a hair over waits.
#[test]
fn the_dispersions_bound_either_side() {
    let q = 9.071_018_331e-5;
    let d0 = (q / 16.0_f64).sqrt();
    for (d, waits) in [(d0 * 0.999, false), (d0 * 1.001, true)] {
        let mut m = Glm::new(no_refit(GlmFamily::Gamma, 1)).unwrap();
        m.step(&[0.0], &[Some(1.0 + d)], 1.0, 1.0);
        assert!(m.waits(0), "one row");
        m.step(&[0.0], &[Some(1.0 - d)], 1.0, 1.0);
        assert_eq!(m.waits(0), waits, "d {d}");
    }
}

/// **The fit starts from the level by the first Fisher-scoring pass of the
/// rows it waited on**, `β = (ln ȳ, 0) + (W M + P)⁻¹ a (Σ w y x̃ − ȳ Σ w
/// x̃)`, `M = Σ w x̃x̃'`, `W = ȳ^(2−p)`, `a = ȳ^(1−p)` under the Tweedie's log
/// link: held to faer's LU on the sums formed here, and `G` to `W M`.
#[test]
fn the_fit_starts_by_the_first_pass_from_the_level() {
    let c = GlmCfg {
        family: GlmFamily::Tweedie,
        var_power: 1.5,
        ..no_refit(GlmFamily::Tweedie, 2)
    };
    let mut m = Glm::new(c).unwrap();
    let mut s = 11u64;
    let mut rows = Vec::new();
    let mut lcg = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    while m.waits(0) {
        let x = [2.0 * lcg() - 1.0, 2.0 * lcg() - 1.0];
        let y = (1.0 + x[0]) * 3.0 * lcg();
        let w = 0.5 + lcg();
        rows.push((x, y, w));
        m.step(&x, &[Some(y)], 1.0, w);
        assert!(rows.len() < 1000, "never identified");
    }
    assert!(rows.len() > 2, "{}", rows.len());
    let k = 3;
    let (mut mm, mut xy, mut msq, mut sw, mut sw2) = (vec![0.0; 9], [0.0; 3], [0.0; 2], 0.0, 0.0);
    for (x, y, w) in &rows {
        let xt = [1.0, x[0], x[1]];
        for i in 0..k {
            for j in 0..k {
                mm[i * k + j] += w * xt[i] * xt[j];
            }
            xy[i] += w * y * xt[i];
        }
        sw += w;
        sw2 += f64::from(*w > 0.0);
        for t in 0..2 {
            msq[t] += w * x[t] * x[t];
        }
    }
    let ybar = xy[0] / sw;
    let (wt, a) = (ybar.powf(0.5), ybar.powf(-0.5));
    let mut lhs: Vec<f64> = mm.iter().map(|v| wt * v).collect();
    // The ridge, 1, in pseudo-rows of the rows' mean weight (PLAN 788),
    // `sw2` counting the rows of weight above 0.
    let u = sw / sw2;
    for t in 0..2 {
        lhs[(t + 1) * k + t + 1] += u * msq[t] / sw;
    }
    let rhs: Vec<f64> = (0..k).map(|i| a * (xy[i] - ybar * mm[i * k])).collect();
    let d = crate::oracle::solve(&lhs, &rhs);
    let want = [ybar.ln() + d[0], d[1], d[2]];
    for (got, want) in m.beta[0].iter().zip(want) {
        assert!(
            (got - want).abs() <= 1e-10 * (1.0 + want.abs()),
            "{got} vs {want}"
        );
    }
    for i in 0..k {
        for j in 0..=i {
            let want = wt * mm[i * k + j];
            assert!((m.gram[0][at(i, j)] - want).abs() <= 1e-12 * want.abs().max(1.0));
        }
    }
}

/// **A zero-weight row and decay leave the wait sound**: rows of weight 0
/// first (rule 9) leave every sum 0, and a decayed history ages them
/// without moving the level's standard error, so a level identified with
/// no decay is identified on the same rows under any half-life.
#[test]
fn zero_weights_and_decay_leave_the_wait_sound() {
    let run = |lam: f64| {
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Lam(lam),
            ..no_refit(GlmFamily::Poisson, 1)
        })
        .unwrap();
        for _ in 0..3 {
            let s = m.step(&[0.5], &[Some(4.0)], 1.0, 0.0);
            assert!(s.pred[0].is_nan());
        }
        assert!(m.level[0].as_ref().unwrap().sound(2, false));
        assert_eq!(m.gram[0], vec![0.0; 3]);
        let mut at = None;
        for i in 0..40 {
            m.step(&[0.5], &[Some(4.0)], 1.0, 1.0);
            if at.is_none() && !m.waits(0) {
                at = Some(i);
            }
        }
        assert!(m.beta[0].iter().all(|b| b.is_finite()));
        at
    };
    // `Σ y = 4 n >= 16.5` at unit weights: the fifth row (`index = 4`); under
    // decay the Kish count of `n` rows is below `n`, so later, never earlier.
    assert_eq!(run(1.0), Some(4));
    assert!(run(0.9).is_some_and(|i| i >= 4));
}

/// **A waiting level's state continues to the bit, and a damaged one is
/// refused**: saved mid-wait and restored, the model's next rows are the
/// same; a list of the wrong length, or one beside a refit, is damage.
#[test]
fn a_waiting_level_restores_and_is_checked() {
    let mut m = Glm::new(no_refit(GlmFamily::Gamma, 1)).unwrap();
    m.step(&[0.1], &[Some(1.0)], 1.0, 1.0);
    m.step(&[0.3], &[Some(2.5)], 1.0, 1.0);
    assert!(m.waits(0));
    let mut r = Glm::restore(&m.state()).unwrap();
    for i in 0..30 {
        let x = [0.1 * f64::from(i)];
        let y = [Some(1.0 + 0.5 * f64::from(i % 3))];
        let (a, b) = (m.step(&x, &y, 1.0, 1.0), r.step(&x, &y, 1.0, 1.0));
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {i}");
    }
    assert_eq!(m, r);
    let mut bad = Glm::new(no_refit(GlmFamily::Gamma, 1)).unwrap();
    bad.level.push(None);
    assert!(
        Glm::restore(&bad.state()).is_err(),
        "a list of 2 for 1 target"
    );
    let mut bad = Glm::new(no_refit(GlmFamily::Gamma, 1)).unwrap();
    bad.level[0].as_mut().unwrap().w2 = -1.0;
    assert!(
        Glm::restore(&bad.state()).is_err(),
        "a squared weight below 0"
    );
    let mut bad = Glm::new(GlmCfg {
        refit_rows: 20,
        ..no_refit(GlmFamily::Gamma, 1)
    })
    .unwrap();
    bad.refit[0].done = true;
    bad.level = vec![Some(Level::new(2, false))];
    assert!(
        Glm::restore(&bad.state()).is_err(),
        "a level beside a completed refit"
    );
    let mut bad_inv = Glm::new(GlmCfg {
        link: GlmLink::Inverse,
        refit_rows: 20,
        ..no_refit(GlmFamily::Gamma, 1)
    })
    .unwrap();
    bad_inv.level = vec![Some(Level::new(2, false))];
    assert!(
        Glm::restore(&bad_inv.state()).is_err(),
        "a level under the inverse link"
    );
}

/// **Every log/logit spec with an intercept waits on its level** (at `1/4`
/// with no refit, or at `max_se` while a refit is pending); without an
/// intercept or under the inverse/power links there is no waiting level.
#[test]
fn only_the_recursions_own_start_waits() {
    let refit = Glm::new(GlmCfg {
        refit_rows: 20,
        ..no_refit(GlmFamily::Poisson, 1)
    })
    .unwrap();
    let flat = Glm::new(GlmCfg {
        fit_intercept: false,
        ..no_refit(GlmFamily::Poisson, 1)
    })
    .unwrap();
    let inv = Glm::new(GlmCfg {
        link: GlmLink::Inverse,
        refit_rows: 20,
        ..no_refit(GlmFamily::Gamma, 1)
    })
    .unwrap();
    assert!(refit.waits(0));
    assert!(flat.level.is_empty() && inv.level.is_empty());
    assert!(Glm::new(no_refit(GlmFamily::Poisson, 1)).unwrap().waits(0));
}
