//! Tests that hold `glm.rs`'s lines to numbers a mutation of them would
//! change (docs/PLAN.md task 546): each pins a value from its definition,
//! beside an ordinary case where the line has one.

use super::tests::{cfg_of, stream_of};
use super::*;

/// A buffer of `n` rows of `nf + 2` numbers: the feature(s), the target and
/// the weight, `x_i = (i + 1)/2 - n/4` in each feature column.
fn buffer(nf: usize, ys: &[f64], ws: &[f64]) -> Vec<f64> {
    let n = ys.len();
    let mut out = Vec::new();
    for i in 0..n {
        for j in 0..nf {
            out.push((i + 1) as f64 / 2.0 - n as f64 / 4.0 + j as f64 * 0.1);
        }
        out.push(ys[i]);
        out.push(ws[i]);
    }
    out
}

/// A default `refit_rows` is `max(200, 10 k)` held to what the cap holds,
/// and off below `2 k` rows: at one feature (`k = 2`) the cap holds `4`
/// rows at 96 bytes (`8 · 3 · 4`), exactly `2 k`, which is kept, and 3 at
/// 95, which is not.
#[test]
fn a_default_refit_of_two_rows_a_coefficient_is_kept() {
    assert_eq!(default_glm_refit_rows_within(1, 1, 96), 4);
    assert_eq!(default_glm_refit_rows_within(1, 1, 95), 0);
    assert_eq!(default_glm_refit_rows_within(1, 1, 24 * 200), 200);
}

/// A waiting buffer holds fewer rows than its count: one that holds as many
/// is not the shape a saved state can be in (the refit ran when it filled).
#[test]
fn a_waiting_buffer_one_short_of_its_count_is_the_shape_and_a_full_one_is_not() {
    let rows = |learned: u32| GlmRefit {
        rows: vec![0.0; learned as usize * 4],
        learned,
        ..GlmRefit::new()
    };
    let count_cfg = |refit_rows: u32| cfg_of(GlmFamily::Poisson, 2, refit_rows);
    let span_cfg = |refit_rows: u32| GlmCfg {
        refit_clock: Some(10.0),
        ..cfg_of(GlmFamily::Poisson, 2, refit_rows)
    };
    let adapt_cfg = || GlmCfg {
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    assert!(rows(5).fits(4, &count_cfg(6)));
    assert!(!rows(6).fits(4, &count_cfg(6)));
    let spanned = |learned: u32| GlmRefit {
        first: Some(Stamp::from(0.0)),
        ..rows(learned)
    };
    assert!(
        spanned(7).fits(4, &span_cfg(6)),
        "a span holds what its span has"
    );
    assert!(
        !rows(7).fits(4, &span_cfg(6)),
        "a span's rows run from its first stamp"
    );
    assert!(rows(7).fits(4, &adapt_cfg()));
    assert!(!spanned(7).fits(4, &adapt_cfg()));
    // A count of 0 reads as 1: the empty buffer fits, one row does not.
    assert!(rows(0).fits(4, &count_cfg(0)));
    assert!(!rows(1).fits(4, &count_cfg(0)));
    let done = GlmRefit {
        done: true,
        ..GlmRefit::new()
    };
    assert!(done.fits(4, &count_cfg(6)));
}

/// `(A + r I) x = b` by the Cholesky factor: `A = [[4, 2], [2, 3]]`, `b =
/// (2, 1)` gives `x = (1/2, 0)`, and at `r = 1`, `A + I = [[5, 2], [2, 4]]`
/// of determinant 16, `x = (6, 1)/16`. A pivot that is 0 (a singular `A`),
/// or infinite, is no solve.
#[test]
fn the_ridged_solve_is_the_systems_and_refuses_a_pivot_that_is_not_a_number() {
    let (mut l, mut x) = (Vec::new(), Vec::new());
    let a = [4.0, 2.0, 3.0];
    assert!(solve_ridged(&a, &[0.0; 2], &[2.0, 1.0], 2, &mut l, &mut x));
    assert!((x[0] - 0.5).abs() < 1e-15 && x[1].abs() < 1e-15, "{x:?}");
    assert!(solve_ridged(&a, &[1.0; 2], &[2.0, 1.0], 2, &mut l, &mut x));
    assert!((x[0] - 0.375).abs() < 1e-15 && (x[1] - 0.0625).abs() < 1e-15);
    // Singular: the second pivot is 1 − 1 = 0.
    assert!(!solve_ridged(
        &[1.0, 1.0, 1.0],
        &[0.0; 2],
        &[1.0, 1.0],
        2,
        &mut l,
        &mut x
    ));
    // An infinite pivot would give a factor whose solve is 0, finite.
    assert!(!solve_ridged(
        &[f64::INFINITY],
        &[0.0],
        &[1.0],
        1,
        &mut l,
        &mut x
    ));
    assert!(!solve_ridged(&[0.0], &[0.0], &[1.0], 1, &mut l, &mut x));
}

fn two_target_model() -> Glm {
    Glm::new(GlmCfg {
        n_targets: 2,
        decay: Decay::Lam(0.5),
        refit_rows: 0,
        max_step: 1.0,
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    })
    .unwrap()
}

/// Each target's own weight is `w ← λ w + v` on the rows that carried it in
/// the support, and the trait method gives the same list.
#[test]
fn a_targets_weight_is_the_decayed_weight_of_its_rows() {
    let mut m = two_target_model();
    assert_eq!(m.target_weights(), &[0.0, 0.0]);
    m.step(&[0.3], &[Some(1.0), None], 1.0, 2.0);
    assert_eq!(m.target_weights(), &[2.0, 0.0]);
    // A count of -1 is outside the support: it only ages the first.
    m.step(&[0.3], &[Some(-1.0), Some(3.0)], 1.0, 0.5);
    assert_eq!(m.target_weights(), &[1.0, 0.5]);
    m.step(&[0.3], &[Some(2.0), Some(0.0)], 1.0, 1.0);
    assert_eq!(m.target_weights(), &[1.5, 1.25]);
    let mut out = vec![9.0];
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, vec![1.5, 1.25]);
}

/// A solve that fails is counted, and the count is the accessor's: a
/// ridge of `1e-300` is lost beside a first row's `G = x̃x̃'`, rank 1, so
/// its second pivot is `1 + 1e-300 − 1 = 0`; the second row, at another
/// `x`, makes `G` definite and fails nothing.
#[test]
fn a_solve_that_fails_in_a_learned_row_is_counted() {
    let mut m = Glm::new(GlmCfg {
        ridge: 1e-300,
        refit_rows: 0,
        max_step: 1.0,
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    })
    .unwrap()
    .unlevelled();
    assert_eq!(m.solve_failures(), 0);
    m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.solve_failures(), 1);
    m.step(&[2.0], &[Some(3.0)], 1.0, 1.0);
    assert_eq!(m.solve_failures(), 1);
    m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.solve_failures(), 1, "G is definite from here on");
}

/// A refit that cannot solve its first pass (three rows at one `x`, a
/// ridge of `1e-300`) is failed and counted, after the failures the rows'
/// own solves already counted (so a count that multiplies shows). The
/// weights 1, 3 and 12 make `G` 1, 4 and 16 times `x̃x̃'`, and the targets
/// all 1 keep `W = 1`, so each pivot is a perfect square and the second is
/// exactly 0, not rounding's.
#[test]
fn a_refit_that_cannot_solve_is_failed_and_counted() {
    let mut m = Glm::new(GlmCfg {
        ridge: 1e-300,
        ..cfg_of(GlmFamily::Poisson, 1, 3)
    })
    .unwrap()
    .unlevelled();
    // The refit is the third row's: it adds one to that row's own failure.
    for (w, failures) in [(1.0, 1), (3.0, 2), (12.0, 4)] {
        m.step(&[1.0], &[Some(1.0)], 1.0, w);
        assert_eq!(m.solve_failures(), failures);
    }
    let st = m.refit_status()[0];
    assert!(st.done && st.failed, "{st:?}");
}

/// The bytes the refit buffers can hold: `8 · targets · refit_rows ·
/// (n_features + 2)`, at features other than 2 (where `n + 2` is `2 n`).
#[test]
fn the_refit_reservation_is_the_buffers_bytes() {
    let m = Glm::new(GlmCfg {
        n_targets: 2,
        ..cfg_of(GlmFamily::Poisson, 3, 10)
    })
    .unwrap();
    assert_eq!(m.refit_reservation(), 2 * 8 * 10 * 5);
    let m = Glm::new(GlmCfg {
        n_targets: 3,
        ..cfg_of(GlmFamily::Poisson, 1, 7)
    })
    .unwrap();
    assert_eq!(m.refit_reservation(), 3 * 8 * 7 * 3);
}

/// After the refit the sums are those of its rows at the fit: `G = Σ v W(η)
/// x̃x̃'`, `W` the family's Fisher weight at the row's `η` under the
/// fitted coefficients, written out from the family's own `working`.
#[test]
fn the_refit_rebuilds_the_gram_from_the_rows_at_the_fit() {
    let n = 40;
    let c = cfg_of(GlmFamily::Poisson, 3, n as u32);
    let rows = stream_of(GlmFamily::Poisson, 4, n, 21);
    let v = |i: usize| 0.5 + 0.25 * (i % 4) as f64;
    let mut m = Glm::new(c.clone()).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, v(i));
    }
    assert!(m.refit_status()[0].done);
    let (b, fam, k) = (m.coefficients()[0].clone(), c.family(), 4);
    let mut want = vec![0.0; k * (k + 1) / 2];
    for (i, (x, y)) in rows.iter().enumerate() {
        let wk = fam.working(dot_aug(&b, x, true), *y).unwrap();
        let xt: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
        for a in 0..k {
            for z in 0..=a {
                want[at(a, z)] += v(i) * wk.w * xt[a] * xt[z];
            }
        }
    }
    let got = &m.gram[0];
    let size = want.iter().fold(0.0_f64, |s, t| s.max(t.abs()));
    assert!(
        max_gap(got, &want) <= 1e-12 * size,
        "{:e}: {got:?} vs {want:?}",
        max_gap(got, &want)
    );
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The penalized objective `Σ v d(y, μ)/2 + Σ P_i b_i²/2`, the Poisson
/// deviance `2 (y ln(y/μ) − (y − μ))` written out: two rows at `x = ±1`
/// of weights 0.5 and 2, `b = (0.2, 0.5)`, `R = 2`. The intercept takes no
/// penalty and the slope `R` times the feature's weighted mean square, 1.
#[test]
fn the_objective_is_the_deviance_and_the_ridge_penalty() {
    let c = GlmCfg {
        ridge: 2.0,
        ..cfg_of(GlmFamily::Poisson, 1, 10)
    };
    let rows = [1.0, 2.0, 0.5, -1.0, 0.0, 2.0];
    let b = [0.2, 0.5];
    let (mu1, mu2) = ((0.2_f64 + 0.5).exp(), (0.2_f64 - 0.5).exp());
    let d1 = 2.0 * (2.0 * (2.0 / mu1).ln() - (2.0 - mu1));
    let d2 = 2.0 * mu2;
    let want = 0.5 * 0.5 * d1 + 0.5 * 2.0 * d2 + 0.5 * 2.0 * (0.5 * 0.5);
    let got = objective(&c, &c.family(), &rows, 1, &b);
    assert!((got - want).abs() < 1e-14 * want, "{got} vs {want}");
    // A row whose `η` gives no mean makes it infinite.
    let inverse = GlmCfg {
        link: GlmLink::Inverse,
        family: GlmFamily::Gamma,
        ..c
    };
    assert!(objective(&inverse, &inverse.family(), &rows, 1, &[-1.0, 0.0]).is_infinite());
}

/// The refit's start is the intercept at the link of the weighted mean,
/// from the buffer's rows: where the start is the fit, a pass finds nothing
/// to move. Features all 0 and a ridge of `1e-12` leave the intercept
/// `ln ȳ`; its first step is below `1e-11`, its second at the rounding.
#[test]
fn the_start_is_the_links_value_at_the_buffers_mean() {
    let c = GlmCfg {
        ridge: 1e-12,
        ..cfg_of(GlmFamily::Poisson, 3, 10)
    };
    let ys = [1.0, 4.0, 2.0, 0.0, 3.0, 6.0, 2.0, 1.0];
    let ws = [1.0, 2.0, 1.0, 1.0, 0.5, 1.0, 1.0, 2.0];
    let mut rows = Vec::new();
    for (y, w) in ys.iter().zip(ws) {
        rows.extend_from_slice(&[0.0, 0.0, 0.0, *y, w]);
    }
    let (b, passes, converged) = refit_fit(&c, &rows, 3).unwrap();
    let (sv, svy): (f64, f64) = ys
        .iter()
        .zip(ws)
        .fold((0.0, 0.0), |(s, t), (y, w)| (s + w, t + w * y));
    assert!(converged && passes <= 2, "{passes} passes");
    assert!((b[0] - (svy / sv).ln()).abs() < 1e-9, "{b:?}");
    assert!(b[1..].iter().all(|v| v.abs() < 1e-12), "{b:?}");
}

/// Rows of weight 0 carry no mean: the start is 0, which is the fit
/// (nothing but the ridge), found in the first pass.
#[test]
fn a_buffer_of_zero_weights_starts_and_stays_at_zero() {
    let c = cfg_of(GlmFamily::Poisson, 1, 10);
    let rows = buffer(1, &[1.0, 3.0, 2.0], &[0.0, 0.0, 0.0]);
    let (b, passes, converged) = refit_fit(&c, &rows, 1).unwrap();
    assert!(converged);
    assert_eq!((passes, b), (1, vec![0.0, 0.0]));
}

/// Without an intercept the start is 0 for every coefficient, however the
/// targets run: a Poisson fit on `x = ±1, ±2` with targets 5, 2, 2, 5 has
/// `Σ (y − 1) x = 0`, so `β = 0` is the fit and the first pass moves
/// nothing (the mean 3.5 would put `ln 3.5` in the slope).
#[test]
fn without_an_intercept_the_start_is_zero() {
    let c = GlmCfg {
        fit_intercept: false,
        ..cfg_of(GlmFamily::Poisson, 1, 10)
    };
    let rows = [-2.0, 5.0, 1.0, -1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 2.0, 5.0, 1.0];
    let (b, passes, converged) = refit_fit(&c, &rows, 1).unwrap();
    assert!(converged);
    assert_eq!((passes, b), (1, vec![0.0]));
}

/// A buffered row's weight is aged by every row after it: each row's
/// `λ` multiplies the weights already held, at features other than 2.
#[test]
fn the_buffers_weights_decay_row_by_row() {
    let lam: f64 = 0.9;
    for nf in [1, 3] {
        let mut m = Glm::new(GlmCfg {
            decay: Decay::Lam(lam),
            ..cfg_of(GlmFamily::Poisson, nf, 50)
        })
        .unwrap();
        let w = [1.0, 2.0, 0.5, 1.5, 1.0];
        for (i, wi) in w.iter().enumerate() {
            let x: Vec<f64> = (0..nf).map(|j| 0.1 * (i + j) as f64).collect();
            m.step(&x, &[Some(1.0 + i as f64)], 1.0, *wi);
        }
        let held = &m.refit[0].rows;
        let decay = m.refit[0].decay;
        assert_eq!(held.len(), 5 * (nf + 2));
        for (i, wi) in w.iter().enumerate() {
            let want = wi * lam.powi((w.len() - 1 - i) as i32);
            let got = held[i * (nf + 2) + nf + 1] * decay;
            assert!((got - want).abs() < 1e-15, "nf {nf} row {i}: {got} {want}");
            assert_eq!(held[i * (nf + 2) + nf], 1.0 + i as f64, "the target");
        }
    }
}

/// A state saved while a refit's buffer is filling restores, at features
/// other than 2, where the row's width `n + 2` and `2 n` are not the same.
#[test]
fn a_state_saved_mid_buffer_restores_at_any_width() {
    for nf in [1, 3] {
        let rows = stream_of(GlmFamily::Poisson, nf + 1, 60, 3);
        let mut m = Glm::new(cfg_of(GlmFamily::Poisson, nf, 100)).unwrap();
        for (x, y) in &rows[..40] {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        assert_eq!(m.refit[0].learned, 40);
        let back = Glm::restore(&m.state()).unwrap();
        assert_eq!(back, m, "nf {nf}");
    }
}

/// A prediction under a floor is the model's with that floor, and the
/// model's own floor is put back.
#[test]
fn a_prediction_under_a_floor_is_the_models_with_that_floor() {
    let rows = stream_of(GlmFamily::Poisson, 3, 30, 5);
    let mut m = Glm::new(GlmCfg {
        min_weight: 1e9,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap();
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let x = [0.2, -0.4];
    assert!(m.predict(&x, 1.0).pred[0].is_nan());
    let open = m.predict_with_floor(&x, &[None], 1.0, 0.0);
    assert!(open.pred[0].is_finite() && open.pred[0] > 0.0, "{open:?}");
    let mut twin = m.clone();
    twin.cfg.min_weight = 0.0;
    assert_eq!(open, twin.predict(&x, 1.0));
    let shut = m.predict_with_floor(&x, &[None], 1.0, 1e12);
    assert!(shut.pred[0].is_nan());
    assert_eq!(m.cfg.min_weight, 1e9, "the model's own floor is back");
}

/// A refit that runs its 100 passes without settling is counted as a
/// failure and says so: Fisher scoring under the Gamma's log link
/// converges linearly, at a rate that rises with the targets' spread, and
/// targets whose logarithm has a standard deviation of 5 (13 orders of
/// magnitude between the extremes) take more than 100 passes. The fit it
/// leaves is the pass cap's, finite, not an error.
#[test]
fn a_refit_that_runs_to_its_pass_cap_is_counted_as_a_failure() {
    let mut s = 12345u64;
    let mut lcg = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut normal = || {
        let (u, v) = (lcg(), lcg());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let n = 200;
    let mut m = Glm::new(cfg_of(GlmFamily::Gamma, 3, n)).unwrap();
    for _ in 0..n {
        let x: Vec<f64> = (0..3).map(|_| normal()).collect();
        let y = (5.0 * normal()).exp();
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let st = m.refit_status()[0];
    assert!(st.done && !st.failed, "{st:?}");
    assert_eq!(st.passes, GLM_REFIT_PASSES);
    assert_eq!(m.solve_failures(), 1);
    assert!(m.coefficients()[0].iter().all(|b| b.is_finite()));
}

/// A step that leaves the link's range is halved until it does not: the
/// Gamma family under its inverse link (a mean only where `η > 0`) on
/// features of spread 2 and every tenth target 50 times the others', whose
/// first full step takes `η` below 0 for some row, and which halves it
/// once. The fit it ends at is the penalized objective's optimum, whose
/// score `Σ v W (z − η) x̃ − P b` is 0: it is held to 1e-9 of the score's
/// terms (measured 1e-12), where a line search that took no step left the
/// start's, which is of their size.
#[test]
fn a_step_out_of_the_links_range_is_halved_to_the_fit() {
    let (nf, n) = (3, 100);
    let c = GlmCfg {
        link: GlmLink::Inverse,
        ..cfg_of(GlmFamily::Gamma, nf, n as u32)
    };
    let mut buf = Vec::new();
    for (i, (x, y)) in stream_of(GlmFamily::Poisson, 4, n, 7).iter().enumerate() {
        buf.extend(x.iter().map(|v| 2.0 * v));
        buf.push(if i % 10 == 0 { 50.0 * y + 1.0 } else { y + 1.0 });
        buf.push(1.0);
    }
    let (b, passes, converged) = refit_fit(&c, &buf, nf).unwrap();
    assert!(converged && passes < GLM_REFIT_PASSES, "{passes}");
    let fam = c.family();
    let mut score = vec![0.0; 4];
    let mut terms = 0.0_f64;
    for row in buf.chunks_exact(nf + 2) {
        let wk = fam.working(dot_aug(&b, &row[..nf], true), row[nf]).unwrap();
        let xt = [1.0, row[0], row[1], row[2]];
        for (s, t) in score.iter_mut().zip(xt) {
            *s += row[nf + 1] * wk.score * t;
            terms = terms.max((row[nf + 1] * wk.score * t).abs());
        }
    }
    let pen = buffer_penalties(&c, &buf, nf);
    for ((s, bi), p) in score.iter_mut().zip(&b).zip(&pen) {
        *s -= p * bi;
    }
    assert!(
        score.iter().all(|s| s.abs() <= 1e-9 * terms),
        "score {score:?} against terms of {terms}"
    );
}

// ---- mutants-w11: the refit over a span's cap, its bytes and its flag ----

const S: i128 = 1_000_000_000;

fn spanned(nf: usize, targets: usize) -> Glm {
    let mut c = cfg_of(GlmFamily::Poisson, nf, 0);
    c.n_targets = targets;
    c.refit_clock = Some(1e12);
    Glm::new(c).unwrap()
}

fn stamp_bytes() -> u64 {
    std::mem::size_of::<Option<Stamp>>() as u64
}

/// The refit buffers' bytes: a stamp a target, and `n_features + 2` numbers
/// of 8 bytes a row held and a row to come, each target's.
#[test]
fn the_refit_buffers_bytes_are_counted_by_target_row_and_width() {
    let mut m = spanned(3, 2);
    assert_eq!(m.refit_held_bytes(0), 2 * stamp_bytes());
    assert_eq!(m.refit_held_bytes(5), 8 * 5 * (3 + 2) + 2 * stamp_bytes());
    let data = stream_of(GlmFamily::Poisson, 4, 4, 7);
    for (i, (x, y)) in data.iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * S));
        m.step(x, &[Some(*y), Some(*y)], 1.0, 1.0);
    }
    // Four rows in each of two buffers.
    assert_eq!(
        m.refit_held_bytes(1),
        8 * (2 * 4 * (3 + 2) + (3 + 2)) + 2 * stamp_bytes()
    );
}

/// The warning's flag is state: saved after the warning, it restores raised.
#[test]
fn a_warned_flag_survives_a_save() {
    let mut c = cfg_of(GlmFamily::Poisson, 2, 0);
    c.refit_clock = Some(1e12);
    c.max_state_bytes = Some(2000);
    let mut m = Glm::new(c).unwrap();
    for (i, (x, y)) in stream_of(GlmFamily::Poisson, 3, 40, 5).iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * S));
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.warned && m.over.is_none());
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let key = b"\xa6warned";
    assert!(bytes.windows(key.len()).any(|w| w == key));
    let back = Glm::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    assert!(back.warned);
}

/// The cap is asked of a row that would be learned into a refit still
/// waiting, on a span, and of no other.
#[test]
fn the_refit_cap_is_asked_of_learned_rows_of_open_targets_on_a_span_only() {
    let data = stream_of(GlmFamily::Poisson, 3, 30, 9);
    let (x, y) = &data[0];
    // A row of no weight takes no room: a cap of the stamps alone holds it.
    let mut m = spanned(2, 1);
    m.cfg.max_state_bytes = Some(stamp_bytes());
    m.stamp_next(Stamp::Ns(0));
    m.step(x, &[Some(*y)], 1.0, 0.0);
    assert_eq!(m.state_over_cap(), None);
    // A row for a target it does not carry takes none either.
    let mut m = spanned(2, 1);
    m.cfg.max_state_bytes = Some(stamp_bytes() + 16);
    m.stamp_next(Stamp::Ns(0));
    m.step(x, &[None], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), None);
    // Nor does a row once the refit is done: its buffer is empty.
    let mut m = spanned(2, 1);
    m.cfg.refit_clock = Some(3.0);
    for (i, (x, y)) in data[..8].iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * S));
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.refit_status()[0].done);
    m.cfg.max_state_bytes = Some(stamp_bytes() + 16);
    m.stamp_next(Stamp::Ns(9 * S));
    m.step(x, &[Some(*y)], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), None);
    // And a model with no span checks no cap: it learns on as a free one.
    let c = cfg_of(GlmFamily::Poisson, 2, 6);
    let (mut capped, mut free) = (Glm::new(c.clone()).unwrap(), Glm::new(c.clone()).unwrap());
    capped.cfg.max_state_bytes = Some(1);
    for (x, y) in &data {
        let (a, b) = (
            capped.step(x, &[Some(*y)], 1.0, 1.0),
            free.step(x, &[Some(*y)], 1.0, 1.0),
        );
        assert_eq!(
            a.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(capped.state_over_cap(), None);
}

/// A row refused at the cap is predicted by the fit's mean where the
/// target's weight has reached `min_weight`, and by nothing before.
#[test]
fn a_row_refused_at_the_cap_is_predicted_where_the_weight_has_reached_the_floor() {
    let data = stream_of(GlmFamily::Poisson, 3, 30, 11);
    let mut c = cfg_of(GlmFamily::Poisson, 2, 0);
    c.refit_clock = Some(1e12);
    c.min_weight = 2.0;
    let mut m = Glm::new(c).unwrap();
    // Room for five rows and the stamp.
    m.cfg.max_state_bytes = Some(stamp_bytes() + 5 * 32);
    for (i, (x, y)) in data[..5].iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * S));
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert_eq!(m.state_over_cap(), None);
    m.stamp_next(Stamp::Ns(5 * S));
    let refused = m.step(&data[5].0, &[Some(data[5].1)], 1.0, 1.0);
    assert!(m.state_over_cap().is_some());
    assert!(refused.pred[0].is_finite(), "{:?}", refused.pred);
    // Before the floor: nothing to say.
    let mut c = cfg_of(GlmFamily::Poisson, 2, 0);
    c.refit_clock = Some(1e12);
    c.min_weight = 2.0;
    let mut m = Glm::new(c).unwrap();
    m.cfg.max_state_bytes = Some(stamp_bytes());
    m.stamp_next(Stamp::Ns(0));
    let first = m.step(&data[0].0, &[Some(data[0].1)], 1.0, 1.0);
    assert!(m.state_over_cap().is_some());
    assert!(first.pred[0].is_nan(), "{:?}", first.pred);
}

/// The adaptive refit's bulk rule, each of its three conditions on both
/// sides of its threshold. What the bulk determines alone is what a fit its
/// few high-leverage rows pin fails: 0.94 of 2.82 at the 128-row fit a
/// Tweedie power of 3 gave with a target near 0, where an outlier's left
/// the bulk determining 2.96 of 2.99.
#[test]
fn the_bulk_rule_needs_the_bulk_to_determine_half_the_fit() {
    let (n, edf) = (128, 2.815);
    let need = 16.0 * edf;
    assert!(bulk_settled(4, n, 128.0, edf, 2.8));
    // The case it is for: few rows above the cut, every row's weight 1,
    // and those few determining the fit.
    assert!(!bulk_settled(4, n, 128.0, edf, 0.94));
    // Each threshold, at it and just past it.
    assert!(bulk_settled(4, n, need, edf, 0.5 * edf));
    assert!(!bulk_settled(4, n, need, edf, 0.5 * edf * (1.0 - 1e-12)));
    assert!(!bulk_settled(4, n, need * (1.0 - 1e-12), edf, edf));
    assert!(bulk_settled(6, 120, 128.0, edf, edf));
    assert!(!bulk_settled(7, 120, 128.0, edf, edf));
}

/// `edf_of` against its definition, `tr(G (G + P)⁻¹)`, by the oracle's LU:
/// a well-determined direction counts about 1, one the ridge dominates
/// about 0, an unpenalized one (`P_e = 0`, the intercept's) exactly 1; and
/// `ridge_share` is `max_e P_e [(G + P)⁻¹]_ee`.
#[test]
fn the_edf_of_an_information_is_its_trace_against_the_ridge() {
    // G = [[400, 10, 0], [10, 50, 2], [0, 2, 0.01]], packed lower.
    let g = [400.0, 10.0, 50.0, 0.0, 2.0, 0.01];
    let full = [400.0, 10.0, 0.0, 10.0, 50.0, 2.0, 0.0, 2.0, 0.01];
    let pen = [0.0, 1.0, 2.0];
    let mut tr = 0.0;
    let mut share: f64 = 0.0;
    for e in 0..3 {
        let mut a = full;
        for i in 0..3 {
            a[i * 3 + i] += pen[i];
        }
        let mut unit = [0.0; 3];
        unit[e] = 1.0;
        let col = crate::oracle::solve(&a, &unit);
        tr += full[e * 3..e * 3 + 3]
            .iter()
            .zip(&col)
            .map(|(p, q)| p * q)
            .sum::<f64>();
        share = share.max(pen[e] * col[e]);
    }
    let (mut l, mut v) = (Vec::new(), Vec::new());
    let got = edf_of(&g, &pen, 3, &mut l, &mut v).unwrap();
    assert!((got - tr).abs() <= 1e-13, "{got} against {tr}");
    assert!(got > 1.9 && got < 2.1, "{got}");
    let got_share = ridge_share(&g, &l, &pen, 3, &mut v);
    assert!(
        (got_share - share).abs() <= 1e-13,
        "{got_share} against {share}"
    );
    assert!(
        got_share > 0.9,
        "the third direction is the penalty's: {got_share}"
    );
    // No factor where `G + P` has a pivot that is not positive.
    assert!(edf_of(&[1.0, 2.0, 1.0], &[0.0; 2], 2, &mut l, &mut v).is_none());
}

/// A stream whose slopes only three rows of 256 inform: every other row's
/// features within 0.006 of 0, so the bulk determines the intercept and
/// those three rows, at a leverage near 1, the two slopes. The bulk's count
/// rule alone (3 rows of 64 above half the cut, `n_kish` 64 against
/// `16 · edf`) committed that fit at the check of 64 rows; the bulk alone
/// determines about 1 of its 2.9 degrees of freedom, so the refit waits for
/// rows that inform the slopes, and commits once they come.
#[test]
fn a_fit_only_its_few_high_leverage_rows_determine_is_not_committed() {
    let c = GlmCfg {
        adaptive_refit: true,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    let row = |i: usize| -> (Vec<f64>, f64) {
        let x = match i {
            5 => vec![3.0, 0.0],
            40 => vec![0.0, 3.0],
            50 => vec![3.0, 3.0],
            _ => vec![
                1e-3 * (((i * 7) % 11) as f64 - 5.0),
                1e-3 * (((i * 5) % 13) as f64 - 6.0),
            ],
        };
        (x, [1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 1.0][i % 7])
    };
    let mut m = Glm::new(c.clone()).unwrap();
    for i in 0..256 {
        let (x, y) = row(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let st = m.refit_status()[0];
    assert!(!st.done && st.learned == 256, "{st:?}");
    // Rows whose features spread inform the slopes, and the refit commits.
    let rest = stream_of(GlmFamily::Poisson, 3, 1024, 93);
    for (x, y) in &rest {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let st = m.refit_status()[0];
    assert!(st.done && !st.failed, "{st:?}");
}

/// A refit's buffer holds a positive target only where a row has both a
/// target above 0 and a weight above 0 once decayed: a Tweedie's dispersion
/// starts there, and every other family's needs no such row.
#[test]
fn only_a_row_of_positive_target_and_weight_starts_a_tweedies_dispersion() {
    let tw = cfg_of(GlmFamily::Tweedie, 1, 0);
    let holds = |c: &GlmCfg, ys: &[f64], ws: &[f64], decay: f64| {
        holds_positive(c, &buffer(1, ys, ws), 1, decay)
    };
    assert!(!holds(&tw, &[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0], 1.0));
    assert!(!holds(&tw, &[0.0, 3.0, 0.0], &[1.0, 0.0, 1.0], 1.0));
    assert!(!holds(&tw, &[0.0, 3.0, 0.0], &[1.0, 1.0, 1.0], 0.0));
    assert!(holds(&tw, &[0.0, 3.0, 0.0], &[1.0, 1.0, 1.0], 1.0));
    let poisson = cfg_of(GlmFamily::Poisson, 1, 0);
    assert!(holds(&poisson, &[0.0, 0.0], &[1.0, 1.0], 1.0));
}

/// A Tweedie takes no try's fit of zero targets alone: zeros do not fix its
/// dispersion, so a fit of them is not one to install, and before its refit
/// commits it runs as the model with no refit does. Without an intercept the
/// fit of a buffer of zeros is finite and away from the recursion's, so an
/// installed one shows in the coefficients.
#[test]
fn a_tweedie_installs_no_fit_of_zero_targets_alone() {
    let plain = GlmCfg {
        var_power: 1.5,
        fit_intercept: false,
        min_weight: 0.0,
        standardize: None,
        ..cfg_of(GlmFamily::Tweedie, 2, 0)
    };
    let adaptive = GlmCfg {
        adaptive_refit: true,
        ..plain.clone()
    };
    let (mut p, mut a) = (Glm::new(plain).unwrap(), Glm::new(adaptive).unwrap());
    for i in 0..64 {
        let x = [
            ((i * 7) % 11) as f64 / 5.0 - 1.0,
            ((i * 5) % 13) as f64 / 6.0 - 1.0,
        ];
        p.step(&x, &[Some(0.0)], 1.0, 1.0);
        a.step(&x, &[Some(0.0)], 1.0, 1.0);
        assert!(!a.refit_status()[0].done, "row {i}");
        for (b, want) in a.beta[0].iter().zip(&p.beta[0]) {
            assert!((b - want).abs() <= 1e-12, "row {i}: {b} {want}");
        }
    }
}

/// The binomial guard shrinks a step only where its proximal root is
/// nearer than the multiplier handed in: at a multiplier equal to the
/// root's it does not fire, so the row is not counted as guarded; a hair
/// above, it does. The root is the Logit equation's, found here by
/// bisection.
#[test]
fn the_guard_fires_only_where_it_shrinks_the_step() {
    let (eta, y, q) = (3.5_f64, 0.0_f64, 5.0_f64);
    let fam = Family::new("t", GlmFamily::Binomial, GlmLink::Logit, 1.5).unwrap();
    let wk = fam.working(eta, y).unwrap();
    let qp = q / (1.0 + wk.w * q);
    let moved = wk.score * qp;
    assert!(moved.abs() > WAITING_CAP);
    // `u − η = q (y − μ(u))`, `q = q' / (1 − w q')`, `w` the row's Fisher
    // weight.
    let (mut lo, mut hi) = (-30.0_f64, eta);
    for _ in 0..200 {
        let u = 0.5 * (lo + hi);
        if u - eta - q * (y - 1.0 / (1.0 + (-u).exp())) < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
    }
    let shrink = (lo - eta) / moved;
    let g = RowGuard::Binomial {
        link: GlmLink::Logit,
        eta: wk.eta,
        y,
        w: 1.0,
    };
    let got = g.scale(moved, false, 1.0, qp, wk.w).expect("fires below 1");
    assert!((got - shrink).abs() <= 1e-12 * shrink, "{got} {shrink}");
    assert_eq!(g.scale(moved, false, got, qp, wk.w), None, "at the root's");
    assert_eq!(
        g.scale(moved, false, got.next_up(), qp, wk.w),
        Some(got),
        "above it"
    );
    // A step no larger than the waiting cap is left alone.
    assert_eq!(g.scale(WAITING_CAP, false, 2.0, qp, wk.w), None);
    assert!(
        g.scale(WAITING_CAP.next_up(), false, 2.0, qp, wk.w)
            .is_some()
    );
}

/// Where the row has no prior left to hold it (`wq` 0, negative, infinite
/// or not a number), the binomial proximal root is the link of the target,
/// the clip's ends at 0 and 1: the inverse link of the root gives the
/// target back, and the root at a very large finite `wq` comes to it.
#[test]
fn a_binomial_root_without_a_prior_is_the_link_of_the_target() {
    let mean = |link: GlmLink, u: f64| match link {
        GlmLink::Logit => 1.0 / (1.0 + (-u).exp()),
        GlmLink::Probit => 0.5 * libm::erfc(-u / std::f64::consts::SQRT_2),
        _ => -(-u.exp()).exp_m1(),
    };
    for link in [GlmLink::Logit, GlmLink::Probit, GlmLink::CLogLog] {
        let (lo, hi) = link.clip();
        for wq in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            for y in [0.05, 0.3, 0.5, 0.9] {
                let (u, passes) = binomial_prox_root(link, 0.7, wq, y);
                assert!(u > lo && u < hi && passes == 0, "{link:?} {wq} {y}: {u}");
                let back = mean(link, u);
                assert!((back - y).abs() <= 1e-12, "{link:?} {wq} {y}: {u} {back}");
            }
            assert_eq!(binomial_prox_root(link, 0.7, wq, 0.0).0, lo);
            assert_eq!(binomial_prox_root(link, 0.7, wq, 1.0).0, hi);
        }
        // The prior's limit: at `wq = 1e12` the root is within the prior's
        // share of the link of the target.
        for y in [0.05, 0.3, 0.9] {
            let (limit, _) = binomial_prox_root(link, 0.7, f64::INFINITY, y);
            let (u, _) = binomial_prox_root(link, 0.7, 1e12, y);
            assert!((u - limit).abs() <= 1e-9, "{link:?} {y}: {u} {limit}");
        }
    }
}

/// The identity link's binomial root, for targets and `η` on every side of
/// the unit interval: the root of `(u − η) u (1 − u) + c (u − y) = 0` in
/// `(0, 1)`, found by bisection, in a handful of Newton passes.
#[test]
fn a_binomial_identity_root_is_found_in_few_passes() {
    let fam = Family::new("glm", GlmFamily::Binomial, GlmLink::Identity, 0.0).unwrap();
    for eta in [-4.0, -0.5, 0.2, 0.9, 1.0, 1.5, 5.0, 40.0] {
        for y in [0.2, 0.5, 0.8] {
            for c in [1e-3, 0.2, 2.5, 25.0] {
                let p = |u: f64| (u - eta) * u * (1.0 - u) + c * (u - y);
                let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
                for _ in 0..80 {
                    let u = 0.5 * (lo + hi);
                    if p(u) < 0.0 {
                        lo = u;
                    } else {
                        hi = u;
                    }
                }
                let mean = fam.mean(eta).map(|(_, m)| m);
                let r = exact_step_root(&fam, eta, c, y, mean).expect("an interior root");
                let what = format!("η {eta} y {y} c {c}: {} {lo}", r.u);
                assert!((r.u - lo).abs() <= 1e-12, "{what}");
                assert!(r.passes <= 10, "{what}, {} passes", r.passes);
            }
        }
    }
}

/// The identity link's Gamma root where `c / y²` underflows, so the solve is
/// rescaled: the root of `(u − η) u² + c (u − y) = 0` above `max(0, η)`, to
/// a few parts in `1e14` of a bisection over `ln u`, for `η` below, at and
/// above 0, small and large beside the root.
#[test]
fn a_rescaled_gamma_root_solves_its_equation() {
    let fam = Family::new("glm", GlmFamily::Gamma, GlmLink::Identity, 0.0).unwrap();
    for (c, y) in [(1e-10_f64, 1e50_f64), (1e-20, 1e70), (1.0, 1e60)] {
        let root = (c * y).cbrt();
        for eta in [-1e3 * root, -1.0, 0.0, 1e-3 * root, 0.5 * root, 1e3 * root] {
            let p = |u: f64| (u - eta) * u * u + c * (u - y);
            let (mut lo, mut hi) = (1e-30_f64.ln(), y.ln());
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                if p(mid.exp()) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let want = lo.exp();
            let r = exact_step_root(&fam, eta, c, y, fam.mean(eta).map(|(_, m)| m))
                .unwrap_or_else(|| panic!("c {c} y {y} η {eta}: no root"));
            assert!(
                (r.u - want).abs() <= 1e-12 * want,
                "c {c} y {y} η {eta}: {} {want}",
                r.u
            );
        }
    }
}
