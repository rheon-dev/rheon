//! `quantile`'s refit (`robust::quantile_refit`; docs/PLAN.md task 278,
//! D-Q2).

use super::*;
use crate::OnlineModel;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn base(tau: f64, decay: Decay, refit_rows: u32) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay,
        loss: RobustLoss::Quantile { tau },
        ridge: 1e-6,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

/// Laplace-ish noise: a difference of two exponentials, from the LCG.
fn laplace(s: &mut u64) -> f64 {
    let u = 0.5 * (lcg(s) + 1.0);
    let v = 0.5 * (lcg(s) + 1.0);
    0.5 * ((u.max(1e-300)).ln() - (v.max(1e-300)).ln())
}

/// One row: the features, the targets and the weight.
type Row = ([f64; 2], Vec<Option<f64>>, f64);

/// `y = 1 + 2x₀ − x₁ + 0.5·Laplace` on one target, or two (the second
/// `−3 + x₁ + 0.5·Laplace`, null every 17 rows), the first `wild` rows'
/// first target `1e4` off, and a zero-weight row every 9 where asked.
fn stream(n: usize, seed: u64, wild: usize, targets: usize, zeros: bool) -> Vec<Row> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let x = [lcg(&mut s), lcg(&mut s)];
            let off = if i < wild { 1e4 } else { 0.0 };
            let y0 = 1.0 + 2.0 * x[0] - x[1] + 0.5 * laplace(&mut s) + off;
            let mut y = vec![Some(y0)];
            if targets == 2 {
                let y1 = -3.0 + x[1] + 0.5 * laplace(&mut s);
                y.push((i % 17 != 3).then_some(y1));
            }
            let w = if zeros && i % 9 == 4 { 0.0 } else { 1.0 };
            (x, y, w)
        })
        .collect()
}

fn run(m: &mut Robust, data: &[Row]) -> Vec<Vec<f64>> {
    data.iter()
        .map(|(x, y, w)| m.step(x, y, 1.0, *w).pred)
        .collect()
}

fn bits(p: &[Vec<f64>]) -> Vec<Vec<u64>> {
    p.iter()
        .map(|r| r.iter().map(|v| v.to_bits()).collect())
        .collect()
}

fn kinds() -> [u32; 4] {
    super::quantile_refit::PASS_KINDS.with(std::cell::Cell::get)
}

fn reset_kinds() {
    super::quantile_refit::PASS_KINDS.with(|c| c.set([0; 4]));
}

/// The refit fires on the row a target's learned rows reach the count, a
/// row outside the band counted as one: the predictions part from those of
/// a run whose refit waits past the data on the next row and not before.
/// It moves its own target alone -- the other's predictions are that run's
/// to the bit until its own buffer fills -- and the solve cadence is that
/// run's on every row.
#[test]
fn the_refit_fires_on_its_count_and_moves_its_own_target_alone() {
    let data = stream(400, 3, 0, 2, false);
    let mut c = base(0.5, Decay::Lam(0.999), 10_000);
    c.n_targets = 2;
    c.max_rows_between_solves = 7;
    c.solve_every = f64::INFINITY;
    let mut off = Robust::new(c.clone()).unwrap();
    c.refit_rows = 100;
    let mut on = Robust::new(c).unwrap();
    let mut fills = [None, None];
    let mut first_move = [None, None];
    for (i, (x, y, w)) in data.iter().enumerate() {
        let (a, b) = (on.step(x, y, 1.0, *w).pred, off.step(x, y, 1.0, *w).pred);
        assert_eq!(on.rows_since_solve, off.rows_since_solve, "row {i}");
        assert_eq!(on.since_solve, off.since_solve, "row {i}");
        for j in 0..2 {
            if first_move[j].is_none() && a[j].to_bits() != b[j].to_bits() {
                first_move[j] = Some(i);
            }
            if fills[j].is_none() && !on.refit[j].open() {
                fills[j] = Some(i);
            }
        }
    }
    // Target 0 is on every row and fills on row 99; target 1 is null on
    // rows 3, 20, 37, 54, 71, 88 and 105, so its 100th row is row 106.
    assert_eq!(fills, [Some(99), Some(106)]);
    assert_eq!(first_move, [Some(100), Some(107)]);
    let st = on.refit_status();
    assert!(
        st.iter().all(|s| s.done && s.passes > 0 && !s.failed),
        "{st:?}"
    );
}

/// The refit's fit is the minimum of the smoothed check loss over its rows
/// at the band its own residuals draw and the level run over it (the module
/// docs of `quantile_refit`): one Newton step of that loss from the fit, solved by
/// `crate::oracle`'s LU on the raw system written from the definition,
/// returns the fit, at two levels, with and without decay, at no ridge and
/// at a ridge of 1e-3. The band's scale is drawn here by hand -- the
/// weighted median of `|r|` (the lower middle: sorted, the first value at
/// which the cumulative weight reaches half), over `Φ⁻¹(3/4)` as a literal
/// -- not by the implementation's helpers (review round 10, S2-2). The
/// ridge enters as `F`'s penalty, `½ (W_h λ / 2h) |β|²` on the slopes
/// (`standardize` off, `D = 1`), `W_h` the band rows' weight: the Newton
/// system then carries `W_h λ` on the slopes' diagonal, and a step that
/// leaves it out moves the fit, which is the evidence the ridge is read.
#[test]
fn the_refit_is_the_smoothed_check_losss_stationary_point() {
    // `Φ⁻¹(3/4)`, scipy's `norm.ppf(0.75)`.
    const Q3: f64 = 0.674_489_750_196_081_7;
    let quantile_of = |a: &[f64], v: &[f64], p: f64| -> f64 {
        let mut pairs: Vec<(f64, f64)> = a.iter().copied().zip(v.iter().copied()).collect();
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        let target = p * v.iter().sum::<f64>();
        let mut cum = 0.0;
        for (value, weight) in pairs {
            cum += weight;
            if cum >= target {
                return value;
            }
        }
        unreachable!("the weights sum to their total")
    };
    for ridge in [0.0, 1e-3] {
        for (tau, lam) in [(0.5, 1.0), (0.8, 1.0), (0.5, 0.995), (0.8, 0.995)] {
            let n = 300;
            let data = stream(n, 11, 5, 1, false);
            let mut c = base(tau, Decay::Lam(lam), n as u32);
            c.ridge = ridge;
            let mut m = Robust::new(c).unwrap();
            run(&mut m, &data);
            let st = m.refit_status()[0];
            assert!(st.done && st.passes > 0 && !st.ran_to_cap(), "{st:?}");
            let fit = m.coefficients().unwrap()[0].clone();
            // The rows' decayed weights and true Kish effective sample size.
            let v: Vec<f64> = (0..n).map(|i| lam.powi((n - 1 - i) as i32)).collect();
            let s1: f64 = v.iter().sum();
            let s2: f64 = v.iter().map(|w| w * w).sum();
            let n_kish = s1 * s1 / s2;
            let z = |i: usize| [1.0, data[i].0[0], data[i].0[1]];
            let y = |i: usize| data[i].1[0].unwrap();
            let r: Vec<f64> = (0..n)
                .map(|i| y(i) - z(i).iter().zip(&fit).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            let med = quantile_of(&r, &v, 0.5);
            let dev: Vec<f64> = r.iter().map(|&ri| (ri - med).abs()).collect();
            let s = quantile_of(&dev, &v, 0.5) / Q3;
            // The band's width and the level the equation is run at over it,
            // which `quantile_band`'s tests hold to scipy's.
            let Drawn { width, tau } = QuantileBand::of(tau, 3, true, 0.2)
                .drawn_at(n_kish)
                .unwrap();
            let h = s * width;
            let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
            let mut band_weight = 0.0;
            for i in 0..n {
                let zi = z(i);
                if r[i].abs() < h {
                    band_weight += v[i];
                    for p in 0..3 {
                        for q in 0..3 {
                            a[p * 3 + q] += v[i] * zi[p] * zi[q];
                        }
                        b[p] += v[i] * zi[p] * (y(i) + 2.0 * h * (tau - 0.5));
                    }
                } else {
                    let psi = if r[i] > 0.0 { tau } else { tau - 1.0 };
                    for p in 0..3 {
                        b[p] += v[i] * zi[p] * 2.0 * h * psi;
                    }
                }
            }
            let unpenalized = crate::oracle::solve(&a, &b);
            for p in 1..3 {
                a[p * 3 + p] += band_weight * ridge;
            }
            let step = crate::oracle::solve(&a, &b);
            let size = fit.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let apart = |c: &[f64]| {
                c.iter()
                    .zip(&fit)
                    .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()))
            };
            let what = format!("ridge {ridge}, tau {tau}, lam {lam}");
            assert!(apart(&step) <= 1e-9 * size, "{what}: {fit:?} -> {step:?}");
            if ridge > 0.0 {
                assert!(
                    apart(&unpenalized) > 1e-6 * size,
                    "{what}: the ridge moves the fit, {}",
                    apart(&unpenalized)
                );
            }
        }
    }
}

/// Five targets 1e4 off in the first rows: the stream takes them as least
/// squares in its warm-up and keeps them in its sums, and without decay
/// they leave only by dilution; the refit scores them afresh as rows
/// outside the band, and the fit is the clean stream's to within its noise.
#[test]
fn wild_first_rows_leave_with_the_refit() {
    let n = 3000;
    let gap = |refit: u32, wild: usize| {
        let mut m = Robust::new(base(0.5, Decay::Lam(1.0), refit)).unwrap();
        run(&mut m, &stream(n, 5, wild, 1, false));
        m.coefficients().unwrap()[0].clone()
    };
    let clean = gap(500, 0);
    let dist = |a: &[f64]| {
        a.iter()
            .zip(&clean)
            .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()))
    };
    let (off, on) = (dist(&gap(0, 5)), dist(&gap(500, 5)));
    assert!(off > 0.1, "the wild rows held the one pass: {off}");
    assert!(on < 0.01, "the refit let them go: {on} (without it {off})");
}

/// From a fit far from its rows, a full Newton step overshoots -- the band's
/// rows are a curvature measured at the fit, not at the step -- and the
/// refit halves it; from a fit whose residuals all sit on one side, the band
/// holds no row and the refit takes the majorizer's step. Either way it
/// reaches the fit it reaches from the stream's own, to the tolerance.
#[test]
fn a_far_start_is_damped_and_an_empty_band_majorized() {
    let n = 400;
    let data = stream(n, 9, 0, 1, false);
    let mut c = base(0.5, Decay::Lam(1.0), n as u32);
    // No solve after the first rows': the refit starts from the fit as the
    // test leaves it.
    c.solve_every = f64::INFINITY;
    let refit_from = |shift: [f64; 3]| {
        let mut m = Robust::new(c.clone()).unwrap();
        run(&mut m, &data[..n - 1]);
        if let Some(b) = m.beta.as_mut() {
            for (v, d) in b[0].iter_mut().zip(shift) {
                *v += d;
            }
        }
        reset_kinds();
        run(&mut m, &data[n - 1..]);
        let st = m.refit_status()[0];
        assert!(
            st.done && !st.failed && !st.ran_to_cap(),
            "{shift:?}: {st:?}"
        );
        (m.coefficients().unwrap()[0].clone(), kinds())
    };
    let (plain, k0) = refit_from([0.0; 3]);
    assert_eq!(k0[2], 0, "the stream's own fit has a band");
    let (far, kf) = refit_from([0.0, 30.0, -30.0]);
    assert!(kf[3] > 0, "a step was halved: {kf:?}");
    let (level, kl) = refit_from([100.0, 0.0, 0.0]);
    assert!(kl[2] > 0, "the majorizer stepped: {kl:?}");
    for (name, b) in [("far", &far), ("level", &level)] {
        let d = b
            .iter()
            .zip(&plain)
            .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
        assert!(d <= 1e-8, "{name}: {b:?} against {plain:?}");
    }
}

/// Saved and loaded mid-buffer, the model goes on as one that never
/// stopped, to the bit.
#[test]
fn a_save_and_load_mid_buffer_goes_on_to_the_bit() {
    let data = stream(300, 4, 3, 2, true);
    let mut cfg = base(0.7, Decay::Lam(0.999), 120);
    cfg.n_targets = 2;
    let whole = run(&mut Robust::new(cfg.clone()).unwrap(), &data);
    let mut m = Robust::new(cfg).unwrap();
    let mut parts = run(&mut m, &data[..70]);
    assert!(m.refit.iter().all(|b| b.open() && b.held() > 0));
    let bytes = rmp_serde::to_vec(&m.state()).unwrap();
    let mut back = Robust::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    parts.extend(run(&mut back, &data[70..]));
    assert_eq!(bits(&whole), bits(&parts));
    assert!(back.refit_status().iter().all(|s| s.done && s.passes > 0));
}

/// A zero-weight row is clock alone (hard rule 9), inside the band or
/// outside it: not buffered and not counted, so without decay a stream with
/// such rows -- a first one among them -- predicts every other row as the
/// stream without them does, to the bit, the refit included.
#[test]
fn zero_weight_rows_neither_count_nor_move_the_refit() {
    let with = stream(300, 6, 3, 2, true);
    let without: Vec<_> = with.iter().filter(|r| r.2 > 0.0).cloned().collect();
    let mut cfg = base(0.5, Decay::Lam(1.0), 80);
    cfg.n_targets = 2;
    let mut lead = vec![([0.3, -0.2], vec![Some(1000.0), Some(0.0)], 0.0)];
    lead.extend(with.iter().cloned());
    let mut a_model = Robust::new(cfg.clone()).unwrap();
    let a = run(&mut a_model, &lead);
    let b = run(&mut Robust::new(cfg).unwrap(), &without);
    let kept: Vec<Vec<f64>> = lead
        .iter()
        .zip(a)
        .filter(|(r, _)| r.2 > 0.0)
        .map(|(_, p)| p)
        .collect();
    assert_eq!(bits(&kept), bits(&b));
    assert!(
        a_model
            .refit_status()
            .iter()
            .all(|s| s.done && s.passes > 0)
    );
}

/// A buffer the stream still takes as its warm-up's least squares -- its
/// rows counted one each and decayed short of three a coefficient, under a
/// half-life of two rows -- is left as the stream built it: the run is the
/// one without the refit, to the bit, its buffer let go without a pass.
#[test]
fn a_buffer_inside_the_warm_up_is_left_alone() {
    let data = stream(200, 8, 0, 1, false);
    let off = run(
        &mut Robust::new(base(0.5, Decay::Halflife(2.0), 0)).unwrap(),
        &data,
    );
    let mut m = Robust::new(base(0.5, Decay::Halflife(2.0), 20)).unwrap();
    let on = run(&mut m, &data);
    assert_eq!(bits(&off), bits(&on));
    let st = m.refit_status()[0];
    assert!(st.done && st.passes == 0 && !st.failed, "{st:?}");
}

/// The count is at least the warm-up's three rows a coefficient: nine here,
/// two features and an intercept.
#[test]
fn a_count_inside_the_warm_up_is_refused() {
    assert!(Robust::new(base(0.5, Decay::Lam(1.0), 8)).is_err());
    assert!(Robust::new(base(0.5, Decay::Lam(1.0), 9)).is_ok());
    assert!(Robust::new(base(0.5, Decay::Lam(1.0), 0)).is_ok());
    let mut origin = base(0.5, Decay::Lam(1.0), 6);
    origin.fit_intercept = false;
    assert!(Robust::new(origin.clone()).is_ok());
    origin.refit_rows = 5;
    assert!(Robust::new(origin).is_err());
}

/// The passes a refit without decay takes on `n` rows of `slow_refit_stream`'s
/// `trial`, each moved by `level`; it neither fails nor runs to its cap. A
/// trial shorter than `n` goes on into the trials 4,000 further each.
fn hard_refit_passes(tau: f64, trial: u64, n: Option<usize>, level: f64) -> u32 {
    let mut rows = crate::huber_refit::slow_refit_stream(trial);
    if let Some(n) = n {
        let mut next = trial;
        while rows.len() < n {
            next += 4_000;
            rows.extend(crate::huber_refit::slow_refit_stream(next));
        }
        rows.truncate(n);
    }
    let mut c = base(tau, Decay::Lam(1.0), rows.len() as u32);
    c.n_features = 1;
    let mut m = Robust::new(c).unwrap();
    for (x, y) in &rows {
        m.step(&[*x], &[Some(*y + level)], 1.0, 1.0);
    }
    let st = m.refit_status()[0];
    assert!(
        st.done && !st.failed && !st.ran_to_cap(),
        "{tau}: trial {trial} at {level}: {st:?}"
    );
    assert_eq!(m.solve_failures, 0, "{tau}: trial {trial} at {level}");
    st.passes
}

/// Over 3,000 short streams with a level added to up to 45% of the rows on
/// one side (`slow_refit_stream`, which takes `huber`'s IRLS up to 428
/// passes), no refit runs to its cap. Nor on the first 1,000 of them moved
/// to a level of `1e6`, where a step's rounding can stay above the stop pass
/// after pass and the refit ends on a step that no longer lowers its loss
/// (task 278's follow-ups); without that end 368 of the 1,000 ran to the cap.
///
/// The mean of the passes taken is 8.1, 99% of the streams take 20 or fewer
/// and 99.9% 54 or fewer, and the most is 78. Under the narrower band before
/// PLAN 889 the mean was 7.6 and the most 35. A pass fits at a width and the
/// next draws the width from that fit's residuals; a wider band ties the two
/// closer, so on a short stream with a shifted level a pass closes about 27%
/// of the gap left (6 of the 4,000 take over 40 passes, on 54 to 136 rows). It
/// closes steadily, to the same stop, and so loses no accuracy. The cap,
/// [`crate::huber_refit::REFIT_PASSES`], is 200: the most is held under half of
/// it, and the mean and the 99th percentile hold what a slowing would move.
#[test]
#[ignore = "extended: a statistical test, 4,000 simulated hard streams"]
fn the_refit_converges_on_hard_short_streams() {
    let streams = (0..3000)
        .map(|t| (t, 0.0))
        .chain((0..1000).map(|t| (t, 1e6)));
    let mut passes: Vec<u32> = streams
        .map(|(trial, level)| hard_refit_passes(0.5, trial, None, level))
        .collect();
    let mean = f64::from(passes.iter().sum::<u32>()) / passes.len() as f64;
    passes.sort_unstable();
    let at = |q: f64| passes[(q * passes.len() as f64) as usize];
    println!(
        "mean {mean}, 99% {}, 99.9% {}, most {}",
        at(0.99),
        at(0.999),
        passes[3_999]
    );
    assert!(mean <= 9.0, "{mean}");
    assert!(at(0.99) <= 25, "{}", at(0.99));
    assert!(passes[3_999] <= 90, "{}", passes[3_999]);
}

/// The same rows at a count and at levels the streams above do not reach,
/// 400 streams each: the most passes are 48 at the median over 100 rows, 27
/// at 0.9 over 2,000 and 68 at 0.99 over 500. The band before PLAN 889 took
/// 103, all 200 and 102.
#[test]
#[ignore = "extended: a statistical test, 1,200 simulated hard streams"]
fn the_refit_converges_on_hard_streams_at_the_tails() {
    for (tau, n, bound) in [(0.5, 100, 55), (0.9, 2_000, 32), (0.99, 500, 78)] {
        let most = (0..400)
            .map(|trial| hard_refit_passes(tau, trial, Some(n), 0.0))
            .max()
            .unwrap();
        assert!(most <= bound, "{tau} over {n}: {most}");
    }
}

/// The refit's stop reads no level (task 278's follow-ups): the same rows
/// moved to `±1e3` refit to the fit at 0 moved by the level, the slopes to
/// `1e-13` and the intercept to its last places, in the same passes. The
/// stop relative to `max|β|` left the slopes `1.2e-11` apart at `1e3`, and
/// the intercept `2.0e-11`.
#[test]
fn a_level_does_not_loosen_the_refit() {
    let n = 400;
    let data = stream(n, 7, 3, 1, false);
    let fit = |level: f64| {
        let shifted: Vec<Row> = data
            .iter()
            .map(|(x, y, w)| (*x, vec![y[0].map(|v| v + level)], *w))
            .collect();
        let mut m = Robust::new(base(0.75, Decay::Lam(1.0), n as u32)).unwrap();
        run(&mut m, &shifted);
        let st = m.refit_status()[0];
        assert!(st.done && !st.ran_to_cap(), "{level}: {st:?}");
        (m.coefficients().unwrap()[0].clone(), st.passes)
    };
    let (at0, p0) = fit(0.0);
    for level in [1e3, -1e3] {
        let (b, p) = fit(level);
        assert!(
            (b[0] - level - at0[0]).abs() <= 1e-11,
            "{level}: {b:?} against {at0:?}"
        );
        for (q, r) in b[1..].iter().zip(&at0[1..]) {
            assert!((q - r).abs() <= 1e-13, "{level}: {b:?} against {at0:?}");
        }
        assert_eq!(p, p0, "{level}");
    }
}

/// A level far above the noise moves the refit's fit by the level and by
/// rounding alone: the intercept to a few hundred units in the last place
/// of the level, the slopes likewise. The test's bound is `128 u (|L| +
/// max|y|)`, the bound the convergence classes hold the stream to. Its
/// "no descent" stop compared the loss at two fits, each a sum of
/// residuals `y - z'β` rounded at the level: at `1e6` that rounding was
/// `1e-10` a row, ten thousand times the loss's own slack, so a Newton step
/// of `1e-5` that did lower the loss read as one that did not, and the
/// refit stopped there; the stream then carried that fit on (task 278,
/// qequiv: up to `4.5e7` of the bound in the convergence class).
#[test]
fn a_far_level_moves_the_refit_by_rounding_alone() {
    let n = 500;
    let (mut worst, mut over) = (0.0f64, Vec::new());
    for seed in 0..20u64 {
        for tau in [0.5, 0.9] {
            let data = stream(n, 100 + seed, 0, 1, false);
            let top = data
                .iter()
                .fold(0.0f64, |m, (_, y, _)| m.max(y[0].unwrap().abs()));
            let fit = |level: f64| {
                let shifted: Vec<Row> = data
                    .iter()
                    .map(|(x, y, w)| (*x, vec![y[0].map(|v| v + level)], *w))
                    .collect();
                let mut m = Robust::new(base(tau, Decay::Lam(1.0), n as u32)).unwrap();
                run(&mut m, &shifted);
                let st = m.refit_status()[0];
                assert!(st.done && !st.ran_to_cap(), "{level}: {st:?}");
                m.coefficients().unwrap()[0].clone()
            };
            let at0 = fit(0.0);
            for level in [1e6, -1e9] {
                let b = fit(level);
                let unit = f64::EPSILON / 2.0 * (level.abs() + top);
                let off = (b[0] - level - at0[0])
                    .abs()
                    .max((b[1] - at0[1]).abs())
                    .max((b[2] - at0[2]).abs())
                    / unit;
                worst = worst.max(off);
                if off > 128.0 {
                    over.push(format!("seed {seed}, tau {tau}, {level}: {off:.0} units"));
                }
            }
        }
    }
    println!("worst: {worst} units");
    assert!(over.is_empty(), "{over:#?}");
}

/// The refit runs to its fit's rounding at any level, so the MAD sketch it
/// anchors at the converged residuals' weighted median is anchored, under a
/// level shift, within a residual's rounding at that level of the anchor at
/// 0 (`Robust::refit_done`). Stopping at the first pass whose move was
/// inside the rounding band left the fit up to the band's width from its
/// minimum, a few hundred units in the last place of the level, and the
/// anchor up to 31 units of the level apart over these streams (1.8 under
/// the rule; the bound is 8): every bucket edge moved by
/// that, rows near one crossed it, and the band moved by a bucket (review
/// 584: 724 units of the level in the convergence class's level shift).
/// A state saved before the rule keeps the old stop, to the bit
/// (`warm_by_variance` false).
#[test]
fn a_far_level_anchors_the_scale_within_a_residuals_rounding() {
    let n = 500;
    let (mut worst, mut over) = (0.0f64, Vec::new());
    for seed in 0..20u64 {
        for tau in [0.5, 0.9] {
            let data = stream(n, 100 + seed, 0, 1, false);
            let top = data
                .iter()
                .fold(0.0f64, |m, (_, y, _)| m.max(y[0].unwrap().abs()));
            let anchor = |level: f64| {
                let shifted: Vec<Row> = data
                    .iter()
                    .map(|(x, y, w)| (*x, vec![y[0].map(|v| v + level)], *w))
                    .collect();
                let mut m = Robust::new(base(tau, Decay::Lam(1.0), n as u32)).unwrap();
                run(&mut m, &shifted);
                assert!(m.refit_status()[0].done, "{level}");
                let (an, ap) = m.iqr[0].anchors();
                (an.unwrap(), ap.unwrap())
            };
            let (at0_n, at0_p) = anchor(0.0);
            for level in [1e6, -1e9f64] {
                let unit = f64::EPSILON / 2.0 * (level.abs() + top);
                let (an, ap) = anchor(level);
                let off = ((an - at0_n).abs().max((ap - at0_p).abs())) / unit;
                worst = worst.max(off);
                if off > 8.0 {
                    over.push(format!("seed {seed}, tau {tau}, {level}: {off:.1} units"));
                }
            }
        }
    }
    println!("worst: {worst} units");
    assert!(over.is_empty(), "{over:#?}");
}

/// The refit runs where the stream draws a band ([`QuantileBand`]), and short
/// of it leaves the buffer as the stream built it, least-squares rows. At
/// three coefficients that is from 53.8 rows at the 0.99 level: a refit after
/// 54 rows runs, after 53 not. At the median it is from 6.37 by Kish's size,
/// which over twenty rows decayed by 0.75 a row is `1.75/0.25 = 7`, and by
/// 0.7 a row `1.7/0.3 = 5.7`.
#[test]
fn the_refit_runs_where_the_stream_draws_a_band() {
    let at = |tau: f64, lam: f64, rows: u32| {
        let mut m = Robust::new(base(tau, Decay::Lam(lam), rows)).unwrap();
        run(&mut m, &stream(rows as usize + 5, 12, 0, 1, false));
        let st = m.refit_status()[0];
        assert!(st.done && !st.failed, "{tau} {lam} {rows}: {st:?}");
        st.passes > 0
    };
    assert!(at(0.99, 1.0, 54) && !at(0.99, 1.0, 53));
    assert!(at(0.5, 0.75, 20) && !at(0.5, 0.7, 20));
}

/// The band's rows are counted one each, not by weight: a stream at weight
/// 0.1 a row takes Newton steps, as the stream at weight 1 does, where its
/// weights summed would leave the band short of a row a coefficient and
/// take the majorizer's (task 281, mutants).
#[test]
fn the_bands_rows_are_counted_one_each() {
    let n = 300;
    let kinds_at = |w: f64| {
        let data: Vec<Row> = stream(n, 13, 0, 1, false)
            .into_iter()
            .map(|(x, y, _)| (x, y, w))
            .collect();
        reset_kinds();
        let mut m = Robust::new(base(0.5, Decay::Lam(1.0), n as u32)).unwrap();
        run(&mut m, &data);
        assert!(m.refit_status()[0].done);
        kinds()
    };
    for w in [1.0, 0.1] {
        let k = kinds_at(w);
        assert!(k[1] > 0 && k[2] == 0, "{w}: {k:?}");
    }
}

/// A band holding exactly a row a coefficient has the curvature for a
/// Newton step, and takes it; one holding a row fewer takes the majorizer's:
/// from a fit of 0 on 400 rows, a few of residuals within 0.3 and the rest
/// between 0.96 and 1.4 on either side, whose band is `0.42` of a scale of
/// `1.2/Φ⁻¹(3/4)` wide, 0.76 (task 281, mutants).
#[test]
fn a_band_of_a_row_a_coefficient_takes_the_newton_step() {
    let first_pass = |inside: usize| {
        let n = 400;
        let mut c = base(0.5, Decay::Lam(1.0), n as u32);
        c.solve_every = f64::INFINITY;
        let mut m = Robust::new(c).unwrap();
        let mut s = 3u64;
        for i in 0..n {
            let x = [lcg(&mut s), lcg(&mut s)];
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let size = if i < inside {
                0.1 * (i + 1) as f64
            } else {
                1.18 + 0.22 * lcg(&mut s)
            };
            if i == n - 1 {
                m.beta.as_mut().expect("solved")[0].fill(0.0);
                reset_kinds();
                super::quantile_refit::FIRST_KIND.with(|k| k.set(None));
            }
            m.step(&x, &[Some(side * size)], 1.0, 1.0);
        }
        assert!(m.refit_status()[0].done);
        super::quantile_refit::FIRST_KIND.with(std::cell::Cell::get)
    };
    assert_eq!(first_pass(3), Some(1), "Newton's");
    assert_eq!(first_pass(2), Some(2), "the majorizer's");
}

/// A fit no row of which lies inside its band -- targets of +1 and −1 in
/// pairs of rows with the same features, so the smoothed loss is flat
/// wherever every fitted value is within `1 − h` of 0, and the band, `0.63`
/// wide here, holds no row there -- is rebuilt as the majorizer's rows,
/// as a pass with such a band is: the target keeps its rows' weight and
/// predicts the next row, as the stream without the refit does. Rebuilt as
/// the stream takes each row, every row a nudge, the sums had no weight and
/// the next row no prediction (task 281).
#[test]
fn a_band_with_no_row_keeps_the_targets_weight() {
    let n = 400;
    let data: Vec<Row> = (0..n)
        .map(|i| {
            let k = i / 2;
            let x = [
                f64::from(k % 10) / 10.0 - 0.45,
                f64::from(k % 7) / 7.0 - 0.43,
            ];
            (x, vec![Some(if i % 2 == 0 { 1.0 } else { -1.0 })], 1.0)
        })
        .collect();
    let mut on = Robust::new(base(0.5, Decay::Lam(1.0), n)).unwrap();
    let mut off = Robust::new(base(0.5, Decay::Lam(1.0), 0)).unwrap();
    run(&mut on, &data);
    run(&mut off, &data);
    let st = on.refit_status()[0];
    assert!(st.done && st.passes > 0 && !st.failed, "{st:?}");
    // The premise: the converged fit's band holds no row.
    let b = on.coefficients().unwrap()[0].clone();
    let fitted = |x: &[f64; 2]| b[0] + b[1] * x[0] + b[2] * x[1];
    // The band at it: the refit's width times the MAD of its residuals, every
    // row at weight 1.
    let absr: Vec<f64> = data
        .iter()
        .map(|(x, y, _)| (y[0].unwrap() - fitted(x)).abs())
        .collect();
    let width = QuantileBand::of(0.5, 3, true, 0.2)
        .width(f64::from(n))
        .unwrap();
    let h = width * crate::huber_refit::weighted_median(&absr, &vec![1.0; absr.len()])
        / crate::robust::NORMAL_Q3;
    assert!(h > 0.6 && h < 0.7, "{h}");
    assert!(absr.iter().all(|r| *r > h), "{h} {absr:?}");
    assert!(
        on.wj[0] > 0.0 && off.wj[0] > 0.0,
        "{} {}",
        on.wj[0],
        off.wj[0]
    );
    assert!(on.ybar[0].is_finite() && on.cross[0].iter().all(|c| c.is_finite()));
    let x = [0.1, 0.1];
    let (p_on, p_off) = (on.predict(&x, 1.0).pred, off.predict(&x, 1.0).pred);
    assert!(
        p_on[0].is_finite() && p_off[0].is_finite(),
        "{p_on:?} {p_off:?}"
    );
    assert!(p_on[0].abs() < 1.0, "a median of ±1 pairs: {p_on:?}");
}

/// A refit that takes every pass is counted once in `solve_failures`, on
/// its row, over what the model without the refit counts there, and its
/// last pass's fit stands. The 16-row stream with four targets 30 off at
/// `τ = 0.75` and `quantile_eps = 1e-3` previously ran to the 200-pass cap
/// under the unit-weight majorizer; with sparse-band acceleration it now
/// converges well below the cap, and forcing the pass loop to its cap
/// verifies the `ran_to_cap() -> solve_failures += 1` contract directly.
#[test]
fn a_refit_that_runs_to_its_cap_is_counted_once() {
    struct ResetCap;
    impl Drop for ResetCap {
        fn drop(&mut self) {
            super::quantile_refit::FORCE_CAP.with(|c| c.set(false));
        }
    }
    let rows = [
        (0.861098701750727, 3.1475333096309686),
        (0.6664494252134896, 2.031214985879759),
        (0.9524682482377222, 0.7155630121703367),
        (-0.09280079788583251, 0.802322542552432),
        (0.7200361619605207, -0.056208739995097456),
        (-0.7924813270775997, 29.657911970641145),
        (-0.8891777654448711, -0.9511709878836129),
        (0.3360907396076267, 32.140838396357466),
        (-0.7808990340251272, -0.7056600423896854),
        (0.32538334264844093, -1.5390300862280992),
        (0.2670157442329868, 1.9396440664778627),
        (0.38218516486505805, 1.7507086468196766),
        (-0.6225324232431733, -0.6389818620568497),
        (0.3665882440091026, 31.0243119047125),
        (0.7391180132036732, 32.08472075046633),
        (0.22566527521606128, 1.1855941179582279),
    ];
    let mut c = base(0.75, Decay::Lam(1.0), 0);
    c.quantile_eps = 1e-3;
    c.n_features = 1;
    let mut off = Robust::new(c.clone()).unwrap();
    c.refit_rows = rows.len() as u32;
    // Normal run: the 16-row stream now converges well below the 200-pass cap.
    let mut normal = Robust::new(c.clone()).unwrap();
    for (x, y) in &rows {
        normal.step(&[*x], &[Some(*y)], 1.0, 1.0);
        off.step(&[*x], &[Some(*y)], 1.0, 1.0);
    }
    let st_norm = normal.refit_status()[0];
    assert!(
        st_norm.done && !st_norm.ran_to_cap() && !st_norm.failed,
        "{st_norm:?}"
    );
    assert_eq!(normal.solve_failures, off.solve_failures);

    // Forced-cap run: hitting REFIT_PASSES counts once in `solve_failures` on
    // the refit row and not before.
    let mut c_off = base(0.75, Decay::Lam(1.0), 0);
    c_off.quantile_eps = 1e-3;
    c_off.n_features = 1;
    let mut off2 = Robust::new(c_off).unwrap();
    let mut on = Robust::new(c).unwrap();
    let _guard = ResetCap;
    super::quantile_refit::FORCE_CAP.with(|flag| flag.set(true));
    for (i, (x, y)) in rows.iter().enumerate() {
        on.step(&[*x], &[Some(*y)], 1.0, 1.0);
        off2.step(&[*x], &[Some(*y)], 1.0, 1.0);
        if i + 1 < rows.len() {
            assert_eq!(on.solve_failures, off2.solve_failures, "row {i}");
        }
    }
    let st = on.refit_status()[0];
    assert!(st.done && st.ran_to_cap() && !st.failed, "{st:?}");
    assert_eq!(on.solve_failures, off2.solve_failures + 1);
}

/// The converged fit's band is counted as a pass's is, one row each and
/// at least a row a coefficient for the stream's rows: nine rows (seed 18,
/// found by a search over short streams, again once the warm-up came to end
/// by its estimation variance) whose converged fit's band holds
/// exactly three, a row for each of the intercept and two slopes, are
/// rebuilt as the stream takes each row, so the target's weight is those
/// three rows' alone -- at a weight of 1 or 0.5 a row -- where the
/// majorizer's would hold all nine (task 281, mutants).
#[test]
fn a_converged_band_of_a_row_a_coefficient_is_rebuilt_as_the_stream() {
    for w in [1.0, 0.5] {
        let data: Vec<Row> = stream(9, 18, 0, 1, false)
            .into_iter()
            .map(|(x, y, _)| (x, y, w))
            .collect();
        let mut m = Robust::new(base(0.5, Decay::Lam(1.0), 9)).unwrap();
        run(&mut m, &data);
        let st = m.refit_status()[0];
        assert!(st.done && st.passes > 0 && !st.failed, "{w}: {st:?}");
        // Rebuilt as the stream's band rows (fewer than all 9 rows, where
        // the majorizer's rebuild would hold all `9 * w`).
        assert!(
            m.wj[0] >= 3.0 * w && m.wj[0] < 9.0 * w,
            "{w}: wj={}",
            m.wj[0]
        );
    }
}

/// A 0/1 feature constant on the rows inside the smoothing band keeps its
/// coefficient under `standardize` (review 2026-11-23, REG-18; the user's
/// decision, "Scales from every row"): `y = 2x₀ + 20x₁` with `x₁` in
/// {0, 1} and two outliers, refit on its last row. The band's Gram held
/// `x₁` constant, so its variance there was 0, the feature was dropped and
/// the fit read `[16.67, 0.29, 0.0]`; standardized by its spread over every
/// row, the fit is the unstandardized one, within the band's half-width
/// (statsmodels' `QuantReg` in `tests/test_quantile_refit.py`).
#[test]
fn a_binary_feature_keeps_its_coefficient_under_standardize() {
    let mut s = 41u64;
    let data: Vec<Row> = (0..80)
        .map(|i| {
            let x = [lcg(&mut s), if lcg(&mut s) > 0.0 { 1.0 } else { 0.0 }];
            let out = if i == 5 || i == 11 { 500.0 } else { 0.0 };
            let y = 2.0 * x[0] + 20.0 * x[1] + 0.01 * laplace(&mut s) + out;
            (x, vec![Some(y)], 1.0)
        })
        .collect();
    let fit = |standardize: bool| {
        let mut c = base(0.5, Decay::Lam(1.0), 80);
        c.standardize = standardize;
        c.quantile_eps = 1e-3;
        let mut m = Robust::new(c).unwrap();
        run(&mut m, &data);
        m.coefficients().expect("a fit")[0].clone()
    };
    let (plain, scaled) = (fit(false), fit(true));
    assert!((plain[2] - 20.0).abs() < 0.01, "{plain:?}");
    // The band's half-width: `(k / n)^0.4` of the residuals' scale, at
    // most `0.27 · 0.02` here; the two fits' values at any row of the
    // data, `|x| ≤ 1`, part by less.
    for (p, q) in plain.iter().zip(&scaled) {
        assert!(
            (p - q).abs() < 0.27 * 0.02 / 3.0,
            "{plain:?} against {scaled:?}"
        );
    }
}

/// Zero-inflated targets (65% exact zero, 35% positive) collapse the MAD
/// scale geometrically toward 0 as the fit approaches the zero hyperplane:
/// without freezing the band once the scale collapses past `REFIT_TOL` of
/// its starting scale, the ratio `moved / s` stays O(1) until the pass cap
/// and counts a `solve_failure`, or a zero-MAD final rebuild resets the
/// sums to OLS. Both zero-inflated and binary tail-quantile streams must
/// converge cleanly without hitting the cap or falling back to OLS.
#[test]
fn zero_inflated_and_binary_targets_converge_without_cap_or_ols_reset() {
    // 1. 80% zero-inflated stream at tau = 0.25 and 0.50: both Q_0.25 and
    // Q_0.75 sit on the zero mass so IQR collapses geometrically toward 0 and
    // exercises the scale-collapse freeze; also verify 65% zero-inflated (where
    // IQR stays positive) converges cleanly without cap or OLS reset.
    let n = 120usize;
    let mut s = 17u64;
    let mut zi_x = Vec::with_capacity(n);
    let mut zi_y80 = Vec::with_capacity(n);
    let mut zi_y65 = Vec::with_capacity(n);
    for i in 0..n {
        let x = [lcg(&mut s), lcg(&mut s)];
        let pos = 2.0 + x[0] - 0.5 * x[1] + 0.5 * laplace(&mut s).abs();
        zi_y80.push(if i % 20 < 16 { 0.0 } else { pos });
        zi_y65.push(if i % 20 < 13 { 0.0 } else { pos });
        zi_x.push(x);
    }
    for tau in [0.25, 0.5] {
        let mut c = base(tau, Decay::Lam(1.0), n as u32);
        c.n_features = 2;
        let mut m = Robust::new(c.clone()).unwrap();
        for i in 0..n {
            m.step(&zi_x[i], &[Some(zi_y80[i])], 1.0, 1.0);
        }
        let st = m.refit_status()[0];
        assert!(
            st.done && !st.failed && !st.ran_to_cap(),
            "zero-inflated 80% tau={tau}: {st:?}"
        );
        assert_eq!(m.solve_failures, 0, "zero-inflated 80% tau={tau}");
        let b = &m.coefficients().unwrap()[0];
        for (idx, &coef) in b.iter().enumerate() {
            assert!(
                coef.abs() < 1e-6,
                "zero-inflated 80% tau={tau} coef[{idx}]={coef} (expected ~0)"
            );
        }
        let mut m65 = Robust::new(c).unwrap();
        for i in 0..n {
            m65.step(&zi_x[i], &[Some(zi_y65[i])], 1.0, 1.0);
        }
        let st65 = m65.refit_status()[0];
        assert!(
            st65.done && !st65.failed && !st65.ran_to_cap(),
            "zero-inflated 65% tau={tau}: {st65:?}"
        );
        assert_eq!(m65.solve_failures, 0, "zero-inflated 65% tau={tau}");
    }

    // 2. Binary target at p = 7, tau = 0.99: true 0.99-quantile is near 1.0
    // (check loss ~0.005); an OLS fallback on zero MAD leaves check loss > 0.5.
    // 100 rows are too few to draw a band at eight coefficients there, and the
    // refit leaves the least-squares rows it finds; 200 are enough. Both are
    // served at the level.
    for n_bin in [100usize, 200] {
        let p_bin = 7usize;
        let mut sb = 91u64;
        let mut bx = Vec::with_capacity(n_bin);
        let mut by = Vec::with_capacity(n_bin);
        for _ in 0..n_bin {
            let row: Vec<f64> = (0..p_bin).map(|_| lcg(&mut sb)).collect();
            let prob = 1.0 / (1.0 + (-0.8 * row[0] + 0.5 * row[1]).exp());
            let u = 0.5 * (lcg(&mut sb) + 1.0);
            by.push(if u < prob { 1.0 } else { 0.0 });
            bx.push(row);
        }
        let mut c = base(0.99, Decay::Lam(1.0), n_bin as u32);
        c.n_features = p_bin;
        let mut m = Robust::new(c).unwrap();
        for i in 0..n_bin {
            m.step(&bx[i], &[Some(by[i])], 1.0, 1.0);
        }
        let st = m.refit_status()[0];
        assert!(
            st.done && !st.failed && !st.ran_to_cap(),
            "binary tau=0.99 over {n_bin}: {st:?}"
        );
        assert_eq!(st.passes > 0, n_bin == 200, "{n_bin}: {st:?}");
        assert_eq!(m.solve_failures, 0, "binary tau=0.99 over {n_bin}");
        let mut b = vec![0.0; p_bin + 1];
        assert!(m.served_row_into(0, &mut b));
        let loss: f64 = (0..n_bin)
            .map(|i| {
                let slopes = bx[i].iter().zip(&b[1..]);
                let r = by[i] - b[0] - slopes.map(|(xi, bi)| xi * bi).sum::<f64>();
                if r >= 0.0 { 0.99 * r } else { -0.01 * r }
            })
            .sum::<f64>()
            / n_bin as f64;
        assert!(loss < 0.03, "binary tau=0.99 over {n_bin}: loss {loss}");
    }
}

/// Tail quantiles under a short half-life have fewer than `k` effective rows
/// inside the smoothing band: the unit-weight majorizer crawls past 200
/// passes even on clean Gaussian-like data, whereas Levenberg-Marquardt
/// blended Newton with line search converges well below the cap.
#[test]
fn sparse_tail_band_converges_without_running_to_cap() {
    let n = 500usize;
    let p = 15usize;
    let mut s = 1u64;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let row: Vec<f64> = (0..p)
            .map(|_| {
                let u = (0.5 * (lcg(&mut s) + 1.0)).max(1e-300);
                let v = 0.5 * (lcg(&mut s) + 1.0);
                (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
            })
            .collect();
        let u = (0.5 * (lcg(&mut s) + 1.0)).max(1e-300);
        let v = 0.5 * (lcg(&mut s) + 1.0);
        let eps = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
        let y = 1.0 + 0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] + eps;
        xs.push(row);
        ys.push(y);
    }
    for tau in [0.01, 0.99] {
        let mut c = base(tau, Decay::Halflife(50.0), n as u32);
        c.n_features = p;
        let mut m = Robust::new(c).unwrap();
        for i in 0..n {
            m.step(&xs[i], &[Some(ys[i])], 1.0, 1.0);
        }
        let st = m.refit_status()[0];
        assert!(
            st.done && !st.failed && !st.ran_to_cap(),
            "sparse tail tau={tau}: {st:?}"
        );
        assert_eq!(m.solve_failures, 0, "sparse tail tau={tau}");
    }
}

/// Recomputing `h = width * MAD(|r|)` on every pass can enter a 2-cycle on
/// clean high-dimensional streams with a narrow `quantile_eps`. Once `h`
/// reverses direction repeatedly it freezes and the fixed-band convex Newton
/// loop converges cleanly.
#[test]
fn band_recomputation_oscillation_freezes_and_converges() {
    let n = 200usize;
    let p = 15usize;
    for seed in 0..8u64 {
        let mut s = 700 + seed * 97;
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            let row: Vec<f64> = (0..p)
                .map(|_| {
                    let u = (0.5 * (lcg(&mut s) + 1.0)).max(1e-300);
                    let v = 0.5 * (lcg(&mut s) + 1.0);
                    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
                })
                .collect();
            let u = (0.5 * (lcg(&mut s) + 1.0)).max(1e-300);
            let v = 0.5 * (lcg(&mut s) + 1.0);
            let eps = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
            let y = 1.0 + 0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] + eps;
            xs.push(row);
            ys.push(y);
        }
        let mut c = base(0.5, Decay::Lam(1.0), n as u32);
        c.n_features = p;
        c.quantile_eps = 0.05;
        let mut m = Robust::new(c).unwrap();
        for i in 0..n {
            m.step(&xs[i], &[Some(ys[i])], 1.0, 1.0);
        }
        let st = m.refit_status()[0];
        assert!(
            st.done && !st.failed && !st.ran_to_cap(),
            "seed {seed}: {st:?}"
        );
        assert_eq!(m.solve_failures, 0, "seed {seed}");
    }
}

/// The other side of the scale-collapse guard: 35% giant symmetric outliers
/// (±1e12) inflate the initial OLS scale `s0` by ~1e12, so when the refit
/// drops onto the clean bulk (noise 0.2), `s / s0 < 1e-10` in a single large
/// step. The guard must not freeze `h` at an intermediate outlier-inflated
/// width; the refit must still recover the clean slopes to within noise.
#[test]
fn huge_outliers_do_not_trigger_scale_collapse_freeze() {
    let n = 300usize;
    let mut s = 55u64;
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let x = [lcg(&mut s), lcg(&mut s)];
        let out = if i % 20 < 7 {
            if i % 2 == 0 { 1e12 } else { -1e12 }
        } else {
            0.0
        };
        let y = 1.0 + 2.0 * x[0] - x[1] + 0.2 * laplace(&mut s) + out;
        data.push((x, vec![Some(y)], 1.0));
    }
    let mut m = Robust::new(base(0.5, Decay::Lam(1.0), n as u32)).unwrap();
    run(&mut m, &data);
    let st = m.refit_status()[0];
    assert!(st.done && !st.failed && !st.ran_to_cap(), "{st:?}");
    assert_eq!(m.solve_failures, 0);
    let b = &m.coefficients().unwrap()[0];
    assert!((b[1] - 2.0).abs() < 0.2, "slope 0: {b:?}");
    assert!((b[2] + 1.0).abs() < 0.2, "slope 1: {b:?}");
}

#[test]
fn signed_refit_buffer_preserves_exact_minus_one_residual_and_roundtrips() {
    let mut b = crate::huber_refit::RefitBuf::keeping_signed_resid();
    // Feed exact `-1.0` alongside `0.0`, `3.0`, `5.0`, and missing (`NaN`):
    // `-1.0` must NOT be confused with unsigned `NOT_TAKEN = -1.0`.
    // With `-1.0` kept: [-1, -1, 0, 3, 5] -> med = 0, devs = [1, 1, 0, 3, 5] -> MAD = 1.0.
    // If `-1.0` were dropped: [0, 3, 5] -> med = 3, devs = [3, 0, 2] -> MAD = 2.0.
    let resids = [-1.0, -1.0, 0.0, 3.0, 5.0, f64::NAN];
    for (i, &r) in resids.iter().enumerate() {
        b.learn_scored(&[i as f64], i as f64, r, 1.0, 1.0, 1.0, 100);
    }
    assert!(b.is_signed());
    assert!(b.fits_signed(1, 100, true, true));
    assert!(!b.fits(1, 100, true), "unsigned fits rejects signed buffer");
    let want = 1.0 / crate::NORMAL_Q3;
    let live = b.warm_scale().unwrap().unwrap();
    assert!((live - want).abs() <= 1e-12, "live={live} want={want}");
    // Round-trip through compact and named msgpack.
    let compact: crate::huber_refit::RefitBuf =
        rmp_serde::from_slice(&rmp_serde::to_vec(&b).unwrap()).unwrap();
    let named: crate::huber_refit::RefitBuf =
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&b).unwrap()).unwrap();
    assert_eq!(compact, b);
    assert_eq!(named, b);
    assert_eq!(compact.warm_scale(), b.warm_scale());
}

#[test]
fn quantile_half_guards_tiny_decayed_kish_sample_size() {
    // 12 rows where older half has decayed to n_kish < 1 (< 3k): must return None.
    let mut buf = Vec::new();
    for i in 0..12 {
        buf.extend([i as f64 * 0.1, 1.0 + 0.5 * i as f64, 1.0, 1.0, 1.0]);
    }
    let rows = crate::huber_refit::Rows::new(&buf, &[], 1);
    let mut v = vec![1e-6; 12];
    v[11] = 1.0; // Kish size ≈ 1.00002 < 3 * 2 = 6
    let vs = v.clone();
    assert!(
        crate::refit_agree::quantile_half(&rows, &v, &vs, true, 0.9, 1e-6, HuberScale::Mad)
            .is_none()
    );
    // Clamped width stays <= 1.0 even at n = 0.01; explicit eps > 1.0 stands.
    assert_eq!(crate::robust::quantile_width(1e-6, 3, 0.01), 1.0);
    assert_eq!(crate::robust::quantile_width(1.5, 3, 10_000.0), 1.5);
}

/// A half is fitted from three rows of Kish weight a coefficient: at two
/// coefficients, six rows of equal weight, and none with five.
#[test]
fn a_quantile_half_needs_three_rows_a_coefficient() {
    let buf: Vec<f64> = [
        (0.0, 1.0),
        (1.0, 2.5),
        (2.0, 2.0),
        (3.0, 4.5),
        (4.0, 4.0),
        (5.0, 7.0),
    ]
    .iter()
    .flat_map(|&(x, y)| [x, y, 1.0, 1.0, 1.0])
    .collect();
    let rows = crate::huber_refit::Rows::new(&buf, &[], 1);
    let fit = |held: usize| {
        let v: Vec<f64> = (0..6).map(|i| if i < held { 1.0 } else { 0.0 }).collect();
        crate::refit_agree::quantile_half(&rows, &v, &v, true, 0.5, 1e-3, HuberScale::Mad)
    };
    assert!(fit(6).is_some());
    assert!(fit(5).is_none());
}

#[test]
fn quantile_bandwidth_uses_kish_size_under_unequal_weights() {
    let mut c = base(0.9, Decay::Lam(1.0), 0);
    c.quantile_eps = crate::QUANTILE_EPS_FLOOR;
    let mut m = Robust::new(c).unwrap();
    let mut s = 31u64;
    // 10 heavy rows (w = 1000) + 1000 tiny rows (w = 1e-6): unweighted nobs = 1010
    // while true Kish size is ~10.
    for i in 0..1010 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = 1.0 + 2.0 * x[0] - x[1] + 0.5 * laplace(&mut s);
        let w = if i < 10 { 1000.0 } else { 1e-6 };
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
    }
    let kish = Robust::true_kish(m.wobs[0], m.vsq[0], m.nobs[0]);
    assert!(
        kish < 11.0 && m.nobs[0] > 1000.0,
        "kish={kish} nobs={}",
        m.nobs[0]
    );
    let band = QuantileBand::of(0.9, 3, true, crate::QUANTILE_EPS_FLOOR);
    let w_nobs = band.drawn_at(m.nobs[0]).unwrap();
    let drawn = m.row_band(0, 1.0).expect("past the edge of 8.7 rows");
    assert_eq!(Some(drawn), band.drawn_at(kish));
    assert!(drawn.width > 3.0 * w_nobs.width, "{drawn:?} {w_nobs:?}");
}
