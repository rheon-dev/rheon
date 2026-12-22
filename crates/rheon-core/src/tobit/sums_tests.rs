//! `tobit`'s recursion on its sums and its noise gate: a censored stretch
//! under a half-life, a surprising row, the exact decayed fit where no row
//! is censored, the gate against its definition, and the gate on the first
//! rows and after a gap (each a repro of the review of the first build,
//! PLAN 812's follow-up).

use super::tests::{cfg, normal, truth};
use super::*;
use crate::oracle;

/// A row of `k` standard normal features and its latent target, `1 + Σ
/// β_i x_i + shift + σ ε` with [`truth`]'s slopes and `σ = 1.5`.
fn draw(k: usize, s: &mut u64, shift: f64) -> (Vec<f64>, f64) {
    let x: Vec<f64> = (0..k).map(|_| normal(s)).collect();
    let lin: f64 = 1.0 + x.iter().zip(truth(k)).map(|(a, b)| a * b).sum::<f64>();
    (x, lin + shift + 1.5 * normal(s))
}

fn sigma(m: &Tobit) -> f64 {
    let c = m.coefficients();
    c[0][c[0].len() - 1]
}

/// D1: a stretch of 15 half-lives with every row at the limit leaves `σ`
/// bounded, and the fit comes back within a few hundred rows of the
/// stream's return. The step form ran `σ` to 1e7 and beyond, and its
/// frozen `1/θ²` held it there.
#[test]
fn a_censored_stretch_does_not_run_sigma_away() {
    for seed in 0..3u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xD1;
        let mut c = cfg(3, Some(0.0), None);
        c.decay = Decay::Halflife(100.0);
        let mut m = Tobit::new(c).unwrap();
        let mut learn = |m: &mut Tobit, shift: f64, n: usize| {
            for _ in 0..n {
                let (x, y) = draw(3, &mut s, shift);
                m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
            }
        };
        learn(&mut m, 0.0, 1500);
        assert!((sigma(&m) - 1.5).abs() < 0.3, "{seed}: {}", sigma(&m));
        let mut top = 0.0_f64;
        for _ in 0..15 {
            learn(&mut m, -12.0, 100);
            top = top.max(sigma(&m));
        }
        assert!(top < 15.0, "{seed}: sigma ran to {top}");
        learn(&mut m, 0.0, 300);
        let back = sigma(&m);
        assert!(
            (back - 1.5).abs() < 0.4,
            "{seed}: sigma {back} after the stretch"
        );
    }
}

/// D3: one exact row 100 standard deviations out, among 4,000: the
/// one-pass fit stays within a standard error of the batch fit of the same
/// rows. The step form cut the row's step at `θ/2` and dropped the rest of
/// its score, and ended 20 standard errors away.
#[test]
fn a_surprising_row_keeps_its_score() {
    for seed in 0..2u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xD3;
        let mut m = Tobit::new(cfg(3, Some(0.0), None)).unwrap();
        let mut rows = Vec::new();
        for i in 0..4001 {
            let (x, mut y) = draw(3, &mut s, 0.0);
            if i == 3000 {
                y = 1.0 + x.iter().zip(truth(3)).map(|(a, b)| a * b).sum::<f64>() + 150.0;
            }
            let y = y.max(0.0);
            m.step(&x, &[Some(y)], 1.0, 1.0);
            rows.push((x, y));
        }
        let buf = super::tests::buffer(&rows, Some(0.0), None);
        let d = m.cfg.design();
        let fit::Fit::Converged { psi, info, .. } =
            fit::fit(&d, &buf, 1.0, None, 4001.0, &mut fit::Work::default())
        else {
            panic!("no fit");
        };
        let gap = crate::refit_rule::replay(&info, &[], &m.psi[0], &psi, 1.0);
        assert!(gap < 1.0, "{seed}: {gap} squared standard errors");
    }
}

/// With no row censored the sums hold the exact rows' likelihood exactly,
/// so the fit is the decayed least-squares fit and its maximum-likelihood
/// spread, `σ² = Σv r²/Σv`, against `crate::oracle`'s LU.
#[test]
fn with_no_censored_row_the_fit_is_the_decayed_least_squares() {
    let (k, n, hl) = (3, 1500, 60.0);
    let mut s = 0xE0_u64;
    let mut c = cfg(k, Some(-1e9), None);
    c.decay = Decay::Halflife(hl);
    let mut m = Tobit::new(c).unwrap();
    let mut rows = Vec::new();
    for _ in 0..n {
        let (x, y) = draw(k, &mut s, 0.0);
        m.step(&x, &[Some(y)], 1.0, 1.0);
        rows.push((x, y));
    }
    assert!(m.start[0].done);
    let q = k + 1;
    let (mut a, mut b) = (vec![0.0; q * q], vec![0.0; q]);
    let lam = 0.5_f64.powf(1.0 / hl);
    let v: Vec<f64> = (0..n).map(|i| lam.powi(n - 1 - i)).collect();
    for ((x, y), &vi) in rows.iter().zip(&v) {
        let z: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
        for r in 0..q {
            b[r] += vi * z[r] * y;
            for c in 0..q {
                a[r * q + c] += vi * z[r] * z[c];
            }
        }
    }
    let beta = oracle::solve(&a, &b);
    let rss: f64 = rows
        .iter()
        .zip(&v)
        .map(|((x, y), &vi)| {
            let fit = beta[0] + x.iter().zip(&beta[1..]).map(|(a, b)| a * b).sum::<f64>();
            vi * (y - fit) * (y - fit)
        })
        .sum();
    let sig = (rss / v.iter().sum::<f64>()).sqrt();
    let got = &m.coefficients()[0];
    for (g, w) in got.iter().zip(beta.iter().chain([sig].iter())) {
        assert!(
            (g - w).abs() <= 1e-9 * w.abs().max(1.0),
            "{got:?} against {beta:?} {sig}"
        );
    }
}

/// The gate's two parts against their definitions: the bound from the
/// exact rows' decayed Kish count, and the row form `u a'I⁻¹a` with `I =
/// G̃ + (nₑ/θ²) e_θe_θ'` solved by `crate::oracle`'s LU.
#[test]
fn the_gate_reads_its_definition() {
    let (k, hl) = (2, 80.0);
    let mut s = 0xF2_u64;
    let mut c = cfg(k, Some(0.0), None);
    c.decay = Decay::Halflife(hl);
    let mut m = Tobit::new(c).unwrap();
    let lam = 0.5_f64.powf(1.0 / hl);
    let (mut ew, mut ew2, mut w2, mut wt) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..600 {
        let (x, y) = draw(k, &mut s, 0.0);
        let w = 0.5 + (i % 3) as f64;
        m.step(&x, &[Some(y.max(0.0))], 1.0, w);
        (ew, ew2, w2, wt) = (lam * ew, lam * lam * ew2, lam * lam * w2, lam * wt);
        if y > 0.0 {
            ew += w;
            ew2 += w * w;
        }
        w2 += w * w;
        wt += w;
    }
    let x = [0.7, -1.2];
    let mut out = Vec::new();
    assert!(m.error_inflation_gate_into(&x, 1.0, &mut out, 2f64.sqrt()));
    let q = (k + 2) as f64;
    let n_e = ew * ew / ew2;
    let bound = q / (n_e - q - 1.0);
    let (np, p) = (k + 2, k + 1);
    let psi = &m.psi[0];
    let mut info = vec![0.0; np * np];
    for r in 0..np {
        for c in 0..np {
            let (hi, lo) = if r >= c { (r, c) } else { (c, r) };
            info[r * np + c] = m.gram[0][fit::at(hi, lo)];
        }
    }
    info[p * np + p] += m.exact[0] / (psi[p] * psi[p]);
    let zg = psi[0] + x[0] * psi[1] + x[1] * psi[2];
    let a = [1.0, x[0], x[1], -zg / psi[p]];
    let h = (w2 / wt) * oracle::quad_form(&info, &a);
    let want = (1.0 + bound.max(h)).sqrt();
    assert!(
        (out[0] - want).abs() <= 1e-12 * want,
        "{} against {want}",
        out[0]
    );
    let mut avg = Vec::new();
    assert!(m.error_inflation_into(&mut avg));
    assert!(((avg[0] - (1.0 + bound).sqrt()) / avg[0]).abs() < 1e-12);
}

/// D2: the gate is shut on the first fits, which rest on a handful of rows,
/// open once the rows carry the fit, and shut again after a gap of 20
/// half-lives, while the rows since are few; a target with no fit reads
/// NaN, withheld under the model's own reason.
#[test]
fn the_gate_shuts_on_the_first_rows_and_after_a_gap() {
    let k = 3;
    let mut s = 0xD2_u64;
    let mut c = cfg(k, Some(0.0), None);
    c.decay = Decay::Halflife(200.0);
    let mut m = Tobit::new(c).unwrap();
    let x0 = [0.3, -0.2, 0.5];
    let gate = |m: &Tobit| {
        let mut out = Vec::new();
        m.error_inflation_gate_into(&x0, 1.0, &mut out, 2f64.sqrt());
        out[0]
    };
    assert!(gate(&m).is_nan());
    let mut first = None;
    for _ in 0..1500 {
        let (x, y) = draw(k, &mut s, 0.0);
        m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
        if first.is_none() && m.started(0) {
            first = Some(gate(&m));
        }
    }
    let first = first.unwrap();
    assert!(first > 2f64.sqrt(), "the first fit's gate {first}");
    let settled = gate(&m);
    assert!(settled < 1.1, "after 1,500 rows {settled}");
    let (x, y) = draw(k, &mut s, 0.0);
    m.step(&x, &[Some(y.max(0.0))], 4000.0, 1.0);
    let after = gate(&m);
    assert!(after > 2f64.sqrt(), "one row after the gap {after}");
    for _ in 0..400 {
        let (x, y) = draw(k, &mut s, 0.0);
        m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
    }
    assert!(gate(&m) < 1.2, "400 rows after the gap {}", gate(&m));
}

/// Where the root has no solution (no exact weight and a score that does
/// not push `θ` up), the fit stands and the solve is counted as failed, as
/// a factor that fails is.
#[test]
fn a_solve_with_no_root_keeps_the_fit_and_is_counted() {
    let mut m = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    let mut s = 7u64;
    while !m.started(0) {
        let (x, y) = draw(2, &mut s, 0.0);
        m.step(&x, &[Some(y.max(0.0))], 1.0, 1.0);
    }
    let (psi, failures) = (m.psi[0].clone(), m.solve_failures());
    m.exact[0] = 0.0;
    m.score[0].iter_mut().for_each(|v| *v = 0.0);
    m.solve(0);
    assert_eq!(m.psi[0], psi);
    assert_eq!(m.solve_failures(), failures + 1);
}
