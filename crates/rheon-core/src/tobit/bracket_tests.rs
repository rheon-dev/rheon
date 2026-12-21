//! `tobit`'s brackets: a row known only to lie in `[lower, upper]` (PLAN
//! 853). Its score and information against finite differences of its
//! log-likelihood, what a bracket says once held to the limits, a bracket
//! whose ends meet read as the plain target to the bit, and the rows that
//! teach nothing.

use super::fit::{self, Design};
use super::tests::{cfg, normal, stream};
use super::*;
use crate::model::Extra;

/// A bracket's score `g w̃ + g₂ w̃₂` and information `c w̃w̃' + c₂ w̃₂w̃₂' +
/// c₁₂ (w̃w̃₂' + w̃₂w̃')` are its log-likelihood's derivatives, in both tails,
/// across 0 and on a narrow bracket.
#[test]
fn a_brackets_score_and_information_are_its_likelihoods_derivatives() {
    let d = Design {
        nf: 2,
        icpt: true,
        two: true,
    };
    let x = [0.7, -1.3];
    let ll =
        |psi: &[f64], t: f64, t2: f64| fit::read_bracket(d.zg(&x, psi), psi[3], t, t2).unwrap().ll;
    for (t, t2) in [(-1.0, 0.5), (0.2, 0.25), (-3.0, 2.0), (1.0, 4.0)] {
        for shift in [-30.0, -8.0, -1.0, 0.0, 1.0, 8.0, 30.0] {
            // A fit whose lower end `θt − z'γ` is near `shift`.
            let mut psi = vec![0.0, 0.3, -0.2, 1.1];
            psi[0] = psi[3] * t - d.zg(&x, &psi) + psi[0] - shift;
            let r = fit::read_bracket(d.zg(&x, &psi), psi[3], t, t2).unwrap();
            let (mut w, mut w2) = (vec![0.0; 4], vec![0.0; 4]);
            d.tilde(&x, t, &mut w);
            d.tilde(&x, t2, &mut w2);
            let score: Vec<f64> = (0..4).map(|i| r.g * w[i] + r.g2 * w2[i]).collect();
            let info = |i: usize, m: usize| {
                r.c * w[i] * w[m] + r.c2 * w2[i] * w2[m] + r.c12 * (w[i] * w2[m] + w2[i] * w[m])
            };
            let h = 1e-6;
            for i in 0..4 {
                let (mut a, mut b) = (psi.clone(), psi.clone());
                a[i] += h;
                b[i] -= h;
                let fd = (ll(&a, t, t2) - ll(&b, t, t2)) / (2.0 * h);
                assert!(
                    (fd - score[i]).abs() < 1e-5 * (1.0 + fd.abs()),
                    "[{t}, {t2}] {shift} {i}: {fd} {}",
                    score[i]
                );
                for m in 0..4 {
                    let (mut a2, mut b2) = (psi.clone(), psi.clone());
                    a2[m] += h;
                    b2[m] -= h;
                    let sc = |q: &[f64]| {
                        let rr = fit::read_bracket(d.zg(&x, q), q[3], t, t2).unwrap();
                        rr.g * w[i] + rr.g2 * w2[i]
                    };
                    let fd = (sc(&a2) - sc(&b2)) / (2.0 * h);
                    // The score's derivative is minus the information.
                    assert!(
                        (fd + info(i, m)).abs() < 1e-5 * (1.0 + fd.abs()),
                        "[{t}, {t2}] {shift} {i} {m}: {fd} {}",
                        info(i, m)
                    );
                }
            }
            assert!(r.c >= 0.0 && r.c2 >= 0.0 && r.c12 * r.c12 <= r.c * r.c2 * (1.0 + 1e-12));
        }
    }
}

/// The score and information a reading gives along `ψ` at features `x`
/// and ends `[t, t₂]`, built as each caller builds them: at the midpoint
/// for a narrow bracket, with the exact row's `1/θ` and `1/θ²` on `θ`.
fn score_and_info(d: &Design, x: &[f64], psi: &[f64], t: f64, t2: f64) -> (Vec<f64>, Vec<f64>) {
    let np = d.np();
    let theta = psi[d.p()];
    let r = fit::read_bracket(d.zg(x, psi), theta, t, t2).unwrap();
    let (mut w, mut w2) = (vec![0.0; np], vec![0.0; np]);
    d.tilde(x, r.at(t, t2), &mut w);
    d.tilde(x, t2, &mut w2);
    let (mut g, mut info) = (vec![0.0; np], vec![0.0; np * np]);
    for i in 0..np {
        g[i] = r.g * w[i];
        for m in 0..np {
            info[i * np + m] = r.c * w[i] * w[m];
        }
        if r.two {
            g[i] += r.g2 * w2[i];
            for m in 0..np {
                info[i * np + m] += r.c2 * w2[i] * w2[m] + r.c12 * (w[i] * w2[m] + w2[i] * w[m]);
            }
        }
    }
    if r.exact {
        g[np - 1] += 1.0 / theta;
        info[np * np - 1] += 1.0 / (theta * theta);
    }
    (g, info)
}

/// A bracket narrow beside the noise is the exact row at its midpoint: at
/// `d √max(1, |m|)` under the cut (`d` its width, `m` its midpoint, in
/// standard deviations) it is read so, its `ℓ` the exact row's plus `ln(t₂
/// − t) − ½ ln 2π`, its score and information the exact row's at the
/// midpoint and the differences of its `ℓ`; just above the cut, read by its
/// two ends, it gives the same score and information to the cut's own
/// error. Below `d` of about `1e-8` the two-end form cancels to nothing,
/// and a stream of such rows never started.
#[test]
fn a_narrow_bracket_is_the_exact_row_at_its_midpoint() {
    let d = Design {
        nf: 2,
        icpt: true,
        two: true,
    };
    let x = [0.7, -1.3];
    let theta = 1.1;
    for m in [-30.0, -3.0, -0.4, 0.0, 0.9, 5.0, 60.0] {
        let scale = f64::max(1.0, f64::abs(m)).sqrt();
        for (half, mid_side) in [(0.9e-4, true), (1e-9, true), (1e-12, true), (1.1e-4, false)] {
            // `d = 2 θ h`, so `d √max(1, |m|) = 2 half`.
            let h = half / (theta * scale);
            let (t, t2) = (2.0 - h, 2.0 + h);
            let mut psi = vec![0.0, 0.3, -0.2, theta];
            psi[0] = theta * 2.0 - d.zg(&x, &psi) + psi[0] - m;
            let r = fit::read_bracket(d.zg(&x, &psi), theta, t, t2).unwrap();
            assert_eq!(r.mid, mid_side, "{m} {half}");
            assert_eq!(r.exact, mid_side);
            let (g, info) = score_and_info(&d, &x, &psi, t, t2);
            // The exact row at the midpoint.
            let tm = 0.5 * (t + t2);
            let e = fit::read_row(d.zg(&x, &psi), theta, tm, fit::EXACT).unwrap();
            let mut w = vec![0.0; 4];
            d.tilde(&x, tm, &mut w);
            for i in 0..4 {
                let gi = e.g * w[i] + if i == 3 { 1.0 / theta } else { 0.0 };
                // Just above the cut the two forms differ by the midpoint
                // form's own error, about `(d max(1, |m|))²/12`, 6e-7 at
                // `|m| = 60`, and the two-end form's cancellation, `ε/d²`.
                let tol = if mid_side { 1e-12 } else { 2e-6 };
                assert!(
                    (g[i] - gi).abs() <= tol * (1.0 + gi.abs()),
                    "{m} {half} {i}: {} {gi}",
                    g[i]
                );
                for k in 0..4 {
                    let ik = e.c * w[i] * w[k]
                        + if i == 3 && k == 3 {
                            1.0 / (theta * theta)
                        } else {
                            0.0
                        };
                    let got = info[i * 4 + k];
                    assert!(
                        (got - ik).abs() <= tol * (1.0 + ik.abs()),
                        "{m} {half} {i} {k}: {got} {ik}"
                    );
                }
            }
            if mid_side {
                let want = e.ll + (t2 - t).ln() - 0.918_938_533_204_672_8;
                assert!(
                    (r.ll - want).abs() <= 1e-12 * (1.0 + want.abs()),
                    "{m} {half}"
                );
                // The score is the differences of `ℓ` (a step that keeps the row narrow).
                let ll = |q: &[f64]| fit::read_bracket(d.zg(&x, q), q[3], t, t2).unwrap().ll;
                for i in 0..4 {
                    let step = 1e-6;
                    let (mut a, mut b) = (psi.clone(), psi.clone());
                    a[i] += step;
                    b[i] -= step;
                    let fd = (ll(&a) - ll(&b)) / (2.0 * step);
                    assert!(
                        (fd - g[i]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "{m} {half} {i}: {fd} {}",
                        g[i]
                    );
                }
            }
        }
    }
}

/// The end of a bracket far in a tail nearer 0 is read with the one-sided
/// row's stable curvature: a bracket `[z, z + 1]` far above the fit has the
/// curvature of the row known only to be above `z`, 1 to the rounding
/// where `r² − e r` would cancel (the old form gave 1.0156 at `e = 1e7` and
/// 0 at `1e8`, where the one-sided row gives 1).
#[test]
fn a_far_brackets_near_end_has_the_one_sided_rows_curvature() {
    for e in [40.0, 1e3, 1e5, 1e7, 1e9] {
        for sign in [1.0, -1.0] {
            let (a, b) = if sign > 0.0 {
                (e, e + 1.0)
            } else {
                (-e - 1.0, -e)
            };
            let r = fit::read_bracket(0.0, 1.0, a, b).unwrap();
            let (near, one) = if sign > 0.0 {
                (r.c, fit::read_row(0.0, 1.0, a, fit::RIGHT).unwrap().c)
            } else {
                (r.c2, fit::read_row(0.0, 1.0, b, fit::LEFT).unwrap().c)
            };
            assert!((near - one).abs() <= 1e-9 * one, "{sign} {e}: {near} {one}");
            // Past `1e8` the one-sided row's own curvature rounds to 0.
            if e < 1e8 {
                assert!((one - 1.0).abs() < 0.02, "{e}: {one}");
            }
        }
    }
}

/// What a bracket says, held to the row's limits: an open end is `None`,
/// an end at or past a limit is open there, and ends that meet are a
/// value.
#[test]
fn a_bracket_held_to_the_limits_reads_each_kind() {
    use Bracket::*;
    let (l, u) = (Some(0.0), Some(10.0));
    let cases = [
        ((None, None), (None, None), Null),
        ((Some(2.0), Some(1.0)), (None, None), Crossed),
        ((Some(1.0), Some(1.0)), (None, None), Point(1.0)),
        ((Some(1.0), Some(3.0)), (None, None), Between(1.0, 3.0)),
        ((None, Some(3.0)), (None, None), Below(3.0)),
        ((Some(1.0), None), (None, None), Above(1.0)),
        // Held to `[0, 10]`.
        ((Some(-5.0), Some(-1.0)), (l, u), Point(0.0)),
        ((Some(-5.0), Some(3.0)), (l, u), Below(3.0)),
        ((None, Some(3.0)), (l, u), Below(3.0)),
        ((Some(4.0), Some(12.0)), (l, u), Above(4.0)),
        ((Some(11.0), None), (l, u), Point(10.0)),
        ((Some(-1.0), Some(11.0)), (l, u), Null),
        ((Some(0.0), Some(3.0)), (l, u), Below(3.0)),
        ((Some(2.0), Some(3.0)), (l, u), Between(2.0, 3.0)),
        ((Some(4.0), Some(4.0)), (l, u), Point(4.0)),
        // Equal ends are the value, as a plain target's, past a limit too.
        ((Some(-4.0), Some(-4.0)), (l, u), Point(-4.0)),
    ];
    for ((lo, hi), (left, right), want) in cases {
        assert_eq!(
            bracket(lo, hi, left, right),
            want,
            "{lo:?} {hi:?} {left:?} {right:?}"
        );
    }
    assert_eq!(bracket_point(Some(-5.0), Some(-1.0), l, u), Some(0.0));
    assert_eq!(bracket_point(Some(1.0), Some(3.0), l, u), None);
}

/// A bracket whose ends are the target, `[y, y]`, is the plain target to
/// the bit: every prediction, extra and coefficient over a stream with rows
/// at both limits, beside a plain target in the same model.
#[test]
fn a_bracket_whose_ends_meet_is_the_plain_target_to_the_bit() {
    let rows = stream(2, 1_500, 7, Some(0.0), Some(4.0));
    let base = TobitCfg {
        n_targets: 2,
        left: Some(0.0),
        right: Some(4.0),
        ..cfg(2, Some(0.0), Some(4.0))
    };
    let mut plain = Tobit::new(base.clone()).unwrap();
    let mut br = Tobit::new(TobitCfg {
        brackets: vec![false, true],
        ..base
    })
    .unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        let y2 = y - 0.5;
        let a = plain.step(x, &[Some(*y), Some(y2)], 1.0, 1.0);
        // The bracket's slot carries no value: its ends are after the targets.
        let b = br.step(x, &[Some(*y), None, Some(y2), Some(y2)], 1.0, 1.0);
        let bits = |v: &[f64]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.pred), bits(&b.pred), "row {i}");
        let ex = |s: &Step| match &s.extra {
            Some(Extra::Tobit { values }) => bits(values),
            _ => Vec::new(),
        };
        assert_eq!(ex(&a), ex(&b), "row {i}");
    }
    let bits = |c: Vec<Vec<f64>>| c.concat().iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(plain.coefficients()), bits(br.coefficients()));
    assert!(plain.started(1));
}

/// Rows that teach a bracketed target nothing: a crossed bracket, both ends
/// open, and a bracket covering both limits leave the state as a null
/// target does, but for the crossed bracket's count.
#[test]
fn a_crossed_or_empty_bracket_teaches_nothing() {
    let c = TobitCfg {
        brackets: vec![true],
        ..cfg(1, Some(0.0), Some(5.0))
    };
    let mut s = 3u64;
    let mut warm = Tobit::new(c).unwrap();
    for _ in 0..300 {
        let x = normal(&mut s);
        let y = (1.0 + 0.5 * x + normal(&mut s)).clamp(0.0, 5.0);
        let (lo, hi) = (y - 0.5, y + 0.5);
        warm.step(&[x], &[None, Some(lo), Some(hi)], 1.0, 1.0);
    }
    assert!(warm.started(0));
    let x = [0.3];
    let mut null = warm.clone();
    null.step(&x, &[None, None, None], 1.0, 1.0);
    for ends in [
        [Some(2.0), Some(1.0)],
        [Some(-1.0), Some(7.0)],
        [None, Some(9.0)],
    ] {
        let mut m = warm.clone();
        m.step(&x, &[None, ends[0], ends[1]], 1.0, 1.0);
        // A crossed bracket is counted, and nothing else moves.
        let crossed = ends[0] > ends[1] && ends[1].is_some();
        assert_eq!(m.row_kinds()[0][4], u64::from(crossed), "{ends:?}");
        m.kinds = null.kinds.clone();
        assert!(m == null, "{ends:?}");
    }
    // Every warm row was between its bracket's ends or at a limit.
    let k = warm.row_kinds()[0];
    assert_eq!(k[0] + k[4], 0, "{k:?}");
    assert_eq!(k[1] + k[2] + k[3], 300, "{k:?}");
}

/// On rows each known only to its bracket of width 1 (no value seen), the
/// one-pass fit comes near the simulation's truth.
#[test]
fn interval_rows_alone_find_the_truth() {
    let c = TobitCfg {
        brackets: vec![true],
        ..cfg(2, None, None)
    };
    let c = TobitCfg { left: None, ..c };
    let mut m = Tobit::new(c).unwrap();
    for (x, y) in stream(2, 20_000, 11, None, None) {
        let lo = y.floor();
        m.step(&x, &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
    }
    let coef = &m.coefficients()[0];
    let want = [1.0, 0.5, -0.3, 1.5];
    for (c, w) in coef.iter().zip(want) {
        assert!((c - w).abs() < 0.05, "{coef:?}");
    }
}

/// Brackets a line threads have a likelihood that rises as `σ → 0` and
/// no maximum: every row ends deep inside its bracket, where its score and
/// its information both fade, so the decrement falls under its cut long
/// before `θ` stops. The fit is named not converged, not taken at an
/// information of `1e-15` of what its rows carry: from there the one-pass
/// recursion solved sums whose pivots were at the rounding, and a last-bit
/// difference in the platform's `exp` moved `ψ` by `1e-4` (CI run
/// 50703428111's Windows legs, PLAN 877). Brackets that no line threads,
/// every other one a unit higher, have a maximum, and it is taken.
#[test]
fn brackets_a_line_threads_have_no_maximum() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
    };
    let mut wk = fit::Work::default();
    for n in [3usize, 4, 6, 10, 40] {
        let rows = |zigzag: bool| -> Vec<f64> {
            (0..n)
                .flat_map(|i| {
                    let x = i as f64 * 0.7 - 1.0;
                    let up = if zigzag && i % 2 == 1 { 1.0 } else { 0.0 };
                    let lo = x - 0.4 + 0.05 * (i % 3) as f64 + up;
                    [x, lo, x + 0.6 + up, fit::INTERVAL, 1.0]
                })
                .collect()
        };
        assert_eq!(
            fit::fit(&d, &rows(false), None, n as f64, &mut wk),
            fit::Fit::NotConverged,
            "{n} rows"
        );
        if n >= 4 {
            let got = fit::fit(&d, &rows(true), None, n as f64, &mut wk);
            assert!(
                matches!(got, fit::Fit::Converged { .. }),
                "{n} rows: {got:?}"
            );
        }
    }
}
