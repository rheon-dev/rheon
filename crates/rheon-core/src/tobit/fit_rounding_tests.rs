//! `tobit`'s batch fit where its log-likelihood shows nothing but its own
//! rounding: the bound on that rounding against exact sums of the same
//! doubles, the fits it must let through whatever their last bits, and those
//! with no maximum, which it must not.

use super::*;
use crate::oracle;
use crate::tobit::tests::normal;

const ONE: Design = Design {
    nf: 1,
    icpt: true,
    two: true,
};

/// The room a step's likelihood had before its rounding was bounded: a little
/// of its own size.
fn of_its_size(f: f64, scale: f64) -> f64 {
    64.0 * f64::EPSILON * (f.abs() + scale)
}

/// Of a bracket `m ± width/2` of `e = θX − μ`, `at` the `θX` of its midpoint:
/// `ln ∫ φ(e) de` over it, and the means of `e` and `e θX` in it, by a 5-point rule on 64 panels, with no difference of two
/// `Φ` in them.
fn within(m: f64, width: f64, at: f64) -> [f64; 3] {
    let nodes = [
        (-0.906_179_845_938_664, 0.236_926_885_056_189),
        (-0.538_469_310_105_683, 0.478_628_670_499_366),
        (0.0, 0.568_888_888_888_889),
        (0.538_469_310_105_683, 0.478_628_670_499_366),
        (0.906_179_845_938_664, 0.236_926_885_056_189),
    ];
    let h = width / 64.0;
    let of = |g: &dyn Fn(f64) -> f64| {
        oracle::sum((0..64).flat_map(|k| {
            nodes.map(|(x, w)| {
                let s = -0.5 * width + h * (f64::from(k) + 0.5 + 0.5 * x);
                0.5 * h * w * (-m * s - 0.5 * s * s).exp() * g(s)
            })
        }))
    };
    let mass = of(&|_| 1.0);
    [
        -0.5 * m * m - HALF_LN_TAU + mass.ln(),
        of(&|s| m + s) / mass,
        of(&|s| (m + s) * (at + s)) / mass,
    ]
}

/// One row's log-likelihood and score are within [`rounding`]'s bounds of
/// their values at the exact `θt − z'γ` of the same doubles, for a target far
/// from 0 and near it, seen exactly, censored, and in brackets from narrow to
/// wide on both sides of 0; and in each of these the log-likelihood's error
/// passes a room read from its size.
#[test]
fn a_rows_rounding_is_within_its_bound() {
    let d = Design { nf: 0, ..ONE };
    let mut wk = Work::default();
    let mut off = Vec::new();
    // The largest error against a room of the likelihood's size, by kind.
    let mut worst = [0.0_f64; 3];
    for level in [0.0, 3.0, 100.0, 9_000.0] {
        for theta in [1.0 / 3.0, 1.3] {
            for at_mid in [-7.3, -4.1, -1.7, -0.3, 0.1, 0.9, 2.6, 5.7] {
                let psi = [theta * level - at_mid, theta];
                // `want` of the exact midpoint and width: `ℓ` and its score.
                let mut check =
                    |kind: f64, width: f64, k: usize, want: &dyn Fn(f64, f64) -> [f64; 3]| {
                        let t2 = level + width;
                        let rows = [level, t2, kind, 1.0];
                        let got = evaluate(&d, &rows, 1.0, None, &psi, true, &mut wk).unwrap();
                        let bound = rounding(&d, &rows, 1.0, None, &psi, &mut off);
                        let m =
                            oracle::dot([(0.5 * theta, level), (0.5 * theta, t2), (-1.0, psi[0])]);
                        let want = want(m, oracle::dot([(theta, t2), (-theta, level)]));
                        let got = [got, wk.grad[0], wk.grad[1]];
                        for (part, bound) in [bound, off[0], off[1]].into_iter().enumerate() {
                            let off = (got[part] - want[part]).abs();
                            assert!(
                                off <= bound,
                                "{level} {theta} {at_mid} {width:e} {kind} {part}: off {off:e}, bound {bound:e}"
                            );
                        }
                        worst[k] =
                            worst[k].max((got[0] - want[0]).abs() / of_its_size(got[0], 1.0));
                    };
                check(EXACT, 0.0, 0, &|e, _| {
                    [theta.ln() - 0.5 * e * e, e, 1.0 / theta - e * level]
                });
                check(LEFT, 0.0, 1, &|e, _| {
                    let at = ln_cdf_at(e);
                    [at.ln, -at.lam, at.lam * level]
                });
                check(RIGHT, 0.0, 1, &|e, _| {
                    let at = ln_cdf_at(-e);
                    [at.ln, at.lam, -at.lam * level]
                });
                // Widths that leave both ends and their sum exact.
                for power in [-13, -12, -11, -8, -4, -2, 0] {
                    check(INTERVAL, 2.0_f64.powi(power), 2, &|m, width| {
                        let mid = level + 0.5 * 2.0_f64.powi(power);
                        let [ln, e, ex] = within(m, width, theta * mid);
                        [ln, e, (1.0 - ex) / theta]
                    });
                }
            }
        }
    }
    assert!(worst.iter().all(|w| *w > 1.0), "{worst:?}");
}

/// The frozen rows' `h'ψ − ½ ψ'G̃ψ + n ln θ`, whose terms cancel, and its
/// gradient are within [`rounding`]'s bounds of their exact sums, and the
/// first's error passes a room read from its size.
#[test]
fn the_frozen_rows_rounding_is_within_its_bound() {
    let mut wk = Work::default();
    let mut worst = 0.0_f64;
    for level in [1.0, 100.0, 5_000.0] {
        for seed in 0..20 {
            let held = data(Seen::Censored, 40, level, seed);
            let psi = converged(&fit(&ONE, &held, 1.0, None, 40.0, &mut wk));
            let (gram, score, exact) = frozen_at(&held, &psi);
            let fz = Frozen {
                gram: &gram,
                score: &score,
                exact,
            };
            let got = evaluate(&ONE, &[], 1.0, Some(fz), &psi, true, &mut wk).unwrap();
            let line = score.iter().zip(&psi).map(|(h, p)| (*h, *p, 1.0));
            let square = (0..3).flat_map(|i| {
                let (gram, psi) = (&gram, &psi);
                (0..3).map(move |m| (-0.5 * psi[i], gram[at(i.max(m), i.min(m))], psi[m]))
            });
            let want = oracle::dot3(line.chain(square).chain([(exact, psi[2].ln(), 1.0)]));
            let mut score_off = Vec::new();
            let bound = rounding(&ONE, &[], 1.0, Some(fz), &psi, &mut score_off);
            for i in 0..3 {
                let row = (0..3).map(|m| (-gram[at(i.max(m), i.min(m))], psi[m]));
                let barrier = if i == 2 { exact / psi[2] } else { 0.0 };
                let want = oracle::dot(row.chain([(score[i], 1.0), (barrier, 1.0)]));
                let (off, bound) = ((wk.grad[i] - want).abs(), score_off[i]);
                assert!(
                    off <= bound,
                    "{level} {seed} {i}: off {off:e}, bound {bound:e}"
                );
            }
            let off = (got - want).abs();
            assert!(off <= bound, "{level} {seed}: off {off:e}, bound {bound:e}");
            worst = worst.max(off / of_its_size(got, 40.0));
        }
    }
    assert!(worst > 1.0, "{worst}");
}

/// How the rows of [`data`] are seen.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Seen {
    Exactly,
    /// Below a limit half a standard deviation under the level, as the limit.
    Censored,
    /// In a bracket of this width about the value.
    Within(f64),
}

/// `n` rows `[x, t, t₂, kind, 1]` of `y = level + 0.8 x + N(0, 1)`.
fn data(seen: Seen, n: usize, level: f64, seed: u64) -> Vec<f64> {
    let mut s = 9_000 + seed;
    (0..n)
        .flat_map(|_| {
            let x = normal(&mut s);
            let y = level + 0.8 * x + normal(&mut s);
            match seen {
                Seen::Censored if y <= level - 0.5 => [x, level - 0.5, level - 0.5, LEFT, 1.0],
                Seen::Exactly | Seen::Censored => [x, y, y, EXACT, 1.0],
                Seen::Within(width) => [x, y - 0.5 * width, y + 0.5 * width, INTERVAL, 1.0],
            }
        })
        .collect()
}

fn converged(got: &Fit) -> Vec<f64> {
    match got {
        Fit::Converged { psi, .. } => psi.clone(),
        failed => panic!("{failed:?}"),
    }
}

/// The sums `G̃`, `h` and the exact rows' weight of `rows` at `psi`.
fn frozen_at(rows: &[f64], psi: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let (mut gram, mut score) = (vec![0.0; 6], vec![0.0; 3]);
    let exact = sums(&ONE, rows, 1.0, psi, &mut gram, &mut score, &mut [0.0; 6]).0;
    (gram, score, exact)
}

/// Runs `f` with [`evaluate`]'s log-likelihood moved within its rounding.
fn with_noise<T>(seed: u64, f: impl FnOnce() -> T) -> T {
    NOISE.set(Some(seed));
    let got = f();
    NOISE.set(None);
    got
}

/// A fit is taken at its maximum whatever the last bits of its likelihood
/// there: as this platform rounds them, and moved anywhere within their bound
/// as another's `exp`, `ln` and fused operations may. With room for a little
/// of the likelihood's size alone, a decrement of `1e-12`, one Newton step
/// from the maximum, was refused that step and every halving of it (narrow
/// brackets at a level of 100, on a processor whose math library runs without
/// fused multiply-adds, CI run 51964037275; one in ten of the fits beside
/// frozen rows at that level, on arm64). Rows all seen exactly have least
/// squares' line and spread, by the exact sums of their moments.
#[test]
fn a_fit_reaches_its_maximum_whatever_its_likelihoods_last_bits() {
    let mut wk = Work::default();
    let (mut fits, mut refused) = (0, Vec::new());
    let n = 40;
    for (seen, level, beside_frozen) in [
        (Seen::Exactly, 100.0, false),
        (Seen::Exactly, 5_000.0, false),
        (Seen::Exactly, 100.0, true),
        (Seen::Exactly, 1_000.0, true),
        (Seen::Censored, 1_000.0, false),
        (Seen::Censored, 1_000.0, true),
        (Seen::Within(2.6e-4), 1.0, false),
        (Seen::Within(2.6e-4), 100.0, false),
        (Seen::Within(2.6e-4), 100.0, true),
        (Seen::Within(0.25), 1_000.0, false),
        (Seen::Within(0.25), 1_000.0, true),
    ] {
        for seed in 0..40 {
            let rows = data(seen, n, level, seed);
            let what = format!("{seen:?} {level} {beside_frozen} {seed}");
            let whole = fit(&ONE, &rows, 1.0, None, n as f64, &mut wk);
            let Fit::Converged { psi: whole, .. } = whole else {
                refused.push(what);
                continue;
            };
            let (old, new) = rows.split_at(rows.len() / 2);
            let (gram, score, exact) = frozen_at(old, &whole);
            let (held, fz) = if beside_frozen {
                let fz = Frozen {
                    gram: &gram,
                    score: &score,
                    exact,
                };
                (new, Some(fz))
            } else {
                (&rows[..], None)
            };
            let want = if seen == Seen::Exactly {
                least_squares(&rows)
            } else {
                whole
            };
            for noise in 0..8 {
                let mut go = || fit(&ONE, held, 1.0, fz, n as f64, &mut wk);
                let got = if noise == 0 {
                    go()
                } else {
                    with_noise(noise, go)
                };
                let what = format!("{what} {noise}");
                fits += 1;
                let Fit::Converged { psi, .. } = got else {
                    refused.push(what);
                    continue;
                };
                // At a decrement of `1e-16` of its rows a fit is `1e-8` of a
                // row's standard deviation from its maximum, in `θ` and along
                // the line: `ψ` is `(β/σ, 1/σ)`.
                let line = |psi: &[f64], x: f64| psi[0] + psi[1] * x - psi[2] * level;
                assert!(
                    (psi[2] / want[2] - 1.0).abs() < 1e-7,
                    "{what}: {psi:?} {want:?}"
                );
                for x in [-1.0, 1.0] {
                    let off = line(&psi, x) - line(&want, x);
                    assert!(off.abs() < 1e-7, "{what}: {psi:?} {want:?}");
                }
            }
        }
    }
    assert!(
        refused.is_empty(),
        "{} of {fits} refused, the first {}",
        refused.len(),
        refused[0]
    );
}

/// `ψ = (β₀, β₁, 1)/σ` of the least-squares line of `rows` and its residuals'
/// root mean square.
fn least_squares(rows: &[f64]) -> Vec<f64> {
    let rows = rows.as_chunks::<5>().0;
    let n = rows.len() as f64;
    let (xs, ys): (Vec<f64>, Vec<f64>) = rows.iter().map(|r| (r[0], r[1])).unzip();
    let sxx = oracle::centred_comoment(&xs, &xs);
    let slope = oracle::centred_comoment(&xs, &ys) / sxx;
    let mean = |v: &[f64]| oracle::sum(v.iter().copied()) / n;
    let rss = oracle::centred_comoment(&ys, &ys) - slope * slope * sxx;
    // `centred_comoment` is `n` times the centred sum.
    let theta = n / rss.sqrt();
    let level = mean(&ys) - slope * mean(&xs);
    vec![theta * level, theta * slope, theta]
}

/// Rows whose likelihood has no maximum are not taken as fitted at any of its
/// last bits: values on a line (`σ → 0`), brackets a line threads, whose score
/// fades with their information, rows all below varying limits, and all at
/// one limit, near 0 and far from it. The room for the rounding is no
/// stop: only the decrement under its cut, at rows that carry information, is
/// a maximum.
#[test]
fn rows_with_no_maximum_are_not_fitted_at_any_last_bits() {
    let mut wk = Work::default();
    for level in [0.0, 100.0, 3_000.0, 2e4, 1e5, 1e6] {
        for seed in 0..20 {
            let mut s = 700 + seed;
            let xs: Vec<f64> = (0..30).map(|_| normal(&mut s)).collect();
            let limits: Vec<f64> = xs.iter().map(|_| level + normal(&mut s)).collect();
            let on_a_line = |x: &f64| [*x, level + 0.5 * x, level + 0.5 * x, EXACT, 1.0];
            let threaded = |x: &f64| [*x, level + x - 0.4, level + x + 0.6, INTERVAL, 1.0];
            let streams: [Vec<f64>; 4] = [
                xs.iter().flat_map(on_a_line).collect(),
                xs.iter().flat_map(threaded).collect(),
                xs.iter()
                    .zip(&limits)
                    .flat_map(|(x, l)| [*x, *l, *l, LEFT, 1.0])
                    .collect(),
                xs.iter()
                    .flat_map(|x| [*x, level, level, LEFT, 1.0])
                    .collect(),
            ];
            for (k, rows) in streams.iter().enumerate() {
                for noise in 0..8 {
                    let mut go = || fit(&ONE, rows, 1.0, None, 30.0, &mut wk);
                    let got = if noise == 0 {
                        go()
                    } else {
                        with_noise(noise, go)
                    };
                    assert!(
                        !matches!(got, Fit::Converged { .. }),
                        "{level} {seed} {k} {noise}: {got:?}"
                    );
                }
            }
        }
    }
}

/// The bound of [`rounding`] is the sum its docs state, row by row: the slope
/// in `e` times `q ε` of the sizes in `e`, the calls' `8 ε` of the numbers
/// they form, at the row's decayed weight; each partial sum's `ε`; and the
/// frozen rows' terms.
#[test]
fn the_bound_is_the_sum_of_its_parts() {
    let (psi, decay) = ([0.5, -0.25, 2.0], 0.5);
    let ln2 = std::f64::consts::LN_2;
    // `[x, t, t₂, kind, weight]`: `z'γ` is 0.75, 0 and 0.25, its size 0.75, 1
    // and 0.75.
    let exact = [-1.0, 1.0, 1.0, EXACT, 3.0];
    let near = [2.0, 0.5, 0.53125, INTERVAL, 1.0];
    let wide = [1.0, -1.0, 0.5, INTERVAL, 4.0];
    let read = |r: &[f64; 5], zg: f64| read_any(zg, 2.0, r[1], r[2], r[3]).unwrap();
    let (a, b, c) = (read(&exact, 0.75), read(&near, 0.0), read(&wide, 0.25));
    let of = |r: &RowRead, slope: f64, sizes: f64, size: f64| {
        slope * 3.0 * sizes + 8.0 * (1.0 + r.ll.abs() + size)
    };
    let own = [
        1.5 * of(&a, 1.25, 0.75 + 2.0, ln2),
        // Ends at 1 and 1.0625: from the midpoint, moved together.
        0.5 * of(&b, (b.g + b.g2).abs(), 1.0 + 1.0625, (b.g - b.g2) * 3.0625),
        // Ends at −2.25 and 0.75: each by itself.
        2.0 * of(&c, c.g - c.g2, 0.75 + 2.0, (c.g - c.g2) * 4.0),
    ];
    let partial = [
        1.5 * a.ll,
        1.5 * a.ll + 0.5 * b.ll,
        1.5 * a.ll + 0.5 * b.ll + 2.0 * c.ll,
    ];
    let rows = [exact, near, wide];
    let held: f64 = own.iter().sum::<f64>() + partial.iter().map(|f| f.abs()).sum::<f64>();
    let got = rounding(
        &ONE,
        rows.as_flattened(),
        decay,
        None,
        &psi,
        &mut Vec::new(),
    ) / f64::EPSILON;
    assert!((got / held - 1.0).abs() < 1e-12, "{got} {held}");

    // `G̃`, packed lower, `h` and `n`.
    let frozen = Frozen {
        gram: &[3.0, -1.0, 2.0, 0.5, -4.0, 5.0],
        score: &[-1.0, 2.0, 3.0],
        exact: 4.0,
    };
    // `Σ|ψ_i| (|h_i| + Σ|G̃_im ψ_m|)`.
    let terms = 0.5 * (1.0 + 1.5 + 0.25 + 1.0)
        + 0.25 * (2.0 + 0.5 + 0.5 + 8.0)
        + 2.0 * (3.0 + 0.25 + 1.0 + 10.0);
    let want = held + 5.0 * (terms + 4.0 * ln2 + partial[2].abs());
    let got = rounding(
        &ONE,
        rows.as_flattened(),
        decay,
        Some(frozen),
        &psi,
        &mut Vec::new(),
    ) / f64::EPSILON;
    assert!((got / want - 1.0).abs() < 1e-12, "{got} {want}");

    // The score's, on the exact row alone, `|w̃| = 1` and `g = 1.25` in each of
    // its numbers; beside it the barrier's `n/θ`, and the frozen rows' terms.
    let mut score = Vec::new();
    rounding(&ONE, &exact, decay, Some(frozen), &psi, &mut score);
    let row = 1.5 * (3.0 * 2.75 + 8.0 * 1.25 * 3.5 + 8.0 * ln2 * 1.25) + 1.5 * 1.25;
    let at_row = 1.5 * 1.25;
    let want = [
        row + 5.0 * (3.75 + at_row),
        row + 5.0 * (11.0 + at_row),
        row + 8.0 * 0.75 + 5.0 * (14.25 + at_row - 0.75) + 5.0 * 2.0,
    ];
    for (got, want) in score.iter().zip(want) {
        let got = got / f64::EPSILON;
        assert!((got / want - 1.0).abs() < 1e-12, "{got} {want}");
    }

    // The row twice: each partial sum's `ε` is of the rows before it too, and
    // the last number's go on from the barrier's part of the first, `v/θ`.
    rounding(
        &ONE,
        [exact, exact].as_flattened(),
        decay,
        None,
        &psi,
        &mut score,
    );
    let own = row - at_row;
    let want = [
        2.0 * own + at_row + 2.0 * at_row,
        2.0 * own + at_row + 2.0 * at_row,
        2.0 * (own + 8.0 * 0.75) + at_row + (2.0 * at_row - 0.75),
    ];
    for (got, want) in score.iter().zip(want) {
        let got = got / f64::EPSILON;
        assert!((got / want - 1.0).abs() < 1e-12, "{got} {want}");
    }

    // A bracket alone: its score is of both ends, each at its own `w̃`, and
    // the calls' `8 ε` are of the numbers formed and of `P` again.
    // `[row, read, v, Σ|sizes|, 1 + |a| + |b|, curvature]`.
    for (r, b, v, sizes, ends, curv) in [
        (&near, &b, 0.5, 1.0 + 1.0625, 3.0625, b.c + b.c2),
        (&wide, &c, 2.0, 0.75 + 2.0, 4.0, c.c + c.c2 + 2.0 * c.c12),
    ] {
        rounding(&ONE, r, decay, None, &psi, &mut score);
        let calls = 8.0 * (b.g.abs() + b.g2.abs()) * ends;
        let (w, w2) = ([1.0, r[0], -b.at(r[1], r[2])], [1.0, r[0], -r[2]]);
        for i in 0..3 {
            let g = (b.g * w[i] + b.g2 * w2[i]).abs();
            let size = f64::max(w[i].abs(), w2[i].abs());
            let theta = if i == 2 { 8.0 * v * b.alpha / 2.0 } else { 0.0 };
            let want = v * ((curv * 3.0 * sizes + calls) * size + calls * g) + v * g + theta;
            let got = score[i] / f64::EPSILON;
            assert!((got / want - 1.0).abs() < 1e-12, "{r:?} {i}: {got} {want}");
        }
    }
}

/// The decrement a score off by `s` can read at a maximum is `(Σ_i s_i
/// √[H⁻¹]_ii)²`, the inverse by another library; no score within `s` reads
/// more.
#[test]
fn the_decrements_rounding_is_its_largest_over_the_scores() {
    let info = [4.0, 1.0, 3.0, -2.0, 0.5, 5.0];
    let full = [4.0, 1.0, -2.0, 1.0, 3.0, 0.5, -2.0, 0.5, 5.0];
    let s = [0.3, 0.1, 0.2];
    let mut l = Vec::new();
    assert!(factor(&info, 3, &mut l));
    let got = decrement_rounding(&l, 3, &s);
    let inv = oracle::inverse(&full);
    let norm: f64 = (0..3).map(|i| s[i] * inv[4 * i].sqrt()).sum();
    assert!((got / (norm * norm) - 1.0).abs() < 1e-13, "{got} {norm}");
    for signs in 0..8 {
        let off: Vec<f64> = (0..3)
            .map(|i| if signs >> i & 1 == 1 { -s[i] } else { s[i] })
            .collect();
        assert!(oracle::quad_form(&full, &off) <= got);
    }
}

/// Eight features each 5,000 of their spreads from 0, beside frozen rows: the
/// score's rounding alone reads a decrement above the cut, and with the cut
/// as the only stop 89 of 100 such fits ran out of passes about their maximum
/// (arm64). Each is taken there, at its own line over the rows.
#[test]
fn a_fit_whose_decrement_is_all_rounding_is_at_its_maximum() {
    let nf = 8;
    let d = Design {
        nf,
        icpt: true,
        two: false,
    };
    let (np, n) = (d.np(), 400);
    let mut wk = Work::default();
    // The fits at a decrement above the cut.
    let mut above = 0;
    for seed in 0..60 {
        let mut s = 5_000 + seed;
        let mut rows = Vec::new();
        for _ in 0..n {
            let x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
            let y = 1.0 + 0.4 * x.iter().sum::<f64>() + normal(&mut s);
            rows.extend(x.iter().map(|v| v + 5_000.0));
            rows.extend([y, EXACT, 1.0]);
        }
        let whole = converged(&fit(&d, &rows, 1.0, None, n as f64, &mut wk));
        let (old, held) = rows.split_at(360 * d.width());
        let (mut gram, mut score) = (vec![0.0; np * (np + 1) / 2], vec![0.0; np]);
        let mut w = vec![0.0; np];
        let exact = sums(&d, old, 1.0, &whole, &mut gram, &mut score, &mut w).0;
        let fz = Some(Frozen {
            gram: &gram,
            score: &score,
            exact,
        });
        let psi = converged(&fit(&d, held, 1.0, fz, n as f64, &mut wk));
        let mut l = Vec::new();
        evaluate(&d, held, 1.0, fz, &psi, true, &mut wk).unwrap();
        assert!(factor(&wk.info, np, &mut l));
        let mut step = wk.grad.clone();
        chol_solve_in(&l, np, &mut step);
        let dec: f64 = step.iter().zip(&wk.grad).map(|(a, b)| a * b).sum();
        above += u32::from(dec > DECREMENT * n as f64);
        for row in rows.chunks_exact(d.width()) {
            let off =
                (d.zg(row, &psi) - d.zg(row, &whole)) - (psi[np - 1] - whole[np - 1]) * row[nf];
            assert!(off.abs() < 1e-6, "{seed}: {off:e}");
        }
    }
    assert!(above > 0);
}

/// The rows of [`data`] at a level of 0, their values rounded to `2^-20`, so
/// that adding a whole `far` to the target, or `off` to the feature, moves
/// every row exactly.
fn moved(seen: Seen, n: usize, seed: u64, far: f64, off: f64) -> Vec<f64> {
    let grid = |v: f64| (v * 1_048_576.0).round() / 1_048_576.0;
    let mut rows = data(seen, n, 0.0, seed);
    for r in rows.as_chunks_mut::<5>().0 {
        r[0] = grid(r[0]) + off;
        let width = r[2] - r[1];
        r[1] = grid(r[1]) + far;
        r[2] = r[1] + width;
    }
    rows
}

/// A fit of the same rows is taken however far the target or the feature is
/// from 0, and is the same fit: a shift moves the intercept alone. With each
/// pivot read against the diagonal of the rows seen exactly, which the
/// intercept explains nearly all of far from 0, every one of these was refused
/// past 11,600 residual spreads of the target, or 8,200 of the feature.
#[test]
fn a_fit_is_the_same_however_far_from_zero_its_rows_are() {
    let mut wk = Work::default();
    let n = 40;
    for seen in [Seen::Exactly, Seen::Censored, Seen::Within(0.25)] {
        for seed in 0..10 {
            let near = moved(seen, n, seed, 0.0, 0.0);
            let want = converged(&fit(&ONE, &near, 1.0, None, n as f64, &mut wk));
            for (far, off) in [
                (1e4, 0.0),
                (1.3e4, 0.0),
                (1e5, 0.0),
                (3e5, 0.0),
                (0.0, 7e3),
                (0.0, 1e4),
                (0.0, 1e5),
                (3e4, 3e4),
            ] {
                let what = format!("{seen:?} {seed} {far:e} {off:e}");
                let rows = moved(seen, n, seed, far, off);
                let whole = fit(&ONE, &rows, 1.0, None, n as f64, &mut wk);
                let whole = match whole {
                    Fit::Converged { psi, .. } => psi,
                    failed => panic!("{what}: {failed:?}"),
                };
                let (old, held) = rows.split_at(rows.len() / 2);
                let (gram, score, exact) = frozen_at(old, &whole);
                let fz = Frozen {
                    gram: &gram,
                    score: &score,
                    exact,
                };
                let beside = converged(&fit(&ONE, held, 1.0, Some(fz), n as f64, &mut wk));
                // The spread's pivot keeps `ε r²` of itself.
                let r = far.max(off);
                let slack = 1e-7 + 40.0 * f64::EPSILON * r * r;
                for psi in [&whole, &beside] {
                    let off_by = (psi[2] / want[2] - 1.0).abs();
                    assert!(off_by < slack, "{what}: {off_by:e} {slack:e}");
                    for x in [-1.0, 1.0] {
                        let line = (psi[0] + psi[1] * (x + off)) / psi[2] - far;
                        let want = (want[0] + want[1] * x) / want[2];
                        assert!((line - want).abs() < slack, "{what}: {line} {want}");
                    }
                }
            }
        }
    }
}

/// A fit is refused where the sums it would hand the one-pass steps have no
/// factor. Of exact rows those hold `1/r²` of the noise's diagonal in its
/// pivot, `r` the target's distance from 0 in residual spreads, and the
/// batch fit's information, with the rows' own `n/θ²`, twice that: against a
/// floor of `10⁻¹²` the steps end at `r = 10⁶` and the fit at `1.4·10⁶`.
#[test]
fn a_fit_the_one_pass_steps_cannot_solve_is_refused() {
    let mut wk = Work::default();
    let n = 40;
    for seed in 0..10 {
        let near = moved(Seen::Exactly, n, seed, 0.0, 0.0);
        let want = converged(&fit(&ONE, &near, 1.0, None, n as f64, &mut wk));
        for (r, solves) in [(0.9e6, true), (1.15e6, false)] {
            let far = (r / want[2]).round();
            let rows = moved(Seen::Exactly, n, seed, far, 0.0);
            let psi = [want[0] + far * want[2], want[1], want[2]];
            let mut l = Vec::new();
            evaluate(&ONE, &rows, 1.0, None, &psi, true, &mut wk).unwrap();
            assert!(factor(&wk.info, 3, &mut l), "{seed} {r:e}");
            assert_eq!(
                recursion_solves(&ONE, &rows, 1.0, None, &psi),
                solves,
                "{seed} {r:e}"
            );
            let got = fit(&ONE, &rows, 1.0, None, n as f64, &mut wk);
            assert_eq!(
                matches!(got, Fit::Converged { .. }),
                solves,
                "{seed} {r:e}: {got:?}"
            );
            assert_eq!(got == Fit::NotIdentified, !solves, "{seed} {r:e}: {got:?}");
        }
    }
}

/// Rows past their limits by about `depth` of their spreads carry information
/// on every coefficient while the least share of a pivot, theirs against that
/// of the same rows seen exactly, is at least `2^-26`, and the decision is the
/// same `far` from 0, where a pivot against the diagonal of the rows seen
/// exactly is under it at every depth. The shares are by another library's
/// inverse, of the rows at 0.
#[test]
fn the_information_a_censored_row_keeps_is_judged_alike_far_from_zero() {
    let d = Design { two: false, ..ONE };
    let mut wk = Work::default();
    let mut sides = [0; 2];
    for seed in 0..5 {
        for tenths in 45..70 {
            let depth = 0.1 * f64::from(tenths);
            let mut s = 40 + seed;
            let grid = |v: f64| (v * 1_048_576.0).round() / 1_048_576.0;
            let near: Vec<[f64; 4]> = (0..30)
                .map(|_| {
                    let x = grid(normal(&mut s));
                    [x, grid(0.5 * x + depth + 0.3 * normal(&mut s)), LEFT, 1.0]
                })
                .collect();
            // Of the rows at 0, at `ψ = (0, 0.5, 1)`.
            let (mut own, mut seen) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
            for [x, t, ..] in &near {
                let (w, c) = ([1.0, *x, -t], ln_cdf_at(t - 0.5 * x).curv);
                for i in 0..3 {
                    for m in 0..3 {
                        own[i][m] += c * w[i] * w[m];
                        seen[i][m] += w[i] * w[m];
                    }
                }
                seen[2][2] += 1.0;
            }
            // Pivot `i` is `1/[(A_{≤i})⁻¹]_ii`.
            let pivot = |a: &[[f64; 3]; 3], i: usize| {
                let lead: Vec<f64> = (0..=i).flat_map(|r| a[r][..=i].to_vec()).collect();
                1.0 / oracle::inverse(&lead)[(i + 1) * (i + 1) - 1]
            };
            let share = (0..3)
                .map(|i| pivot(&own, i) / pivot(&seen, i))
                .fold(f64::INFINITY, f64::min);
            if (share / 2.0_f64.powi(-26) - 1.0).abs() < 1e-3 {
                continue;
            }
            let want = share > 2.0_f64.powi(-26);
            sides[usize::from(want)] += 1;
            for far in [0.0, 3e4] {
                let rows: Vec<f64> = near
                    .iter()
                    .flat_map(|[x, t, kind, w]| [*x, t + far, *kind, *w])
                    .collect();
                let psi = [far, 0.5, 1.0];
                evaluate(&d, &rows, 1.0, None, &psi, true, &mut wk).unwrap();
                let mut l = Vec::new();
                assert!(factor(&wk.info, 3, &mut l));
                let on_diagonal = informed(&l, &wk.yard, 3);
                assert!(far == 0.0 || !on_diagonal, "{seed} {depth}");
                let mut piv = Vec::new();
                let got = on_diagonal
                    || (pivots_seen_exactly(&d, &rows, 1.0, None, 1.0, &mut piv)
                        && informed(&l, &piv, 3));
                assert_eq!(got, want, "{seed} {depth} {far}: {share:e}");
            }
        }
    }
    assert!(sides.iter().all(|&n| n > 20), "{sides:?}");
}
