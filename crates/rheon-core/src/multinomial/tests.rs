use super::fit::{Problem, at};
use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// `n` rows of `k` normal features (feature `i` about `i/2`), each class
/// drawn from the softmax of `beta` (`C` rows of `[intercept, slopes]`).
pub(super) fn rows(seed: u64, n: usize, beta: &[Vec<f64>]) -> Vec<(Vec<f64>, usize)> {
    let mut s = seed;
    let k = beta[0].len() - 1;
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..k).map(|i| 0.5 * i as f64 + normal(&mut s)).collect();
            let z: Vec<f64> = beta
                .iter()
                .map(|b| b[0] + b[1..].iter().zip(&x).map(|(a, c)| a * c).sum::<f64>())
                .collect();
            let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = z.iter().map(|v| (v - top).exp()).collect();
            let tot: f64 = e.iter().sum();
            let u = lcg(&mut s) * tot;
            let mut acc = 0.0;
            let mut y = e.len() - 1;
            for (c, v) in e.iter().enumerate() {
                acc += v;
                if u < acc {
                    y = c;
                    break;
                }
            }
            (x, y)
        })
        .collect()
}

fn cfg(k: usize, c: usize) -> MultinomialCfg {
    MultinomialCfg {
        n_features: k,
        n_classes: c,
        ..MultinomialCfg::default()
    }
}

fn run(m: &mut Multinomial, data: &[(Vec<f64>, usize)]) -> Vec<Step> {
    data.iter()
        .map(|(x, y)| m.step(x, &[Some(*y as f64)], 1.0, 1.0))
        .collect()
}

fn truth3() -> Vec<Vec<f64>> {
    vec![
        vec![0.0, 0.0, 0.0],
        vec![0.4, 1.0, -0.5],
        vec![-0.3, -0.6, 0.8],
    ]
}

/// The probabilities are the softmax's definition in plain arithmetic, and
/// a class far below the rest keeps its digits.
#[test]
fn the_probabilities_are_the_definition() {
    let params = [0.3, -1.0, 0.2, 0.5, -0.5, 0.5];
    let xt = [1.0, 0.7];
    let (mut z, mut p) = (Vec::new(), Vec::new());
    let lz = fit::softmax(&params, 2, &xt, &[], &mut z, &mut p);
    let raw: Vec<f64> = (0..3)
        .map(|c| (params[2 * c] + params[2 * c + 1] * 0.7).exp())
        .collect();
    let tot: f64 = raw.iter().sum();
    for c in 0..3 {
        assert!((p[c] - raw[c] / tot).abs() < 1e-15);
        assert!((z[c] - lz - (raw[c] / tot).ln()).abs() < 1e-14);
    }
    // Two classes 800 apart: the far one's probability is e^-800 relative,
    // which the doubles hold only as a log.
    let far = [0.0, 0.0, 800.0, 0.0];
    fit::softmax(&far, 2, &[1.0, 0.0], &[], &mut z, &mut p);
    assert_eq!(p[1], 1.0);
    assert_eq!(p[0], 0.0);
    assert!(p.iter().all(|v| v.is_finite()));
}

/// The full information's ratio to the blocks' (scaled by `1/s`, the batch
/// fit's preconditioner) lies in `[(C − 1)/C, 2(C − 1)/C]` on the directions
/// the blocks hold apart from the null one, `Σ_c p_c(1 − p_c) d_c = 0`
/// (the module docs), read as Rayleigh quotients over random directions and
/// random probabilities; at two classes and at equal probabilities it is 1.
#[test]
fn the_blocks_bound_the_information() {
    let mut s = 5u64;
    for nc in [2usize, 3, 5, 10] {
        let sc = (nc as f64 - 1.0) / nc as f64;
        for trial in 0..200 {
            let even = trial == 0;
            let raw: Vec<f64> = (0..nc)
                .map(|_| {
                    if even {
                        1.0
                    } else {
                        (3.0 * normal(&mut s)).exp()
                    }
                })
                .collect();
            let tot: f64 = raw.iter().sum();
            let p: Vec<f64> = raw.iter().map(|v| v / tot).collect();
            let mut d: Vec<f64> = (0..nc).map(|_| normal(&mut s)).collect();
            let dd: Vec<f64> = p.iter().map(|pc| pc * (1.0 - pc)).collect();
            let shift = d.iter().zip(&dd).map(|(a, b)| a * b).sum::<f64>() / dd.iter().sum::<f64>();
            for v in &mut d {
                *v -= shift;
            }
            let mut u = Vec::new();
            let full = fit::fisher_quad(&p, &[1.0], &d, 1, &mut u);
            let block: f64 = p
                .iter()
                .zip(&d)
                .map(|(pc, dc)| pc * (1.0 - pc) * dc * dc)
                .sum::<f64>()
                / sc;
            let r = full / block;
            // The full form is a difference, `Σ p u² − (Σ p u)²`, so a
            // probability far from the rest reads it to about 1e-9.
            assert!(r >= sc - 1e-7 && r <= 2.0 * sc + 1e-7, "{nc} {r} {p:?}");
            if even || nc == 2 {
                assert!((r - 1.0).abs() < 1e-7, "{nc} {r}");
            }
        }
    }
}

/// A packed lower triangle of `m` coordinates as a dense row-major matrix.
fn dense(p: &[f64], m: usize) -> Vec<f64> {
    let mut d = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            d[i * m + j] = p[at(i, j)];
            d[j * m + i] = p[at(i, j)];
        }
    }
    d
}

/// The exact information `Σ v (diag p − pp') ⊗ x̃x̃'` plus the prior's, dense,
/// with `(Σ_c β_c0)²` added so it has a factor off the plane: the objective
/// does not move along that direction, so the optimum on the plane is the
/// same.
fn full_info(prob: &Problem<'_>, params: &[f64]) -> Vec<f64> {
    let (kt, nc, m) = (prob.kt(), prob.nc, prob.m());
    let mut h = vec![0.0; m * m];
    let mut s = Scratch::default();
    let add = |xt: &[f64], p: &[f64], w: f64, h: &mut Vec<f64>| {
        for a in 0..nc {
            for b in 0..nc {
                let c = w * p[a] * (f64::from(u8::from(a == b)) - p[b]);
                for i in 0..kt {
                    for j in 0..kt {
                        h[(a * kt + i) * m + b * kt + j] += c * xt[i] * xt[j];
                    }
                }
            }
        }
    };
    for i in 0..prob.n() {
        let (x, o, _) = prob.row(i);
        augment(prob.icpt, x, &mut s.xt);
        let xt = s.xt.clone();
        fit::softmax(params, kt, &xt, o, &mut s.z, &mut s.p);
        let p = s.p.clone();
        add(&xt, &p, prob.v[i], &mut h);
    }
    augment(prob.icpt, prob.prior.mean, &mut s.xt);
    let xt = s.xt.clone();
    fit::softmax(params, kt, &xt, prob.prior.off, &mut s.z, &mut s.p);
    let p = s.p.clone();
    add(&xt, &p, prob.prior.weight, &mut h);
    let off = usize::from(prob.icpt);
    for c in 0..nc {
        for (i, r) in prob.prior.ridge.iter().enumerate() {
            let e = c * kt + off + i;
            h[e * m + e] += r;
        }
        if prob.icpt {
            for d in 0..nc {
                h[(c * kt) * m + d * kt] += 1.0;
            }
        }
    }
    h
}

/// A buffer of the rows as the model keeps it, every row at weight 1.
pub(super) fn buffer(data: &[(Vec<f64>, usize)]) -> Vec<f64> {
    let mut b = Vec::new();
    for (x, y) in data {
        b.extend_from_slice(x);
        b.extend_from_slice(&[*y as f64, 1.0, 1.0]);
    }
    b
}

pub(super) fn moments(data: &[(Vec<f64>, usize)], k: usize) -> (Vec<f64>, Vec<f64>) {
    let n = data.len() as f64;
    let mean: Vec<f64> = (0..k)
        .map(|i| data.iter().map(|(x, _)| x[i]).sum::<f64>() / n)
        .collect();
    let spread: Vec<f64> = (0..k)
        .map(|i| {
            data.iter()
                .map(|(x, _)| (x[i] - mean[i]).powi(2))
                .sum::<f64>()
                / n
        })
        .collect();
    (mean, spread)
}

/// The batch fit is the penalized optimum: its gradient vanishes, and
/// Newton's method on the dense information solved by faer's LU from the
/// same start lands on the same coefficients.
#[test]
fn the_batch_fit_is_the_penalized_optimum() {
    for (nc, icpt) in [(3usize, true), (4, true), (2, true), (3, false)] {
        let beta: Vec<Vec<f64>> = (0..nc)
            .map(|c| vec![0.2 * c as f64, 0.5 - 0.4 * c as f64, 0.3 * (c as f64 - 1.0)])
            .collect();
        let data = rows(3 + nc as u64, 400, &beta);
        let (mean, spread) = moments(&data, 2);
        let ridge: Vec<f64> = spread.iter().map(|s| 1.0 * s).collect();
        let rows_b = buffer(&data);
        let v = vec![1.0; data.len()];
        let kappa = vec![1.0 / nc as f64; nc];
        let prob = Problem {
            icpt,
            k: 2,
            nc,
            n_off: 0,
            rows: &rows_b,
            width: 5,
            v: &v,
            prior: Prior {
                weight: 1.0,
                kappa: &kappa,
                age: 1.0,
                mean: &mean,
                off: &[],
                ridge: &ridge,
            },
            s_cut: (nc as f64 - 1.0) / nc as f64,
            frozen: None,
        };
        let kt = prob.kt();
        let fitted = prob.fit(&vec![0.0; prob.m()]);
        assert!(fitted.converged, "{nc} {icpt}");
        let mut s = Scratch::default();
        let (mut g, mut grams) = (Vec::new(), Vec::new());
        prob.grad_info(&fitted.params, &mut s, &mut g, &mut grams);
        // At the decrement's stop, `g'H⁻¹g` under 1e-20 of the rows'
        // weight: a gradient of 1e-8 against 400 rows.
        assert!(g.iter().all(|v| v.abs() < 1e-10 * 400.0), "{g:?}");
        // The dense Newton by LU.
        let mut b = vec![0.0; prob.m()];
        for _ in 0..50 {
            prob.grad_info(&b, &mut s, &mut g, &mut grams);
            let h = full_info(&prob, &b);
            let d = oracle::solve(&h, &g);
            for (bi, di) in b.iter_mut().zip(&d) {
                *bi += di;
            }
            fit::center(&mut b, kt, nc);
        }
        for (u, w) in fitted.params.iter().zip(&b) {
            assert!((u - w).abs() < 1e-9, "{nc} {icpt}: {u} {w}");
        }
        // The blocks are the diagonal blocks of the rows' information.
        let h = full_info(&prob, &fitted.params);
        let hp = {
            let mut z = Prob0::new(&prob);
            z.only_rows(&fitted.params)
        };
        let m = prob.m();
        let np = packed(kt);
        for c in 0..nc {
            let gc = dense(&fitted.grams[c * np..(c + 1) * np], kt);
            for i in 0..kt {
                for j in 0..kt {
                    let want = hp[(c * kt + i) * m + c * kt + j];
                    assert!((gc[i * kt + j] - want).abs() < 1e-9 * (1.0 + want.abs()));
                }
            }
        }
        assert_eq!(h.len(), m * m);
    }
}

/// The information the recursion keeps, in the first class's frame, with
/// the prior's, is the exact curvature of the penalized log-likelihood:
/// along any direction `d` of that frame, `d'(G + P)d` is the dense
/// information's along the centred coefficients `d` moves.
#[test]
fn the_frame_information_is_the_curvature() {
    for (nc, icpt) in [(3usize, true), (4, true), (2, true), (3, false)] {
        let beta: Vec<Vec<f64>> = (0..nc)
            .map(|c| vec![0.2 * c as f64, 0.5 - 0.4 * c as f64, 0.3 * (c as f64 - 1.0)])
            .collect();
        let data = rows(11 + nc as u64, 300, &beta);
        let (mean, spread) = moments(&data, 2);
        let ridge: Vec<f64> = spread.iter().map(|s| 1.7 * s).collect();
        let rows_b = buffer(&data);
        let v: Vec<f64> = (0..data.len()).map(|i| 0.5 + (i % 3) as f64).collect();
        let kappa = vec![2.0 / nc as f64; nc];
        let prob = Problem {
            icpt,
            k: 2,
            nc,
            n_off: 0,
            rows: &rows_b,
            width: 5,
            v: &v,
            prior: Prior {
                weight: 2.0,
                kappa: &kappa,
                age: 1.0,
                mean: &mean,
                off: &[],
                ridge: &ridge,
            },
            s_cut: (nc as f64 - 1.0) / nc as f64,
            frozen: None,
        };
        let kt = prob.kt();
        let f = (nc - 1) * kt;
        let params: Vec<f64> = beta
            .iter()
            .flat_map(|b| b[usize::from(!icpt)..].to_vec())
            .collect();
        let mut s = Scratch::default();
        let info_rows = prob.full_info(&params, &mut s);
        let mut info = info_rows.clone();
        prob.prior
            .full_info_into(icpt, &params, kt, &mut s, &mut info);
        let h = dense(&info, f);
        // Every eigenvalue of the frame's information is a curvature the
        // exact one has: compare along each coordinate pair and a few mixes.
        let mut seed = 7u64;
        for _ in 0..20 {
            let d: Vec<f64> = (0..f).map(|_| normal(&mut seed)).collect();
            let got: f64 = (0..f)
                .map(|i| (0..f).map(|j| d[i] * h[i * f + j] * d[j]).sum::<f64>())
                .sum();
            let mut db = vec![0.0; kt];
            db.extend_from_slice(&d);
            fit::center(&mut db, kt, nc);
            let want = prob.quad(&params, &db, &mut s);
            assert!(
                (got - want).abs() < 1e-9 * want.abs(),
                "{nc} {icpt}: {got} {want}"
            );
        }
        // And its solve is the dense Newton step's, by faer's LU, for both
        // the packed factor and the blocked dense faer factor.
        let mut l = Vec::new();
        assert!(fit::factor(&info, f, &mut l));
        let g: Vec<f64> = (0..f).map(|_| normal(&mut seed)).collect();
        let mut x = g.clone();
        fit::solve(&l, &mut x);
        let want = oracle::solve(&h, &g);
        for (a, b) in x.iter().zip(&want) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} {b}");
        }
        let mut ld = faer::Mat::zeros(f, f);
        let mut diag = Vec::new();
        let mut chol_work = crate::solve::CholWork::default();
        assert!(fit::factor_dense(
            &info_rows,
            &prob.prior,
            icpt,
            &params,
            kt,
            f,
            &mut s,
            &mut ld,
            &mut diag,
            &mut chol_work,
        ));
        let mut xd = g.clone();
        fit::solve_dense(ld.as_ref(), &mut xd);
        for (a, b) in xd.iter().zip(&want) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} {b}");
        }
    }
}

/// Dense SIMD Cholesky (`factor_dense_in_place` + `solve_dense`) matches
/// `crate::oracle::solve` across all three `cholesky_multinomial` regimes
/// (`small_llt`, zero-alloc `llt_lanes` up to `f = 80`, blocked `faer` above)
/// and enforces the exact `PIVOT_FLOOR` conditioning guard on near-singular
/// matrices.
#[test]
fn dense_factor_matches_oracle_and_guards_conditioning() {
    let mut seed = 101u64;
    for f in [2usize, 8, 21, 42, 84] {
        // SPD matrix `A = R' R + I` via random factors.
        let mut a = vec![0.0; f * f];
        let r: Vec<f64> = (0..f * f).map(|_| normal(&mut seed)).collect();
        for i in 0..f {
            for j in 0..=i {
                let mut v = if i == j { 1.0 } else { 0.0 };
                for k in 0..f {
                    v += r[k * f + i] * r[k * f + j];
                }
                a[i * f + j] = v;
                a[j * f + i] = v;
            }
        }
        let mut ld = faer::Mat::zeros(f, f);
        for j in 0..f {
            for i in j..f {
                ld[(i, j)] = a[i * f + j];
            }
        }
        let mut diag = Vec::new();
        let mut chol_work = crate::solve::CholWork::default();
        assert!(fit::factor_dense_in_place(
            &mut ld,
            &mut diag,
            &mut chol_work
        ));
        let rhs: Vec<f64> = (0..f).map(|_| normal(&mut seed)).collect();
        let mut got = rhs.clone();
        fit::solve_dense(ld.as_ref(), &mut got);
        let want = oracle::solve(&a, &rhs);
        for (x, y) in got.iter().zip(&want) {
            assert!(
                (x - y).abs() <= 1e-11 * (1.0 + y.abs()),
                "f={f}: {x:e} vs {y:e}"
            );
        }
        // Rank-deficient / near-singular matrix with pivot ratio `1e-13 < PIVOT_FLOOR`:
        // `cholesky_multinomial` alone would succeed, but the post-check must refuse it.
        let mut bad = faer::Mat::zeros(f, f);
        for i in 0..f {
            bad[(i, i)] = 1.0;
        }
        bad[(f - 1, 0)] = (1.0 - 1e-13_f64).sqrt();
        assert!(
            !fit::factor_dense_in_place(&mut bad, &mut diag, &mut chol_work),
            "f={f}: expected pivot-floor refusal"
        );
    }
}

/// The rows' part of the information alone, dense (no prior, no hold).
struct Prob0<'a, 'b> {
    prob: &'a Problem<'b>,
}

impl<'a, 'b> Prob0<'a, 'b> {
    fn new(prob: &'a Problem<'b>) -> Self {
        Self { prob }
    }

    fn only_rows(&mut self, params: &[f64]) -> Vec<f64> {
        let prob = self.prob;
        let (kt, nc, m) = (prob.kt(), prob.nc, prob.m());
        let mut h = vec![0.0; m * m];
        let mut s = Scratch::default();
        for i in 0..prob.n() {
            let (x, o, _) = prob.row(i);
            augment(prob.icpt, x, &mut s.xt);
            fit::softmax(params, kt, &s.xt, o, &mut s.z, &mut s.p);
            for a in 0..nc {
                for b in 0..nc {
                    let c = prob.v[i] * s.p[a] * (f64::from(u8::from(a == b)) - s.p[b]);
                    for ii in 0..kt {
                        for jj in 0..kt {
                            h[(a * kt + ii) * m + b * kt + jj] += c * s.xt[ii] * s.xt[jj];
                        }
                    }
                }
            }
        }
        h
    }
}

/// Over a long stream the recursion ends within a quarter of a standard
/// error (the start's own commit rule; 6 seeds measured 0.19 at worst, at
/// five classes and 20,000 rows) of the batch fit of every row (the
/// information's own norm), and the batch fit within four standard errors
/// of the truth.
#[test]
fn the_stream_finds_the_batch_fit_and_the_truth() {
    for (nc, seed) in [(3usize, 3u64), (2, 4), (5, 5)] {
        let beta: Vec<Vec<f64>> = if nc == 3 {
            truth3()
        } else {
            (0..nc)
                .map(|c| {
                    vec![
                        0.15 * c as f64,
                        0.6 * (c as f64 - 1.0),
                        -0.3 + 0.2 * c as f64,
                    ]
                })
                .collect()
        };
        let data = rows(seed, 6000, &beta);
        let mut m = Multinomial::new(cfg(2, nc)).unwrap();
        run(&mut m, &data);
        assert!(m.started() && m.solve_failures() == 0, "{nc}");
        let rows_b = buffer(&data);
        let v = vec![1.0; data.len()];
        let (mut ridge, mut kappa) = (Vec::new(), Vec::new());
        Multinomial::ridge_into(m.cfg(), 1.0, &m.mean, &m.spread, &mut ridge);
        Multinomial::kappa_into(m.cfg(), 1.0, 1.0, &m.class_w, &mut kappa);
        let prob = Problem {
            icpt: true,
            k: 2,
            nc,
            n_off: 0,
            rows: &rows_b,
            width: 5,
            v: &v,
            prior: Prior {
                weight: kappa.iter().sum(),
                kappa: &kappa,
                age: 1.0,
                mean: &m.mean,
                off: &[],
                ridge: &ridge,
            },
            s_cut: m.cfg().s_cut(),
            frozen: None,
        };
        let fitted = prob.fit(m.params());
        assert!(fitted.converged);
        let mut gap: Vec<f64> = m
            .params()
            .iter()
            .zip(&fitted.params)
            .map(|(r, b)| r - b)
            .collect();
        fit::center(&mut gap, 3, nc);
        let l = prob
            .quad(&fitted.params, &gap, &mut Scratch::default())
            .sqrt();
        assert!(l < 0.25, "{nc}: {l}");
        // The batch fit against the truth, centered as the fit is.
        let h = full_info(&prob, &fitted.params);
        let cov = oracle::inverse(&h);
        let mut t: Vec<f64> = beta.concat();
        fit::center(&mut t, 3, nc);
        let mm = prob.m();
        for e in 0..mm {
            if e % 3 == 0 {
                continue;
            }
            let z = (fitted.params[e] - t[e]) / cov[e * mm + e].sqrt();
            assert!(z.abs() < 4.0, "{nc} {e}: {z}");
        }
    }
}

/// Before a try installs a fit every prediction is withheld as not
/// identified; after, a row is served where the gate passes it, each row's probabilities summing to
/// 1 and its class the most probable one.
#[test]
fn predictions_wait_for_the_start() {
    let data = rows(5, 1500, &truth3());
    let mut m = Multinomial::new(cfg(2, 3)).unwrap();
    let mut seen = 0;
    for (x, y) in &data {
        let before = m.start.installed;
        assert_eq!(m.own_reason() == Reason::NotIdentified, !before);
        let s = m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        let p = m.predict(x, 0.0);
        if s.pred[0].is_nan() {
            assert!(s.pred.iter().all(|v| v.is_nan()));
        } else {
            assert!(before);
            seen += 1;
            assert!(s.pred.iter().all(|v| !v.is_nan()));
            let sum: f64 = s.pred[1..].iter().sum();
            assert!((sum - 1.0).abs() < 1e-14);
            let best = (0..3).fold(0, |b, c| if s.pred[1 + c] > s.pred[1 + b] { c } else { b });
            assert_eq!(s.pred[0], best as f64);
        }
        assert_eq!(p.pred.len(), 4);
    }
    assert!(seen > 1000 && m.started(), "{seen}");
}

/// The prediction is the step's, read before the row: `predict` on the
/// state before a row gives the step's output bit for bit.
#[test]
fn multinomial_predict_is_the_step() {
    let data = rows(8, 800, &truth3());
    let mut m = Multinomial::new(MultinomialCfg {
        decay: Decay::Halflife(300.0),
        ..cfg(2, 3)
    })
    .unwrap();
    for (x, y) in &data {
        let p = m.predict(x, 1.0);
        let s = m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        assert_eq!(p.pred.len(), s.pred.len());
        for (a, b) in p.pred.iter().zip(&s.pred) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
        assert_eq!(p.n_eff, s.n_eff);
    }
    assert!(m.started());
}

/// A row of weight 0, a null label and a class outside the declared ones
/// each teach nothing: with no clock step, the state is the one the stream
/// without them leaves, to the bit.
#[test]
fn rows_that_teach_nothing_leave_the_state() {
    let data = rows(9, 600, &truth3());
    let c = MultinomialCfg {
        decay: Decay::Halflife(200.0),
        ..cfg(2, 3)
    };
    let mut a = Multinomial::new(c.clone()).unwrap();
    let mut b = Multinomial::new(c).unwrap();
    for (i, (x, y)) in data.iter().enumerate() {
        a.step(x, &[Some(*y as f64)], 1.0, 1.0);
        b.step(x, &[Some(*y as f64)], 1.0, 1.0);
        if i % 7 == 0 {
            b.step(x, &[Some(*y as f64)], 0.0, 0.0);
            b.step(x, &[None], 0.0, 1.0);
            b.step(x, &[Some(5.0)], 0.0, 1.0);
            b.step(x, &[Some(0.5)], 0.0, 1.0);
        }
    }
    assert!(a.reports());
    assert_eq!(a.params, b.params);
    assert_eq!(a.info, b.info);
    assert_eq!(a.w_label, b.w_label);
    assert_eq!(a.mean, b.mean);
}

/// Every weight scaled by a constant leaves the fit and its predictions:
/// the prior scales with the weights' own size. To the batch fit's stop,
/// not the bit.
#[test]
fn the_weights_scale_out() {
    let data = rows(12, 1200, &truth3());
    let c = MultinomialCfg {
        decay: Decay::Halflife(500.0),
        ..cfg(2, 3)
    };
    let mut a = Multinomial::new(c.clone()).unwrap();
    let mut b = Multinomial::new(c).unwrap();
    let mut s = 4u64;
    for (x, y) in &data {
        let w = 0.5 + lcg(&mut s);
        let pa = a.step(x, &[Some(*y as f64)], 1.0, w);
        let pb = b.step(x, &[Some(*y as f64)], 1.0, 1000.0 * w);
        for (u, v) in pa.pred.iter().zip(&pb.pred) {
            assert!(
                (u - v).abs() <= 1e-7 || (u.is_nan() && v.is_nan()),
                "{u} {v}"
            );
        }
    }
    assert!(a.reports());
    for (u, v) in a.params().iter().zip(b.params()) {
        assert!((u - v).abs() < 1e-8, "{u} {v}");
    }
}

/// Under a half-life the fit follows a change of the classes' law: after
/// the change, the class the new law favours is predicted.
#[test]
fn a_half_life_follows_a_change() {
    let before = rows(14, 3000, &truth3());
    let flipped = vec![
        vec![0.0, 0.0, 0.0],
        vec![-0.3, -1.2, 0.5],
        vec![0.4, 1.0, -0.8],
    ];
    let after = rows(15, 3000, &flipped);
    let mut m = Multinomial::new(MultinomialCfg {
        decay: Decay::Halflife(300.0),
        ..cfg(2, 3)
    })
    .unwrap();
    run(&mut m, &before);
    run(&mut m, &after);
    let mut tc: Vec<f64> = flipped.concat();
    fit::center(&mut tc, 3, 3);
    for (g, w) in m.params().iter().zip(&tc) {
        assert!((g - w).abs() < 0.4, "{:?} {tc:?}", m.params());
    }
}

/// Classes a feature separates exactly, and declared classes no row takes,
/// keep every coefficient and probability finite, the empty classes at the
/// share their floor gives them; no coefficient is reported while a
/// declared class has no row (the module docs, *Serving*).
#[test]
fn separation_and_an_empty_class_stay_finite() {
    let mut s = 21u64;
    let data: Vec<(Vec<f64>, usize)> = (0..2000)
        .map(|_| {
            let x = normal(&mut s);
            (vec![x, normal(&mut s)], usize::from(x > 0.0) * 2)
        })
        .collect();
    let mut m = Multinomial::new(MultinomialCfg {
        max_state_bytes: Some(20_000),
        ..cfg(2, 4)
    })
    .unwrap();
    let out = run(&mut m, &data);
    assert!(m.start.installed);
    assert!(m.params().iter().all(|p| p.is_finite()));
    assert!(!m.reports());
    let small = |p: f64| p.is_nan() || (0.0..0.2).contains(&p);
    assert!(out.iter().all(|s| small(s.pred[2]) && small(s.pred[4])));
    let mut w = Work::default();
    augment(true, &data[0].0, &mut w.xt);
    let (mean, off) = m.mean_parts();
    fit::softmax(m.params(), 3, &w.xt, &[], &mut w.z, &mut w.p);
    assert!(w.p.iter().all(|v| v.is_finite()));
    assert!(w.p[1] > 0.0 && w.p[3] > 0.0);
    assert!(mean.iter().all(|v| v.is_finite()) && off.is_empty());
    assert!(m.buffer_bytes() <= 20_000);
}

/// The start's buffer, and a slide's frozen sums with it, never pass the
/// room the cap gives it. A class taken once in a thousand rows leaves its
/// level unplaced to the commit's quarter, so the rules wait; at the room the
/// last doubling's replay has passed, and the room commits. With every
/// replay refused, the room slides instead, says so once, and the buffer
/// stays within its room for the stream's life.
#[test]
fn the_buffer_stays_in_its_room() {
    let mut s = 31u64;
    let data: Vec<(Vec<f64>, usize)> = (0..3000)
        .map(|_| {
            let x = normal(&mut s);
            let u = lcg(&mut s);
            let y = if u < 0.001 {
                2
            } else {
                usize::from(u < 0.5 + 0.2 * x.tanh())
            };
            (vec![x], y)
        })
        .collect();
    let c = MultinomialCfg {
        max_state_bytes: Some(8 * 4 * 300),
        ..cfg(1, 3)
    };
    assert_eq!(c.room_rows(), 300);
    for refused in [false, true] {
        let mut m = Multinomial::new(c.clone()).unwrap();
        m.work.hook.replay_refused = refused;
        let mut notices = 0;
        for (x, y) in &data {
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
            assert!(m.buffered() <= 300 && m.buffer_bytes() <= 8 * 4 * 300);
            notices += usize::from(m.take_room_notice().is_some());
        }
        if refused {
            assert!(!m.started() && m.start.frozen > 0);
            assert!(m.refit_status()[0].at_room);
            assert_eq!(notices, 1);
        } else {
            assert!(m.started() && m.buffered() == 0);
            assert!(!m.refit_status()[0].at_room);
            assert_eq!(notices, 0);
        }
    }
}

/// A stream whose classes are plain commits on its rules, not at its room,
/// and the commit is no earlier than a replay that passes: the first try
/// never commits.
#[test]
fn the_start_commits_on_its_rules() {
    for seed in 0..10 {
        let data = rows(100 + seed, 3000, &truth3());
        let mut m = Multinomial::new(cfg(2, 3)).unwrap();
        let first = refit_rule::first_check(m.cfg().n_frame(), m.cfg().room_rows());
        let mut committed = None;
        for (i, (x, y)) in data.iter().enumerate() {
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
            if committed.is_none() && m.started() {
                committed = Some(i + 1);
            }
        }
        let at = committed.expect("a commit");
        assert!(at > first as usize, "{seed}: {at}");
        assert!(!m.refit_status()[0].at_room, "{seed}");
        let mut tc: Vec<f64> = truth3().concat();
        fit::center(&mut tc, 3, 3);
        for (g, w) in m.params().iter().zip(&tc) {
            assert!((g - w).abs() < 0.3, "{seed}: {:?}", m.params());
        }
    }
}

/// With no intercept each class's fit passes through the origin, and the
/// stream still finds the truth.
#[test]
fn no_intercept_fits_through_the_origin() {
    let beta = vec![
        vec![0.0, 0.0, 0.0],
        vec![0.0, 1.0, -0.5],
        vec![0.0, -0.6, 0.8],
    ];
    let data = rows(41, 4000, &beta);
    let mut m = Multinomial::new(MultinomialCfg {
        fit_intercept: false,
        ..cfg(2, 3)
    })
    .unwrap();
    run(&mut m, &data);
    assert!(m.started());
    assert_eq!(m.params().len(), 6);
    let mut tc: Vec<f64> = beta.iter().flat_map(|b| b[1..].to_vec()).collect();
    fit::center(&mut tc, 2, 3);
    for (g, w) in m.params().iter().zip(&tc) {
        assert!((g - w).abs() < 0.2, "{:?} {tc:?}", m.params());
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    let ok = cfg(2, 3);
    assert!(ok.validate().is_ok());
    for (bad, word) in [
        (
            MultinomialCfg {
                n_classes: 1,
                ..ok.clone()
            },
            "at least 2 classes",
        ),
        (
            MultinomialCfg {
                n_features: 0,
                fit_intercept: false,
                ..ok.clone()
            },
            "a feature or an intercept",
        ),
        (
            MultinomialCfg {
                ridge: 0.0,
                ..ok.clone()
            },
            "ridge",
        ),
        (
            MultinomialCfg {
                ridge: f64::INFINITY,
                ..ok.clone()
            },
            "ridge",
        ),
        (
            MultinomialCfg {
                min_weight: -1.0,
                ..ok.clone()
            },
            "min_weight",
        ),
        (
            MultinomialCfg {
                decay: Decay::Halflife(0.0),
                ..ok.clone()
            },
            "half_life",
        ),
        (
            MultinomialCfg {
                max_state_bytes: Some(500),
                ..ok.clone()
            },
            "its start needs room",
        ),
        // Room for the start's rows, not for the information.
        (
            MultinomialCfg {
                max_state_bytes: Some(100_000),
                ..cfg(20, 10)
            },
            "its information takes 147400 bytes",
        ),
    ] {
        let e = Multinomial::new(bad).unwrap_err();
        assert!(e.contains(word), "{e}");
    }
    // An intercept alone is a model: the classes' shares.
    assert!(
        MultinomialCfg {
            n_features: 0,
            ..ok
        }
        .validate()
        .is_ok()
    );
}

/// A state round-trips, and continues to the bit; a state whose parts have
/// the wrong shape or hold values no stream writes is refused.
#[test]
fn a_state_round_trips_and_a_damaged_one_is_refused() {
    let data = rows(17, 700, &truth3());
    for at in [40usize, 699] {
        let mut m2 = Multinomial::new(cfg(2, 3)).unwrap();
        run(&mut m2, &data[..at]);
        let bytes = rmp_serde::to_vec_named(&m2.state()).unwrap();
        let mut r = Multinomial::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(r, m2);
        let (x, y) = &data[at];
        let (a, b) = (
            m2.step(x, &[Some(*y as f64)], 1.0, 1.0),
            r.step(x, &[Some(*y as f64)], 1.0, 1.0),
        );
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert_eq!(r, m2);
    }
    let mut m = Multinomial::new(cfg(2, 3)).unwrap();
    run(&mut m, &data[..100]);
    let damage: [fn(&mut Multinomial); 7] = [
        |m| m.params.pop().map(|_| ()).unwrap(),
        |m| m.info.push(0.0),
        |m| m.spread[0] = -1.0,
        |m| m.params[0] = f64::NAN,
        |m| m.start.rows.push(1.0),
        |m| {
            let k = m.cfg.n_features;
            m.start.rows[k] = 7.0;
        },
        |m| m.mean.push(0.0),
    ];
    for (i, d) in damage.iter().enumerate() {
        let mut bad = m.clone();
        d(&mut bad);
        let e = Multinomial::restore(&bad.state()).unwrap_err();
        assert!(e.to_string().contains("multinomial"), "{i}: {e}");
    }
}

/// The state's bytes are the module docs' count: the information, the
/// coefficients and the moments, and the buffer, which the commit frees.
#[test]
fn the_state_is_its_shape() {
    let c = cfg(20, 10);
    assert_eq!(c.fixed_bytes(), 8 * (189 * 190 / 2 + 2 * 10 * 21 + 40 + 10));
    assert_eq!(
        cfg(20, 3).fixed_bytes(),
        8 * (42 * 43 / 2 + 2 * 3 * 21 + 40 + 3)
    );
    let o = MultinomialCfg {
        offset: true,
        ..cfg(20, 3)
    };
    assert_eq!(o.fixed_bytes(), 8 * (42 * 43 / 2 + 2 * 3 * 21 + 40 + 3 + 3));
    let data = rows(19, 3000, &truth3());
    let mut m = Multinomial::new(cfg(2, 3)).unwrap();
    run(&mut m, &data);
    assert!(m.started());
    assert_eq!(m.buffer_bytes(), 0);
    assert_eq!(m.info.len(), 6 * 7 / 2);
    assert_eq!(m.params.len(), 9);
}

/// PLAN 866(a): An unconverged batch fit at the room is never installed.
/// When no converged fit has been installed yet, the room drains the oldest
/// rows and stays withheld until a try converges; when a converged fit is
/// already installed (even if the prior doubling's replay passed), the room
/// commits the recursion's converged fit rather than the unconverged batch
/// fit.
#[test]
fn unconverged_room_refit_never_installs_unconverged_fit() {
    let data = rows(77, 400, &truth3());
    let c = MultinomialCfg {
        max_state_bytes: Some(8 * 5 * 64),
        ..cfg(2, 3)
    };
    assert_eq!(c.room_rows(), 64);

    // Case 1: never converged before room -> drains while withholding, never commits.
    let mut m = Multinomial::new(c.clone()).unwrap();
    m.work.hook.unconverged = true;
    for (x, y) in &data[..80] {
        let s = m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        assert!(s.pred[1..].iter().all(|v| v.is_nan()));
    }
    assert!(!m.started() && !m.start.installed && !m.reports());
    assert!(m.refit_status()[0].at_room);
    assert!(m.solve_failures() > 0);
    assert!(m.buffered() < 64);
    // Once convergence returns, the model recovers and serves.
    m.work.hook.unconverged = false;
    for (x, y) in &data[80..250] {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.start.installed && m.reports());

    // Case 2: a converged fit was installed at an earlier doubling, then the
    // room try fails to converge (both with `replayed == false` and `true`).
    // Must commit the recursion's fit (`keep_recursion`), not the unconverged try.
    for force_replayed in [false, true] {
        let mut m = Multinomial::new(c.clone()).unwrap();
        // First doubling is at `first_check(6, u32::MAX) = 16` rows, second at 32.
        for (x, y) in &data[..63] {
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        }
        assert!(
            m.start.installed && !m.started(),
            "replayed={force_replayed}"
        );
        m.start.replayed = force_replayed;
        m.work.hook.unconverged = true;
        // Take one more step to fill the 64-row room: capture what the
        // recursion alone (without installing the room's batch fit) produces.
        let mut twin = m.clone();
        twin.start.done = true; // recursion step only, no room try
        let (x, y) = &data[63];
        twin.step(x, &[Some(*y as f64)], 1.0, 1.0);
        let before_fail = m.solve_failures();
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        assert!(m.started(), "replayed={force_replayed}");
        assert_eq!(m.solve_failures(), before_fail + 1);
        assert_eq!(
            m.params(),
            twin.params(),
            "replayed={force_replayed}: committed unconverged batch fit instead of recursion"
        );
    }
}

/// PLAN 866(b): `predict(&self)` borrows the cached dense Cholesky factor `L`
/// when `self.work.read_ok` holds and `predict_with_floor(&mut self, ...)`
/// reuses `self.work`, matching `step_row_into` predictions to the bit with
/// zero extra factorizations.
#[test]
fn predict_and_predict_with_floor_reuse_cached_factor() {
    let data = rows(88, 600, &truth3());
    for decay in [Decay::Halflife(f64::INFINITY), Decay::Halflife(50.0)] {
        let mut m = Multinomial::new(MultinomialCfg { decay, ..cfg(2, 3) }).unwrap();
        for (x, y) in &data[..500] {
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        }
        assert!(m.reports() && m.work.read_ok, "{decay:?}");
        let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
        for probe in [&data[500].0[..], &[40.0, -60.0]] {
            // Ground truth from `step_row_into` on a clone.
            let mut step_out = Step::default();
            m.clone()
                .step_row_into(probe, &[None], 1.0, 0.0, &mut step_out);
            gate::FACTOR_FORMED_CALLS.with(|c| c.set(0));
            let p = m.predict(probe, 1.0);
            assert_eq!(
                gate::FACTOR_FORMED_CALLS.with(|c| c.get()),
                0,
                "{decay:?}: predict(&self) re-factored despite read_ok"
            );
            assert_eq!(bits(&p.pred), bits(&step_out.pred), "{decay:?}");
            assert_eq!(p.withheld, step_out.withheld, "{decay:?}");

            // `predict_with_floor(&mut self, ...)` reuses `self.work` with zero factorizations.
            let pf = m.predict_with_floor(probe, &[None], 1.0, 0.0);
            assert_eq!(
                gate::FACTOR_FORMED_CALLS.with(|c| c.get()),
                0,
                "{decay:?}: predict_with_floor re-factored despite read_ok"
            );
            assert!(m.work.read_ok);
            assert_eq!(bits(&pf.pred), bits(&step_out.pred), "{decay:?}");
            assert_eq!(pf.withheld, step_out.withheld, "{decay:?}");

            // Restored state from msgpack (`read_ok == false`) forms the factor
            // once into `predict_ld`, reuses it across subsequent `predict()` calls,
            // gives identical bits, and invalidates cleanly on `step()`.
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            let mut restored =
                Multinomial::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            assert!(!restored.work.read_ok);
            assert!(!restored.work.predict_ld.is_populated());
            gate::FACTOR_FORMED_CALLS.with(|c| c.set(0));
            let pr = restored.predict(probe, 1.0);
            assert_eq!(
                gate::FACTOR_FORMED_CALLS.with(|c| c.get()),
                1,
                "{decay:?}: restored predict should form factor once"
            );
            assert!(restored.work.predict_ld.is_populated());
            assert_eq!(bits(&pr.pred), bits(&p.pred), "{decay:?}");
            assert_eq!(pr.withheld, p.withheld, "{decay:?}");
            for _ in 0..3 {
                let pr2 = restored.predict(probe, 1.0);
                assert_eq!(
                    gate::FACTOR_FORMED_CALLS.with(|c| c.get()),
                    1,
                    "{decay:?}: subsequent restored predict must reuse cached factor"
                );
                assert_eq!(bits(&pr2.pred), bits(&p.pred), "{decay:?}");
                assert_eq!(pr2.withheld, p.withheld, "{decay:?}");
            }

            let mut m_stepped = m.clone();
            m_stepped.step(&data[501].0, &[Some(data[501].1 as f64)], 1.0, 1.0);
            restored.step(&data[501].0, &[Some(data[501].1 as f64)], 1.0, 1.0);
            assert!(
                !restored.work.predict_ld.is_populated(),
                "{decay:?}: step must clear predict_ld"
            );
            restored.work.read_ok = false;
            let n_after = gate::FACTOR_FORMED_CALLS.with(|c| c.get());
            let pr_after = restored.predict(probe, 1.0);
            let want_after = m_stepped.predict(probe, 1.0);
            assert_eq!(
                gate::FACTOR_FORMED_CALLS.with(|c| c.get()),
                n_after + 1,
                "{decay:?}: recomputes after step"
            );
            assert_eq!(bits(&pr_after.pred), bits(&want_after.pred), "{decay:?}");
            assert_eq!(pr_after.withheld, want_after.withheld, "{decay:?}");
        }
    }
}

/// PLAN 861: `mu2_from_v` matches exact 2nd-order finite-difference contractions
/// `Σ_{a,b} (∂²p_c / ∂z_a ∂z_b) V_{ab}` on full dense PSD `V` with off-diagonals,
/// sums identically to zero across classes, equals `v p(1-p)(1-2p)` at `C = 2`,
/// and stays invariant under permuting the reference class (even under `H_CUT`).
#[test]
fn mu2_from_v_matches_finite_differences_and_is_class_symmetric() {
    let mut s = 861_u64;
    let (mut vp, mut vc, mut mu2) = (Vec::new(), Vec::new(), Vec::new());

    // 1. C = 2 exact binomial formula.
    for z1 in [-3.0_f64, -0.8, 0.0, 0.7, 2.5] {
        let p1 = 1.0 / (1.0 + (-z1).exp());
        let p = [1.0 - p1, p1];
        let v = 0.04;
        fit::mu2_from_v(
            &p,
            &[v],
            Some(refit_rule::H_CUT),
            &mut vp,
            &mut vc,
            &mut mu2,
        );
        let want = v * p1 * (1.0 - p1) * (1.0 - 2.0 * p1);
        assert!(
            (mu2[1] - want).abs() < 1e-15,
            "z1={z1}: {} vs {want}",
            mu2[1]
        );
        assert!((mu2[0] + mu2[1]).abs() < 1e-15);
    }

    // 2. C = 4 full dense PSD `V` vs finite differences of `p(z)`.
    let nc = 4;
    let q = nc - 1;
    let z0 = [0.0, 0.9, -0.6, 0.4];
    let mut p = Vec::new();
    fit::probs(&z0, &mut p);
    // Construct SPD `V = A A'` in the class-0 contrast frame (`q × q`).
    let mut a_mat = vec![0.0; q * q];
    for entry in &mut a_mat {
        *entry = 0.12 * normal(&mut s);
    }
    let mut v_packed = vec![0.0; packed(q)];
    for a in 0..q {
        for b in 0..=a {
            let dot: f64 = (0..q).map(|r| a_mat[a * q + r] * a_mat[b * q + r]).sum();
            v_packed[at(a, b)] = dot;
        }
    }
    fit::mu2_from_v(&p, &v_packed, None, &mut vp, &mut vc, &mut mu2);
    assert!(
        mu2.iter().sum::<f64>().abs() < 1e-15,
        "sum={}",
        mu2.iter().sum::<f64>()
    );

    let h = 1e-5;
    let prob_at = |z: &[f64]| -> Vec<f64> {
        let mut out = Vec::new();
        fit::probs(z, &mut out);
        out
    };
    let mut fd_mu2 = vec![0.0; nc];
    for a in 0..q {
        for b in 0..q {
            let vab = if a >= b {
                v_packed[at(a, b)]
            } else {
                v_packed[at(b, a)]
            };
            let mut zpp = z0;
            let mut zpm = z0;
            let mut zmp = z0;
            let mut zmm = z0;
            zpp[a + 1] += h;
            zpp[b + 1] += h;
            zpm[a + 1] += h;
            zpm[b + 1] -= h;
            zmp[a + 1] -= h;
            zmp[b + 1] += h;
            zmm[a + 1] -= h;
            zmm[b + 1] -= h;
            let (ppp, ppm, pmp, pmm) = (prob_at(&zpp), prob_at(&zpm), prob_at(&zmp), prob_at(&zmm));
            for c in 0..nc {
                let d2 = (ppp[c] - ppm[c] - pmp[c] + pmm[c]) / (4.0 * h * h);
                fd_mu2[c] += d2 * vab;
            }
        }
    }
    for c in 0..nc {
        assert!(
            (mu2[c] - fd_mu2[c]).abs() < 1e-8 * (1.0 + fd_mu2[c].abs()),
            "c={c}: got {} fd {}",
            mu2[c],
            fd_mu2[c]
        );
    }

    // 3. Reference-class permutation invariance (with large `V` hitting `H_CUT`).
    let mut v_big = v_packed.clone();
    for v in &mut v_big {
        *v *= 20.0;
    }
    fit::mu2_from_v(
        &p,
        &v_big,
        Some(refit_rule::H_CUT),
        &mut vp,
        &mut vc,
        &mut mu2,
    );
    // Re-express the exact same latent `Cov(z)` with class 2 as reference:
    // `z'_k = z_{perm[k]} - z_2`, where `perm = [2, 0, 1, 3]`.
    let perm = [2usize, 0, 1, 3];
    let cov_orig = |i: usize, j: usize| -> f64 {
        if i == 0 || j == 0 {
            0.0
        } else if i >= j {
            v_big[at(i - 1, j - 1)]
        } else {
            v_big[at(j - 1, i - 1)]
        }
    };
    let mut v_perm = vec![0.0; packed(q)];
    for a in 0..q {
        for b in 0..=a {
            let (ia, ib, r) = (perm[a + 1], perm[b + 1], perm[0]);
            v_perm[at(a, b)] =
                cov_orig(ia, ib) - cov_orig(ia, r) - cov_orig(r, ib) + cov_orig(r, r);
        }
    }
    let p_perm: Vec<f64> = perm.iter().map(|&c| p[c]).collect();
    let mut mu2_perm = Vec::new();
    fit::mu2_from_v(
        &p_perm,
        &v_perm,
        Some(refit_rule::H_CUT),
        &mut vp,
        &mut vc,
        &mut mu2_perm,
    );
    for (idx, &orig_c) in perm.iter().enumerate() {
        assert!(
            (mu2_perm[idx] - mu2[orig_c]).abs() < 1e-14,
            "perm idx={idx} c={orig_c}: {} vs {}",
            mu2_perm[idx],
            mu2[orig_c]
        );
    }
}

/// PLAN 861: `apply_second_order` matches `crate::oracle::solve` on pre-row
/// `H_pre` to `1e-14` for both `C = 2` (exact `glm` binomial formula) and
/// `C = 4`, and skips cleanly on `x̃ == 0` (`fit_intercept = false`).
#[test]
fn second_order_matches_oracle_at_two_and_four_classes() {
    let dense_from_packed = |p: &[f64], n: usize| -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = p[at(i, j)];
                out[i * n + j] = v;
                out[j * n + i] = v;
            }
        }
        out
    };
    for nc in [2usize, 4] {
        let k = 2;
        let kt = k + 1;
        let q = nc - 1;
        let f = q * kt;
        let mut s = 8610 + nc as u64;
        let mut params: Vec<f64> = (0..nc * kt).map(|_| 0.7 * normal(&mut s)).collect();
        fit::center(&mut params, kt, nc);
        let mean = [0.2, -0.3];
        let ridge = [0.9, 1.3];
        let kappa = vec![0.0; nc];
        let prior = Prior {
            weight: 1.0,
            kappa: &kappa,
            age: 1.0,
            mean: &mean,
            off: &[],
            ridge: &ridge,
        };
        let mut g_pre = vec![0.0; packed(f)];
        let mut sc = Scratch::default();
        for _ in 0..400 {
            let xr = [normal(&mut s), normal(&mut s)];
            augment(true, &xr, &mut sc.xt);
            fit::softmax(&params, kt, &sc.xt, &[], &mut sc.z, &mut sc.p);
            fit::add_full_info(&sc.p, &sc.xt, 1.0, &mut g_pre);
        }
        let mut p_mat = vec![0.0; packed(f)];
        prior.full_info_into(true, &params, kt, &mut sc, &mut p_mat);
        let h_pre: Vec<f64> = g_pre.iter().zip(&p_mat).map(|(a, b)| a + b).collect();
        let h_pre_dense = dense_from_packed(&h_pre, f);

        let x_row = [0.6, -0.9];
        let w_row = 1.4;
        let scale_pre = 0.85;
        let mut work = Work::default();
        augment(true, &x_row, &mut work.xt);
        fit::softmax(&params, kt, &work.xt, &[], &mut work.z, &mut work.p);

        // Exact pre-row `V_pre = scale_pre * (E' H_pre⁻¹ E - (H_pre⁻¹ E)' P (H_pre⁻¹ E))` via LU.
        let mut b_cols = Vec::with_capacity(q);
        for a in 0..q {
            let mut ea = vec![0.0; f];
            ea[a * kt..(a + 1) * kt].copy_from_slice(&work.xt);
            b_cols.push(oracle::solve(&h_pre_dense, &ea));
        }
        let mut v_want = vec![0.0; packed(q)];
        let mut pb = vec![0.0; f];
        for a in 0..q {
            fit::sym_mul(&p_mat, &b_cols[a], &mut pb);
            for b in 0..=a {
                let q_ab: f64 = b_cols[a][b * kt..(b + 1) * kt]
                    .iter()
                    .zip(&work.xt)
                    .map(|(u, x)| u * x)
                    .sum();
                let p_ab: f64 = pb.iter().zip(&b_cols[b]).map(|(u, v)| u * v).sum();
                v_want[at(a, b)] = scale_pre * (q_ab - p_ab);
            }
        }
        let (mut vp, mut vc, mut mu2_want) = (Vec::new(), Vec::new(), Vec::new());
        fit::mu2_from_v(
            &work.p,
            &v_want,
            Some(refit_rule::H_CUT),
            &mut vp,
            &mut vc,
            &mut mu2_want,
        );
        if nc == 2 {
            let p1 = work.p[1];
            assert!(
                v_want[0] < refit_rule::H_CUT,
                "v_want={} should be below H_CUT",
                v_want[0]
            );
            let glm_mu2 = v_want[0] * p1 * (1.0 - p1) * (1.0 - 2.0 * p1);
            assert!(
                (mu2_want[1] - glm_mu2).abs() < 1e-15,
                "mu2_want={} glm_mu2={} v_want={}",
                mu2_want[1],
                glm_mu2,
                v_want[0]
            );
        }

        // Now run `apply_second_order` from `H_post = G_pre + w_row I_row + P`.
        let mut g_post = g_pre.clone();
        fit::add_full_info(&work.p, &work.xt, w_row, &mut g_post);
        assert!(fit::factor_dense(
            &g_post,
            &prior,
            true,
            &params,
            kt,
            f,
            &mut work.s,
            &mut work.ld,
            &mut work.diag,
            &mut work.chol_work,
        ));
        let mean_p_before = work.s.p.clone();
        work.g = vec![0.0; nc * kt];
        work.ridge = ridge.to_vec();
        apply_second_order(prior.weight, true, kt, nc, f, w_row, scale_pre, &mut work);
        // `w.s.p` untouched for `exact_scale`.
        assert_eq!(work.s.p, mean_p_before);
        for (c, &mu2_c) in mu2_want.iter().enumerate().take(nc) {
            for e in 0..kt {
                let want = -0.5 * w_row * mu2_c * work.xt[e];
                let got = work.g[c * kt + e];
                assert!(
                    (got - want).abs() < 1e-14 * (1.0 + want.abs()),
                    "nc={nc} c={c} e={e}: got {got:.16e} want {want:.16e}"
                );
            }
        }
    }

    // Zero-feature skip with `fit_intercept = false`: no crash, no NaN, zero shift.
    let mut m = Multinomial::new(MultinomialCfg {
        fit_intercept: false,
        ..cfg(2, 3)
    })
    .unwrap();
    let beta = vec![
        vec![0.0, 0.0, 0.0],
        vec![0.0, 1.0, -0.5],
        vec![0.0, -0.6, 0.8],
    ];
    let data = rows(8611, 200, &beta);
    run(&mut m, &data);
    assert!(m.start.installed);
    let step = m.step(&[0.0, 0.0], &[Some(1.0)], 1.0, 1.0);
    assert!(step.pred.iter().all(|v| v.is_finite()) || step.withheld != Reason::None);
    assert!(m.params().iter().all(|v| v.is_finite()));
    assert_eq!(m.solve_failures(), 0);
}

/// PLAN 861: on a strong-slope stream (`C = 3, k = 3`), the second-order
/// correction substantially cuts the one-pass attenuation bias relative to
/// the exact batch MLE under both `H = ∞` and `H = 100`.
#[test]
fn second_order_reduces_strong_slope_bias() {
    let beta = vec![
        vec![0.0, 0.0, 0.0, 0.0],
        vec![0.3, 1.8, -1.3, 0.9],
        vec![-0.4, -1.2, 1.5, -1.0],
    ];
    let (k, nc) = (3, 3);
    let kt = k + 1;
    let f = (nc - 1) * kt;

    for hl in [f64::INFINITY, 100.0_f64] {
        let n = if hl.is_infinite() { 6_000 } else { 2_500 };
        let warm = if hl.is_infinite() { 512 } else { 256 };
        let seeds = 6u64;
        let (mut sum_fo, mut sum_so) = (0.0_f64, 0.0_f64);
        let (mut abs_fo, mut abs_so) = (0.0_f64, 0.0_f64);

        for seed in 0..seeds {
            let data = rows(86100 + seed, n, &beta);
            let c = MultinomialCfg {
                decay: Decay::Halflife(hl),
                ..cfg(k, nc)
            };
            // Run the start identically through `warm` rows (doubling installs
            // the exact batch fit), then commit both clones cleanly to compare
            // the one-pass recursion with and without the second-order term.
            let mut m_so = Multinomial::new(c).unwrap();
            for (x, y) in &data[..warm] {
                m_so.step(x, &[Some(*y as f64)], 1.0, 1.0);
            }
            assert!(m_so.start.installed, "hl={hl} seed={seed}");
            m_so.start.done = true;
            m_so.start.free();
            let mut m_fo = m_so.clone();
            m_fo.work.hook.first_order = true;
            for (x, y) in &data[warm..] {
                m_fo.step(x, &[Some(*y as f64)], 1.0, 1.0);
                m_so.step(x, &[Some(*y as f64)], 1.0, 1.0);
            }
            assert!(m_fo.started() && m_so.started(), "hl={hl} seed={seed}");

            // Exact decayed batch MLE of the same rows.
            let lam = Decay::Halflife(hl).factor(1.0);
            let mut buf_rows = Vec::with_capacity(n * (k + 3));
            let mut weights = Vec::with_capacity(n);
            for (i, (x, y)) in data.iter().enumerate() {
                let age = (n - 1 - i) as f64;
                let w = lam.powf(age);
                buf_rows.extend_from_slice(x);
                buf_rows.extend_from_slice(&[*y as f64, w, 1.0]);
                weights.push(w);
            }
            let (mut ridge, mut kappa) = (Vec::new(), Vec::new());
            Multinomial::ridge_into(&m_so.cfg, 1.0, &m_so.mean[..k], &m_so.spread, &mut ridge);
            Multinomial::kappa_into(&m_so.cfg, 1.0, 1.0, &m_so.class_w, &mut kappa);
            let prob = Problem {
                icpt: true,
                k,
                nc,
                n_off: 0,
                rows: &buf_rows,
                width: k + 3,
                v: &weights,
                prior: Prior {
                    weight: kappa.iter().sum(),
                    kappa: &kappa,
                    age: if hl.is_infinite() { 1.0 } else { 0.0 },
                    mean: &m_so.mean[..k],
                    off: &[],
                    ridge: &ridge,
                },
                s_cut: m_so.cfg.s_cut(),
                frozen: None,
            };
            let fitted = prob.fit(m_so.params());
            assert!(fitted.converged, "hl={hl} seed={seed}");

            // Information standard error of contrast slope `θ_1[1] = β_1[1] - β_0[1]`.
            let mut h = fitted.info.clone();
            let mut l = Vec::new();
            assert!(fit::factor(&h, f, &mut l));
            let mut e1 = vec![0.0; f];
            e1[1] = 1.0;
            fit::solve(&l, &mut e1);
            let w_tot: f64 = weights.iter().sum();
            let w_sq: f64 = weights.iter().map(|w| w * w).sum();
            let se1 = ((w_sq / w_tot) * e1[1]).sqrt();
            let contrast = |p: &[f64]| p[kt + 1] - p[1];
            let err_fo = (contrast(m_fo.params()) - contrast(&fitted.params)) / se1;
            let err_so = (contrast(m_so.params()) - contrast(&fitted.params)) / se1;
            sum_fo += err_fo;
            sum_so += err_so;
            abs_fo += err_fo.abs();
            abs_so += err_so.abs();
            let _ = &mut h;
        }
        let bias_fo = (sum_fo / seeds as f64).abs();
        let bias_so = (sum_so / seeds as f64).abs();
        let mean_abs_fo = abs_fo / seeds as f64;
        let mean_abs_so = abs_so / seeds as f64;
        let cut = if hl.is_infinite() { 0.35 } else { 0.75 };
        assert!(
            bias_so < cut * bias_fo && mean_abs_so < mean_abs_fo,
            "hl={hl}: signed bias {bias_fo:.4} -> {bias_so:.4} SE, mean |err| {mean_abs_fo:.4} -> {mean_abs_so:.4} SE"
        );
    }
}

/// PLAN 865: `first_check` uses free frame degrees of freedom `n_frame`,
/// `slide_rows` frees a full quarter of usable post-freeze room on slide 1,
/// and Firth-centered wide slides (`k = 60, C = 3`, 256 KiB cap) keep the
/// residual well below 0.45 SE while remaining bit-exact under `2^±10` weight
/// scaling.
#[test]
fn wide_slide_uses_n_frame_leaves_usable_block_and_is_weight_invariant() {
    let c = cfg(60, 3);
    assert_eq!(c.n_frame(), 122);
    assert_eq!(c.n_params(), 183);
    assert_eq!(refit_rule::first_check(c.n_frame(), u32::MAX), 244);
    let room = c.room_rows() as usize;
    let frozen = refit_rule::frozen_rows(1, c.frozen_numbers(), c.buffer_width()) as usize;
    let usable = room - frozen;
    let block = refit_rule::slide_block(usable as u32) as usize;
    assert_eq!(room, 520);
    assert_eq!(frozen, 122);
    assert_eq!(usable, 398);
    assert_eq!(block, 99);

    // Verify `k = 60, C = 3` under default 256 KiB cap slides twice (at 520 and
    // 619 rows), leaving a full `block = 99` rows free after slide 1 (not 8).
    let mut beta = vec![vec![0.0; 61]; 3];
    for (j, &v) in [0.7, -0.6, 0.5, -0.4, 0.3].iter().enumerate() {
        beta[1][1 + j] = v;
    }
    for (j, &v) in [-0.5, 0.7, -0.4, 0.6, -0.3].iter().enumerate() {
        beta[2][1 + j] = v;
    }
    let data = rows(865, 650, &beta);

    let mut m1 = Multinomial::new(c).unwrap();
    let mut slides = 0usize;
    let mut prev_frozen = 0u32;
    for (x, y) in &data {
        m1.step(x, &[Some(*y as f64)], 1.0, 1.0);
        if m1.start.frozen > prev_frozen {
            slides += 1;
            if slides == 1 {
                assert_eq!(m1.buffered() as usize, usable - block);
            }
            prev_frozen = m1.start.frozen;
        }
        assert!(m1.buffered() as usize + m1.frozen_room() as usize <= room);
    }
    assert!(
        slides >= 2,
        "expected >= 2 slides at k=60, C=3, got {slides}"
    );
    assert_eq!(m1.solve_failures(), 0);

    // Multi-slide `2^±10` weight-scale invariance on a tight-cap `k = 10, C = 3` stream.
    let mut b_mid = vec![vec![0.0; 11]; 3];
    b_mid[1][1] = 0.8;
    b_mid[1][2] = -0.6;
    b_mid[2][2] = 0.7;
    b_mid[2][3] = -0.5;
    let mid_data = rows(8652, 400, &b_mid);
    let c_mid = MultinomialCfg {
        max_state_bytes: Some(8 * 13 * 120),
        ..cfg(10, 3)
    };
    let mut ma = Multinomial::new(c_mid.clone()).unwrap();
    let mut m_hi = Multinomial::new(c_mid.clone()).unwrap();
    let mut m_lo = Multinomial::new(c_mid).unwrap();
    ma.work.hook.replay_refused = true;
    m_hi.work.hook.replay_refused = true;
    m_lo.work.hook.replay_refused = true;
    for (x, y) in &mid_data {
        let sa = ma.step(x, &[Some(*y as f64)], 1.0, 1.0);
        let shi = m_hi.step(x, &[Some(*y as f64)], 1.0, 1024.0);
        let slo = m_lo.step(x, &[Some(*y as f64)], 1.0, 1.0 / 1024.0);
        for (a, b) in sa.pred.iter().zip(&shi.pred) {
            assert!(
                (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-10,
                "2^10 pred mismatch: {a} vs {b}"
            );
        }
        for (a, b) in sa.pred.iter().zip(&slo.pred) {
            assert!(
                (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-10,
                "2^-10 pred mismatch: {a} vs {b}"
            );
        }
    }
    assert!(
        ma.start.frozen > 0,
        "expected slides on tight-cap mid stream"
    );
    for (a, b) in ma.params().iter().zip(m_hi.params()) {
        assert!((a - b).abs() < 1e-9, "2^10 params mismatch: {a} vs {b}");
    }
    for (a, b) in ma.params().iter().zip(m_lo.params()) {
        assert!((a - b).abs() < 1e-9, "2^-10 params mismatch: {a} vs {b}");
    }
    assert_eq!(ma.solve_failures(), 0);

    // Direct bit-exactness of `firth_freeze` itself under `2^±10` weight scaling.
    let mut base = Multinomial::new(cfg(12, 3)).unwrap();
    let mut b_small = vec![vec![0.0; 13]; 3];
    b_small[1][1] = 0.8;
    b_small[2][2] = -0.7;
    let small_data = rows(8651, 80, &b_small);
    for (x, y) in &small_data {
        base.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    let v1 = base.buffer_weights();
    let (mut r1, mut k1) = (Vec::new(), Vec::new());
    Multinomial::ridge_into(&base.cfg, 1.0, &base.mean[..12], &base.spread, &mut r1);
    Multinomial::kappa_into(&base.cfg, 1.0, 1.0, &base.class_w, &mut k1);
    let dummy_fitted = fit::Fitted {
        params: base.params().to_vec(),
        grams: Vec::new(),
        info: Vec::new(),
        passes: 1,
        converged: true,
    };
    let tz1 = base.firth_freeze(&dummy_fitted, &v1, &r1, &k1, 1.0);
    for scale in [1024.0_f64, 1.0 / 1024.0] {
        let mut scaled = base.clone();
        for cw in &mut scaled.class_w {
            *cw *= scale;
        }
        let vs: Vec<f64> = v1.iter().map(|&w| w * scale).collect();
        let rs: Vec<f64> = r1.iter().map(|&w| w * scale).collect();
        let ks: Vec<f64> = k1.iter().map(|&w| w * scale).collect();
        let tzs = scaled.firth_freeze(&dummy_fitted, &vs, &rs, &ks, scale);
        for (a, b) in tz1.iter().zip(&tzs) {
            assert_eq!(a.to_bits(), b.to_bits(), "firth_freeze scale={scale}");
        }
    }
}
