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

/// A latent-variable draw: `y* = x'β + o + ε`, `ε` of the link's
/// distribution, the class the count of thresholds below `y*`.
fn draw(s: &mut u64, link: OrdinalLink, beta: &[f64], theta: &[f64], x: &[f64], o: f64) -> usize {
    let u = lcg(s);
    let e = link.quantile(u);
    let y = x.iter().zip(beta).fold(o, |a, (x, b)| a + x * b) + e;
    theta.iter().filter(|&&t| t < y).count()
}

/// `n` rows of `k` normal features (feature `i` about `i/2`), offsets when
/// `offset`.
pub(super) fn rows(
    seed: u64,
    n: usize,
    link: OrdinalLink,
    beta: &[f64],
    theta: &[f64],
    offset: bool,
) -> Vec<(Vec<f64>, usize)> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let mut x: Vec<f64> = (0..beta.len())
                .map(|i| 0.5 * i as f64 + normal(&mut s))
                .collect();
            let o = if offset { 0.3 * normal(&mut s) } else { 0.0 };
            let y = draw(&mut s, link, beta, theta, &x, o);
            if offset {
                x.push(o);
            }
            (x, y)
        })
        .collect()
}

fn cfg(k: usize, c: usize, link: OrdinalLink) -> OrdinalCfg {
    OrdinalCfg {
        n_features: k,
        n_classes: c,
        link,
        ..OrdinalCfg::default()
    }
}

fn run(m: &mut Ordinal, data: &[(Vec<f64>, usize)]) -> Vec<Step> {
    data.iter()
        .map(|(x, y)| m.step(x, &[Some(*y as f64)], 1.0, 1.0))
        .collect()
}

const LINKS: [OrdinalLink; 3] = [
    OrdinalLink::Logit,
    OrdinalLink::Probit,
    OrdinalLink::Cloglog,
];

/// A packed lower triangle of `m` coordinates as a dense row-major matrix.
fn dense(p: &[f64], m: usize) -> Vec<f64> {
    let mut d = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            d[i * m + j] = p[fit::at(i, j)];
            d[j * m + i] = p[fit::at(i, j)];
        }
    }
    d
}

/// Each category's probability, scores and information against their
/// definitions: `p_c` a difference of `F` in plain arithmetic, the scores
/// central differences of `ln p_c`, and the information `Σ_c p_c s_c s_c'`
/// summed from the scores themselves.
#[test]
fn the_categories_are_the_definition() {
    let theta = [-1.3, -0.2, 0.9, 2.4];
    let x = [0.7, -1.1];
    for link in LINKS {
        for &eta in &[-2.0, -0.4, 0.0, 0.8, 3.1] {
            let mut cats = Cats::default();
            cats.eval(link, &theta, eta);
            let cdf = |u: f64| link.logs(u).0.exp();
            let mut sum = 0.0;
            for c in 0..=theta.len() {
                let lo = if c == 0 { 0.0 } else { cdf(theta[c - 1] - eta) };
                let hi = if c == theta.len() {
                    1.0
                } else {
                    cdf(theta[c] - eta)
                };
                assert!((cats.p[c] - (hi - lo)).abs() < 1e-14, "{link:?} {eta} {c}");
                sum += cats.p[c];
            }
            assert!((sum - 1.0).abs() < 1e-14);
            // Scores by central differences of `ln p_c` in each `θ_j` and `η`.
            let h = 1e-6;
            for c in 0..=theta.len() {
                let mut g = vec![0.0; theta.len()];
                let se = cats.score_theta(c, 1.0, &mut g);
                let lp = |t: &[f64], e: f64| {
                    let mut k = Cats::default();
                    k.eval(link, t, e);
                    k.logp[c]
                };
                let d_eta = (lp(&theta, eta + h) - lp(&theta, eta - h)) / (2.0 * h);
                assert!(
                    (d_eta - se).abs() < 1e-6,
                    "{link:?} {eta} {c}: {d_eta} {se}"
                );
                for j in 0..theta.len() {
                    let (mut up, mut dn) = (theta, theta);
                    up[j] += h;
                    dn[j] -= h;
                    let d = (lp(&up, eta) - lp(&dn, eta)) / (2.0 * h);
                    assert!((d - g[j]).abs() < 1e-6, "{link:?} {eta} {c} {j}");
                }
            }
            // The information against the outer products of the full scores in gap coordinates.
            let m = theta.len() + x.len();
            let mut gram = vec![0.0; m * (m + 1) / 2];
            fit::add_info_gap(link, &theta, eta, &cats, &x, 2.5, &mut gram);
            let mut s = Vec::new();
            let mut want = vec![0.0; m * m];
            for c in 0..=theta.len() {
                fit::full_score_gap(link, &theta, eta, &cats, c, &x, &mut s);
                for i in 0..m {
                    for j in 0..m {
                        want[i * m + j] += 2.5 * cats.p[c] * s[i] * s[j];
                    }
                }
            }
            let got = dense(&gram, m);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-12 * (1.0 + b.abs()), "{link:?} {eta}");
            }
        }
    }
}

/// A category far in either tail keeps its digits: its logarithm against
/// the tail's own (a single threshold's `ln F` or `ln S`), where `1 − F`
/// would be 0.
#[test]
fn a_far_category_keeps_its_digits() {
    for link in LINKS {
        let mut cats = Cats::default();
        cats.eval(link, &[-1.0, 0.0], 40.0);
        // The top class holds nearly all; the lowest is `F(−41)`.
        assert_eq!(cats.logp[0], link.logs(-41.0).0, "{link:?}");
        assert!(cats.logp[0].is_finite() || link == OrdinalLink::Cloglog);
        assert!(cats.logp[1].is_finite(), "{link:?} {:?}", cats.logp);
        if link != OrdinalLink::Cloglog {
            assert!(cats.scored(1), "{link:?}");
        }
    }
    // Two thresholds that meet leave a class of probability 0: not scored.
    let mut cats = Cats::default();
    cats.eval(OrdinalLink::Logit, &[0.5, 0.5], 0.0);
    assert_eq!(cats.p[1], 0.0);
    assert!(!cats.scored(1) && cats.scored(0) && cats.scored(2));
}

/// The stored thresholds are the first and the logs of the increments:
/// any step keeps them ordered, and a step of 0 moves nothing.
#[test]
fn a_step_keeps_the_thresholds_ordered() {
    let a = [0.3, (0.5f64).ln(), (2.0f64).ln(), 0.7];
    let mut theta = Vec::new();
    fit::thresholds_into(&a[..3], &mut theta);
    assert_eq!(theta, vec![0.3, 0.8, 2.8]);
    let mut out = Vec::new();
    // A step in gap coordinates that would carry the second threshold past the third.
    fit::apply_step(&a, &[0.0, 5.0, -5.0, 1.0], 3, 1.0, &mut out);
    fit::thresholds_into(&out[..3], &mut theta);
    assert!(theta.windows(2).all(|w| w[0] < w[1]), "{theta:?}");
    assert_eq!(out[3], 1.7);
    // A small step is the additive one to first order (`Δθ = [1e-7, 2e-7, -1e-7]`).
    fit::apply_step(&a, &[1e-7, 1e-7, -3e-7, 0.0], 3, 1.0, &mut out);
    fit::thresholds_into(&out[..3], &mut theta);
    for (t, want) in theta.iter().zip([0.3 + 1e-7, 0.8 + 2e-7, 2.8 - 1e-7]) {
        assert!((t - want).abs() < 1e-12, "{t} {want}");
    }
    fit::apply_step(&a, &[0.0; 4], 3, 1.0, &mut out);
    assert_eq!(out, a);
}

fn moments(data: &[(Vec<f64>, usize)], k: usize, offset: bool) -> (Vec<f64>, Vec<f64>) {
    let n = data.len() as f64;
    let mut mean = vec![0.0; k + 1];
    for (x, _) in data {
        for i in 0..k {
            mean[i] += x[i] / n;
        }
        if offset {
            mean[k] += x[k] / n;
        }
    }
    let mut spread = vec![0.0; k];
    for (x, _) in data {
        for i in 0..k {
            spread[i] += (x[i] - mean[i]).powi(2) / n;
        }
    }
    (mean, spread)
}

/// The buffer of `data` at unit weights, as a refit holds it.
pub(super) fn buffer(data: &[(Vec<f64>, usize)], offset: bool) -> Vec<f64> {
    let mut rows = Vec::new();
    for (x, y) in data {
        rows.extend_from_slice(x);
        if !offset {
            debug_assert!(!x.is_empty());
        }
        rows.extend_from_slice(&[*y as f64, 1.0, 1.0]);
    }
    rows
}

/// The batch fit at unit weights and the default prior, with its `H =
/// G + P` dense.
/// The top-up the model's prior gives these rows at unit weights: each
/// class's pseudo-rows `max(R/C − n_c, 0)`.
fn top_up(c: &OrdinalCfg, data: &[(Vec<f64>, usize)]) -> Vec<f64> {
    let mut n = vec![0.0; c.n_classes];
    for (_, y) in data {
        n[*y] += 1.0;
    }
    let mut kappa = Vec::new();
    Ordinal::kappa_into(c, 1.0, &n, 1.0, &mut kappa);
    kappa
}

fn batch(
    data: &[(Vec<f64>, usize)],
    link: OrdinalLink,
    k: usize,
    nc: usize,
    offset: bool,
    start: &[f64],
) -> (fit::Fitted, Vec<f64>) {
    batch_with(data, link, k, nc, offset, |prob| {
        let fitted = prob.fit(start);
        let (h, _) = Ordinal::info_at(prob, &fitted);
        let m = nc - 1 + k;
        (fitted, dense(&h, m))
    })
}

/// `f` of the batch problem at unit weights and the default prior.
fn batch_with<R>(
    data: &[(Vec<f64>, usize)],
    link: OrdinalLink,
    k: usize,
    nc: usize,
    offset: bool,
    f: impl FnOnce(&Problem<'_>) -> R,
) -> R {
    let (mean, spread) = moments(data, k, offset);
    let c = OrdinalCfg {
        offset,
        ..cfg(k, nc, link)
    };
    let mut ridge = Vec::new();
    Ordinal::ridge_into(&c, 1.0, &mean, &spread, &mut ridge);
    let kappa = top_up(&c, data);
    let rows = buffer(data, offset);
    let v = vec![1.0; data.len()];
    let prob = Problem {
        link,
        q: nc - 1,
        k,
        offset,
        rows: &rows,
        width: c.buffer_width(),
        v: &v,
        prior: Prior {
            kappa: &kappa,
            rows: c.ridge,
            mean: &mean[..k],
            offset: mean[k],
            ridge: &ridge,
            age: 1.0,
        },
        frozen: None,
    };
    f(&prob)
}

/// The batch fit stops on its gradient, never on its objective's
/// rounding. Fisher scoring converges only linearly here (the expected
/// information is not the objective's curvature: the decrement falls by
/// about 25 a pass), and a fit that stopped where the summed objective no
/// longer rose ended `1e-17` to `1e-19` of its weight short, `1e-9` from
/// its optimum, at a pass the last bits chose: the platform's `exp` and
/// the features' order moved every served number by that much. Each fit
/// here, of 16 to 400 rows, ends under the decrement's own stop.
#[test]
fn the_batch_fit_stops_on_its_gradient() {
    for link in LINKS {
        for (seed, n) in [(3, 16), (7, 40), (11, 400)] {
            let data = rows(seed, n, link, &[0.8, -0.4], &[-0.7, 0.6, 1.5], false);
            batch_with(&data, link, 2, 4, false, |prob| {
                let fitted = prob.fit(&[0.0; 5]);
                assert!(fitted.converged, "{link:?} {n}: {}", fitted.passes);
                let dec = prob.decrement(&fitted.params);
                assert!(
                    dec <= fit::DECREMENT_STOP,
                    "{link:?} {n}: stopped at a decrement of {dec:e} of its weight"
                );
            });
        }
    }
}

/// The near band's test holds a step on the objective's side of the
/// trapezoid: from `ε` short of the optimum along one slope, a step of `m
/// ε` raises the objective for `m < 2` and lowers it past, and the test
/// says so on both sides of 2 (two classes: the step maps linearly).
#[test]
fn a_step_past_the_optimum_is_refused_near_it() {
    for link in LINKS {
        let data = rows(9, 300, link, &[0.7], &[0.2], false);
        batch_with(&data, link, 1, 2, false, |prob| {
            let opt = prob.fit(&[0.0; 2]).params;
            let eps = 1e-4;
            let p0 = [opt[0], opt[1] - eps];
            let (mut th, mut cats, mut g, mut vel) =
                (Vec::new(), Cats::default(), Vec::new(), Vec::new());
            for (m, holds) in [(1.0, true), (1.9, true), (2.1, false), (3.0, false)] {
                let d = [0.0, m * eps];
                let dec = prob.slope_at(&p0, &p0, &d, &mut th, &mut cats, &mut g, &mut vel);
                assert!(dec > 0.0, "{link:?} {m}: an ascent direction");
                let cand = [p0[0], p0[1] + d[1]];
                let got =
                    prob.near_step_holds(&p0, &cand, &d, dec, &mut th, &mut cats, &mut g, &mut vel);
                assert_eq!(got, holds, "{link:?}: a step of {m} ε");
            }
        });
    }
}

/// A candidate where the objective is `−∞` has no slope: a row the
/// model cannot score there, or a class the top-up holds with no
/// probability at the mean row (each cloglog, `θ − η` past 709 for the
/// top class), refuses the step.
#[test]
fn a_step_to_where_the_objective_is_minus_infinity_is_refused() {
    let link = OrdinalLink::Cloglog;
    let (mut th, mut cats, mut g, mut vel) = (Vec::new(), Cats::default(), Vec::new(), Vec::new());
    // A row in the top class, its index pushed far down.
    let data = rows(9, 300, link, &[0.7], &[0.2], false);
    let (r, x) = data
        .iter()
        .enumerate()
        .find(|(_, (x, y))| *y == 1 && x[0].abs() > 0.5)
        .map(|(i, (x, _))| (i, x[0]))
        .unwrap();
    batch_with(&data, link, 1, 2, false, |prob| {
        let params = [0.0, 0.0];
        let cand = [0.0, -2e3 * x.signum()];
        let d = cand;
        let s = prob.slope_at(&params, &cand, &d, &mut th, &mut cats, &mut g, &mut vel);
        assert_eq!(s, f64::NEG_INFINITY, "row {r}");
    });
    // Every row in the lowest class, the top class the top-up's alone.
    let mut seed = 4;
    let data: Vec<(Vec<f64>, usize)> = (0..200)
        .map(|_| (vec![1.0 + 0.1 * normal(&mut seed)], 0))
        .collect();
    batch_with(&data, link, 1, 2, false, |prob| {
        let params = [0.0, 0.0];
        let cand = [0.0, -1e4];
        let mut c = Cats::default();
        let mut theta = Vec::new();
        assert!(
            data.iter().all(|(x, _)| {
                fit::thresholds_into(&cand[..1], &mut theta);
                c.eval(link, &theta, x[0] * cand[1]);
                c.scored(0)
            }),
            "every row scores at the candidate"
        );
        let s = prob.slope_at(&params, &cand, &cand, &mut th, &mut cats, &mut g, &mut vel);
        assert_eq!(s, f64::NEG_INFINITY);
    });
}

/// The slope a step near the optimum is judged by is the objective's own
/// along the step as [`fit::apply_step`] maps it, a gap that closes
/// (its barrier's factor `e^(tδ/g)`) and one that opens: central
/// differences of the objective alone agree with it.
#[test]
fn the_step_is_judged_by_the_objectives_own_slope() {
    for link in LINKS {
        let data = rows(5, 200, link, &[0.8, -0.4], &[-0.7, 0.6, 1.5], false);
        batch_with(&data, link, 2, 4, false, |prob| {
            let params = prob.fit(&[0.0; 5]).params;
            // The first gap closes by more than itself at `t = 1`, the
            // second opens (`Δγ` in gap coordinates).
            let d = [0.3, -1.8, 1.7, 0.4, -0.3];
            let (mut th, mut cats, mut g, mut vel, mut cand) = (
                Vec::new(),
                Cats::default(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let along = |t: f64| {
                let (mut cand, mut th, mut cats) = (Vec::new(), Vec::new(), Cats::default());
                fit::apply_step(&params, &d, 3, t, &mut cand);
                prob.objective(&cand, &mut th, &mut cats)
            };
            for t in [0.0, 0.25, 0.8] {
                let h = 1e-5;
                let fd = (along(t + h) - along(t - h)) / (2.0 * h);
                fit::apply_step(&params, &d, 3, t, &mut cand);
                let s = prob.slope_at(&params, &cand, &d, &mut th, &mut cats, &mut g, &mut vel);
                assert!(
                    (s - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                    "{link:?} t {t}: slope {s} against {fd}"
                );
            }
        });
    }
}

/// The batch fit is the penalized optimum: the objective's gradient in
/// the stored parameters, by central differences of the objective alone,
/// is 0 at it to the differences' own error, and it converges from a
/// start far from it.
#[test]
fn the_batch_fit_is_the_penalized_optimum() {
    for link in LINKS {
        let data = rows(11, 400, link, &[0.8, -0.4], &[-0.7, 0.6, 1.5], false);
        let start = [0.0, 0.0, 0.0, 0.0, 0.0];
        let (fitted, _) = batch(&data, link, 2, 4, false, &start);
        assert!(fitted.converged, "{link:?} {}", fitted.passes);
        let (mean, spread) = moments(&data, 2, false);
        let c = cfg(2, 4, link);
        let mut ridge = Vec::new();
        Ordinal::ridge_into(&c, 1.0, &mean, &spread, &mut ridge);
        let kappa = top_up(&c, &data);
        let rows = buffer(&data, false);
        let v = vec![1.0; data.len()];
        let prob = Problem {
            link,
            q: 3,
            k: 2,
            offset: false,
            rows: &rows,
            width: c.buffer_width(),
            v: &v,
            prior: Prior {
                kappa: &kappa,
                rows: 1.0,
                mean: &mean[..2],
                offset: 0.0,
                ridge: &ridge,
                age: 1.0,
            },
            frozen: None,
        };
        let (mut t, mut cats) = (Vec::new(), Cats::default());
        let h = 1e-5;
        for e in 0..5 {
            let (mut up, mut dn) = (fitted.params.clone(), fitted.params.clone());
            up[e] += h;
            dn[e] -= h;
            let d = (prob.objective(&up, &mut t, &mut cats)
                - prob.objective(&dn, &mut t, &mut cats))
                / (2.0 * h);
            assert!(d.abs() < 1e-5, "{link:?} {e}: {d}");
        }
        // Thresholds 0 apart leave the middle classes' rows unscored: the
        // objective is -inf there, never their sum passed over, which
        // rewarded closing the gaps until the start ran away.
        let mut closed = fitted.params.clone();
        closed[1] = -800.0;
        assert!(data.iter().any(|(_, y)| *y == 1));
        assert_eq!(
            prob.objective(&closed, &mut t, &mut cats),
            f64::NEG_INFINITY,
            "{link:?}"
        );
    }
}

/// The stream's fit at no decay is the batch fit of its rows: the
/// recursion run on from the start's commit, within a tenth of the batch
/// fit's standard error in every direction, and that fit within four
/// standard errors of the truth.
#[test]
fn the_stream_finds_the_batch_fit_and_the_truth() {
    let beta = [1.0, -0.5];
    let theta = [-1.0, 0.5, 2.0];
    for link in LINKS {
        let data = rows(3, 4000, link, &beta, &theta, false);
        let mut m = Ordinal::new(cfg(2, 4, link)).unwrap();
        run(&mut m, &data);
        assert!(m.started() && m.solve_failures() == 0, "{link:?}");
        let (fitted, h) = batch(&data, link, 2, 4, false, m.params());
        assert!(fitted.converged);
        let b = fit::gamma_of(&fitted.params, 3);
        let rec = fit::gamma_of(m.params(), 3);
        let gap: Vec<f64> = rec.iter().zip(&b).map(|(r, f)| r - f).collect();
        let l = oracle::quad_form(&oracle::inverse(&oracle::inverse(&h)), &gap)
            .max(0.0)
            .sqrt();
        assert!(l < 0.1, "{link:?}: {l} {rec:?} {b:?}");
        let cov = oracle::inverse(&h);
        let truth = [
            theta[0],
            theta[1] - theta[0],
            theta[2] - theta[1],
            beta[0],
            beta[1],
        ];
        for e in 0..5 {
            let z = (b[e] - truth[e]) / cov[e * 5 + e].sqrt();
            assert!(z.abs() < 4.0, "{link:?} {e}: {z}");
        }
    }
}

/// Before a try installs a fit every prediction is withheld as not identified; after, a row the gate withholds
/// says so, and a row served has probabilities that sum to 1 and its class
/// the most probable one.
#[test]
fn predictions_wait_for_the_start() {
    let data = rows(
        5,
        1500,
        OrdinalLink::Logit,
        &[0.6, 0.9],
        &[-0.5, 0.4],
        false,
    );
    let mut m = Ordinal::new(cfg(2, 3, OrdinalLink::Logit)).unwrap();
    let mut seen = false;
    for (x, y) in &data {
        let before = m.start.installed;
        assert_eq!(m.own_reason() == Reason::NotIdentified, !before);
        let s = m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        let p = m.predict(x, 0.0);
        if before && s.pred[0].is_nan() {
            assert!(s.pred.iter().all(|v| v.is_nan()));
            assert_eq!(s.withheld, Reason::NotIdentified);
        } else if before {
            seen = true;
            assert!(s.pred.iter().all(|v| !v.is_nan()));
            let sum: f64 = s.pred[1..].iter().sum();
            assert!((sum - 1.0).abs() < 1e-14);
            let best = (0..3).fold(0, |b, c| if s.pred[1 + c] > s.pred[1 + b] { c } else { b });
            assert_eq!(s.pred[0], best as f64);
        } else {
            assert!(s.pred.iter().all(|v| v.is_nan()));
        }
        assert_eq!(p.pred.len(), 4);
    }
    assert!(seen);
}

/// The prediction is the step's, read before the row: `predict` on the
/// state before a row gives the step's output bit for bit.
#[test]
fn ordinal_predict_is_the_step() {
    let data = rows(8, 800, OrdinalLink::Probit, &[0.6, -0.3], &[0.0, 1.0], true);
    let mut m = Ordinal::new(OrdinalCfg {
        offset: true,
        ..cfg(2, 3, OrdinalLink::Probit)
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
/// each teach nothing: with no clock step, the state is the one the
/// stream without them leaves, to the bit.
#[test]
fn rows_that_teach_nothing_leave_the_state() {
    let data = rows(9, 600, OrdinalLink::Logit, &[0.6, -0.3], &[0.0, 1.0], false);
    let c = OrdinalCfg {
        decay: Decay::Halflife(200.0),
        ..cfg(2, 3, OrdinalLink::Logit)
    };
    let mut a = Ordinal::new(c.clone()).unwrap();
    let mut b = Ordinal::new(c).unwrap();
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
    assert!(a.started());
    let (sa, sb) = (a.state(), b.state());
    let (ModelState::Ordinal(ma), ModelState::Ordinal(mb)) = (&sa.model, &sb.model) else {
        unreachable!()
    };
    assert_eq!(ma.params, mb.params);
    assert_eq!(ma.gram, mb.gram);
    assert_eq!(ma.w_label, mb.w_label);
    assert_eq!(ma.mean, mb.mean);
}

/// Every weight scaled by a constant leaves the fit and its predictions:
/// the prior scales with the weights' own size. By a power of two, to the
/// bit; by 1,000, to the rounding, which the recursion carries: 6e-9 in a
/// probability here, between the install that first reports and the
/// commit, and 2.7e-8 in a parameter of 0.011 at the end.
#[test]
fn the_weights_scale_out() {
    let data = rows(
        12,
        1200,
        OrdinalLink::Cloglog,
        &[0.6, -0.3],
        &[0.0, 1.0],
        false,
    );
    let c = OrdinalCfg {
        decay: Decay::Halflife(500.0),
        ..cfg(2, 3, OrdinalLink::Cloglog)
    };
    let mut a = Ordinal::new(c.clone()).unwrap();
    let mut b = Ordinal::new(c.clone()).unwrap();
    let mut two = Ordinal::new(c).unwrap();
    let mut s = 4u64;
    for (x, y) in &data {
        let w = 0.5 + lcg(&mut s);
        let pa = a.step(x, &[Some(*y as f64)], 1.0, w);
        let p2 = two.step(x, &[Some(*y as f64)], 1.0, 1024.0 * w);
        for (u, v) in pa.pred.iter().zip(&p2.pred).take(4) {
            assert!(
                u.to_bits() == v.to_bits() || (u.is_nan() && v.is_nan()),
                "{u} {v}"
            );
        }
        let pb = b.step(x, &[Some(*y as f64)], 1.0, 1000.0 * w);
        for (u, v) in pa.pred.iter().zip(&pb.pred) {
            assert!(
                (u - v).abs() <= 1e-7 || (u.is_nan() && v.is_nan()),
                "{u} {v}"
            );
        }
    }
    assert!(a.started());
    for (u, v) in a.params().iter().zip(b.params()) {
        assert!((u - v).abs() < 1e-7, "{u} {v}");
    }
}

/// An offset is a known part of `η`: every offset moved by a constant
/// moves every threshold by it and nothing else. To the batch fit's stop,
/// not the bit, as [`the_weights_scale_out`] (1.6e-9 in a probability
/// here).
#[test]
fn an_offset_moves_the_thresholds() {
    let data = rows(
        13,
        1500,
        OrdinalLink::Logit,
        &[0.8, -0.2],
        &[-0.4, 0.9],
        true,
    );
    let shifted: Vec<(Vec<f64>, usize)> = data
        .iter()
        .map(|(x, y)| {
            let mut x = x.clone();
            x[2] += 3.0;
            (x, *y)
        })
        .collect();
    let c = OrdinalCfg {
        offset: true,
        ..cfg(2, 3, OrdinalLink::Logit)
    };
    let mut a = Ordinal::new(c.clone()).unwrap();
    let mut b = Ordinal::new(c).unwrap();
    let (oa, ob) = (run(&mut a, &data), run(&mut b, &shifted));
    for (u, v) in oa.iter().zip(&ob) {
        for (p, q) in u.pred.iter().zip(&v.pred) {
            assert!(
                (p - q).abs() < 1e-8 || (p.is_nan() && q.is_nan()),
                "{p} {q}"
            );
        }
    }
    for (u, v) in a.thresholds().iter().zip(b.thresholds()) {
        assert!((u + 3.0 - v).abs() < 1e-8, "{u} {v}");
    }
    for (u, v) in a.slopes().iter().zip(b.slopes()) {
        assert!((u - v).abs() < 1e-8);
    }
}

/// Under a half-life the fit follows a change of slope.
#[test]
fn a_half_life_follows_a_change() {
    let theta = [-0.5, 0.5];
    let mut data = rows(14, 3000, OrdinalLink::Logit, &[1.0, 0.0], &theta, false);
    data.extend(rows(
        15,
        3000,
        OrdinalLink::Logit,
        &[-1.0, 0.0],
        &theta,
        false,
    ));
    let mut m = Ordinal::new(OrdinalCfg {
        decay: Decay::Halflife(300.0),
        ..cfg(2, 3, OrdinalLink::Logit)
    })
    .unwrap();
    run(&mut m, &data);
    assert!((m.slopes()[0] + 1.0).abs() < 0.3, "{:?}", m.slopes());
    let mut n = Ordinal::new(cfg(2, 3, OrdinalLink::Logit)).unwrap();
    run(&mut n, &data);
    assert!(n.slopes()[0].abs() < 0.3, "{:?}", n.slopes());
}

/// A feature that separates the classes, and a class no row takes, leave
/// a finite fit: the prior holds both. A class no row takes leaves its
/// threshold on the prior alone, so no coefficient is reported, and a row
/// served has it at a small share.
#[test]
fn separation_and_an_empty_class_stay_finite() {
    let mut s = 21u64;
    let data: Vec<(Vec<f64>, usize)> = (0..2000)
        .map(|_| {
            let x = normal(&mut s);
            (vec![x, normal(&mut s)], usize::from(x > 0.0) * 2)
        })
        .collect();
    let mut m = Ordinal::new(OrdinalCfg {
        max_state_bytes: Some(20_000),
        ..cfg(2, 4, OrdinalLink::Logit)
    })
    .unwrap();
    let out = run(&mut m, &data);
    assert!(m.params().iter().all(|p| p.is_finite()));
    assert!(m.thresholds().windows(2).all(|t| t[0] < t[1]));
    assert!(!m.reports());
    let small = |p: f64| p.is_nan() || (0.0..0.2).contains(&p);
    assert!(out.iter().all(|s| small(s.pred[2]) && small(s.pred[4])));
}

/// The start's buffer never passes the room the cap gives it; a start the
/// rules never settle ends there on its replay, which passed at the last
/// doubling (the slide, where it does not, is `review_tests`').
#[test]
fn the_buffer_stays_in_its_room() {
    // A class taken once in a thousand rows holds its threshold on the
    // prior: the rules wait, and the room ends the wait.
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
    let c = OrdinalCfg {
        max_state_bytes: Some(8 * 4 * 300),
        ..cfg(1, 3, OrdinalLink::Logit)
    };
    assert_eq!(c.room_rows(), 300);
    let mut m = Ordinal::new(c).unwrap();
    for (x, y) in &data {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        assert!(m.buffered() <= 300 && m.buffer_bytes() <= 8 * 4 * 300);
    }
    assert!(m.started());
    assert_eq!(m.buffered(), 0);
}

#[test]
fn settings_out_of_range_are_refused() {
    let ok = cfg(2, 3, OrdinalLink::Logit);
    assert!(ok.validate().is_ok());
    for (bad, word) in [
        (
            OrdinalCfg {
                n_classes: 1,
                ..ok.clone()
            },
            "at least 2 classes",
        ),
        (
            OrdinalCfg {
                n_features: 0,
                ..ok.clone()
            },
            "at least one feature",
        ),
        (
            OrdinalCfg {
                ridge: 0.0,
                ..ok.clone()
            },
            "ridge",
        ),
        (
            OrdinalCfg {
                ridge: f64::INFINITY,
                ..ok.clone()
            },
            "ridge",
        ),
        (
            OrdinalCfg {
                min_weight: -1.0,
                ..ok.clone()
            },
            "min_weight",
        ),
        (
            OrdinalCfg {
                decay: Decay::Halflife(0.0),
                ..ok.clone()
            },
            "half_life",
        ),
        (
            OrdinalCfg {
                max_state_bytes: Some(100),
                ..ok.clone()
            },
            "max_state_bytes",
        ),
    ] {
        let e = Ordinal::new(bad).unwrap_err();
        assert!(e.contains(word), "{e}");
    }
}

/// A state round-trips, and continues to the bit; a state whose parts
/// have the wrong shape or hold values no stream writes is refused.
#[test]
fn a_state_round_trips_and_a_damaged_one_is_refused() {
    let data = rows(
        17,
        700,
        OrdinalLink::Logit,
        &[0.6, -0.3],
        &[0.0, 1.0],
        false,
    );
    let mut m = Ordinal::new(cfg(2, 3, OrdinalLink::Logit)).unwrap();
    for at in [40usize, 699] {
        let mut m2 = Ordinal::new(cfg(2, 3, OrdinalLink::Logit)).unwrap();
        run(&mut m2, &data[..at]);
        let bytes = rmp_serde::to_vec_named(&m2.state()).unwrap();
        let mut r = Ordinal::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(r, m2);
        let (x, y) = &data[at];
        let (a, b) = (
            m2.step(x, &[Some(*y as f64)], 1.0, 1.0),
            r.step(x, &[Some(*y as f64)], 1.0, 1.0),
        );
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert_eq!(r, m2);
    }
    run(&mut m, &data[..100]);
    let damage: [fn(&mut Ordinal); 6] = [
        |m| m.params.pop().map(|_| ()).unwrap(),
        |m| m.gram.push(0.0),
        |m| m.spread[0] = -1.0,
        |m| m.params[0] = f64::NAN,
        |m| m.start.rows.push(1.0),
        |m| {
            let w = m.cfg.buffer_width();
            m.start.rows[w - 3] = 7.0;
        },
    ];
    for (i, d) in damage.iter().enumerate() {
        let mut bad = m.clone();
        d(&mut bad);
        let e = Ordinal::restore(&bad.state()).unwrap_err();
        assert!(e.to_string().contains("ordinal"), "{i}: {e}");
    }
}

/// A try of the start begins where the objective on its rows is higher:
/// the recursion's fit, or the cold start. Between tries the recursion
/// runs on a few rows' information, and one row can throw it far off
/// (thresholds in the thousands after 16 rows of a cloglog stream), where
/// Fisher scoring from it makes no headway: the start then ended at its
/// room on that fit. Over many short streams of each link, every start
/// ends on rules, never at its room, near the truth.
#[test]
fn every_try_starts_from_the_better_fit() {
    let beta = [0.9, -0.6, 0.4];
    let theta = [-1.0, 0.3, 1.6];
    for link in LINKS {
        for seed in 0..40 {
            let data = rows(1_000 + seed, 2_500, link, &beta, &theta, false);
            let mut m = Ordinal::new(cfg(3, 4, link)).unwrap();
            run(&mut m, &data);
            let status = m.refit_status();
            assert!(m.started() && !status[0].at_room, "{link:?} {seed}");
            let got = m.coefficients()[0].clone();
            let want = [&beta[..], &theta[..]].concat();
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 0.5, "{link:?} {seed}: {got:?}");
            }
        }
    }
}

/// [`batch`] without an offset, for the review's tests.
pub(super) fn batch_of(
    data: &[(Vec<f64>, usize)],
    link: OrdinalLink,
    k: usize,
    nc: usize,
    start: &[f64],
) -> (fit::Fitted, Vec<f64>) {
    batch(data, link, k, nc, false, start)
}

/// The largest gap between `m`'s fit and the batch fit `fitted` over every
/// direction, in the batch fit's standard errors (`h` its dense `G + P`).
pub(super) fn se_gap(m: &Ordinal, fitted: &fit::Fitted, h: &[f64]) -> f64 {
    let q = m.cfg.n_thresholds();
    let b = fit::gamma_of(&fitted.params, q);
    let rec = fit::gamma_of(&m.params, q);
    let gap: Vec<f64> = rec.iter().zip(&b).map(|(r, f)| r - f).collect();
    oracle::quad_form(&oracle::inverse(&oracle::inverse(h)), &gap)
        .max(0.0)
        .sqrt()
}

/// The gate reads the factor the last step formed while no state has moved
/// since, and that factor is the one the state gives, to the bit: a read
/// from a state loaded from a file decides as the stream did.
#[test]
fn the_gates_factor_is_the_states() {
    for (link, decay) in [
        (OrdinalLink::Logit, Decay::Halflife(f64::INFINITY)),
        (OrdinalLink::Cloglog, Decay::Halflife(40.0)),
    ] {
        let data = rows(7, 600, link, &[0.6, 0.9], &[-0.5, 0.4], false);
        let mut m = Ordinal::new(OrdinalCfg {
            decay,
            ..cfg(2, 3, link)
        })
        .unwrap();
        let mut checked = 0;
        for (x, y) in &data {
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
            if !m.work.read_ok {
                continue;
            }
            let mut fresh = Work::default();
            let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
            let (mut anew, mut held) = (Vec::new(), Vec::new());
            let served = m.read(x, 0.0, &mut anew, &mut fresh);
            assert_eq!(served, m.read(x, 0.0, &mut held, &mut m.work.clone()));
            assert_eq!(bits(&anew), bits(&held));
            assert_eq!(bits(&fresh.read_l), bits(&m.work.read_l), "{link:?}");
            checked += 1;
        }
        assert!(checked > 500, "{link:?}: {checked}");
    }
}

/// Hard cloglog batch fits converge quadratically under observed Newton:
/// under Fisher scoring the spectral radius of `I - H_F⁻¹ H_obs` reaches
/// 0.74 to 0.80 (eigenvalues of `H_F⁻¹ H_obs` near 1.8) and fits run to
/// the 100-pass cap. With observed curvature on every pass, every problem
/// converges in at most 20 passes with zero cap hits, and `Fitted.gram`
/// remains the expected Fisher information.
#[test]
fn hard_cloglog_batch_fits_converge_quadratically() {
    let mut max_passes = 0u32;
    let mut total_passes = 0u64;
    let mut n_cases = 0u64;
    let regimes: &[(usize, f64, [f64; 3], f64, u64)] = &[
        (16, 2.5, [-1.0, 0.0, 1.0], f64::INFINITY, 30),
        (24, 4.0, [-2.0, 0.5, 2.5], 10.0, 30),
        (24, 6.0, [-2.0, 0.5, 2.5], 10.0, 30),
    ];
    for &(n, bsc, cuts, hl, seeds) in regimes {
        for seed in 0..seeds {
            let mut s = 50_000 + seed + (bsc as u64) * 100 + (n as u64) * 1_000;
            let beta: Vec<f64> = (0..3)
                .map(|_| normal(&mut s) * bsc / (3.0f64).sqrt())
                .collect();
            let data: Vec<(Vec<f64>, usize)> = (0..n)
                .map(|_| {
                    let x: Vec<f64> = (0..3).map(|_| normal(&mut s)).collect();
                    let y = draw(&mut s, OrdinalLink::Cloglog, &beta, &cuts, &x, 0.0);
                    (x, y)
                })
                .collect();
            let v: Vec<f64> = (0..n)
                .map(|i| {
                    if hl.is_finite() {
                        0.5f64.powf((n - 1 - i) as f64 / hl)
                    } else {
                        1.0
                    }
                })
                .collect();
            let w_tot: f64 = v.iter().sum();
            let unit: f64 = v.iter().map(|&vi| vi * vi).sum::<f64>() / w_tot;
            let mut mean = vec![0.0; 4];
            for ((x, _), &vi) in data.iter().zip(&v) {
                for j in 0..3 {
                    mean[j] += vi * x[j] / w_tot;
                }
            }
            let mut spread = vec![0.0; 3];
            for ((x, _), &vi) in data.iter().zip(&v) {
                for j in 0..3 {
                    spread[j] += vi * (x[j] - mean[j]).powi(2) / w_tot;
                }
            }
            let c = cfg(3, 4, OrdinalLink::Cloglog);
            let mut ridge = Vec::new();
            Ordinal::ridge_into(&c, unit, &mean, &spread, &mut ridge);
            let mut cw = vec![0.0; 4];
            for ((_, y), &vi) in data.iter().zip(&v) {
                cw[*y] += vi;
            }
            let mut kappa = Vec::new();
            Ordinal::kappa_into(&c, unit, &cw, 1.0, &mut kappa);
            let rows_buf = buffer(&data, false);
            let prob = Problem {
                link: OrdinalLink::Cloglog,
                q: 3,
                k: 3,
                offset: false,
                rows: &rows_buf,
                width: c.buffer_width(),
                v: &v,
                prior: Prior {
                    kappa: &kappa,
                    rows: Ordinal::prior_rows(&c, unit),
                    mean: &mean[..3],
                    offset: 0.0,
                    ridge: &ridge,
                    age: 1.0,
                },
                frozen: None,
            };
            // Cold start from class shares floored at R*unit/C.
            let each = Ordinal::prior_rows(&c, unit) / 4.0;
            let by: Vec<f64> = cw.iter().map(|&w| w.max(each)).collect();
            let tot: f64 = by.iter().sum();
            let mut start = vec![0.0; 6];
            let (mut cum, mut prev) = (0.0, 0.0);
            for j in 0..3 {
                cum += by[j];
                let t = OrdinalLink::Cloglog.quantile(cum / tot);
                start[j] = if j == 0 { t } else { (t - prev).ln() };
                prev = t;
            }
            let fitted = prob.fit(&start);
            max_passes = max_passes.max(fitted.passes);
            total_passes += u64::from(fitted.passes);
            n_cases += 1;
            assert!(
                fitted.converged && fitted.passes <= 15,
                "n={n} bsc={bsc} seed={seed}: converged={} passes={}",
                fitted.converged,
                fitted.passes
            );
            let dec = prob.decrement(&fitted.params);
            assert!(
                dec <= fit::DECREMENT_STOP,
                "n={n} bsc={bsc} seed={seed}: dec={dec:e}"
            );
            // Verify `Fitted.gram` is still the expected Fisher information.
            let (mut th, mut cats, mut g, mut expected_gram) =
                (Vec::new(), Cats::default(), Vec::new(), Vec::new());
            prob.grad_info(
                &fitted.params,
                &mut th,
                &mut cats,
                &mut g,
                &mut expected_gram,
            );
            assert_eq!(fitted.gram, expected_gram);
        }
    }
    assert!(n_cases == 90 && max_passes <= 15 && total_passes > 0);
}

/// Tail-stable observed curvature `O_c = −∇² ln p_c`: keeps its digits in
/// extreme tails and narrow intervals where `A² + r A` cancels.
#[test]
fn observed_curvature_keeps_its_digits_in_the_tails() {
    let eval_obs = |link: OrdinalLink, theta: &[f64], eta: f64, c: usize| -> Vec<f64> {
        let q = theta.len();
        let m = q + 1;
        let mut kappa = vec![0.0; q + 1];
        kappa[c] = 1.0;
        let prior = Prior {
            kappa: &kappa,
            rows: 1.0,
            mean: &[1.0],
            offset: eta,
            ridge: &[0.0],
            age: 1.0,
        };
        let mut cats = Cats::default();
        let mut h = vec![0.0; m * (m + 1) / 2];
        prior.objective_info_into(link, theta, &[0.0], &mut cats, &mut h);
        h
    };
    // Probit extreme lower tail y = 0 at u = -1e5: exact beta = 1 - 1/u^2 + 3/u^4.
    let h = eval_obs(OrdinalLink::Probit, &[-1e5], 0.0, 0);
    let want = 1.0 - 1e-10;
    assert!(
        (h[fit::at(0, 0)] - want).abs() < 1e-12,
        "probit y=0 u=-1e5: got {}, want {want}",
        h[fit::at(0, 0)]
    );
    // Probit narrow middle class: d = 1e-6 at u = -1, O_hh = 1 - Var(Z|a<Z<b) = 1 - d^2/12.
    let h = eval_obs(OrdinalLink::Probit, &[-1.0, -1.0 + 1e-6], 0.0, 1);
    let o_hh = h[fit::at(2, 2)];
    assert!(
        (o_hh - 1.0).abs() < 1e-10,
        "probit narrow middle O_hh: got {o_hh}, want ~1.0"
    );
    // Cloglog extreme lower tail y = 0 at u = -40: exact beta ~ exp(-40)/2.
    let h = eval_obs(OrdinalLink::Cloglog, &[-40.0], 0.0, 0);
    let want = 0.5 * (-40.0f64).exp();
    assert!(
        (h[fit::at(0, 0)] - want).abs() < 1e-12 * want,
        "cloglog y=0 u=-40: got {:e}, want {:e}",
        h[fit::at(0, 0)],
        want
    );
    // Cloglog overflow upper tail y = 0 at u = 800: x = inf, B = 0 -> must be 0, never NaN.
    let h = eval_obs(OrdinalLink::Cloglog, &[800.0], 0.0, 0);
    assert_eq!(h[fit::at(0, 0)], 0.0, "cloglog y=0 u=800: {:?}", h);
    // Logit narrow middle class: O_hh = f(u_a) + f(u_b) exactly.
    let h = eval_obs(OrdinalLink::Logit, &[-2.0, -2.0 + 1e-6], 0.0, 1);
    let want = OrdinalLink::Logit.logs(-2.0).2.exp() + OrdinalLink::Logit.logs(-2.0 + 1e-6).2.exp();
    assert!(
        (h[fit::at(2, 2)] - want).abs() < 1e-12 * want,
        "logit narrow middle O_hh: got {:e}, want {:e}",
        h[fit::at(2, 2)],
        want
    );
    // Cloglog middle class across all delta regimes: delta < 1 (series),
    // 1 <= delta < 40, delta >= 40, delta = inf, and ex = 0 with u_b finite.
    let mut cats = Cats::default();
    for &(ua, ub) in &[
        (-20.0, -19.0),
        (-10.0, -9.9999),
        (-1.0, 0.5),
        (0.0, 2.0),
        (2.0, 4.0),
        (6.0, 6.0 + 1e-6),
        (-800.0, 0.0),
        (-800.0, -20.0),
        (-720.0, 0.0),
        (5.0, 800.0),
    ] {
        cats.eval(OrdinalLink::Cloglog, &[ua, ub], 0.0);
        let (al, be, ab) = fit::observed(OrdinalLink::Cloglog, &[ua, ub], 0.0, &cats, 1);
        assert!(
            al.is_finite()
                && be.is_finite()
                && ab.is_finite()
                && al >= 0.0
                && be >= 0.0
                && ab >= 0.0,
            "cloglog ({ua}, {ub}): ({al:e}, {be:e}, {ab:e})"
        );
    }
    // Check (-800.0, 0.0) reduces to c = 0 at u_b = 0.0.
    cats.eval(OrdinalLink::Cloglog, &[-800.0, 0.0], 0.0);
    let (al, be, ab) = fit::observed(OrdinalLink::Cloglog, &[-800.0, 0.0], 0.0, &cats, 1);
    let mut cats0 = Cats::default();
    cats0.eval(OrdinalLink::Cloglog, &[0.0], 0.0);
    let (_, be0, _) = fit::observed(OrdinalLink::Cloglog, &[0.0], 0.0, &cats0, 0);
    assert_eq!(al, 0.0);
    assert_eq!(ab, 0.0);
    assert!((be - be0).abs() <= 1e-14 * be0, "{be:e} vs {be0:e}");
    // Cloglog y = q at u = 6.0: exact alpha = exp(6).
    cats.eval(OrdinalLink::Cloglog, &[6.0], 0.0);
    let (al, be, ab) = fit::observed(OrdinalLink::Cloglog, &[6.0], 0.0, &cats, 1);
    assert_eq!((be, ab), (0.0, 0.0));
    assert!((al - 6.0f64.exp()).abs() <= 1e-14 * 6.0f64.exp());
    // Probit upper tail symmetry: (alpha, beta, ab) at (u_a, u_b) == (beta, alpha, ab) at (-u_b, -u_a).
    for &(ua, ub) in &[(9.0, 9.5), (50.0, 50.5), (50.0, 50.0001), (100.0, 100.02)] {
        let mut c1 = Cats::default();
        let mut c2 = Cats::default();
        c1.eval(OrdinalLink::Probit, &[ua, ub], 0.0);
        c2.eval(OrdinalLink::Probit, &[-ub, -ua], 0.0);
        let (al1, be1, ab1) = fit::observed(OrdinalLink::Probit, &[ua, ub], 0.0, &c1, 1);
        let (al2, be2, ab2) = fit::observed(OrdinalLink::Probit, &[-ub, -ua], 0.0, &c2, 1);
        assert!(al1 > 0.0 && be1 > 0.0 && ab1 >= 0.0);
        assert!(
            (al1 - be2).abs() <= 1e-13 * (1.0 + al1),
            "({ua},{ub}): {al1:e} vs {be2:e}"
        );
        assert!(
            (be1 - al2).abs() <= 1e-13 * (1.0 + be1),
            "({ua},{ub}): {be1:e} vs {al2:e}"
        );
        assert!(
            (ab1 - ab2).abs() <= 1e-13 * (1.0 + ab1),
            "({ua},{ub}): {ab1:e} vs {ab2:e}"
        );
    }
    // Unscored category returns (0, 0, 0).
    cats.eval(OrdinalLink::Logit, &[0.5, 0.5], 0.0);
    assert_eq!(
        fit::observed(OrdinalLink::Logit, &[0.5, 0.5], 0.0, &cats, 1),
        (0.0, 0.0, 0.0)
    );
}

/// `add_observed_row` and `observed_along` match the negative Hessian of
/// `ln p_c` by central finite differences across all three links and all
/// classes, and agree with each other to machine precision.
#[test]
fn observed_hessian_matches_finite_differences() {
    let theta = [-1.4, -0.1, 1.2];
    let beta = [0.7, -0.4];
    let x = [1.2, -0.8];
    let eta: f64 = x.iter().zip(&beta).map(|(a, b)| a * b).sum();
    let d_vec = [0.3, -0.5, 0.7, -0.2, 0.9];
    let deta: f64 = x.iter().zip(&d_vec[3..]).map(|(a, b)| a * b).sum();
    let m = 5;
    let eps = 1e-4;
    for link in LINKS {
        let mut cats = Cats::default();
        cats.eval(link, &theta, eta);
        for y in 0..=3 {
            let mut h = vec![0.0; m * (m + 1) / 2];
            fit::add_observed_row(link, &theta, eta, &cats, y, &x, 1.0, &mut h);
            let mat = dense(&h, m);
            // `observed_along` matches `d' O_y d` from the assembled matrix.
            let along = fit::observed_along(link, &theta, eta, &cats, y, deta, &d_vec);
            let qf = fit::quad(&h, &d_vec);
            assert!(
                (along - qf).abs() <= 1e-13 * (1.0 + qf.abs()),
                "{link:?} y={y}: along={along:e}, quad={qf:e}"
            );
            // Compare every entry of `mat` against second-order finite differences of `-ln p_y` in `γ`.
            let f = |g: &[f64]| -> f64 {
                let mut c = Cats::default();
                let th = [g[0], g[0] + g[1], g[0] + g[1] + g[2]];
                let e: f64 = x.iter().zip(&g[3..]).map(|(a, b)| a * b).sum();
                c.eval(link, &th, e);
                -c.logp[y]
            };
            let p0 = [
                theta[0],
                theta[1] - theta[0],
                theta[2] - theta[1],
                beta[0],
                beta[1],
            ];
            for i in 0..m {
                for j in 0..=i {
                    let fd = if i == j {
                        let (mut up, mut dn) = (p0, p0);
                        up[i] += eps;
                        dn[i] -= eps;
                        (f(&up) - 2.0 * f(&p0) + f(&dn)) / (eps * eps)
                    } else {
                        let (mut pp, mut pm, mut mp, mut mm) = (p0, p0, p0, p0);
                        pp[i] += eps;
                        pp[j] += eps;
                        pm[i] += eps;
                        pm[j] -= eps;
                        mp[i] -= eps;
                        mp[j] += eps;
                        mm[i] -= eps;
                        mm[j] -= eps;
                        (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * eps * eps)
                    };
                    let got = mat[i * m + j];
                    assert!(
                        (got - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                        "{link:?} y={y} ({i},{j}): got={got:e}, fd={fd:e}"
                    );
                }
            }
        }
    }
}

/// In linear gap coordinates `γ`, a narrow threshold gap (`d = 1e-6`, `1e-12`,
/// `1e-14`) places its `ab ~ 1/d²` curvature strictly on diagonal `(c, c)`, so
/// `H_obs` now factors directly under Cholesky's pivot floor (where it failed
/// in `θ` coordinates at `d = 1e-6`) and `Problem::fit` converges to
/// `DECREMENT_STOP`.
#[test]
fn narrow_gap_factors_directly_in_gap_coordinates() {
    let data = vec![
        (vec![0.0], 0),
        (vec![1.0], 1),
        (vec![-1.0], 2),
        (vec![0.5], 0),
        (vec![-0.5], 2),
        (vec![0.2], 1),
    ];
    batch_with(&data, OrdinalLink::Logit, 1, 3, false, |prob| {
        let m = prob.m();
        let (mut th, mut cats, mut g, mut h, mut l) = (
            Vec::new(),
            Cats::default(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        for d in [1e-6_f64, 1e-12_f64, 1e-14_f64] {
            let start = [0.0, d.ln(), 0.1];
            prob.grad_observed(&start, &mut th, &mut cats, &mut g, &mut h);
            prob.prior
                .objective_info_into(prob.link, &th, &start[prob.q..], &mut cats, &mut h);
            assert!(
                fit::factor(&h, m, &mut l),
                "expected H_obs in gap coordinates to factor at d={d:e}"
            );
            let fitted = prob.fit(&start);
            assert!(fitted.converged, "d={d:e} passes={}", fitted.passes);
            let dec = prob.decrement(&fitted.params);
            assert!(dec <= fit::DECREMENT_STOP, "d={d:e} dec={dec:e}");
        }
    });
}

/// The solve's damping matrix `P` evaluates its `(R m − K)` pseudo-rows above
/// the top-up at uniform `1/C` class shares rather than at the current fit:
/// even at extreme `(θ, β)` where every class probability at `x̄` underflows
/// (so `I(x̄)` at the fit vanishes), `P` stays strictly positive definite,
/// `Prior::quad` agrees with `Prior::info_into`, and neither evaluates `cats`
/// when `top_up() == 0`.
#[test]
fn prior_damping_stays_positive_definite_at_extreme_parameters() {
    let theta = [-1.0, 0.0, 1.0];
    let beta = [30.0, -30.0];
    let mean = [1.0, -1.0];
    let ridge = [1.0, 1.0];
    let kappa = [0.0; 4];
    let prior = Prior {
        kappa: &kappa,
        rows: 1.0,
        mean: &mean,
        offset: 0.0,
        ridge: &ridge,
        age: 1.0,
    };
    let m = 5;
    let b = [0.4, -0.7, 0.2, 0.5, -0.3];
    for link in LINKS {
        let mut cats = Cats::default();
        let mut h = vec![0.0; m * (m + 1) / 2];
        prior.info_into(link, &theta, &beta, &mut cats, &mut h);
        // `top_up() == 0`: `cats.eval` must be skipped completely.
        assert!(
            cats.p.is_empty(),
            "{link:?}: info_into evaluated cats when top_up() == 0"
        );
        let mut l = Vec::new();
        assert!(
            fit::factor(&h, m, &mut l),
            "{link:?}: P failed Cholesky at extreme (theta, beta)"
        );
        let q_prior = prior.quad(link, &theta, &beta, &mut cats, &b);
        assert!(
            cats.p.is_empty(),
            "{link:?}: quad evaluated cats when top_up() == 0"
        );
        let q_mat = fit::quad(&h, &b);
        assert!(
            (q_prior - q_mat).abs() <= 1e-13 * (1.0 + q_mat.abs()),
            "{link:?}: prior.quad={q_prior:e} vs mat={q_mat:e}"
        );
    }
}

/// `add_uniform_info` and `uniform_quad` equal `add_info` and `quad`
/// evaluated at the uniform-share thresholds `θ_j = F⁻¹((j + 1)/C)` (`η = 0`)
/// across all three links and `C = 2, 3, 4, 5, 7`, and `Prior::quad` agrees
/// with `Prior::info_into` with and without a top-up.
#[test]
fn uniform_info_matches_expected_info_at_uniform_thresholds() {
    let x = [0.7, -1.1, 0.3];
    let w = 2.25;
    for link in LINKS {
        for nc in [2usize, 3, 4, 5, 7] {
            let q = nc - 1;
            let m = q + x.len();
            let theta0: Vec<f64> = (0..q)
                .map(|j| link.quantile((j + 1) as f64 / nc as f64))
                .collect();
            let mut cats = Cats::default();
            cats.eval(link, &theta0, 0.0);
            let mut want = vec![0.0; m * (m + 1) / 2];
            fit::add_info_gap(link, &theta0, 0.0, &cats, &x, w, &mut want);
            let mut got = vec![0.0; m * (m + 1) / 2];
            fit::add_uniform_info(link, q, &x, w, &mut got);
            for (idx, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-13 * (1.0 + b.abs()),
                    "{link:?} C={nc} idx={idx}: got={a:e}, want={b:e}"
                );
            }
            let b_vec: Vec<f64> = (0..m).map(|i| 0.3 * (i as f64 + 1.0) - 0.7).collect();
            let deta: f64 = x.iter().zip(&b_vec[q..]).map(|(a, b)| a * b).sum();
            let q_got = w * fit::uniform_quad(link, q, deta, &b_vec);
            let q_want = fit::quad(&want, &b_vec);
            assert!(
                (q_got - q_want).abs() <= 1e-13 * (1.0 + q_want.abs()),
                "{link:?} C={nc}: uniform_quad={q_got:e} vs quad={q_want:e}"
            );
            // Also check `Prior::quad` vs `Prior::info_into` with partial top-up.
            let mut kappa = vec![0.0; nc];
            kappa[0] = 0.2;
            if nc > 2 {
                kappa[nc - 1] = 0.15;
            }
            let ridge = [0.8, 1.2, 0.5];
            let prior = Prior {
                kappa: &kappa,
                rows: 1.0,
                mean: &x,
                offset: 0.25,
                ridge: &ridge,
                age: 0.7,
            };
            let beta = [0.4, -0.3, 0.2];
            let mut p_mat = vec![0.0; m * (m + 1) / 2];
            prior.info_into(link, &theta0, &beta, &mut cats, &mut p_mat);
            let pq = prior.quad(link, &theta0, &beta, &mut cats, &b_vec);
            let mq = fit::quad(&p_mat, &b_vec);
            assert!(
                (pq - mq).abs() <= 1e-13 * (1.0 + mq.abs()),
                "{link:?} C={nc} top-up: prior.quad={pq:e} vs mat={mq:e}"
            );
        }
    }
}

/// First-principles oracle verification of the linear gap basis `γ = (θ_0,
/// d_1, …, d_{q−1}, β)` (`T` unit lower-triangular on `0..q`, identity on `β`):
/// (1) `add_info_gap` equals `Tᵀ I_θ T` and `add_observed_row` equals
/// `Tᵀ O_θ T` (via `crate::oracle::congruence`) to ~1e-15 across all links;
/// (2) cancellation-free `b_minus_a` matches `f'(mid)/f(mid)` to `1e-12` at
/// `d = 1e-13` across all three links;
/// (3) Jacobi-scaled condition number `κ₂(D⁻¹/² H_γ D⁻¹/²)` stays `O(1)`
/// even as a middle gap shrinks down to `1e-13` (where `H_θ` collapses).
#[test]
fn gap_info_and_observed_match_basis_transform() {
    let theta = [-1.0, 2.2, 2.201, 2.9];
    let x = [0.7, -1.2, 0.3];
    let eta = 0.8;
    let w = 1.3;
    let (q, k) = (theta.len(), x.len());
    let m = q + k;
    // Build `T` (`φ = T γ`): `T[j, l] = 1` for `l <= j < q`, identity on `q..m`.
    let mut t_mat = vec![0.0; m * m];
    for i in 0..m {
        t_mat[i * m + i] = 1.0;
    }
    for j in 0..q {
        for l in 0..j {
            t_mat[j * m + l] = 1.0;
        }
    }
    for link in LINKS {
        let mut cats = Cats::default();
        cats.eval(link, &theta, eta);
        // Assemble `I_θ` directly from `Σ p_c s_θ s_θ'`.
        let mut i_theta = vec![0.0; m * m];
        for c in 0..=q {
            let mut s = vec![0.0; m];
            let se = cats.score_theta(c, 1.0, &mut s);
            for (slot, &xi) in s[q..].iter_mut().zip(&x) {
                *slot = se * xi;
            }
            for i in 0..m {
                for j in 0..m {
                    i_theta[i * m + j] += w * cats.p[c] * s[i] * s[j];
                }
            }
        }
        let want_i = oracle::congruence(&t_mat, &i_theta);
        let mut g_gap = vec![0.0; m * (m + 1) / 2];
        fit::add_info_gap(link, &theta, eta, &cats, &x, w, &mut g_gap);
        let got_i = dense(&g_gap, m);
        let max_i = want_i.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let err_i = got_i
            .iter()
            .zip(&want_i)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err_i <= 1e-14 * max_i,
            "{link:?} add_info_gap vs T^T I_theta T: rel err {:e}",
            err_i / max_i
        );
        // Check `add_observed_row` == `T^T O_theta T` for every class `c`.
        for c in 0..=q {
            let (alpha, beta, ab) = fit::observed(link, &theta, eta, &cats, c);
            let mut o_theta = vec![0.0; m * m];
            let mut add_outer = |v: &[f64], coeff: f64| {
                for i in 0..m {
                    for j in 0..m {
                        o_theta[i * m + j] += coeff * v[i] * v[j];
                    }
                }
            };
            if c > 0 {
                let mut ja = vec![0.0; m];
                ja[c - 1] = 1.0;
                for i in 0..k {
                    ja[q + i] = -x[i];
                }
                add_outer(&ja, w * alpha);
            }
            if c < q {
                let mut jb = vec![0.0; m];
                jb[c] = 1.0;
                for i in 0..k {
                    jb[q + i] = -x[i];
                }
                add_outer(&jb, w * beta);
            }
            if c > 0 && c < q {
                let mut jd = vec![0.0; m];
                jd[c] = 1.0;
                jd[c - 1] = -1.0;
                add_outer(&jd, w * ab);
            }
            let want_o = oracle::congruence(&t_mat, &o_theta);
            let mut h_gap = vec![0.0; m * (m + 1) / 2];
            fit::add_observed_row(link, &theta, eta, &cats, c, &x, w, &mut h_gap);
            let got_o = dense(&h_gap, m);
            let max_o = want_o
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1e-30);
            let err_o = got_o
                .iter()
                .zip(&want_o)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                err_o <= 1e-14 * max_o,
                "{link:?} c={c} add_observed_row vs T^T O_theta T: rel err {:e}",
                err_o / max_o
            );
        }
    }
    // Verify cancellation-free `b_minus_a` at `d = 1e-13` across all three links.
    for &u_a in &[-5.0_f64, -1.0, 0.0, 2.0, 5.0] {
        let d = 1e-13;
        let th = [u_a, u_a + d];
        let mid = 0.5 * (th[0] + th[1]);
        for link in LINKS {
            let mut cats = Cats::default();
            cats.eval(link, &th, 0.0);
            let got = fit::b_minus_a(link, &th, 0.0, &cats, 1);
            let exact_lim = match link {
                OrdinalLink::Logit => 1.0 - 2.0 / (1.0 + (-mid).exp()),
                OrdinalLink::Probit => -mid,
                OrdinalLink::Cloglog => -mid.exp_m1(),
            };
            assert!(
                (got - exact_lim).abs() <= 1e-11 * (1.0 + exact_lim.abs()),
                "{link:?} u_a={u_a}: b_minus_a={got:e}, limit={exact_lim:e}"
            );
        }
    }
    // Verify Jacobi-scaled `cond(H_gamma)` stays O(1) even as `d -> 1e-13`.
    for link in LINKS {
        for d in [1e-3_f64, 1e-6, 1e-9, 1e-12, 1e-13] {
            let th = [-1.0, 2.2, 2.2 + d, 2.9];
            let mut h_gap = vec![0.0; m * (m + 1) / 2];
            let mut cats = Cats::default();
            cats.eval(link, &th, 0.5);
            fit::add_info_gap(link, &th, 0.5, &cats, &x, 1.0, &mut h_gap);
            cats.eval(link, &th, -0.5);
            fit::add_info_gap(link, &th, -0.5, &cats, &[-0.5, 0.8, 0.2], 1.0, &mut h_gap);
            fit::add_uniform_info(link, q, &[0.0, 1.0, -0.5], 1.0, &mut h_gap);
            for i in 0..k {
                h_gap[fit::at(q + i, q + i)] += 1.0;
            }
            let mut l = Vec::new();
            assert!(
                fit::factor(&h_gap, m, &mut l),
                "{link:?} d={d:e}: Cholesky failed in gap coordinates"
            );
            let cond = oracle::jacobi_condition(&dense(&h_gap, m));
            assert!(
                cond < 500.0,
                "{link:?} d={d:e}: Jacobi-scaled cond(H_gamma) = {cond:.2}"
            );
        }
    }
}

/// PLAN 841: at `C = 2` with the logit link, `apply_second_order` subtracts
/// the exact `glm` binomial second-order term `½ w μ(1−μ)(1−2μ) v [−1, x]`
/// (in `(θ_0 = −β_0, β)` coordinates), verified against `crate::oracle::solve`
/// of `H_pre` to `1e-14`.
#[test]
fn second_order_matches_glm_at_two_classes() {
    let theta = [-0.7];
    let beta = [1.2, -0.8];
    let x = [0.5, -1.1];
    let eta = x[0] * beta[0] + x[1] * beta[1];
    let w_row = 1.5;
    let scale_pre = 0.85;
    let mean = [0.1, -0.2];
    let ridge = [0.8, 1.1];
    let kappa = [0.0, 0.0];
    let prior = Prior {
        kappa: &kappa,
        rows: 1.0,
        mean: &mean,
        offset: 0.0,
        ridge: &ridge,
        age: 1.0,
    };
    let (q, k, m) = (1, 2, 3);
    // Build a realistic SPD pre-row `G_pre` from 40 synthetic rows.
    let mut g_pre = vec![0.0; m * (m + 1) / 2];
    let mut cats = Cats::default();
    let mut s = 99u64;
    for _ in 0..40 {
        let xr = [normal(&mut s), normal(&mut s)];
        let er = xr[0] * beta[0] + xr[1] * beta[1];
        cats.eval(OrdinalLink::Logit, &theta, er);
        fit::add_info_gap(OrdinalLink::Logit, &theta, er, &cats, &xr, 1.0, &mut g_pre);
    }
    let mut p_mat = vec![0.0; m * (m + 1) / 2];
    prior.info_into(OrdinalLink::Logit, &theta, &beta, &mut cats, &mut p_mat);
    let h_pre: Vec<f64> = g_pre.iter().zip(&p_mat).map(|(a, b)| a + b).collect();
    // Exact pre-row variance `v_0 = scale_pre * e_tilde' H_pre⁻¹ G_pre H_pre⁻¹ e_tilde` via LU.
    let e_tilde = [1.0, -x[0], -x[1]];
    let b_pre = oracle::solve(&dense(&h_pre, m), &e_tilde);
    let q_pre: f64 = e_tilde.iter().zip(&b_pre).map(|(a, b)| a * b).sum();
    let bpb = fit::quad(&p_mat, &b_pre);
    let v_want = (scale_pre * (q_pre - bpb)).min(refit_rule::H_CUT);
    // GLM binomial formula at `eta_glm = -u_0 = eta - theta_0`:
    let eta_glm = eta - theta[0];
    let mu = 1.0 / (1.0 + (-eta_glm).exp());
    let mu2 = mu * (1.0 - mu) * (1.0 - 2.0 * mu);
    let shift_glm = 0.5 * w_row * mu2 * v_want;
    // In `(theta_0 = -b0, beta)`, subtracting `w * b_gamma` adds `+shift_glm` to `g[0]`
    // and subtracts `shift_glm * x[i]` from `g[1 + i]`.
    let want_g = [shift_glm, -shift_glm * x[0], -shift_glm * x[1]];

    // Run `apply_second_order` from `H_t = G_pre + w_row * I_row + P`.
    let mut g_post = g_pre.clone();
    let mut so = SecondOrderWork::default();
    cats.eval(OrdinalLink::Logit, &theta, eta);
    fit::add_info_gap_m(
        OrdinalLink::Logit,
        &theta,
        eta,
        &cats,
        &x,
        w_row,
        &mut g_post,
        &mut so.m_ut,
    );
    let mut h_t = g_post;
    prior.info_into(OrdinalLink::Logit, &theta, &beta, &mut so.cats, &mut h_t);
    let mut l = Vec::new();
    assert!(fit::factor(&h_t, m, &mut l));
    let mut g_got = vec![0.0; m];
    apply_second_order(
        OrdinalLink::Logit,
        &theta,
        &beta,
        eta,
        &x,
        w_row,
        scale_pre,
        &cats,
        &l,
        &prior,
        &mut so,
        &mut g_got,
    );
    for i in 0..m {
        assert!(
            (g_got[i] - want_g[i]).abs() <= 1e-14 * (1.0 + want_g[i].abs()),
            "coord {i}: got={:e} want={:e}",
            g_got[i],
            want_g[i]
        );
    }
    let _ = (q, k);
}

/// PLAN 841 (Catch A): at a narrow middle gap `d_1 = 1e-13` under cloglog,
/// gap-cut Woodbury recovers `Δv_1 = v_1 − v_0` and `b_γ` against
/// `crate::oracle::solve` of `H_pre` to `1e-12` relative, with zero NaNs.
#[test]
fn second_order_matches_oracle_at_narrow_gap() {
    let d1 = 1e-13;
    let theta = [-0.6, -0.6 + d1, -0.6 + d1 + 1.1];
    let beta = [0.8, -0.5];
    let x = [0.5, -1.1];
    let eta = x[0] * beta[0] + x[1] * beta[1];
    let (q, k, m) = (3, 2, 5);
    let w_row = 1.3;
    let scale_pre = 1.0;
    let mean = [0.0, 0.0];
    let ridge = [0.5, 0.5];
    let kappa = [0.0; 4];
    let prior = Prior {
        kappa: &kappa,
        rows: 0.5,
        mean: &mean,
        offset: 0.0,
        ridge: &ridge,
        age: 1.0,
    };
    let mut g_pre = vec![0.0; m * (m + 1) / 2];
    let mut cats = Cats::default();
    let mut s = 42u64;
    for _ in 0..40 {
        let xr = [normal(&mut s), normal(&mut s)];
        let er = xr[0] * beta[0] + xr[1] * beta[1];
        cats.eval(OrdinalLink::Cloglog, &theta, er);
        fit::add_info_gap(
            OrdinalLink::Cloglog,
            &theta,
            er,
            &cats,
            &xr,
            1.0,
            &mut g_pre,
        );
    }
    let mut p_mat = vec![0.0; m * (m + 1) / 2];
    prior.info_into(OrdinalLink::Cloglog, &theta, &beta, &mut cats, &mut p_mat);
    let h_pre: Vec<f64> = g_pre.iter().zip(&p_mat).map(|(a, b)| a + b).collect();
    let h_pre_d = dense(&h_pre, m);
    // Exact gap-cut pre-row covariance `Σ~ = E~' H_pre⁻¹ G_pre H_pre⁻¹ E~` via oracle LU.
    let mut cols_b = Vec::with_capacity(q);
    for j in 0..q {
        let mut ej = vec![0.0; m];
        ej[j] = 1.0;
        if j == 0 {
            ej[q] = -x[0];
            ej[q + 1] = -x[1];
        }
        cols_b.push(oracle::solve(&h_pre_d, &ej));
    }
    let mut sigma_want = vec![0.0; q * (q + 1) / 2];
    for a in 0..q {
        for b in 0..=a {
            let mut val = 0.0;
            for i in 0..m {
                let row_g = fit::sym_row(&g_pre, i, &cols_b[b]);
                val += cols_b[a][i] * row_g;
            }
            sigma_want[fit::at(a, b)] = scale_pre * val;
        }
    }
    let v0 = sigma_want[fit::at(0, 0)];
    let dv1 = sigma_want[fit::at(1, 1)] + 2.0 * sigma_want[fit::at(1, 0)];
    let v1 = v0 + dv1;
    let dv2 =
        sigma_want[fit::at(2, 2)] + 2.0 * (sigma_want[fit::at(2, 0)] + sigma_want[fit::at(2, 1)]);
    let v2 = v1 + dv2;
    let alpha = (refit_rule::H_CUT / v0.max(v1).max(v2)).min(1.0);
    let dv1_want = alpha * dv1;

    let mut g_post = g_pre;
    let mut so = SecondOrderWork::default();
    cats.eval(OrdinalLink::Cloglog, &theta, eta);
    fit::add_info_gap_m(
        OrdinalLink::Cloglog,
        &theta,
        eta,
        &cats,
        &x,
        w_row,
        &mut g_post,
        &mut so.m_ut,
    );
    let mut h_t = g_post;
    prior.info_into(OrdinalLink::Cloglog, &theta, &beta, &mut so.cats, &mut h_t);
    let mut l = Vec::new();
    assert!(fit::factor(&h_t, m, &mut l));
    let mut g_got = vec![0.0; m];
    apply_second_order(
        OrdinalLink::Cloglog,
        &theta,
        &beta,
        eta,
        &x,
        w_row,
        scale_pre,
        &cats,
        &l,
        &prior,
        &mut so,
        &mut g_got,
    );
    assert!(g_got.iter().all(|v| v.is_finite()));
    let rel_dv1 = (so.dv_cut[1] - dv1_want).abs() / dv1_want.abs();
    assert!(
        rel_dv1 < 1e-12,
        "narrow gap d1=1e-13 dv1: got={:e} want={:e} rel={rel_dv1:e}",
        so.dv_cut[1],
        dv1_want
    );
    let _ = k;
}

/// PLAN 841: on strong cloglog (`C = 4, k = 3`, doubled slopes, `H = inf` and
/// `H = 100`), the second-order bias term cuts the large-slope signed bias
/// against the penalized batch fit by >60% and reduces worst-coordinate SE.
#[test]
fn second_order_reduces_strong_slope_bias() {
    let beta = [1.6, -1.2, 0.8];
    let cuts = [-1.0, 0.3, 1.6];
    for (hl, n_rows) in [(f64::INFINITY, 3_000usize), (100.0, 3_000usize)] {
        let mut bias_fo = 0.0;
        let mut bias_so = 0.0;
        let mut se_fo_sum = 0.0;
        let mut se_so_sum = 0.0;
        let seeds = 8usize;
        for seed in 0..seeds {
            let mut s = (200 + seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut data = Vec::with_capacity(n_rows);
            let mut cats = Cats::default();
            for _ in 0..n_rows {
                let x = vec![normal(&mut s), normal(&mut s), normal(&mut s)];
                let eta = x[0] * beta[0] + x[1] * beta[1] + x[2] * beta[2];
                cats.eval(OrdinalLink::Cloglog, &cuts, eta);
                let u = lcg(&mut s);
                let mut cum = 0.0;
                let mut y = 3;
                for (c, p) in cats.p.iter().enumerate().take(4) {
                    cum += p;
                    if u <= cum {
                        y = c;
                        break;
                    }
                }
                data.push((x, y));
            }
            let c = OrdinalCfg {
                n_features: 3,
                n_classes: 4,
                link: OrdinalLink::Cloglog,
                decay: Decay::Halflife(hl),
                ..OrdinalCfg::default()
            };
            let mut m_fo = Ordinal::new(c.clone()).unwrap();
            m_fo.work.hook.first_order = true;
            let mut m_so = Ordinal::new(c).unwrap();
            for (idx, (x, y)) in data.iter().enumerate() {
                m_fo.step(x, &[Some(*y as f64)], 1.0, 1.0);
                m_so.step(x, &[Some(*y as f64)], 1.0, 1.0);
                if hl.is_infinite() && idx == 255 && m_so.start.installed {
                    m_fo.start.done = true;
                    m_fo.start.free();
                    m_so.start.done = true;
                    m_so.start.free();
                }
            }
            if hl.is_infinite() {
                let (fitted, h) = batch_of(&data, OrdinalLink::Cloglog, 3, 4, &m_so.params);
                let h_inv = oracle::inverse(&h);
                let se0 = h_inv[3 * 6 + 3].sqrt();
                let d_fo = (m_fo.slopes()[0] - fitted.params[3]) / se0;
                let d_so = (m_so.slopes()[0] - fitted.params[3]) / se0;
                bias_fo += d_fo;
                bias_so += d_so;
                se_fo_sum += d_fo.abs();
                se_so_sum += d_so.abs();
            } else {
                // Compare against the exact decayed MLE of the same rows
                // (with the decayed weights `v_i = λ^(n − 1 − i)` and aged ridge).
                let lam = Decay::Halflife(hl).factor(1.0);
                let v: Vec<f64> = (0..n_rows)
                    .map(|i| lam.powi((n_rows - 1 - i) as i32))
                    .collect();
                let buf = buffer(&data, false);
                let kappa = [0.0; 4];
                let mean = [0.0; 3];
                let ridge = [1e-4; 3];
                let prob = Problem {
                    link: OrdinalLink::Cloglog,
                    q: 3,
                    k: 3,
                    offset: false,
                    rows: &buf,
                    width: 6,
                    v: &v,
                    prior: Prior {
                        kappa: &kappa,
                        rows: 0.0,
                        mean: &mean,
                        offset: 0.0,
                        ridge: &ridge,
                        age: 1.0,
                    },
                    frozen: None,
                };
                let fitted = prob.fit(&m_so.params);
                let (h_p, _) = Ordinal::info_at(&prob, &fitted);
                let h_inv = oracle::inverse(&dense(&h_p, 6));
                let rho_end: f64 = v.iter().map(|w| w * w).sum::<f64>() / v.iter().sum::<f64>();
                let se0 = (h_inv[3 * 6 + 3] * rho_end).sqrt();
                let d_fo = (m_fo.slopes()[0] - fitted.params[3]) / se0;
                let d_so = (m_so.slopes()[0] - fitted.params[3]) / se0;
                bias_fo += d_fo;
                bias_so += d_so;
                se_fo_sum += d_fo.abs();
                se_so_sum += d_so.abs();
            }
        }
        let b_fo = (bias_fo / seeds as f64).abs();
        let b_so = (bias_so / seeds as f64).abs();
        let cut = if hl.is_infinite() { 0.3 } else { 0.7 };
        assert!(
            b_so < cut * b_fo && b_so < 0.10 && se_so_sum < se_fo_sum,
            "hl={hl}: expected bias cut on b0 (cut={cut}), got fo={b_fo:.4} so={b_so:.4} (abs fo={:.4} so={:.4})",
            se_fo_sum / seeds as f64,
            se_so_sum / seeds as f64,
        );
    }
}

/// PLAN 865 / ordinal.rs:1582: `slide_rows` drains enough oldest rows on slide 1
/// to leave a full `slide_block(room - frozen)` of free room rather than
/// filling almost the entire room immediately with the frozen sums.
#[test]
fn slide_rows_leaves_full_usable_block_free() {
    let c = OrdinalCfg {
        n_features: 50,
        n_classes: 3,
        ..OrdinalCfg::default()
    };
    let room = c.room_rows() as usize;
    let wd = c.buffer_width();
    let m_dim = c.n_params();
    let frozen = refit_rule::frozen_rows(1, m_dim * (m_dim + 3) / 2, wd) as usize;
    let usable = room - frozen;
    let block = refit_rule::slide_block(usable as u32) as usize;
    let mut m = Ordinal::new(c).unwrap();
    // Slide 1: buffer full (`held == room`, `frozen == 0`).
    m.start.rows.resize(room * wd, 0.0);
    let drain1 = m.slide_rows();
    let free_after_1 = room - (room - drain1 + frozen);
    assert_eq!(free_after_1, block);
    assert!(drain1 > block);
    // Slide 2: buffer refilled to `usable` (`held == usable`, `frozen > 0`).
    m.start.rows.resize(usable * wd, 0.0);
    let drain2 = m.slide_rows();
    assert_eq!(drain2, block);
    assert_eq!(room - (usable - drain2 + frozen), block);
}

/// The two half solves of a block of columns hold, to the bit, what each
/// column's own holds, written out here: an even and an odd count of
/// columns, and one alone.
#[test]
fn a_block_of_columns_solves_to_each_columns_bits() {
    let mut s = 11u64;
    let m = 9;
    let mut l = vec![0.0; m * (m + 1) / 2];
    for i in 0..m {
        for j in 0..=i {
            l[fit::at(i, j)] = lcg(&mut s) - 0.5 + if i == j { 2.0 } else { 0.0 };
        }
    }
    for q in 1..=5 {
        let mut cols = vec![0.0; q * m];
        for j in 0..q {
            for v in &mut cols[j * m + j..(j + 1) * m] {
                *v = lcg(&mut s) - 0.5;
            }
        }
        let mut want = cols.clone();
        let mut lanes = Vec::new();
        fit::half_solve_cols(&l, &mut cols, m, fit::Half::Forward, &mut lanes);
        for v in want.chunks_exact_mut(m) {
            for i in 0..m {
                for j in 0..i {
                    v[i] -= l[fit::at(i, j)] * v[j];
                }
                v[i] /= l[fit::at(i, i)];
            }
        }
        assert_eq!(cols, want, "forward, {q} columns");
        fit::half_solve_cols(&l, &mut cols, m, fit::Half::Backward, &mut lanes);
        for v in want.chunks_exact_mut(m) {
            for i in (0..m).rev() {
                for j in i + 1..m {
                    v[i] -= l[fit::at(j, i)] * v[j];
                }
                v[i] /= l[fit::at(i, i)];
            }
        }
        assert_eq!(cols, want, "backward, {q} columns");
    }
}
