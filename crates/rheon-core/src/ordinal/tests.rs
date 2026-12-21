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
fn rows(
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
            // The information against the outer products of the full scores.
            let m = theta.len() + x.len();
            let mut gram = vec![0.0; m * (m + 1) / 2];
            fit::add_info(&cats, &x, 2.5, &mut gram);
            let mut s = Vec::new();
            let mut want = vec![0.0; m * m];
            for c in 0..=theta.len() {
                fit::full_score(&cats, c, &x, &mut s);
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
    // A step that would carry the second threshold past the third.
    fit::apply_step(&a, &[0.0, 5.0, 0.0, 1.0], 3, 1.0, &mut out);
    fit::thresholds_into(&out[..3], &mut theta);
    assert!(theta.windows(2).all(|w| w[0] < w[1]), "{theta:?}");
    assert_eq!(out[3], 1.7);
    // A small step is the additive one to first order.
    fit::apply_step(&a, &[1e-7, 2e-7, -1e-7, 0.0], 3, 1.0, &mut out);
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
            // second opens.
            let d = [0.3, -1.5, 0.2, 0.4, -0.3];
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
        let mut b = Vec::new();
        fit::thresholds_into(&fitted.params[..3], &mut b);
        b.extend_from_slice(&fitted.params[3..]);
        let mut rec = m.thresholds();
        rec.extend_from_slice(m.slopes());
        let gap: Vec<f64> = rec.iter().zip(&b).map(|(r, f)| r - f).collect();
        let l = oracle::quad_form(&oracle::inverse(&oracle::inverse(&h)), &gap)
            .max(0.0)
            .sqrt();
        assert!(l < 0.1, "{link:?}: {l} {rec:?} {b:?}");
        let cov = oracle::inverse(&h);
        let truth: Vec<f64> = theta.iter().chain(&beta).copied().collect();
        for e in 0..5 {
            let z = (b[e] - truth[e]) / cov[e * 5 + e].sqrt();
            assert!(z.abs() < 4.0, "{link:?} {e}: {z}");
        }
    }
}

/// Before a try installs a fit whose rows identify the levels every
/// prediction is withheld as not identified; after, a row the gate withholds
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
        let before = m.reports();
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
/// a finite fit: the prior holds both. A first or last class no row takes
/// leaves its threshold on the prior alone, and every prediction is
/// withheld.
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
    assert!(out.iter().all(|s| s.pred.iter().all(|p| p.is_nan())));
    let read = m.predict(&[0.0, 0.0], 0.0);
    assert!(read.pred.iter().all(|p| p.is_nan()));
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
    let mut b = Vec::new();
    fit::thresholds_into(&fitted.params[..q], &mut b);
    b.extend_from_slice(&fitted.params[q..]);
    let mut rec = m.thresholds();
    rec.extend_from_slice(m.slopes());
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
            assert!(m.gate_passes(x, &mut fresh) == m.gate_passes(x, &mut m.work.clone()));
            let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&fresh.read_l), bits(&m.work.read_l), "{link:?}");
            checked += 1;
        }
        assert!(checked > 500, "{link:?}: {checked}");
    }
}
