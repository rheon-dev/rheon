//! Tests that pin behaviour a mutation run found no other test holding.

use super::fit::Fitted;
use super::*;
use crate::oracle;

fn sigma(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// Firth's expansion centre at two classes, in `theta = beta_1 - beta_0`:
/// three damped Newton steps, solved with the whole prior curvature `R m` at
/// the mean row, not the top-up's pseudo-rows (0 here, both classes holding
/// more than `R/2` rows):
///
/// ```text
/// g = sum v (y - p) x + mult sum h (1/2 - p) x + (h_f - G_f theta) - (0, ridge theta_1 / 2)
/// H = sum v p (1-p) x x' + G_f + R q (1-q) xbar xbar' + diag(0, ridge / 2),   h = v p (1-p) x'H^-1 x
/// theta <- theta + 0.7 min(1, 2 / |H^-1 g|) H^-1 g
/// ```
///
/// (`ridge = R s`, `s` the feature's spread, `m = 1` at unit weights; `G_f`,
/// `h_f` the frozen rows' sums, `mult` the whole weight over the live rows'
/// once there are any).
struct Firth<'a> {
    xs: &'a [f64],
    ys: &'a [u8],
    v: &'a [f64],
    r: f64,
    mean: f64,
    ridge: f64,
    mult: f64,
    gf: [f64; 4],
    hf: [f64; 2],
    /// Each row's offset of the second class over the first, and its mean.
    off: [f64; 10],
    off_mean: f64,
}

impl Firth<'_> {
    fn centre(&self, start: [f64; 2]) -> [f64; 2] {
        let mut theta = start;
        for _ in 0..3 {
            let p = |x: f64, o: f64| sigma(theta[0] + theta[1] * x + o);
            let q = p(self.mean, self.off_mean);
            let xbar = [1.0, self.mean];
            let mut h = self.gf;
            for ((&x, &v), &o) in self.xs.iter().zip(self.v).zip(&self.off) {
                let (xt, w) = ([1.0, x], v * p(x, o) * (1.0 - p(x, o)));
                for i in 0..2 {
                    for j in 0..2 {
                        h[2 * i + j] += w * xt[i] * xt[j];
                    }
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    h[2 * i + j] += self.r * q * (1.0 - q) * xbar[i] * xbar[j];
                }
            }
            h[3] += self.ridge / 2.0;
            let mut g = [
                self.hf[0] - self.gf[0] * theta[0] - self.gf[1] * theta[1],
                self.hf[1]
                    - self.gf[2] * theta[0]
                    - self.gf[3] * theta[1]
                    - self.ridge * theta[1] / 2.0,
            ];
            for (((&x, &y), &v), &o) in self.xs.iter().zip(self.ys).zip(self.v).zip(&self.off) {
                let (xt, pi) = ([1.0, x], p(x, o));
                let lev = v * pi * (1.0 - pi) * oracle::quad_form(&h, &xt);
                for i in 0..2 {
                    g[i] += (v * (f64::from(y) - pi) + self.mult * lev * (0.5 - pi)) * xt[i];
                }
            }
            let step = oracle::solve(&h, &g);
            let damp = 0.7 * (2.0 / step[0].hypot(step[1])).min(1.0);
            theta = [theta[0] + damp * step[0], theta[1] + damp * step[1]];
        }
        theta
    }
}

const XS: [f64; 10] = [0.3, -1.2, 0.8, 2.0, -0.4, 1.1, -2.2, 0.6, -0.9, 1.7];
const YS: [u8; 10] = [0, 0, 1, 1, 0, 1, 0, 1, 1, 1];

/// The slide's expansion centre is Firth's ([`Firth`]) on the live rows at
/// their own weights, the whole weight over the live rows' (`mult`)
/// counting only once rows are frozen, whose sums then join both `g` and
/// `H`.
#[test]
fn the_slides_expansion_centre_is_firths_under_the_whole_prior_curvature() {
    let r = 4.0;
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 2,
        ridge: r,
        ..MultinomialCfg::default()
    })
    .unwrap();
    for (&x, &y) in XS.iter().zip(&YS) {
        m.step(&[x], &[Some(f64::from(y))], 1.0, 1.0);
    }
    assert_eq!(m.buffered(), 10, "no try yet: every row is held");

    let n = XS.len() as f64;
    let mean = XS.iter().sum::<f64>() / n;
    let ridge = r * XS.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let start = [0.2, 1.5];
    let fitted = Fitted {
        params: vec![
            -start[0] / 2.0,
            -start[1] / 2.0,
            start[0] / 2.0,
            start[1] / 2.0,
        ],
        grams: Vec::new(),
        info: Vec::new(),
        passes: 1,
        converged: true,
    };
    let same = |m: &Multinomial, v: &[f64], oracle: Firth<'_>, what: &str| {
        let got = m.firth_freeze(&fitted, v, &[ridge], &[0.0, 0.0], 1.0);
        let want = oracle.centre(start);
        for e in 0..2 {
            let have = got[2 + e] - got[e];
            assert!(
                (have - want[e]).abs() < 1e-12,
                "{what}, {e}: {have} against {}",
                want[e]
            );
            assert!((got[e] + got[2 + e]).abs() < 1e-12, "centred: {got:?}");
        }
    };
    let oracle = |v, mult, gf, hf| Firth {
        xs: &XS,
        ys: &YS,
        v,
        r,
        mean,
        ridge,
        mult,
        gf,
        hf,
        off: [0.0; 10],
        off_mean: 0.0,
    };
    same(
        &m,
        &[1.0; 10],
        oracle(&[1.0; 10], 1.0, [0.0; 4], [0.0; 2]),
        "live",
    );
    // Live rows lighter than the classes' weight, and nothing frozen: no
    // row has left the buffer that `mult` could stand for.
    same(
        &m,
        &[0.5; 10],
        oracle(&[0.5; 10], 1.0, [0.0; 4], [0.0; 2]),
        "light",
    );

    // Frozen rows, and a whole weight of 25 against the live rows' 10.
    m.start.frozen = 15;
    m.start.frozen_info = vec![2.0, 0.5, 1.5];
    m.start.frozen_score = vec![0.7, -0.4];
    m.class_w = vec![11.0, 14.0];
    let frozen = |mult| oracle(&[1.0; 10], mult, [2.0, 0.5, 0.5, 1.5], [0.7, -0.4]);
    same(&m, &[1.0; 10], frozen(2.5), "frozen");

    // Each row's offsets shift its own logit, and the mean offsets the mean
    // row's.
    let offsets: [[f64; 2]; 10] =
        std::array::from_fn(|i| [(i % 3) as f64 / 4.0, (i % 4) as f64 / 2.0 - 0.5]);
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 2,
        ridge: r,
        offset: true,
        ..MultinomialCfg::default()
    })
    .unwrap();
    for ((&x, &y), o) in XS.iter().zip(&YS).zip(&offsets) {
        m.step(&[x, o[0], o[1]], &[Some(f64::from(y))], 1.0, 1.0);
    }
    assert_eq!(m.buffered(), 10);
    let off = std::array::from_fn(|i| offsets[i][1] - offsets[i][0]);
    let shifted = Firth {
        off,
        off_mean: off.iter().sum::<f64>() / n,
        ..oracle(&[1.0; 10], 1.0, [0.0; 4], [0.0; 2])
    };
    same(&m, &[1.0; 10], shifted, "offsets");
}

/// Firth's expansion centre for any number of classes, on live rows of unit
/// weight with nothing frozen, in the first class's frame: three Newton steps
/// on the score under Jeffreys' prior,
///
/// ```text
/// H = sum M(p) (x) x x' + R M(q) (x) xbar xbar' + (I - 11'/C) (x) diag(ridge),   M(p) = diag(p) - p p'
/// g_c = sum ((y = c) - p_c) x - ridge beta_c + 1/2 sum x sum_ab (dM_ab/deta_c) x' (H^-1)_ab x
/// theta <- theta + 0.7 min(1, 2 / |H^-1 g|) H^-1 g
/// ```
///
/// over the classes after the first, `beta_c` the class's coefficients less
/// the classes' mean. Returns `theta` and the longest step before damping.
fn firth_frame(
    xs: &[Vec<f64>],
    ys: &[usize],
    nc: usize,
    r: f64,
    ridge: &[f64],
    start: &[f64],
) -> (Vec<f64>, f64) {
    let (q, kt) = (nc - 1, ridge.len() + 1);
    let f = q * kt;
    let xt: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| std::iter::once(1.0).chain(x.iter().copied()).collect())
        .collect();
    let xbar: Vec<f64> = (0..kt)
        .map(|j| xt.iter().map(|x| x[j]).sum::<f64>() / xt.len() as f64)
        .collect();
    let mut theta = start.to_vec();
    let mut longest = 0.0_f64;
    for _ in 0..3 {
        let probs = |x: &[f64]| -> Vec<f64> {
            let eta: Vec<f64> = (0..nc)
                .map(|c| {
                    if c == 0 {
                        0.0
                    } else {
                        (0..kt).map(|j| theta[(c - 1) * kt + j] * x[j]).sum()
                    }
                })
                .collect();
            let z: f64 = eta.iter().map(|e| e.exp()).sum();
            eta.iter().map(|e| e.exp() / z).collect()
        };
        let delta = |a: usize, b: usize| f64::from(u8::from(a == b));
        let m = |p: &[f64], a: usize, b: usize| p[a] * (delta(a, b) - p[b]);
        let mut h = vec![0.0; f * f];
        let pq = probs(&xbar);
        for (x, w, p) in xt
            .iter()
            .map(|x| (x, 1.0, probs(x)))
            .chain([(&xbar, r, pq)])
        {
            for a in 0..q {
                for b in 0..q {
                    for i in 0..kt {
                        for j in 0..kt {
                            h[(a * kt + i) * f + b * kt + j] +=
                                w * m(&p, a + 1, b + 1) * x[i] * x[j];
                        }
                    }
                }
            }
        }
        for a in 0..q {
            for b in 0..q {
                for (i, ri) in ridge.iter().enumerate() {
                    h[(a * kt + 1 + i) * f + b * kt + 1 + i] +=
                        (delta(a, b) - 1.0 / nc as f64) * ri;
                }
            }
        }
        let mut g = vec![0.0; f];
        for c in 1..nc {
            for (i, ri) in ridge.iter().enumerate() {
                let mean = (0..q).map(|a| theta[a * kt + 1 + i]).sum::<f64>() / nc as f64;
                g[(c - 1) * kt + 1 + i] -= ri * (theta[(c - 1) * kt + 1 + i] - mean);
            }
        }
        let inverse: Vec<Vec<f64>> = (0..f)
            .map(|j| {
                let unit: Vec<f64> = (0..f).map(|i| delta(i, j)).collect();
                oracle::solve(&h, &unit)
            })
            .collect();
        for (x, &y) in xt.iter().zip(ys) {
            let p = probs(x);
            // V_ab = x' (H^-1)_ab x over the classes after the first.
            let v: Vec<f64> = (0..q * q)
                .map(|ab| {
                    let (a, b) = (ab / q, ab % q);
                    (0..kt)
                        .flat_map(|i| (0..kt).map(move |j| (i, j)))
                        .map(|(i, j)| x[i] * inverse[b * kt + j][a * kt + i] * x[j])
                        .sum()
                })
                .collect();
            for c in 1..nc {
                let mut bias = 0.0;
                for a in 1..nc {
                    for b in 1..nc {
                        let dm = delta(a, b) * p[a] * (delta(a, c) - p[c])
                            - p[a] * p[b] * (delta(a, c) - p[c])
                            - p[a] * p[b] * (delta(b, c) - p[c]);
                        bias += 0.5 * dm * v[(a - 1) * q + b - 1];
                    }
                }
                for j in 0..kt {
                    g[(c - 1) * kt + j] += (delta(y, c) - p[c] + bias) * x[j];
                }
            }
        }
        let step = oracle::solve(&h, &g);
        let norm = step.iter().map(|s| s * s).sum::<f64>().sqrt();
        longest = longest.max(norm);
        let damp = 0.7 * (2.0 / norm).min(1.0);
        for (t, s) in theta.iter_mut().zip(&step) {
            *t += damp * s;
        }
    }
    (theta, longest)
}

/// The centre's Newton steps are Firth's at three classes from a start far
/// enough off that a step is cut to length 2, and at four classes of 24
/// features, whose triangular solves take the class columns two at a time.
#[test]
fn the_slides_expansion_centre_is_firths_at_more_classes() {
    for (k, nc, far, rows) in [(1usize, 3usize, 3.0, 12usize), (24, 4, 0.3, 10)] {
        let r = 4.0;
        let mut m = Multinomial::new(MultinomialCfg {
            n_features: k,
            n_classes: nc,
            ridge: r,
            ..MultinomialCfg::default()
        })
        .unwrap();
        let xs: Vec<Vec<f64>> = (0..rows)
            .map(|i| {
                (0..k)
                    .map(|j| (((3 * i * i + (2 * j + 1) * i + 5 * j) % 13) as f64) / 4.0 - 1.5)
                    .collect()
            })
            .collect();
        let ys: Vec<usize> = (0..rows).map(|i| (i + i / nc) % nc).collect();
        for (x, &y) in xs.iter().zip(&ys) {
            m.step(x, &[Some(y as f64)], 1.0, 1.0);
        }
        assert_eq!(m.buffered() as usize, rows, "no try yet");
        let (q, kt) = (nc - 1, k + 1);
        if k == 24 {
            assert_eq!(fit::tri_strip(q * kt, q), 2);
        }
        let ridge: Vec<f64> = (0..k)
            .map(|j| {
                let mean = xs.iter().map(|x| x[j]).sum::<f64>() / rows as f64;
                r * xs.iter().map(|x| (x[j] - mean).powi(2)).sum::<f64>() / rows as f64
            })
            .collect();
        let start: Vec<f64> = (0..q * kt)
            .map(|i| far * if i % 3 == 0 { 1.0 } else { -0.7 })
            .collect();
        let mut beta = vec![0.0; nc * kt];
        beta[kt..].copy_from_slice(&start);
        fit::center(&mut beta, kt, nc);
        let fitted = Fitted {
            params: beta,
            grams: Vec::new(),
            info: Vec::new(),
            passes: 1,
            converged: true,
        };
        let got = m.firth_freeze(&fitted, &vec![1.0; rows], &ridge, &vec![0.0; nc], 1.0);
        let (want, longest) = firth_frame(&xs, &ys, nc, r, &ridge, &start);
        if far > 1.0 {
            assert!(longest > 2.0, "a step is cut: {longest}");
        }
        for c in 1..nc {
            for j in 0..kt {
                let have = got[c * kt + j] - got[j];
                let want = want[(c - 1) * kt + j];
                assert!(
                    (have - want).abs() < 1e-9,
                    "{nc} classes, class {c}, {j}: {have} against {want}"
                );
            }
        }
    }
}

/// The factor of `G + P` and the second-order term's solves are kept from
/// row to row: a step of the recursion writes into the matrices the row
/// before used, allocating none. A new matrix is made while the old one is
/// alive, so it could not sit where the old one did.
#[test]
fn a_row_of_the_recursion_factors_into_the_matrix_it_holds() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 3,
        ..MultinomialCfg::default()
    })
    .unwrap();
    let row = |i: usize| (((i * 7 % 11) as f64) / 3.0 - 1.5, (i * 5 % 3) as f64);
    // Past the try at 32 learned rows and short of the one at 64, which
    // installs a batch fit in place of a step.
    for i in 0..34 {
        let (x, y) = row(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.start.installed && m.work.read_ok);
    let at = |w: &Work| [&w.ld, &w.rhs, &w.gb, &w.gpb].map(|a| a.as_ref().as_ptr());
    let held = at(&m.work);
    for i in 34..60 {
        let (x, y) = row(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
        assert!(m.work.read_ok);
        assert_eq!(at(&m.work), held, "row {i}");
    }
}

/// Every pivot of the dense factor is held to `1e-12` of its own diagonal,
/// at any scale: a column as far from the one before as `1 - c^2 = 1e-13`
/// is refused on a diagonal of `1e8`, and one at `1 - c^2 = 1/2` is taken on
/// a diagonal of `1e-8`.
#[test]
fn the_dense_factors_pivot_floor_is_a_share_of_the_pivots_own_diagonal() {
    let mut work = crate::solve::CholWork::default();
    let mut factors = |d: f64, gap: f64| {
        let c = (1.0 - gap).sqrt();
        let mut ld = faer::Mat::from_fn(2, 2, |i, j| if i == j { d } else { d * c });
        fit::factor_dense_in_place(&mut ld, &mut Vec::new(), &mut work)
    };
    assert!(
        !factors(1e8, 1e-13),
        "a pivot under the floor at a large scale"
    );
    assert!(factors(1e-8, 0.5), "a sound pivot at a small scale");
}

/// The columns a triangular solve of order `f` takes at once: as many as
/// keep the recursion's products `(f/2) strip (f/2)` within 4096, one at
/// least and never more than there are; past order 128, all of them, `faer`'s
/// blocked product taking over.
#[test]
fn a_solves_strip_is_the_widest_inside_the_small_product() {
    for f in 1..=200usize {
        for ncols in 1..=40usize {
            let half = f.div_ceil(2);
            let want = if f > 128 {
                ncols
            } else {
                (1..=ncols)
                    .rev()
                    .find(|s| half * half * s <= 4096)
                    .unwrap_or(1)
            };
            assert_eq!(fit::tri_strip(f, ncols), want, "f {f}, {ncols} columns");
        }
    }
}

/// Two classes of one feature, not separable.
fn noisy(i: usize) -> (f64, f64) {
    let x = ((i * 7 % 11) as f64) / 3.0 - 1.5;
    (x, ((i * 5 + i / 3) % 2) as f64)
}

/// Where the frozen sums (2 rows' worth here) and a first try's 16 rows do
/// not fit the room, the room commits the converged try; where they just
/// fit, it slides.
#[test]
fn the_room_slides_only_where_the_frozen_sums_fit_beside_a_first_try() {
    for (room, slides) in [(17u64, false), (18, true)] {
        let mut m = Multinomial::new(MultinomialCfg {
            n_features: 1,
            n_classes: 2,
            max_state_bytes: Some(8 * 4 * room),
            ..MultinomialCfg::default()
        })
        .unwrap();
        assert_eq!(u64::from(m.cfg.room_rows()), room);
        for i in 0..room as usize {
            let (x, y) = noisy(i);
            m.step(&[x], &[Some(y)], 1.0, 1.0);
        }
        assert_eq!(m.started(), !slides, "room {room}");
        assert_eq!(m.start.frozen > 0, slides, "room {room}");
    }
}

/// The slide's expansion centre is the try's fit, untouched, where the live
/// rows hold no weight or the weights have no size to read: no step is
/// taken from the prior alone.
#[test]
fn the_slides_expansion_centre_is_the_fit_where_nothing_weighs_it() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 2,
        ridge: 4.0,
        ..MultinomialCfg::default()
    })
    .unwrap();
    for i in 0..10 {
        let (x, y) = noisy(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    let fitted = Fitted {
        params: vec![-0.1, -0.7, 0.1, 0.7],
        grams: Vec::new(),
        info: Vec::new(),
        passes: 1,
        converged: true,
    };
    let weighed = [1.0; 10];
    let mut nothing = [0.0; 10];
    let mut boundless = weighed;
    boundless[0] = f64::INFINITY;
    for (v, unit) in [
        (&nothing, 1.0),
        (&boundless, 1.0),
        (&weighed, 0.0),
        (&weighed, f64::INFINITY),
        (&weighed, f64::NAN),
    ] {
        let got = m.firth_freeze(&fitted, v, &[3.0], &[0.0, 0.0], unit);
        assert_eq!(got, fitted.params, "{v:?} {unit}");
    }
    nothing[0] = 1.0;
    let got = m.firth_freeze(&fitted, &nothing, &[3.0], &[0.0, 0.0], 1.0);
    assert_ne!(got, fitted.params, "one row weighs it");
}

/// A model of `nc` classes and `k` features over `rows` rows of weight 2,
/// halved every `half_life` of them.
fn gated(k: usize, nc: usize, half_life: f64, rows: usize, weight: f64) -> Multinomial {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: k,
        n_classes: nc,
        ridge: 3.0,
        decay: Decay::Halflife(half_life),
        ..MultinomialCfg::default()
    })
    .unwrap();
    for i in 0..rows {
        let x: Vec<f64> = (0..k).map(|j| feature(i, j)).collect();
        // A draw from a softmax in the first features, by a hash of the row.
        let odds: Vec<f64> = (0..nc)
            .map(|c| (1.2 * x[c % k] - 0.6 * x[(c + 1) % k] * (c % 2) as f64).exp())
            .collect();
        let hash = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11;
        let mut at = hash as f64 / (1u64 << 53) as f64 * odds.iter().sum::<f64>();
        let y = odds
            .iter()
            .position(|o| {
                at -= o;
                at < 0.0
            })
            .unwrap_or(nc - 1);
        m.step(&x, &[Some(y as f64)], 1.0, weight);
    }
    assert!(m.start.installed, "a fit to gate");
    m
}

fn feature(i: usize, j: usize) -> f64 {
    (((3 * i * i + (2 * j + 1) * i + 5 * j) % 13) as f64) / 4.0 - 1.5
}

/// The largest standard error over the class contrasts at `x`, and its pair:
///
/// ```text
/// s_ab^2 = u (r v' b + (1 - r) b' P b),   b = H^-1 v,   v = (e_a - e_b) (x) (1, x),   H = G + P
/// P = R m M(q) (x) xbar xbar' + (I - 11'/C) (x) diag(0, R m s),   M(q) = diag(q) - q q'
/// r = d / W,   u = (sum of squared weights) / d
/// ```
///
/// `q` the probabilities of the mean row at the fit the last step read,
/// `G` the learned information, all over the classes after the first.
fn widest_contrast(m: &Multinomial, x: &[f64]) -> (f64, (usize, usize)) {
    let (nc, kt, f) = (m.cfg.n_classes, m.cfg.kt(), m.cfg.n_frame());
    let row = |x: &[f64]| -> Vec<f64> { std::iter::once(1.0).chain(x.iter().copied()).collect() };
    let xbar = row(&m.mean[..m.cfg.n_features]);
    let eta: Vec<f64> = (0..nc)
        .map(|c| (0..kt).map(|j| m.step_at[c * kt + j] * xbar[j]).sum())
        .collect();
    let z: f64 = eta.iter().map(|e| e.exp()).sum();
    let q: Vec<f64> = eta.iter().map(|e| e.exp() / z).collect();
    let weight = m.cfg.ridge * m.unit();
    let delta = |a: usize, b: usize| f64::from(u8::from(a == b));
    let mut p = vec![0.0; f * f];
    for a in 1..nc {
        for b in 1..nc {
            let (ra, rb) = ((a - 1) * kt, (b - 1) * kt);
            for i in 0..kt {
                for j in 0..kt {
                    p[(ra + i) * f + rb + j] =
                        weight * q[a] * (delta(a, b) - q[b]) * xbar[i] * xbar[j];
                }
            }
            for i in 1..kt {
                p[(ra + i) * f + rb + i] +=
                    (delta(a, b) - 1.0 / nc as f64) * weight * m.spread[i - 1];
            }
        }
    }
    let mut h = p.clone();
    for i in 0..f {
        for j in 0..f {
            h[i * f + j] += m.info[fit::at(i.max(j), i.min(j))];
        }
    }
    let total: f64 = m.class_w.iter().sum();
    let (rho, u) = ((m.w_d2 / total).min(1.0), m.class_w2 / m.w_d2);
    let xt = row(x);
    let mut widest = (0.0, (0, 0));
    for b in 1..nc {
        for a in 0..b {
            let v: Vec<f64> = (1..nc)
                .flat_map(|c| xt.iter().map(move |xi| (delta(c, a) - delta(c, b)) * xi))
                .collect();
            let sol = oracle::solve(&h, &v);
            let along: f64 = v.iter().zip(&sol).map(|(v, s)| v * s).sum();
            let sandwich: f64 = (0..f)
                .map(|i| sol[i] * (0..f).map(|j| p[i * f + j] * sol[j]).sum::<f64>())
                .sum();
            let s = (u * (rho * along + (1.0 - rho) * sandwich)).sqrt();
            if s > widest.0 {
                widest = (s, (a, b));
            }
        }
    }
    widest
}

/// The gate serves a row whose widest class contrast has a standard error
/// of at most `max_se`, and no other: at four classes, under a half-life,
/// whichever pair of classes is widest, and at 24 features, whose solves
/// take the class columns two at a time.
#[test]
fn the_gate_cuts_at_the_widest_class_contrasts_standard_error() {
    for (k, rows, points) in [(2usize, 300usize, 60usize), (24, 500, 6)] {
        let mut m = gated(k, 4, 80.0, rows, 2.0);
        assert!(m.w_d2 < m.class_w.iter().sum::<f64>(), "a sandwich term");
        let mut pairs = std::collections::BTreeSet::new();
        for i in 0..points {
            let x: Vec<f64> = (0..k).map(|j| 1.5 * feature(rows + i, j)).collect();
            let (s, pair) = widest_contrast(&m, &x);
            pairs.insert(pair);
            let mut w = Work::default();
            m.cfg.max_se = s * (1.0 + 1e-8);
            assert!(m.gate_passes(&x, &mut w), "k {k}, row {i}: under {s}");
            m.cfg.max_se = s * (1.0 - 1e-8);
            assert!(!m.gate_passes(&x, &mut w), "k {k}, row {i}: over {s}");
        }
        if k == 2 {
            assert!(pairs.iter().any(|p| p.0 == 0), "{pairs:?}");
            assert!(pairs.iter().filter(|p| p.0 > 0).count() > 1, "{pairs:?}");
        }
    }
}

/// The gate's three solves stay where they were put from one row to the
/// next, and a fit that no decay has weighted solves neither of the
/// sandwich's two.
#[test]
fn the_gate_keeps_its_matrices_and_skips_the_sandwich_without_decay() {
    let mut m = gated(2, 3, 80.0, 100, 1.0);
    m.cfg.max_se = 100.0;
    let mut w = Work::default();
    assert!(m.gate_passes(&[0.2, -0.4], &mut w));
    let held = [&w.rhs, &w.gb, &w.gpb].map(|a| a.as_ref().as_ptr());
    for i in 0..5 {
        assert!(m.gate_passes(&[0.1 * f64::from(i), 0.3], &mut w));
        let now = [&w.rhs, &w.gb, &w.gpb].map(|a| a.as_ref().as_ptr());
        assert_eq!(now, held, "row {i}");
    }
    let mut m = gated(2, 3, f64::INFINITY, 100, 1.0);
    m.cfg.max_se = 100.0;
    let mut w = Work::default();
    assert!(m.gate_passes(&[0.2, -0.4], &mut w));
    assert_eq!((w.gb.nrows(), w.gpb.nrows()), (0, 0));
}

/// The bytes reported for the factor are those of the buffers kept from row
/// to row: the factor and its diagonal, the three solves, the second-order
/// term's scratch and, past order 80, faer's; nothing before a fit.
#[test]
fn factor_bytes_counts_the_buffers_a_fit_keeps() {
    for k in [2usize, 27] {
        let empty = Multinomial::new(MultinomialCfg {
            n_features: k,
            n_classes: 4,
            ..MultinomialCfg::default()
        })
        .unwrap();
        assert_eq!(empty.factor_bytes(), 0);
        let mut m = gated(k, 4, 80.0, 500, 2.0);
        let mut w = std::mem::take(&mut m.work);
        m.cfg.max_se = 100.0;
        assert!(m.gate_passes(&vec![0.1; k], &mut w));
        let f = m.cfg.n_frame();
        let so = &w.so;
        let numbers = w.ld.nrows() * w.ld.ncols()
            + w.diag.len()
            + [&w.rhs, &w.gb, &w.gpb]
                .map(|a| a.nrows() * a.ncols())
                .iter()
                .sum::<usize>()
            + [
                &so.lq,
                &so.ls,
                &so.q_pre,
                &so.p_prime,
                &so.v_mat,
                &so.w_mat,
                &so.c_tr,
                &so.u_buf,
                &so.vp,
                &so.vc,
                &so.mu2,
            ]
            .map(Vec::len)
            .iter()
            .sum::<usize>();
        let faers = crate::solve::cholesky_multinomial_scratch_bytes(f);
        assert_eq!(faers > 0, f > 80);
        assert_eq!(m.factor_bytes(), (8 * numbers + faers) as u64, "k {k}");
    }
}

/// A step cut short stops where the row's own log likelihood, the prior's
/// pseudo-rows' and the rest as a quadratic stop rising along the Newton
/// direction `D = H^-1 g`:
///
/// ```text
/// psi'(t) = g'D - t h0 + w (p(0) - p(t)) . dz + (kappa . dzb) (at 0 less at t)
/// h0 = D' (H - w I(x) - K I(xbar)) D,   dz = D x,   dzb = D xbar,   K = sum kappa
/// ```
///
/// `I(x) = M(p(x)) (x) x x'`, so `H - w I(x) - K I(xbar)` is the past rows'
/// information, the prior's `R m - K` pseudo-rows and the ridge. The row is
/// one the fit is sure against, after a gap that has left it no weight to
/// speak of, and one class has never been seen, so it is topped up.
#[test]
fn a_cut_step_stops_where_the_likelihood_stops_rising_along_it() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 3,
        ridge: 3.0,
        decay: Decay::Halflife(20.0),
        ..MultinomialCfg::default()
    })
    .unwrap();
    for i in 0..300 {
        let x = feature(i, 0);
        let y = usize::from(x + feature(i, 3) / 3.0 > 0.0);
        m.step(&[x], &[Some(y as f64)], 1.0, 1.0);
    }
    assert!(m.start.installed);
    m.start.done = true;
    m.start.free();
    let (nc, kt) = (3, 2);
    let before = m.params.clone();
    let (x, y) = (2.0, 0usize);
    m.step(&[x], &[Some(y as f64)], 90.0, 1.0);
    assert_eq!(m.work.restarts, 0);

    let w = &m.work;
    let d = &w.d;
    let moved: Vec<f64> = m.params.iter().zip(&before).map(|(a, b)| a - b).collect();
    let along: f64 = d.iter().map(|d| d * d).sum();
    let t = moved.iter().zip(d).map(|(u, d)| u * d).sum::<f64>() / along;
    assert!(t > 0.0 && t < 0.9, "a cut step: {t}");
    for (u, d) in moved.iter().zip(d) {
        assert!((u - t * d).abs() < 1e-9, "along the direction");
    }

    let row = |x: f64| [1.0, x];
    let dot = |c: usize, p: &[f64], x: &[f64; 2]| p[c * kt] * x[0] + p[c * kt + 1] * x[1];
    let probs = |eta: &[f64]| -> Vec<f64> {
        let z: f64 = eta.iter().map(|e| e.exp()).sum();
        eta.iter().map(|e| e.exp() / z).collect()
    };
    let at = |x: &[f64; 2], t: f64| {
        probs(
            &(0..nc)
                .map(|c| dot(c, &before, x) + t * dot(c, d, x))
                .collect::<Vec<_>>(),
        )
    };
    let (xt, xbar) = (row(x), row(m.mean[0]));
    let dz: Vec<f64> = (0..nc).map(|c| dot(c, d, &xt)).collect();
    let dzb: Vec<f64> = (0..nc).map(|c| dot(c, d, &xbar)).collect();
    let kappa = &w.kappa;
    let total: f64 = kappa.iter().sum();
    assert!(total > 0.0, "a class is topped up: {kappa:?}");
    let by = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();

    // The direction in the first class's frame.
    let frame: Vec<f64> = (1..nc)
        .flat_map(|c| (0..kt).map(move |j| (c, j)))
        .map(|(c, j)| d[c * kt + j] - d[j])
        .collect();
    let f = frame.len();
    let gd = by(&w.g[kt..], &frame);
    // D' G D of the information after the row, less the row's own.
    let mut past: f64 = (0..f)
        .flat_map(|i| (0..f).map(move |j| (i, j)))
        .map(|(i, j)| frame[i] * m.info[fit::at(i.max(j), i.min(j))] * frame[j])
        .sum();
    let spread_of = |p: &[f64], by: &[f64]| {
        let mean: f64 = (0..nc).map(|c| p[c] * by[c]).sum();
        (0..nc).map(|c| p[c] * (by[c] - mean).powi(2)).sum::<f64>()
    };
    past -= spread_of(&at(&xt, 0.0), &dz);
    let weight = m.cfg.ridge * m.unit();
    let ridge = weight * m.spread[0];
    let pseudo = (weight - total) * spread_of(&at(&xbar, 0.0), &dzb);
    let penalty: f64 = (0..nc).map(|c| ridge * d[c * kt + 1].powi(2)).sum();
    let h0 = past + pseudo + penalty;

    let row_part = dz[y] - by(&at(&xt, t), &dz) - (dz[y] - by(&at(&xt, 0.0), &dz));
    let top_part = total * (by(&at(&xbar, 0.0), &dzb) - by(&at(&xbar, t), &dzb));
    let slope = gd - t * h0 + row_part + top_part;
    assert!(
        slope.abs() < 1e-8 * gd,
        "psi'({t}) = {slope}, against g'D = {gd}"
    );
}

/// A restored state is refused where the frozen sums are the wrong shape,
/// where a committed start still holds rows, and where the rows and the
/// frozen sums together pass the room; at the room exactly it is taken.
#[test]
fn a_restored_start_is_held_to_its_shape_and_its_room() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 2,
        max_state_bytes: Some(8 * 4 * 40),
        ..MultinomialCfg::default()
    })
    .unwrap();
    assert_eq!(m.cfg.room_rows(), 40);
    m.start.frozen = 30;
    m.start.frozen_info = vec![1.0; 3];
    m.start.frozen_score = vec![0.0; 2];
    let held = m.frozen_room() as usize;
    assert!(held >= 2, "{held}");
    let fill = |m: &mut Multinomial, rows: usize| {
        m.start.rows = [0.5, 1.0, 1.0, 1.0].repeat(rows);
    };
    fill(&mut m, 40 - held);
    assert!(m.check_restored().is_ok(), "at the room");
    fill(&mut m, 40 - held + 1);
    assert!(m.check_restored().is_err(), "past the room");
    fill(&mut m, 4);
    m.start.frozen_info.push(1.0);
    assert!(m.check_restored().is_err(), "the frozen sums' shape");
    m.start.frozen_info.pop();
    assert!(m.check_restored().is_ok());
    m.start.done = true;
    assert!(m.check_restored().is_err(), "a committed start holds rows");
}

/// The second-order term shifts no score where the row or the prior share
/// cannot be weighed, and none where the row is all but all the information
/// there is. With one coefficient and two classes, `S = 1 - w p (1 - p) x^2 /
/// H` is one number, the prior's share of `H`: at `S` near `1e-14` its factor
/// is under the `1e-6` it is held to, though the variance before the row,
/// `x^2 / (H - w p (1 - p) x^2)`, is as good as any.
#[test]
fn the_second_order_term_is_left_out_where_it_cannot_be_read() {
    let params = vec![-0.25, 0.25];
    let kappa = vec![0.0; 2];
    let prior = Prior {
        weight: 1e-3,
        kappa: &kappa,
        age: 1.0,
        mean: &[0.2],
        off: &[],
        ridge: &[1e-3],
    };
    // Whether the term moves the score of a row at `x = 1`, the factor being
    // of `w0 p (1 - p) + P`.
    let shifted = |w0: f64, weight: f64, scale: f64| {
        let mut work = Work::default();
        augment(false, &[1.0], &mut work.xt);
        fit::softmax(&params, 1, &work.xt, &[], &mut work.z, &mut work.p);
        let mut info = vec![0.0; 1];
        fit::add_full_info(&work.p, &work.xt, w0, &mut info);
        assert!(fit::factor_dense(
            &info,
            &prior,
            false,
            &params,
            1,
            1,
            &mut work.s,
            &mut work.ld,
            &mut work.diag,
            &mut work.chol_work,
        ));
        work.ridge = vec![1e-3];
        work.g = vec![0.0; 2];
        apply_second_order(prior.weight, false, 1, 2, 1, weight, scale, &mut work);
        work.g.iter().any(|g| *g != 0.0)
    };
    assert!(shifted(50.0, 1.0, 0.8), "a row beside information");
    assert!(!shifted(50.0, -1.0, 0.8), "a row of weight below 0");
    assert!(!shifted(50.0, 1.0, -0.8), "a prior share below 0");
    assert!(!shifted(3e11, 3e11, 0.8), "a row all but all there is");
}

/// A row that outweighs all before it (`held + w == w`) reads its variance
/// at the last step's own weight, `V = unit (Q - C' P' C)`, not at the share
/// `u r` of a history that rounds to nothing beside it.
#[test]
fn a_row_that_outweighs_the_history_reads_its_variance_at_the_last_unit() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 3,
        ridge: 1e-6,
        decay: Decay::Halflife(50.0),
        ..MultinomialCfg::default()
    })
    .unwrap();
    for i in 0..300 {
        let x = feature(i, 0);
        let y = usize::from(x + feature(i, 3) / 3.0 > 0.0) + usize::from(i % 7 == 0);
        m.step(&[x], &[Some(y as f64)], 1.0, 2.0);
    }
    assert!(m.start.installed);
    m.start.done = true;
    m.start.free();
    let unit = m.unit();
    let share = m.class_w2 / m.w_d2 * (m.w_d2 / m.class_w.iter().sum::<f64>()).min(1.0);
    assert!((share - unit).abs() > 0.5, "{share} against {unit}");
    m.step(&[0.0], &[Some(1.0)], 1.0, 1e20);
    let so = &m.work.so;
    let (q, c) = (2usize, &so.c_tr);
    let mut pc = vec![0.0; q];
    fit::sym_mul(&so.p_prime, &c[..q], &mut pc);
    let prior: f64 = c[..q].iter().zip(&pc).map(|(a, b)| a * b).sum();
    let got = so.v_mat[0] / (so.q_pre[0] - prior);
    assert!((got - unit).abs() < 1e-12, "{got} against {unit}");
}

/// A row learned late enters the squared-decay sum once more decayed: its
/// weight times the decay it has already taken.
#[test]
fn a_late_rows_weight_is_aged_in_the_squared_decay_sum() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 2,
        ..MultinomialCfg::default()
    })
    .unwrap();
    for i in 0..10 {
        let (x, y) = noisy(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    let before = m.w_d2;
    m.hold_row_age(0.25);
    m.step(&[0.4], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.w_d2, before + 0.25);
    m.step(&[-0.4], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.w_d2, before + 1.25, "the age is held for one row");
}

/// Where zero-weight rows age a history until its squared-decay sum `Σ λ²ᵃ w`
/// underflows to 0 while its rows still weigh more than the next one, the row
/// reads its variance at the last step's own weight, `V = unit (Q - C' P' C)`,
/// as a history without that sum must: the share `u ρ` would be `∞ · 0`, and
/// the second-order term would be left out. The last row's weight, `1e-113`,
/// is under `WEIGHT_FLOOR`, which the plumbing reads as missing; the core
/// takes it, and the test needs it.
#[test]
fn a_history_with_no_squared_decay_sum_reads_its_variance_at_the_last_unit() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 2,
        ridge: 1e-250,
        decay: Decay::Halflife(1.0),
        ..MultinomialCfg::default()
    })
    .unwrap();
    for i in 0..600 {
        let (x, y) = noisy(i);
        m.step(&[x], &[Some(y)], 0.0, 1e100);
    }
    assert!(m.start.installed);
    m.start.done = true;
    m.start.free();
    // 1e-215 in all, on rows of no weight, which age the sums alone.
    for lam in [1e-100_f64, 1e-100, 1e-15] {
        m.step(&[0.0], &[Some(1.0)], -lam.log2(), 0.0);
    }
    assert!(
        m.w_d2 == 0.0 && m.class_w2 > 0.0,
        "{} {}",
        m.w_d2,
        m.class_w2
    );
    let unit = m.unit();
    m.work.so.v_mat.fill(f64::NAN);
    m.step(&[0.3], &[Some(1.0)], 0.0, 1e-113);
    let so = &m.work.so;
    let mut pc = vec![0.0; 1];
    fit::sym_mul(&so.p_prime, &so.c_tr[..1], &mut pc);
    let got = so.v_mat[0] / (so.q_pre[0] - so.c_tr[0] * pc[0]);
    assert!((got / unit - 1.0).abs() < 1e-12, "{got} against {unit}");
}

/// A factor on every weight moves no fit, down to weights whose squares
/// underflow to 0: at `2^-540` a row each, the sum of the squared weights is
/// 0, the variance is read at the last step's own weight and the
/// coefficients are those of weight 1, to the rounding of 60 rows' steps
/// (6e-12 of them; leaving the second-order term out moves them by 1e-3).
/// The weight is far under `WEIGHT_FLOOR`, which the plumbing reads as
/// missing; the core takes it, and only there do the squares underflow.
#[test]
fn weights_whose_squares_underflow_fit_as_weights_of_one() {
    let run = |weight: f64| {
        let mut m = Multinomial::new(MultinomialCfg {
            n_features: 1,
            n_classes: 3,
            ridge: 1e-6,
            decay: Decay::Halflife(50.0),
            ..MultinomialCfg::default()
        })
        .unwrap();
        for i in 0..60 {
            let x = feature(i, 0);
            let y = usize::from(x + feature(i, 3) / 3.0 > 0.0) + usize::from(i % 7 == 0);
            m.step(&[x], &[Some(y as f64)], 1.0, weight);
        }
        assert!(m.start.installed);
        (m.class_w2, m.params.clone())
    };
    let (_, one) = run(1.0);
    let (squares, tiny) = run(2f64.powi(-540));
    assert_eq!(squares, 0.0);
    for (a, b) in tiny.iter().zip(&one) {
        assert!((a - b).abs() <= 1e-10 * (1.0 + b.abs()), "{a} against {b}");
    }
}
