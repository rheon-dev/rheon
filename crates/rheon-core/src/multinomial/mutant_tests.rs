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

/// The factor of `G + P` is kept from row to row: a step of the recursion
/// writes into the matrix the row before factored, allocating none. A new
/// matrix is made while the old one is alive, so it could not sit where the
/// old one did.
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
    let held = m.work.ld.as_ref().as_ptr();
    for i in 34..60 {
        let (x, y) = row(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
        assert!(m.work.read_ok);
        assert_eq!(m.work.ld.as_ref().as_ptr(), held, "row {i}");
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
