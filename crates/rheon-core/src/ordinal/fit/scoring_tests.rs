//! A row's categories and the prior that reads them.

use super::*;

/// A middle class whose two thresholds sit in one tail takes its probability
/// from that tail's two values, wherever `η` is, so that it keeps its digits.
/// `P = F(u_b) − F(u_a)` with `u = θ − η`: at `u = (−44, −39)` it is
/// `e^−39 (1 − e^−5)` to the doubles (`F(u) = e^u` less `e^2u`, a `1e-17`
/// part), and `(39, 44)` is its mirror image. `1 − F(u_a) − S(u_b)` there
/// is no digit of it.
#[test]
fn a_class_between_two_thresholds_in_one_tail_keeps_its_digits() {
    let want = -39.0 + (-(-5.0_f64).exp()).ln_1p();
    for (theta, eta) in [([-45.0, -40.0], -1.0), ([40.0, 45.0], 1.0)] {
        let mut cats = Cats::default();
        cats.eval(OrdinalLink::Logit, &theta, eta);
        assert!(
            (cats.logp[1] - want).abs() < 1e-13,
            "{theta:?} {eta}: {} {want}",
            cats.logp[1]
        );
    }
}

/// A prior that holds no class (no top-up) is its ridge alone: it reads no
/// categories at the mean row.
#[test]
fn a_prior_holding_no_class_reads_no_categories() {
    let prior = Prior {
        kappa: &[0.0, 0.0, 0.0],
        rows: 5.0,
        mean: &[1.0],
        offset: 0.0,
        ridge: &[3.0],
        age: 0.5,
    };
    let mut cats = Cats::default();
    let got = prior.log(OrdinalLink::Logit, &[-1.0, 1.0], &[2.0], &mut cats);
    assert_eq!(got, -3.0);
    assert!(cats.logp.is_empty() && cats.p.is_empty(), "{cats:?}");
}

/// Rows of one feature and three classes, `[x, y, w, D]`, from a fixed
/// stream.
fn three_classes(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut rows = Vec::new();
    for _ in 0..n {
        let x = 4.0 * next() - 2.0;
        let y = ((3.0 * next() + 0.4 * x).max(0.0) as usize).min(2);
        rows.extend_from_slice(&[x, y as f64, 1.0, 1.0]);
    }
    rows
}

/// The fit of `rows`, each of weight `c`, beside a prior that weighs
/// `3 c` rows: the whole problem `c` times over.
fn fit_at(link: OrdinalLink, rows: &[f64], c: f64, prior_rows: f64) -> Fitted {
    let v = vec![c; rows.len() / 4];
    let kappa = [0.5 * c, 0.5 * c, 0.5 * c];
    let prob = Problem {
        link,
        q: 2,
        k: 1,
        offset: false,
        rows,
        width: 4,
        v: &v,
        prior: Prior {
            kappa: &kappa,
            rows: prior_rows * c,
            mean: &[0.0],
            offset: 0.0,
            ridge: &[0.1 * c],
            age: 1.0,
        },
        frozen: None,
    };
    prob.fit(&[0.0; 3])
}

/// The fit stops on a decrement per unit of its weight, so a problem whose
/// every weight is `c` times another's takes the same passes to the same fit
/// and says it converged.
#[test]
fn heavier_rows_take_the_same_passes_and_converge() {
    for (link, n, seed) in [
        (OrdinalLink::Cloglog, 40, 7),
        (OrdinalLink::Probit, 400, 17),
    ] {
        let rows = three_classes(n, seed);
        let unit = fit_at(link, &rows, 1.0, 3.0);
        assert!(unit.converged, "{link:?}");
        for c in [1e-4, 1e4, 1e8] {
            let got = fit_at(link, &rows, c, 3.0);
            assert_eq!(
                (got.converged, got.passes),
                (true, unit.passes),
                "{link:?} {c:e}"
            );
        }
    }
}

/// The weight a decrement is read per is the rows' and the prior's: rows of
/// less weight than the prior's still converge.
#[test]
fn rows_lighter_than_the_prior_still_converge() {
    let rows = three_classes(40, 3);
    let got = fit_at(OrdinalLink::Logit, &rows, 1.0, 100.0);
    assert!(got.converged, "{}", got.passes);
}

/// A fit that does not reach its stop takes [`FIT_PASSES`] passes and no
/// more, and says it did not converge. The classes are separable at every
/// scale of a feature that runs down by fours, with no prior to hold the
/// slope: each scale saturates in turn and the slope runs on.
#[test]
fn a_fit_short_of_its_stop_takes_the_most_passes_and_no_more() {
    let rows: Vec<f64> = (0..40)
        .flat_map(|j| {
            let x = 4.0_f64.powi(-j);
            [-x, 0.0, 1.0, 1.0, x, 1.0, 1.0, 1.0]
        })
        .collect();
    let v = vec![1.0; 80];
    let prob = Problem {
        link: OrdinalLink::Logit,
        q: 1,
        k: 1,
        offset: false,
        rows: &rows,
        width: 4,
        v: &v,
        prior: Prior {
            kappa: &[0.0, 0.0],
            rows: 0.0,
            mean: &[0.0],
            offset: 0.0,
            ridge: &[0.0],
            age: 1.0,
        },
        frozen: None,
    };
    let got = prob.fit(&[0.0; 2]);
    assert_eq!((got.passes, got.converged), (FIT_PASSES, false), "{got:?}");
}

/// Far from the optimum, at a decrement well above [`DECREMENT_CONVERGED`]
/// of the fit's weight, a step is judged by the objective's own value, not by
/// its slopes alone.
#[test]
fn a_step_far_from_the_optimum_is_judged_by_the_objective() {
    let rows = three_classes(40, 3);
    OBJECTIVE_READS.set(0);
    let got = fit_at(OrdinalLink::Logit, &rows, 1.0, 3.0);
    let reads = OBJECTIVE_READS.get();
    assert!(
        got.converged && reads >= 2,
        "{reads} reads in {}",
        got.passes
    );
}

/// One exact-step call with no top-up.
struct Step {
    link: OrdinalLink,
    theta: [f64; 2],
    x: [f64; 2],
    beta: [f64; 2],
    d: [f64; 4],
    y: usize,
    w: f64,
    gd: f64,
}

impl Step {
    fn scale(&self, row_info: Option<f64>) -> f64 {
        let eta = self.x[0] * self.beta[0] + self.x[1] * self.beta[1];
        let mut cats = Cats::default();
        cats.eval(self.link, &self.theta, eta);
        let deta = self.x[0] * self.d[2] + self.x[1] * self.d[3];
        let row_info = row_info.unwrap_or_else(|| {
            (0..3)
                .filter(|&c| cats.p[c] > 0.0)
                .map(|c| {
                    let v = along(self.link, &self.theta, eta, &cats, c, deta, &self.d);
                    cats.p[c] * v * v
                })
                .sum()
        });
        let prior = Prior {
            kappa: &[0.0, 0.0, 0.0],
            rows: 1.0,
            mean: &[0.0, 0.0],
            offset: 0.0,
            ridge: &[1.0, 1.0],
            age: 1.0,
        };
        let mut scratch = (Vec::new(), Cats::default(), Cats::default());
        exact_scale(
            self.link,
            &cats,
            &self.theta,
            &self.beta,
            eta,
            &self.x,
            &self.d,
            self.gd,
            row_info,
            self.w,
            self.y,
            &prior,
            &mut scratch,
        )
    }
}

/// A step along which the objective is still rising at its end is taken
/// whole: exactly 1.
#[test]
fn a_step_still_rising_at_its_end_is_taken_whole() {
    let step = Step {
        link: OrdinalLink::Logit,
        theta: [-0.5, 0.5],
        x: [0.7, -0.4],
        beta: [0.2, 0.3],
        d: [0.05, 0.02, 0.03, -0.04],
        y: 1,
        w: 1.0,
        gd: 10.0,
    };
    assert_eq!(step.scale(Some(1e9)), 1.0);
}

/// A direction the objective does not rise along (`g'Δ` not above 0) is not
/// searched: the step is taken whole.
#[test]
fn a_direction_with_no_ascent_is_taken_whole() {
    for gd in [-1.0, 0.0] {
        let step = Step {
            link: OrdinalLink::Logit,
            theta: [-0.5, 0.5],
            x: [0.7, -0.4],
            beta: [0.2, 0.3],
            d: [0.5, 0.2, 1.0, -1.0],
            y: 0,
            w: 1.0,
            gd,
        };
        assert_eq!(step.scale(Some(0.0)), 1.0, "{gd}");
    }
}

/// The reads of `ψ'` over 3,000 seeded steps whose lengths, row weights and
/// `g'Δ` over the length squared lie in the three ranges, for those whose
/// root is inside `(0, 1)`: how many, their mean and their most.
fn reads_of_roots(len: (f64, f64), w: (f64, f64), gd: (f64, f64)) -> (u32, f64, u32) {
    let mut s = 7_u64;
    let mut uniform = move |(lo, hi): (f64, f64)| {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        lo + (hi - lo) * (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let links = [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::Cloglog,
    ];
    let (mut roots, mut reads, mut most) = (0_u32, 0_u32, 0_u32);
    for case in 0..3000 {
        let t0 = uniform((-1.5, -0.5));
        let scale = uniform(len);
        let step = Step {
            link: links[case % 3],
            theta: [t0, t0 + uniform((0.2, 1.2))],
            x: [uniform((-1.5, 1.5)), uniform((-1.5, 1.5))],
            beta: [uniform((-0.7, 0.7)), uniform((-0.7, 0.7))],
            d: std::array::from_fn(|_| scale * uniform((-1.0, 1.0))),
            y: (uniform((0.0, 3.0)) as usize).min(2),
            w: uniform(w),
            gd: uniform(gd) * scale * scale,
        };
        SLOPE_READS.set(0);
        if step.scale(None) < 1.0 {
            let n = SLOPE_READS.get();
            roots += 1;
            reads += n;
            most = most.max(n);
        }
    }
    (roots, f64::from(reads) / f64::from(roots), most)
}

/// The root of `ψ'` is found by regula falsi, which reads it a few times; a
/// bisection to the same width reads it about 40 times. Over the short steps
/// here it takes 15.0 reads a root (1,945 roots, 41 the most).
#[test]
fn the_exact_steps_root_is_found_in_few_reads() {
    let (roots, mean, most) = reads_of_roots((0.1, 3.0), (0.3, 4.0), (0.01, 2.0));
    assert!(roots > 1000, "{roots}");
    assert!(mean < 18.0, "{mean} reads a root, {most} the most");
}

/// Long steps curve `ψ'` so that regula falsi would keep one end for good;
/// halving that end's value when the other moves twice running (Illinois)
/// keeps every root here within 41 reads.
#[test]
fn a_long_steps_root_does_not_stall_at_one_end() {
    let (roots, mean, most) = reads_of_roots((1.0, 10.0), (1.0, 20.0), (2.0, 50.0));
    assert!(roots > 1000, "{roots}");
    assert!(most < 60, "{mean} reads a root, {most} the most");
}
