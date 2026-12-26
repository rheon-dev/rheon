//! A decay of the estimate (PLAN 767): the step against Ljung and
//! Söderström's recursive prediction error with a forgetting factor, written
//! out by hand from the book's equations; the start's forward weights
//! against the decayed weights summed explicitly; `n_eff` and each target's
//! weight against their decayed sums (hard rule 8); the return to the start
//! on both sides of its condition; the projection into the invertible
//! region on both sides; a change of the true parameters tracked; and a save
//! at every row continuing to the bit.

// Index loops over a matrix's rows and columns read plainest as indices.
#![allow(clippy::needless_range_loop)]

use super::est::{self, Buffer, Shape};
use super::est_tests::{estimated, normal, opened, params, simulate, some};
use super::*;
use crate::model::OnlineModel;

/// `estimated`'s settings with the transforms as given and a decay.
fn decayed(
    order: [usize; 3],
    seasonal_order: [usize; 4],
    k: usize,
    decay: Decay,
    transforms: bool,
) -> SarimaCfg {
    SarimaCfg {
        decay,
        estimate: Some(SarimaEstimate {
            enforce_stationarity: transforms,
            enforce_invertibility: transforms,
            ..SarimaEstimate::default()
        }),
        ..estimated(order, seasonal_order, k)
    }
}

/// An ARMA(p, q) series about 0 (`simulate`'s level taken back off).
fn arma(ar: &[f64], ma: &[f64], n: usize, seed: u64) -> Vec<f64> {
    let truth = params(ar, ma, &[], &[], 1.0);
    simulate([ar.len(), 0, ma.len()], [0, 0, 0, 0], &truth, &[], n, seed)
        .iter()
        .map(|v| v - 10.0)
        .collect()
}

/// Whether `1 + c_1 B + c_2 B^2` (`c` of length at most 2) has its roots
/// outside the unit circle: the stability triangle, written for this test
/// rather than read from the model's step-down test.
fn invertible_by_hand(c: &[f64]) -> bool {
    match *c {
        [] => true,
        [c1] => c1.abs() < 1.0,
        [c1, c2] => c2.abs() < 1.0 && c2 - c1 > -1.0 && c2 + c1 > -1.0,
        _ => unreachable!("the test's orders"),
    }
}

/// Whether `1 - phi_1 B - phi_2 B^2` is stationary: the same triangle on
/// `-phi`.
fn stationary_by_hand(phi: &[f64]) -> bool {
    invertible_by_hand(&phi.iter().map(|v| -v).collect::<Vec<_>>())
}

/// Ljung and Söderström's recursive prediction error method with a
/// forgetting factor for an ARMA(p, q) (*Theory and Practice of Recursive
/// Identification*, 1983, the RPEM for an ARMAX with no input), written
/// from the book: with the decayed weight `V' = f V + w` and `gamma = w /
/// V'`,
///
/// ```text
/// eps_t   = z_t - sum phi_i z_{t-i} - sum theta_j ebar_{t-j}       (a priori)
/// psi_t   = (u_{t-1}, ..., u_{t-p}, r_{t-1}, ..., r_{t-q})
/// R'      = R + gamma (psi psi' - R)
/// par'    = par + gamma R'^{-1} psi eps,  not taken where it leaves the region
/// sigma2' = sigma2 + gamma (eps^2 - sigma2)
/// ebar_t  = z_t - sum phi'_i z_{t-i} - sum theta'_j ebar_{t-j}     (a posteriori)
/// u_t     = z_t - sum theta'_j u_{t-j},   r_t = ebar_t - sum theta'_j r_{t-j}
/// ```
///
/// with `R'^{-1} psi` solved by faer's partial-pivot LU (`crate::oracle`),
/// which shares nothing with the model's Cholesky. The region is the book's
/// stability region: `C(B)` invertible, and `A(B)` stationary where that is
/// enforced (`ar`).
struct Rpem {
    p: usize,
    ar: bool,
    par: Vec<f64>,
    r: Vec<f64>,
    v: f64,
    sigma2: f64,
    /// Newest last: `z`, `ebar`, `u`, `r`.
    z: Vec<f64>,
    e: Vec<f64>,
    u: Vec<f64>,
    rr: Vec<f64>,
    /// Steps refused by the projection.
    refused: usize,
}

impl Rpem {
    fn lag(ring: &[f64], i: usize) -> f64 {
        ring[ring.len() - i]
    }

    fn predict(&self, par: &[f64]) -> f64 {
        let (phi, theta) = par.split_at(self.p);
        let mut s = 0.0;
        for (i, a) in phi.iter().enumerate() {
            s += a * Self::lag(&self.z, i + 1);
        }
        for (j, c) in theta.iter().enumerate() {
            s += c * Self::lag(&self.e, j + 1);
        }
        s
    }

    /// One observed row: the a-priori prediction, then the update.
    fn row(&mut self, z: f64, w: f64, f: f64) -> f64 {
        let n = self.par.len();
        let q = n - self.p;
        let z_hat = self.predict(&self.par);
        let eps = z - z_hat;
        let mut psi = Vec::with_capacity(n);
        psi.extend((1..=self.p).map(|i| Self::lag(&self.u, i)));
        psi.extend((1..=q).map(|j| Self::lag(&self.rr, j)));
        self.v = f * self.v + w;
        let gamma = w / self.v;
        for i in 0..n {
            for j in 0..n {
                self.r[i * n + j] += gamma * (psi[i] * psi[j] - self.r[i * n + j]);
            }
        }
        let rhs: Vec<f64> = psi.iter().map(|v| v * eps).collect();
        let d = crate::oracle::solve(&self.r, &rhs);
        let cand: Vec<f64> = self
            .par
            .iter()
            .zip(&d)
            .map(|(a, b)| a + gamma * b)
            .collect();
        let inside = invertible_by_hand(&cand[self.p..])
            && (!self.ar || stationary_by_hand(&cand[..self.p]));
        if inside {
            self.par = cand;
        } else {
            self.refused += 1;
        }
        self.sigma2 += gamma * (eps * eps - self.sigma2);
        let ebar = z - self.predict(&self.par);
        let theta = &self.par[self.p..];
        let mut u = z;
        let mut r = ebar;
        for (j, c) in theta.iter().enumerate() {
            u -= c * Self::lag(&self.u, j + 1);
            r -= c * Self::lag(&self.rr, j + 1);
        }
        for (ring, v) in [
            (&mut self.z, z),
            (&mut self.e, ebar),
            (&mut self.u, u),
            (&mut self.rr, r),
        ] {
            ring.remove(0);
            ring.push(v);
        }
        z_hat
    }
}

/// The run's start as the hand recursion reads it: a decayed run holds the
/// parameters themselves and `R` in their coordinates, whatever the
/// transforms.
fn rpem_of(run: &est::Run, p: usize, ar: bool) -> Rpem {
    let [z, e, u, _, r, _] = run.rings.history();
    assert!(run.decayed());
    Rpem {
        p,
        ar,
        par: run.x.clone(),
        r: run.rm.clone(),
        v: run.v,
        sigma2: run.sigma2,
        z,
        e,
        u,
        rr: r,
        refused: 0,
    }
}

/// Runs the model and the hand recursion side by side from the model's
/// start: the parameters after every row and each reported prediction
/// within the rounding two different solves of `R` give, and the run's `V`,
/// `R` and `sigma2` at the end. Returns the hand recursion (its refusals)
/// and the rows reported.
fn against_the_hand(c: SarimaCfg, ys: &[f64], w: impl Fn(usize) -> f64) -> (Rpem, usize) {
    let p = c.order[0];
    let ar = c.estimate.unwrap().enforce_stationarity;
    let f = c.decay.portable_factor(1.0);
    let n = ys.len();
    let mut m = Sarima::new(c).unwrap();
    let mut out = Step::default();
    let mut t = 0;
    while m.est[0].run.is_none() {
        m.step_into(&[], &[Some(ys[t])], 1.0, 1.0, &mut out);
        t += 1;
        assert!(t < n / 2, "the start was never accepted");
    }
    let shape = m.cfg.shape().unwrap();
    let start = m.est[0].run.as_ref().unwrap();
    assert!(
        shape.inside(&start.x, &mut Vec::new(), &mut Vec::new()),
        "the start {:?} is outside the region",
        start.x
    );
    let mut hand = rpem_of(start, p, ar);
    let mut reported = 0;
    for t in t..n {
        let w = w(t);
        m.step_into(&[], &[Some(ys[t])], 1.0, w, &mut out);
        let want = hand.row(ys[t], w, f);
        if out.pred[0].is_finite() {
            reported += 1;
            assert!((out.pred[0] - want).abs() < 1e-9, "row {t}");
        }
        let run = m.est[0].run.as_ref().expect("went back to the start");
        for (a, b) in run.x.iter().zip(&hand.par) {
            assert!(
                (a - b).abs() < 1e-9,
                "row {t}: {:?} vs {:?}",
                run.x,
                hand.par
            );
        }
    }
    let run = m.est[0].run.as_ref().unwrap();
    for (a, b) in run.rm.iter().zip(&hand.r) {
        assert!(
            (a - b).abs() < 1e-9 * (1.0 + b.abs()),
            "{:?} vs {:?}",
            run.rm,
            hand.r
        );
    }
    assert!((run.v - hand.v).abs() < 1e-9 * hand.v);
    assert!((run.sigma2 - hand.sigma2).abs() < 1e-9);
    (hand, reported)
}

/// The step after the start is the book's recursion, in the parameters' own
/// coordinates on the default settings (the transforms on) and with them
/// off alike: an ARMA(1,1) and an ARMA(2,1) under a half-life of 150 rows,
/// uneven weights.
#[test]
fn the_step_is_ljung_and_soderstroms_rpem_with_a_forgetting_factor() {
    for transforms in [true, false] {
        for (ar, ma, seed) in [
            (&[0.5][..], &[0.3][..], 31),
            (&[0.5, -0.3][..], &[0.4][..], 32),
        ] {
            let n = 4000;
            let ys = arma(ar, ma, n, seed);
            let h = 150.0;
            let c = decayed(
                [ar.len(), 0, ma.len()],
                [0, 0, 0, 0],
                0,
                Decay::Halflife(h),
                transforms,
            );
            let f = Decay::Halflife(h).portable_factor(1.0);
            let (hand, reported) = against_the_hand(c, &ys, |t| 1.0 + (t % 3) as f64);
            assert!(reported > n / 2, "{ar:?} {ma:?}: {reported} rows reported");
            // `V` settles at the decayed weights' sum: `mean w / (1 - f)`.
            let settled = 2.0 / (1.0 - f);
            assert!(
                (hand.v / settled - 1.0).abs() < 0.01,
                "{} vs {settled}",
                hand.v
            );
        }
    }
}

/// The buffer's weights before the start are the rows' decayed weights,
/// `w_i f(p_now - p_i)`, times the forward scale: on an irregular clock with
/// uneven weights, a step of 0 among them, and the scale brought back down
/// many times by a ceiling of `2^4`. The start never opens here (`max_se`
/// past any fit), so the buffer grows for the whole stream.
#[test]
fn the_buffer_holds_the_decayed_weights_at_the_forward_scale() {
    let n = 600;
    let ys = arma(&[0.5], &[], n, 5);
    let h = 7.0;
    let mut c = decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(h), true);
    c.estimate.as_mut().unwrap().max_se = 1e-9;
    for ceiling in [FORWARD_CEILING, 16.0] {
        TEST_CEILING.with(|cl| cl.set(ceiling));
        let mut m = Sarima::new(c.clone()).unwrap();
        let mut out = Step::default();
        let (mut clock, mut rows) = (0.0, Vec::new());
        for t in 0..n {
            let d = [1.0, 1.0, 0.0, 1.0, 2.0][t % 5];
            let w = 0.5 + (t % 7) as f64 * 0.25;
            clock += d;
            m.step_into(&[], &[Some(ys[t])], d, w, &mut out);
            rows.push((clock, w));
        }
        TEST_CEILING.with(|cl| cl.set(FORWARD_CEILING));
        assert!(m.est[0].run.is_none());
        let e = &m.est[0];
        // Each row buffered, oldest first: a step of 0 takes the next slot
        // (`missing_slots`), so every row is an observed entry.
        // (a step of 2 leaves a slot unobserved, an entry of its own)
        let held: Vec<f64> = e.buf.weight.iter().copied().filter(|w| *w > 0.0).collect();
        assert_eq!(held.len(), rows.len());
        for (got, (p, w)) in held.iter().zip(&rows) {
            let want = w * 0.5_f64.powf((clock - p) / h);
            let got = got / m.est[0].forward;
            assert!(
                (got - want).abs() <= 1e-12 * want.max(1e-300) || want < 1e-290,
                "{got:e} vs {want:e}"
            );
        }
        assert!(m.est[0].forward >= 0.5 && m.est[0].forward < ceiling);
    }
}

/// A buffer scaled down by a power of two (a ceiling of `2^4` against one
/// of `2^64`) is the same buffer: every weight is the same ratio of every
/// other, so the start opens at the same row on the same fit and the run
/// reports the same predictions.
#[test]
fn a_rescaled_buffer_starts_the_same_run() {
    let n = 3000;
    let ys = arma(&[0.6], &[0.3], n, 8);
    let c = decayed([1, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(300.0), true);
    let go = |ceiling: f64| {
        TEST_CEILING.with(|cl| cl.set(ceiling));
        let mut m = Sarima::new(c.clone()).unwrap();
        let preds = super::est_tests::run(&mut m, &some(&ys), &[], &vec![1.0; n]);
        TEST_CEILING.with(|cl| cl.set(FORWARD_CEILING));
        preds
    };
    let (a, b) = (go(FORWARD_CEILING), go(16.0));
    let open = opened(&a).expect("never opened");
    assert_eq!(opened(&b), Some(open));
    let worst = a
        .iter()
        .zip(&b)
        .skip(open)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(worst < 1e-9, "the rescaled run differs by {worst:e}");
}

/// The start's fit of a buffer at forward weights is its fit at the
/// decayed weights themselves: the same parameters, and its `V` over the
/// scale the decayed weights' sum.
#[test]
fn the_start_fits_the_decayed_likelihood() {
    let n = 2500;
    let ys = arma(&[0.6], &[0.3], n, 9);
    let c = decayed([1, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(1500.0), true);
    let shape = c.shape().unwrap();
    let f = Decay::Halflife(1500.0).portable_factor(1.0);
    let (mut fwd, mut exact) = (Buffer::default(), Buffer::default());
    let mut g = 1.0;
    for t in 0..n {
        let w = 1.0 + (t % 4) as f64;
        g /= f;
        fwd.w.push_back(ys[t]);
        fwd.weight.push_back(w * g);
        exact.w.push_back(ys[t]);
        exact.weight.push_back(w * f.powi((n - 1 - t) as i32));
    }
    let a = est::fit(&shape, &fwd, 0.1, 1).expect("forward weights: no start");
    let b = est::fit(&shape, &exact, 0.1, 1).expect("decayed weights: no start");
    for (x, y) in a.par.iter().zip(&b.par) {
        assert!((x - y).abs() < 1e-7, "{:?} vs {:?}", a.par, b.par);
    }
    assert!((a.v / g / b.v - 1.0).abs() < 1e-12);
    assert!((a.sigma2 / b.sigma2 - 1.0).abs() < 1e-9);
}

/// Hard rule 8 under a decay: `n_eff` is every row's weight before this
/// one, decayed to this row's stamp before its own decay; each target's
/// weight is that of its own observed rows, which `min_weight` reads. On an
/// irregular clock (steps of 0, 1 and 3) with uneven weights and a target
/// null on some rows.
#[test]
fn n_eff_and_each_targets_weight_are_the_decayed_sums() {
    let n = 400;
    let ys = arma(&[0.4], &[], n, 4);
    let h = 25.0;
    let c = SarimaCfg {
        n_targets: 2,
        ..decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(h), true)
    };
    let mut m = Sarima::new(c).unwrap();
    let mut out = Step::default();
    let (mut clock, mut rows): (f64, Vec<(f64, f64, bool)>) = (0.0, Vec::new());
    for t in 0..n {
        let d = [1.0, 0.0, 3.0, 1.0][t % 4];
        let w = 0.25 + (t % 5) as f64 * 0.5;
        clock += d;
        let second = t % 6 != 2;
        let at = |rows: &[(f64, f64, bool)], only: bool| -> f64 {
            crate::oracle::sum(
                rows.iter()
                    .filter(|r| !only || r.2)
                    .map(|(p, w, _)| w * 0.5_f64.powf((clock - d - p) / h)),
            )
        };
        let (all, own) = (at(&rows, false), at(&rows, true));
        m.step_into(
            &[],
            &[Some(ys[t]), second.then_some(-ys[t])],
            d,
            w,
            &mut out,
        );
        assert!((out.n_eff - all).abs() <= 1e-12 * all.max(1.0), "row {t}");
        rows.push((clock, w, second));
        // after the row: each target's weight, decayed to this row's stamp
        let mut tn = Vec::new();
        m.target_n_eff_into(&mut tn);
        let own_now = own * 0.5_f64.powf(d / h) + if second { w } else { 0.0 };
        assert!(
            (tn[1] - own_now).abs() <= 1e-12 * own_now.max(1.0),
            "row {t}"
        );
    }
}

/// A run whose decayed weight no longer determines its step goes back to
/// its start, on both sides of `V + w < n w`: an ARMA(1,1), `n = 2`, after
/// its start, given one row of weight `1.1 V` (it restarts: the row is
/// reported from the run, then buffered as the start's first) and, on a
/// twin, `0.9 V` (it steps).
#[test]
fn a_run_the_decay_leaves_underdetermined_goes_back_to_its_start() {
    let n = 3000;
    let ys = arma(&[0.6], &[0.3], n, 21);
    let h = 200.0;
    let c = decayed([1, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(h), true);
    let f = Decay::Halflife(h).portable_factor(1.0);
    let mut m = Sarima::new(c).unwrap();
    let mut out = Step::default();
    let mut t = 0;
    while t < 1500 || m.est[0].run.is_none() {
        m.step_into(&[], &[Some(ys[t])], 1.0, 1.0, &mut out);
        t += 1;
    }
    let v = m.est[0].run.as_ref().unwrap().v * f;
    for (by, restarts) in [(1.1, true), (0.9, false)] {
        let mut twin = m.clone();
        twin.step_into(&[], &[Some(ys[t])], 1.0, by * v, &mut out);
        assert!(out.pred[0].is_finite(), "the row is reported from the run");
        assert_eq!(twin.est[0].run.is_none(), restarts, "weight {by} V");
        if restarts {
            assert_eq!(twin.wait(0), Some(SarimaWait::Buffering));
            assert_eq!(twin.est[0].buf.len(), 1);
            assert_eq!(twin.est[0].forward, 1.0);
            // the target reports nothing until a start is accepted again,
            // which it is, from the rows after
            let rest =
                super::est_tests::run(&mut twin, &some(&ys[t + 1..]), &[], &vec![1.0; n - t - 1]);
            assert!(rest[0].is_nan());
            assert!(opened(&rest).is_some(), "never started again");
        }
    }
}

/// A clock step past the factor's underflow (about 1,075 half-lives)
/// leaves no weight of any row: every target goes back to its start, the
/// started and the buffering alike, and the row is buffered as the first.
#[test]
fn a_factor_of_zero_starts_every_target_again() {
    let n = 2000;
    let ys = arma(&[0.6], &[], n, 22);
    let h = 100.0;
    let c = SarimaCfg {
        n_targets: 2,
        ..decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(h), true)
    };
    let mut m = Sarima::new(c).unwrap();
    let mut out = Step::default();
    for t in 0..n - 1 {
        // the second target observed only at the end: still buffering
        let second = (t > n - 40).then_some(ys[t]);
        m.step_into(&[], &[Some(ys[t]), second], 1.0, 1.0, &mut out);
    }
    assert!(m.est[0].run.is_some());
    assert!(m.est[1].run.is_none() && m.est[1].buffering());
    assert!(m.est[1].forward > 1.0 && m.est[0].forward == 1.0);
    let gap = 1200.0 * h;
    assert_eq!(Decay::Halflife(h).portable_factor(gap), 0.0);
    m.step_into(&[], &[Some(ys[n - 1]), Some(ys[n - 1])], gap, 1.0, &mut out);
    assert!(out.pred.iter().all(|v| v.is_nan()));
    for j in 0..2 {
        assert!(m.est[j].run.is_none());
        assert_eq!(m.est[j].buf.len(), 1, "target {j}");
        assert_eq!(m.wait(j), Some(SarimaWait::Buffering));
    }
}

/// The projection into the region, on both sides, against the hand
/// recursion's: a step whose candidate leaves the region is not taken (the
/// parameters stay, `R` and `sigma2` step), every other step is. The
/// moving-average factor is held invertible on the default settings (an
/// MA(1) at `theta = -0.9` under a half-life of 40 rows: the transform
/// keeps the start inside, and the step in the parameters' coordinates
/// can cross); the autoregressive one stationary where
/// `enforce_stationarity` is on (an AR(1) at 0.85 under a half-life of 25
/// rows), and not where it is off, where the same series' steps cross 1.
#[test]
fn a_step_out_of_the_region_is_not_taken() {
    let n = 6000;
    let ma = arma(&[], &[-0.9], n, 23);
    let c = decayed([0, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(40.0), true);
    let (hand, _) = against_the_hand(c, &ma, |_| 1.0);
    assert!(hand.refused > 0, "no step across the invertibility bound");
    // With the transform off the start is read for invertibility all the
    // same, so the run opens inside and the projection holds it there.
    let c = SarimaCfg {
        estimate: Some(SarimaEstimate {
            enforce_invertibility: false,
            ..SarimaEstimate::default()
        }),
        ..decayed([0, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(40.0), true)
    };
    let (hand, _) = against_the_hand(c, &ma, |_| 1.0);
    assert!(
        hand.refused > 0,
        "no step across the bound with the transform off"
    );
    let ar = arma(&[0.85], &[], n, 24);
    let c = decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(25.0), true);
    let (hand, _) = against_the_hand(c, &ar, |_| 1.0);
    assert!(hand.refused > 0, "no step across the stationarity bound");
    let c = SarimaCfg {
        estimate: Some(SarimaEstimate {
            enforce_stationarity: false,
            ..SarimaEstimate::default()
        }),
        ..decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(25.0), true)
    };
    let (hand, _) = against_the_hand(c, &ar, |_| 1.0);
    assert_eq!(
        hand.refused, 0,
        "a step was refused where nothing is enforced"
    );
}

/// A change of the true parameters: an AR(1) whose `phi` moves from 0.6 to
/// -0.4 halfway. Under a half-life of 300 rows the estimate is within 0.1
/// of the new value 4,000 rows later; without a decay it is still more
/// than 0.25 from it, on its way to a fit of both halves.
#[test]
fn a_decayed_estimate_follows_a_change_of_the_true_parameters() {
    let n = 8000;
    let a = arma(&[0.6], &[], n / 2, 41);
    let b = arma(&[-0.4], &[], n / 2, 42);
    let ys: Vec<f64> = a.into_iter().chain(b).collect();
    let fit = |decay: Decay| {
        let mut m = Sarima::new(decayed([1, 0, 0], [0, 0, 0, 0], 0, decay, true)).unwrap();
        super::est_tests::run(&mut m, &some(&ys), &[], &vec![1.0; n]);
        m.params(0).unwrap().ar[0]
    };
    let with = fit(Decay::Halflife(300.0));
    let without = fit(Decay::Halflife(f64::INFINITY));
    assert!((with + 0.4).abs() < 0.1, "decayed: {with}");
    assert!((without + 0.4).abs() > 0.25, "undecayed: {without}");
}

/// A save at every row continues to the bit under a decay: buffering (the
/// forward scale rescaled by a ceiling of `2^4`), started, back to the
/// start after a long gap, with regressors, weights of 0 and nulls.
#[test]
fn a_decayed_save_at_every_row_continues_to_the_bit() {
    TEST_CEILING.with(|cl| cl.set(16.0));
    let order = [1, 1, 0];
    let seasonal = [0, 0, 1, 4];
    let mut truth = params(&[0.4], &[], &[], &[-0.4], 0.7);
    truth.exog = vec![1.5];
    let n = 1400;
    let mut rng = 2;
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let ys = simulate(order, seasonal, &truth, &x, n, 12);
    let c = SarimaCfg {
        decay: Decay::Halflife(150.0),
        ..estimated(order, seasonal, 1)
    };
    let mut whole = Sarima::new(c.clone()).unwrap();
    let mut saved = Sarima::new(c).unwrap();
    let mut out = Step::default();
    let (mut opened_at, mut restarted) = (None, false);
    for t in 0..n {
        let w = if t % 17 == 3 {
            0.0
        } else {
            1.0 + (t % 3) as f64
        };
        let y = (t % 29 != 11).then_some(ys[t]);
        let d = if t == 900 {
            3000.0
        } else if t % 41 == 40 {
            3.0
        } else {
            1.0
        };
        let was = whole.est[0].run.is_some();
        whole.step_into(&x[t..t + 1], &[y], d, w, &mut out);
        restarted |= was && whole.est[0].run.is_none();
        let a = out.pred[0];
        let bytes = rmp_serde::to_vec_named(&saved.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        saved = Sarima::restore(&state).unwrap();
        saved.step_into(&x[t..t + 1], &[y], d, w, &mut out);
        assert_eq!(a.to_bits(), out.pred[0].to_bits(), "row {t}");
        if a.is_finite() && opened_at.is_none() {
            opened_at = Some(t);
        }
    }
    TEST_CEILING.with(|cl| cl.set(FORWARD_CEILING));
    assert!(opened_at.is_some(), "the start never opened");
    assert!(restarted, "the gap never took the run back to its start");
    assert_eq!(whole, saved);
}

/// Without a decay nothing of it is written: the state's bytes hold no
/// decay and no forward scale, so an undecayed state is the bytes it was.
/// Under one, the decay is written in the settings and the forward scale
/// only while some buffer holds an entry.
#[test]
fn only_a_decayed_state_writes_its_decay() {
    let n = 800;
    let ys = arma(&[0.6], &[0.3], n, 24);
    let has = |m: &Sarima, key: &str| {
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        bytes.windows(key.len()).any(|w| w == key.as_bytes())
    };
    let mut plain = Sarima::new(estimated([1, 0, 1], [0, 0, 0, 0], 0)).unwrap();
    super::est_tests::run(&mut plain, &some(&ys), &[], &vec![1.0; n]);
    assert!(!has(&plain, "decay") && !has(&plain, "forward"));
    let c = decayed([1, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(300.0), true);
    let mut m = Sarima::new(c).unwrap();
    super::est_tests::run(&mut m, &some(&ys[..50]), &[], &vec![1.0; 50]);
    assert!(has(&m, "decay") && has(&m, "forward"));
    super::est_tests::run(&mut m, &some(&ys[50..]), &[], &vec![1.0; n - 50]);
    assert!(m.est[0].run.is_some());
    assert!(has(&m, "decay") && !has(&m, "forward"));
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap().len() as u64;
    assert!(bytes <= m.bytes(), "{bytes} past the bound {}", m.bytes());
}

/// Settings: a decay is refused where the parameters are given (nothing
/// is estimated, so nothing forgets), and out of range as every model's.
#[test]
fn a_decay_is_refused_at_given_parameters() {
    let mut c = super::est_tests::estimated([1, 0, 0], [0, 0, 0, 0], 0);
    c.estimate = None;
    c.params = vec![params(&[0.5], &[], &[], &[], 1.0)];
    c.decay = Decay::Halflife(100.0);
    let e = Sarima::new(c.clone()).unwrap_err();
    assert!(
        e.contains("Leave out half_life and lam, or leave out params"),
        "{e}"
    );
    c.decay = Decay::Halflife(f64::INFINITY);
    assert!(Sarima::new(c).is_ok());
    let bad = decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Lam(1.5), true);
    assert!(Sarima::new(bad).is_err());
    let _: Shape = decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Lam(0.99), true)
        .shape()
        .unwrap();
}

/// A pure autoregression's conditional residual is linear in its
/// coefficients, so the decayed step in their own coordinates is recursive
/// least squares with forgetting, started from the start's exact fit: at
/// every row from the start on, the run's coefficients are the decayed
/// weighted least squares of every row so far (zero pre-sample), solved here
/// from the weighted normal equations summed explicitly at each row by
/// faer's LU (`crate::oracle`), within 1e-9. An AR(1) near a bound (0.95)
/// and an AR(2), uneven weights, the default settings (the transforms on).
#[test]
fn a_pure_autoregression_is_the_exact_decayed_least_squares_at_every_row() {
    for (ar, h, seed) in [(&[0.95][..], 250.0, 51), (&[0.5, -0.3][..], 100.0, 52)] {
        let n = 2500;
        let p = ar.len();
        let ys = arma(ar, &[], n, seed);
        let w = |t: usize| 1.0 + (t % 3) as f64;
        let f = Decay::Halflife(h).portable_factor(1.0);
        let lags = |t: usize| -> Vec<f64> {
            (1..=p)
                .map(|i| if t >= i { ys[t - i] } else { 0.0 })
                .collect()
        };
        let c = decayed([p, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(h), true);
        let mut m = Sarima::new(c).unwrap();
        let mut out = Step::default();
        let (mut worst, mut rows) = (0.0_f64, 0);
        for t in 0..n {
            m.step_into(&[], &[Some(ys[t])], 1.0, w(t), &mut out);
            let Some(run) = m.est[0].run.as_ref() else {
                continue;
            };
            let (mut a, mut b) = (vec![0.0; p * p], vec![0.0; p]);
            for i in 0..=t {
                let wi = w(i) * f.powi((t - i) as i32);
                let l = lags(i);
                for r in 0..p {
                    b[r] += wi * l[r] * ys[i];
                    for s in 0..p {
                        a[r * p + s] += wi * l[r] * l[s];
                    }
                }
            }
            let want = crate::oracle::solve(&a, &b);
            for (got, want) in run.x.iter().zip(&want) {
                worst = worst.max((got - want).abs());
            }
            rows += 1;
        }
        assert!(rows > n / 2, "{ar:?}: started for {rows} rows");
        assert!(worst < 1e-9, "{ar:?}: {worst:e} from the exact fit");
    }
}

/// The largest move of any coefficient in one row, and whether one ever
/// took the other sign from the truth's, over `seeds` series of `n` rows.
fn moves(ar: &[f64], ma: &[f64], h: f64, n: usize, seeds: std::ops::Range<u64>) -> (f64, bool) {
    let (mut most, mut flipped) = (0.0_f64, false);
    let truth: Vec<f64> = ar.iter().chain(ma).copied().collect();
    for seed in seeds {
        let ys = arma(ar, ma, n, seed);
        let c = decayed(
            [ar.len(), 0, ma.len()],
            [0, 0, 0, 0],
            0,
            Decay::Halflife(h),
            true,
        );
        let mut m = Sarima::new(c).unwrap();
        let mut out = Step::default();
        let mut last: Option<Vec<f64>> = None;
        for y in &ys {
            m.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
            let now = m.est[0].run.as_ref().map(|r| r.x.clone());
            if let (Some(a), Some(b)) = (&last, &now) {
                for (x, y) in a.iter().zip(b) {
                    most = most.max((x - y).abs());
                }
            }
            if let Some(b) = &now {
                flipped |= b.iter().zip(&truth).any(|(x, t)| x * t < 0.0);
            }
            last = now;
        }
    }
    (most, flipped)
}

/// Finding A of the review: a step in the transforms' unconstrained
/// coordinates, whose `R` forgets down to the Jacobian near a bound, threw a
/// coefficient across the region (`phi` 0.969 to -0.047 in one row; 2.07 such
/// moves a 10,000 rows on an AR(1) at 0.99 under a half-life of 250, 0.88 on
/// an MA(1) at -0.95 under 60). In the parameters' own coordinates no
/// coefficient moves more than 0.3 in a row and none takes the wrong sign:
/// four seeds of 20,000 rows each.
#[test]
#[ignore = "extended: eight series of 20,000 rows"]
fn no_coefficient_is_thrown_across_the_region() {
    for (ar, ma, h) in [(&[0.99][..], &[][..], 250.0), (&[][..], &[-0.95][..], 60.0)] {
        let (most, flipped) = moves(ar, ma, h, 20_000, 0..4);
        assert!(most < 0.3, "{ar:?} {ma:?}: a move of {most}");
        assert!(!flipped, "{ar:?} {ma:?}: a coefficient took the wrong sign");
    }
}

/// A decayed run of `shape`'s at the parameters `x`, `R` and `sigma2` given,
/// with Kish's count `kish` (`V = kish`, `V2 = kish`), regressors' moments
/// `xm`.
fn gated_run(shape: &Shape, x: &[f64], rm: &[f64], kish: f64, xm: &[f64]) -> est::Run {
    est::Run {
        x: x.to_vec(),
        sigma2: 1.0,
        v: kish,
        rm: rm.to_vec(),
        rings: est::Rings::new(shape),
        v2: Some(kish),
        xm: xm.to_vec(),
    }
}

/// The running gate's reading of `run`.
fn gate(shape: &Shape, run: &est::Run) -> Option<SarimaWait> {
    run.gate(shape, est::MAX_SE, &mut est::Work::default())
}

/// The running gate, each of its three cuts on both sides, the standard
/// errors from `R^-1` by faer's LU (`crate::oracle`):
///
/// 1. on the bound: an AR(2) whose last partial autocorrelation is `phi_2`,
///    0.9991 (withheld) and 0.998 (reported, its standard error tiny), and
///    not read with the transform off; an MA(1) at the same two values read
///    with its transform off too (PLAN 785's start reads it so);
/// 2. a standard error past `max_se`: an AR(1) at 0.3 whose `se = sqrt(1 / (r
///    n))` is 0.101 and 0.099; a regressor's by its own rule;
///    a regressor whose mean square is 0 not read; `R` not positive definite;
/// 3. a factor pair the rows do not support: an ARMA(1,1) at `(0.2, -0.15)`
///    with a correlated `R`, the Wald statistic `n b' [(R^-1)_bb]^-1 b` just
///    under and over the first try's cut.
///
/// The start's check of a one-coefficient factor within two standard errors
/// of its bound is not read again: `phi + 2 se` at 1.001 is reported.
#[test]
fn the_running_gate_reads_each_cut_on_both_sides() {
    use SarimaWait::{NotIdentified, OnBound};
    let ar2 = decayed([2, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(100.0), true)
        .shape()
        .unwrap();
    let r2 = [1.0, 0.0, 0.0, 1.0];
    assert_eq!(
        gate(&ar2, &gated_run(&ar2, &[0.0, 0.9991], &r2, 1e12, &[])),
        Some(OnBound)
    );
    assert_eq!(
        gate(&ar2, &gated_run(&ar2, &[0.0, 0.998], &r2, 1e12, &[])),
        None
    );
    let off = Shape {
        stationary: false,
        ..ar2
    };
    assert_eq!(
        gate(&off, &gated_run(&off, &[0.0, 0.9991], &r2, 1e12, &[])),
        None
    );
    for invertible in [true, false] {
        let ma1 = Shape {
            invertible,
            ..decayed([0, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(100.0), true)
                .shape()
                .unwrap()
        };
        for (theta, want) in [
            (-0.9991, Some(OnBound)),
            (0.9991, Some(OnBound)),
            (-0.998, None),
        ] {
            assert_eq!(
                gate(&ma1, &gated_run(&ma1, &[theta], &[1.0], 1e12, &[])),
                want,
                "theta {theta}, transform {invertible}"
            );
        }
    }

    let ar1 = decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(100.0), true)
        .shape()
        .unwrap();
    // `se = sqrt(sigma2 / (r n))`: 0.101 and 0.099 at `r = 1`
    for (se, want) in [(0.101, Some(NotIdentified)), (0.099, None)] {
        let n = 1.0 / (se * se);
        let r = [crate::oracle::inverse(&[1.0])[0]];
        assert_eq!(
            gate(&ar1, &gated_run(&ar1, &[0.3], &r, n, &[])),
            want,
            "se {se}"
        );
    }
    assert_eq!(
        gate(&ar1, &gated_run(&ar1, &[0.3], &[0.0], 1e6, &[])),
        Some(NotIdentified),
        "R not positive definite"
    );
    // the start's two-standard-error check, not read again: `phi + 2 se`
    // past 1 and short of it, `se` under `max_se`, both reported
    for (phi, want) in [(0.901, None), (0.899, None)] {
        let n = 1.0 / (0.05 * 0.05);
        assert_eq!(
            gate(&ar1, &gated_run(&ar1, &[phi], &[1.0], n, &[])),
            want,
            "phi {phi}"
        );
    }

    // a regressor's standard error ("What a regressor is held for" in
    // `est.rs`): of mean 0 and a size of a half, `0.5 / sqrt(r n)`; of a
    // size past what the filter passes of it (2 against `sqrt(r)` = 1), `1 /
    // sqrt(n)`, where it varies (mean 1) and where it is a constant (mean
    // 2); a regressor whose every value was 0 not read at all
    let x1 = decayed([0, 0, 0], [0, 0, 0, 0], 1, Decay::Halflife(100.0), true)
        .shape()
        .unwrap();
    for (mean, square, n) in [(0.0, 0.25, 25.0), (1.0, 4.0, 100.0), (2.0, 4.0, 100.0)] {
        for (by, want) in [(0.98, Some(NotIdentified)), (1.02, None)] {
            assert_eq!(
                gate(
                    &x1,
                    &gated_run(&x1, &[0.5], &[1.0], by * n, &[mean, square])
                ),
                want,
                "mean {mean}, square {square}, {by} of {n}"
            );
        }
    }
    assert_eq!(
        gate(&x1, &gated_run(&x1, &[0.0], &[1.0], 1.0, &[0.0, 0.0])),
        None
    );

    // cut 4: `b = (0.2, -0.15)`, `R` correlated; the Wald statistic is `n
    // b' [(R^-1)_bb]^-1 b = n b' R b` for the pair that is the whole of `R`
    let arma = decayed([1, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(100.0), true)
        .shape()
        .unwrap();
    let rm = [1.0, 0.4, 0.4, 1.0];
    let b = [0.2, -0.15];
    let inv = crate::oracle::inverse(&rm);
    let per_row = crate::oracle::quad_form(&inv, &b);
    let cut = est::pair_lr_cut(1);
    for (by, want) in [(0.99, Some(NotIdentified)), (1.01, None)] {
        let n = by * cut / per_row;
        // the standard errors pass at this count, so the pair is the cut
        assert!((inv[0] / n).sqrt() < 0.1 && (inv[3] / n).sqrt() < 0.1);
        assert_eq!(
            gate(&arma, &gated_run(&arma, &b, &rm, n, &[])),
            want,
            "{by}"
        );
    }
}

/// The running gate in a stream: an ARMA(1,1) at `(0.5, 0.4)` has every row
/// reported once its start is past, under a half-life of 250 rows; when the
/// series turns to white noise, which has no pair to identify, the
/// coefficients walk the ridge where the two factors cancel, and from 10
/// half-lives on its rows are withheld (`not_identified`); a read without the step (`predict`)
/// reports what the step does, the prediction and the reason; and after a
/// gap of 20 half-lives an AR(1), whose one parameter never takes it back to
/// its start, reports the first row (a decay moves neither `R` nor Kish's
/// count) and withholds the rows after it until its evidence is back.
#[test]
fn the_running_gate_withholds_what_the_evidence_does_not_hold() {
    let n = 6000;
    let h = 250.0;
    // (rows withheld, rows a run reported or withheld) over `from..`
    let share = |ys: &[f64], from: usize| {
        let c = decayed([1, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(h), true);
        let mut m = Sarima::new(c).unwrap();
        let mut out = Step::default();
        let (mut held, mut started) = (0, 0);
        for (t, y) in ys.iter().enumerate() {
            let read = m.predict_reported(&[], &[None], 1.0);
            let open = m.est[0].run.is_some();
            m.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
            assert_eq!(read.pred[0].to_bits(), out.pred[0].to_bits(), "row {t}");
            assert_eq!(read.withheld, out.withheld, "row {t}");
            if open && t >= from {
                started += 1;
                if out.pred[0].is_nan() {
                    assert_eq!(out.withheld, crate::Reason::NotIdentified, "row {t}");
                    held += 1;
                }
            }
        }
        (held, started)
    };
    let ys = arma(&[0.5], &[0.4], n, 62);
    let (held, started) = share(&ys, 0);
    assert!(started > n / 2 && held == 0, "{held} of {started}");
    let mut rng = 61;
    let noise = ys[..3000]
        .iter()
        .copied()
        .chain((0..5000).map(|_| normal(&mut rng)));
    let noise: Vec<f64> = noise.collect();
    let (held, started) = share(&noise, 3000 + 10 * h as usize);
    assert!(
        started > 2000 && held as f64 > 0.9 * started as f64,
        "{held} of {started}"
    );

    let h = 100.0;
    let ys = arma(&[0.6], &[], 3000, 63);
    let c = decayed([1, 0, 0], [0, 0, 0, 0], 0, Decay::Halflife(h), true);
    let mut m = Sarima::new(c).unwrap();
    let mut out = Step::default();
    for y in &ys[..2000] {
        m.step_into(&[], &[Some(*y)], 1.0, 1.0, &mut out);
    }
    assert!(out.pred[0].is_finite(), "reported before the gap");
    let mut after = Vec::new();
    for (i, y) in ys[2000..].iter().enumerate() {
        let d = if i == 0 { 20.0 * h } else { 1.0 };
        m.step_into(&[], &[Some(*y)], d, 1.0, &mut out);
        assert!(
            m.est[0].run.is_some(),
            "an AR(1) never goes back to its start"
        );
        after.push((out.pred[0].is_finite(), out.withheld));
    }
    assert!(
        after[0].0,
        "the first row after the gap is the fit before it"
    );
    let held = after[1..20].iter().filter(|r| !r.0).count();
    assert!(held >= 15, "{held} of the next 19 withheld");
    assert!(
        after[1..20]
            .iter()
            .all(|r| r.0 || r.1 != crate::Reason::None)
    );
    assert!(after[900..].iter().all(|r| r.0), "never reported again");
}

/// A regressor that differences to 0 since the start (a constant under `d
/// = 1`) has `psi` 0 and its row of `R` 0 off the diagonal: its diagonal is
/// held at the 1 the start set, by that condition, where `(1 - a)` a row
/// would take it to the least subnormal in about 1,075 half-lives; its
/// coefficient stays at 0. 4,000 rows under a half-life of 2 rows.
#[test]
fn a_dead_regressors_diagonal_is_held() {
    let n = 4000;
    let order = [1, 1, 0];
    let truth = params(&[0.4], &[], &[], &[], 1.0);
    let x = vec![1.0; n];
    let ys = simulate(order, [0, 0, 0, 0], &truth, &[], n, 71);
    let c = SarimaCfg {
        decay: Decay::Halflife(20.0),
        ..estimated(order, [0, 0, 0, 0], 1)
    };
    let mut m = Sarima::new(c).unwrap();
    let mut out = Step::default();
    for t in 0..n {
        let d = if t < 500 { 1.0 } else { 0.1 };
        m.step_into(&x[t..t + 1], &[Some(ys[t])], d, 1.0, &mut out);
    }
    let run = m.est[0].run.as_ref().expect("never started");
    assert!(run.decayed());
    assert_eq!(run.rm[0], 1.0);
    assert_eq!(run.rm[1], 0.0);
    assert_eq!(run.x[0], 0.0);
    assert_eq!(run.xm, [0.0, 0.0]);
}

/// Each target's forward scale is its own: a target that goes back to its
/// start beside another still buffering starts from a scale of 1, as it
/// would alone, so the two runs are the same to the bit. The second target
/// is null on every row, so its buffer holds a run of slots throughout.
#[test]
fn a_targets_start_is_its_own_beside_another_buffering() {
    let n = 3000;
    let ys = arma(&[0.6], &[0.3], n, 81);
    let h = 200.0;
    let cfg = |targets: usize| SarimaCfg {
        n_targets: targets,
        ..decayed([1, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(h), true)
    };
    let (mut alone, mut beside) = (Sarima::new(cfg(1)).unwrap(), Sarima::new(cfg(2)).unwrap());
    let (mut a, mut b) = (Step::default(), Step::default());
    let (mut restarted, mut seen) = (false, false);
    for t in 0..n {
        // one row heavy enough to take the run back to its start
        let w = match alone.est[0].run.as_ref() {
            Some(run) if t > 1500 && !restarted => {
                restarted = true;
                2.0 * run.v
            }
            _ => 1.0,
        };
        alone.step_into(&[], &[Some(ys[t])], 1.0, w, &mut a);
        beside.step_into(&[], &[Some(ys[t]), None], 1.0, w, &mut b);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {t}");
        if restarted && !seen {
            // the row it went back on: its buffer's first entry at a scale
            // of 1, the other target's buffer at its own
            seen = true;
            assert!(beside.est[0].run.is_none());
            assert!(beside.est[1].forward > 1.0 && beside.est[0].forward == 1.0);
        }
    }
    assert!(restarted && alone.est[0].run.is_some());
    assert_eq!(alone.est[0], beside.est[0]);
}
