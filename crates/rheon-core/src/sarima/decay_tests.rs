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
/// par'    = par + gamma R'^{-1} psi eps,  not taken where it leaves C(B) invertible no more
/// sigma2' = sigma2 + gamma (eps^2 - sigma2)
/// ebar_t  = z_t - sum phi'_i z_{t-i} - sum theta'_j ebar_{t-j}     (a posteriori)
/// u_t     = z_t - sum theta'_j u_{t-j},   r_t = ebar_t - sum theta'_j r_{t-j}
/// ```
///
/// with `R'^{-1} psi` solved by faer's partial-pivot LU (`crate::oracle`),
/// which shares nothing with the model's Cholesky.
struct Rpem {
    p: usize,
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
        if !invertible_by_hand(&self.par[self.p..]) || invertible_by_hand(&cand[self.p..]) {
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

/// The run's start as the hand recursion reads it (transforms off, so the
/// unconstrained coordinates are the parameters).
fn rpem_of(run: &est::Run, p: usize) -> Rpem {
    let [z, e, u, _, r, _] = run.rings.history();
    Rpem {
        p,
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

/// The step after the start is the book's recursion: an ARMA(1,1) and an
/// ARMA(2,1) under a half-life of 150 rows, each row's prediction and the
/// parameters, `V`, `R` and `sigma2` at the end, within the rounding two
/// different solves of `R` give.
#[test]
fn the_step_is_ljung_and_soderstroms_rpem_with_a_forgetting_factor() {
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
            false,
        );
        let f = Decay::Halflife(h).portable_factor(1.0);
        let mut m = Sarima::new(c).unwrap();
        let mut out = Step::default();
        let mut t = 0;
        while m.est[0].run.is_none() {
            m.step_into(&[], &[Some(ys[t])], 1.0, 1.0, &mut out);
            t += 1;
            assert!(t < n / 2, "the start was never accepted");
        }
        let mut hand = rpem_of(m.est[0].run.as_ref().unwrap(), ar.len());
        let start = t;
        let mut worst = 0.0_f64;
        for t in start..n {
            let w = 1.0 + (t % 3) as f64;
            m.step_into(&[], &[Some(ys[t])], 1.0, w, &mut out);
            let want = hand.row(ys[t], w, f);
            worst = worst.max((out.pred[0] - want).abs());
            assert!(m.est[0].run.is_some(), "row {t}: went back to the start");
        }
        let run = m.est[0].run.as_ref().unwrap();
        assert!(
            worst < 1e-9,
            "{ar:?} {ma:?}: predictions differ by {worst:e}"
        );
        for (a, b) in run.x.iter().zip(&hand.par) {
            assert!((a - b).abs() < 1e-9, "{:?} vs {:?}", run.x, hand.par);
        }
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
        // `V` settles at the decayed weights' sum: `mean w / (1 - f)`.
        let settled = 2.0 / (1.0 - f);
        assert!(
            (run.v / settled - 1.0).abs() < 0.01,
            "{} vs {settled}",
            run.v
        );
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
            let got = got / m.forward;
            assert!(
                (got - want).abs() <= 1e-12 * want.max(1e-300) || want < 1e-290,
                "{got:e} vs {want:e}"
            );
        }
        assert!(m.forward >= 0.5 && m.forward < ceiling);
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
    for (x, y) in a.x.iter().zip(&b.x) {
        assert!((x - y).abs() < 1e-7, "{:?} vs {:?}", a.x, b.x);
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
            assert_eq!(twin.forward, 1.0);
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
    assert!(m.forward > 1.0);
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

/// The projection into the region where the predictor is stable, on both
/// sides: with the invertibility transform off, a step that would put a
/// root of `C(B)` on or inside the unit circle is not taken (the parameters
/// stay, `R` and `sigma2` step), and every other step is. On an MA(1) at
/// `theta = -0.97` under a half-life of 40 rows, whose steps cross the
/// bound often; each row's step is also taken by a clone with the
/// projection off, which says which side the row is on.
#[test]
fn a_step_across_the_invertibility_bound_is_not_taken() {
    let n = 6000;
    let ys = arma(&[], &[-0.97], n, 23);
    let shape_cfg = decayed([0, 0, 1], [0, 0, 0, 0], 0, Decay::Halflife(40.0), false);
    let shape = shape_cfg.shape().unwrap();
    let mut m = Sarima::new(shape_cfg).unwrap();
    let mut out = Step::default();
    let (mut refused, mut taken) = (0, 0);
    for t in 0..n {
        let before = m.est[0].run.clone();
        m.step_into(&[], &[Some(ys[t])], 1.0, 1.0, &mut out);
        let (Some(mut free), Some(after)) = (before, m.est[0].run.as_ref()) else {
            continue;
        };
        let x0 = free.x.clone();
        let inside = shape.ma_invertible(&free.params(&shape));
        let mut work = est::Work::default();
        free.v *= Decay::Halflife(40.0).portable_factor(1.0);
        free.slot(&shape, Some(ys[t]), 1.0, None, None, false, &mut work);
        let crossed = inside && !shape.ma_invertible(&free.params(&shape));
        if inside {
            assert!(shape.ma_invertible(&after.params(&shape)), "row {t}");
        }
        if crossed {
            assert_eq!(after.x, x0, "row {t}: a step across the bound was taken");
            assert_eq!(after.rm, free.rm);
            refused += 1;
        } else {
            assert_eq!(
                after.x, free.x,
                "row {t}: a step inside the region was not taken"
            );
            taken += 1;
        }
    }
    assert!(refused > 0 && taken > 0, "refused {refused}, taken {taken}");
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
