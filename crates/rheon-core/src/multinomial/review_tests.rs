//! Tests for the review of `multinomial` (PLAN 807): the decaying prior,
//! the exact step, the restart after a history of less than one row, the
//! serving gate and the offsets. The figures for the build before them
//! (fc055601a) quoted in their docs are the review's measurements.

use super::fit::{Problem, at};
use super::*;
use crate::oracle;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// A uniform draw in `(0, 1)`.
fn unif(s: &mut u64) -> f64 {
    0.5 * (lcg(s) + 1.0).max(1e-300)
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (unif(s), unif(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// The three classes' true coefficients, `[intercept, slopes]` each.
const BETA3: [[f64; 4]; 3] = [
    [0.0, 0.0, 0.0, 0.0],
    [0.4, 0.8, -0.5, 0.3],
    [-0.3, -0.6, 0.7, 0.5],
];

/// A row of three features of unequal spread and mean, and its class drawn
/// from the softmax of [`BETA3`], its slopes times `scale`; `drop`, a class
/// no row takes (its probability given to the others).
fn draw(s: &mut u64, scale: f64, drop: Option<usize>) -> (Vec<f64>, usize) {
    let x = vec![normal(s), 2.0 * normal(s) + 1.0, 0.5 * normal(s) - 0.5];
    let z: Vec<f64> = BETA3
        .iter()
        .enumerate()
        .map(|(c, b)| {
            if Some(c) == drop {
                f64::NEG_INFINITY
            } else {
                b[0] + scale * (b[1] * x[0] + b[2] * x[1] + b[3] * x[2])
            }
        })
        .collect();
    let top = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - top).exp()).collect();
    let total: f64 = e.iter().sum();
    let u = unif(s) * total;
    let mut acc = 0.0;
    for (c, v) in e.iter().enumerate() {
        acc += v;
        if u < acc {
            return (x, c);
        }
    }
    (x, e.iter().rposition(|v| *v > 0.0).unwrap())
}

fn cfg3(half_life: f64) -> MultinomialCfg {
    MultinomialCfg {
        n_features: 3,
        n_classes: 3,
        decay: Decay::Halflife(half_life),
        ..MultinomialCfg::default()
    }
}

fn learn(m: &mut Multinomial, x: &[f64], c: usize, d: f64, w: f64) -> Step {
    m.step(x, &[Some(c as f64)], d, w)
}

/// The rows as a batch fit reads them: features, class, weight, 1.
fn buffer(rows: &[(Vec<f64>, usize)]) -> Vec<f64> {
    let mut b = Vec::new();
    for (x, c) in rows {
        b.extend_from_slice(x);
        b.extend_from_slice(&[*c as f64, 1.0, 1.0]);
    }
    b
}

/// The rows' weights under a half-life of `h` rows at the last of them.
fn decayed(n: usize, h: f64) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5f64.powf((n - 1 - i) as f64 / h))
        .collect()
}

/// The decayed likelihood's maximum (no prior at all) of `rows` at weights
/// `v`, from `start`, and the standard error of each coordinate in the
/// first class's frame, from its information's inverse (`crate::oracle`).
fn decayed_mle(
    rows: &[(Vec<f64>, usize)],
    v: &[f64],
    nc: usize,
    start: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let k = rows[0].0.len();
    let b = buffer(rows);
    let (zero_k, zero_c, mean) = (vec![0.0; k], vec![0.0; nc], vec![0.0; k]);
    let prob = Problem {
        icpt: true,
        k,
        nc,
        n_off: 0,
        rows: &b,
        width: k + 3,
        v,
        prior: Prior {
            weight: 0.0,
            kappa: &zero_c,
            age: 0.0,
            mean: &mean,
            off: &[],
            ridge: &zero_k,
        },
        s_cut: (nc as f64 - 1.0) / nc as f64,
        frozen: None,
    };
    let fitted = prob.fit(start);
    assert!(fitted.converged);
    (fitted.params.clone(), frame_se(&fitted.info, prob.f()))
}

/// The standard errors `√[H⁻¹]_ee` of a packed information in the frame.
fn frame_se(info: &[f64], f: usize) -> Vec<f64> {
    let mut dense = vec![0.0; f * f];
    for i in 0..f {
        for j in 0..=i {
            dense[i * f + j] = info[at(i, j)];
            dense[j * f + i] = info[at(i, j)];
        }
    }
    let inv = oracle::inverse(&dense);
    (0..f).map(|e| inv[e * f + e].sqrt()).collect()
}

/// The largest `|a − b|/se` over the first class's frame.
fn max_z(a: &[f64], b: &[f64], se: &[f64], kt: usize) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let mut t = Vec::new();
    fit::to_frame(&d, kt, &mut t);
    t.iter()
        .zip(se)
        .map(|(d, s)| d.abs() / s)
        .fold(0.0, f64::max)
}

/// The slopes' projection of `a` on `b`, `a'b / b'b`.
fn projection(a: &[f64], b: &[f64], kt: usize) -> f64 {
    let (mut ab, mut bb) = (0.0, 0.0);
    for (ac, bc) in a.chunks_exact(kt).zip(b.chunks_exact(kt)) {
        for (x, y) in ac[1..].iter().zip(&bc[1..]) {
            ab += x * y;
            bb += y * y;
        }
    }
    ab / bb
}

/// The top-up the state holds now, `κ_c = max(R m/C − m_c, 0)`.
fn kappa_of(m: &Multinomial) -> Vec<f64> {
    let mut k = Vec::new();
    Multinomial::kappa_into(&m.cfg, m.unit(), 1.0, &m.class_w, &mut k);
    k
}

/// DESIGN 1 and 9: the objective the state's prior states, its pseudo-rows
/// at the state's `κ` and its ridge at the state's age, has its maximum at
/// the decayed likelihood's once the ridge has aged: under a half-life the
/// prior holds nothing a fit of present classes is read from. The prior that
/// did not decay held the slopes at 0.92 of the maximum's at a half-life of
/// 100 rows, 0.52 of a standard error from it.
#[test]
fn the_objective_is_the_decayed_likelihood_once_the_ridge_has_aged() {
    let h = 100.0;
    let mut m = Multinomial::new(cfg3(h)).unwrap();
    let mut s = 3u64;
    let rows: Vec<(Vec<f64>, usize)> = (0..4_200).map(|_| draw(&mut s, 1.0, None)).collect();
    for (x, c) in &rows {
        learn(&mut m, x, *c, 1.0, 1.0);
    }
    assert!(m.started() && m.ridge_age < 1e-9, "{}", m.ridge_age);
    let kappa = kappa_of(&m);
    assert!(kappa.iter().all(|&k| k == 0.0), "{kappa:?}");
    let v = decayed(rows.len(), h);
    let (mle, se) = decayed_mle(&rows, &v, 3, &m.params);
    let (mut ridge, b) = (Vec::new(), buffer(&rows));
    Multinomial::ridge_into(&m.cfg, m.unit(), &m.mean, &m.spread, &mut ridge);
    let prob = Problem {
        icpt: true,
        k: 3,
        nc: 3,
        n_off: 0,
        rows: &b,
        width: 6,
        v: &v,
        prior: Prior {
            weight: 0.0,
            kappa: &kappa,
            age: m.ridge_age,
            mean: &m.mean,
            off: &[],
            ridge: &ridge,
        },
        s_cut: m.cfg.s_cut(),
        frozen: None,
    };
    let objective = prob.fit(&m.params);
    assert!(objective.converged);
    let z = max_z(&objective.params, &mle, &se, 4);
    assert!(z < 1e-6, "{z}");
    // Without decay the ridge stays whole, and once every class holds `R/C`
    // of a row the pseudo-rows are gone: the objective is the ridge's alone.
    let mut flat = Multinomial::new(cfg3(f64::INFINITY)).unwrap();
    for (x, c) in rows.iter().take(1_000) {
        learn(&mut flat, x, *c, 1.0, 1.0);
    }
    assert!(kappa_of(&flat).iter().all(|&k| k == 0.0));
    assert_eq!(flat.ridge_age, 1.0);
}

/// DESIGN 2: the one-pass fit follows the decayed likelihood's maximum,
/// its slopes' projection on the maximum's at least 0.95 at a half-life
/// of 100 rows and 0.975 at 300, at the true slopes and at twice them
/// (the prior that did not decay: 0.75 to 0.90 and 0.88 to 0.96).
/// Checkpoints 8 half-lives apart from the 16th (once the start has
/// committed at 1,024 rows under `n_frame` doublings and the ridge has
/// aged), two seeds.
#[test]
#[ignore = "extended: four streams of up to 9,600 rows, each checkpoint a batch fit"]
fn the_recursion_follows_the_decayed_likelihood() {
    for (h, floor) in [(100.0, 0.95), (300.0, 0.975)] {
        for scale in [1.0, 2.0] {
            let (mut sum, mut n) = (0.0, 0);
            for seed in [1u64, 2] {
                let mut m = Multinomial::new(cfg3(h)).unwrap();
                let mut s = seed;
                let mut rows = Vec::new();
                let checks: Vec<usize> = (0..3)
                    .map(|i| (16.0 * h + 8.0 * h * i as f64) as usize)
                    .collect();
                for t in 1..=*checks.last().unwrap() {
                    let (x, c) = draw(&mut s, scale, None);
                    learn(&mut m, &x, c, 1.0, 1.0);
                    rows.push((x, c));
                    if checks.contains(&t) {
                        let v = decayed(rows.len(), h);
                        let (mle, _) = decayed_mle(&rows, &v, 3, &m.params);
                        sum += projection(&m.params, &mle, 4);
                        n += 1;
                    }
                }
            }
            let mean = sum / n as f64;
            assert!(mean >= floor, "h {h}, slopes x{scale}: {mean}");
        }
    }
}

/// DESIGN 3 and 7: a row of weight `ε` with no clock step moves the fit by
/// `O(ε)` on every row of a stretch where a class goes quiet and its weight
/// crosses its floor `R m/C`, on each side of the kink: the step's
/// gradient is its objective's, the top-up `κ` and what the sums hold of
/// it `κ'` agreeing to the bit where nothing moved them. And no row's move
/// in the crossing is larger than an ordinary row's.
#[test]
fn the_step_is_its_objectives_across_the_floor() {
    let h = 50.0;
    let mut m = Multinomial::new(cfg3(h)).unwrap();
    let mut s = 5u64;
    let mut ordinary: f64 = 0.0;
    for t in 0..2_000 {
        let (x, c) = draw(&mut s, 1.0, None);
        let before = m.params.clone();
        learn(&mut m, &x, c, 1.0, 1.0);
        if t >= 1_000 {
            let mv = before
                .iter()
                .zip(&m.params)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            ordinary = ordinary.max(mv);
        }
    }
    assert!(m.started());
    let floor = m.cfg.ridge * m.unit() / 3.0;
    let (mut under, mut over, mut crossing) = (0, 0, 0.0_f64);
    for _ in 0..800 {
        let (x, c) = draw(&mut s, 1.0, Some(2));
        let (under_now, near) = (
            m.class_w[2] < floor,
            (m.class_w[2] / floor - 1.0).abs() < 2.0,
        );
        if near {
            let mut probe = m.clone();
            // The weights' own size counts rows, so a row of weight `ε`
            // among rows of 1 moves it by a row's share, and the prior with
            // it: held, the row is the only thing that moves.
            probe.work.hook.keep_unit = true;
            let eps = 1e-9;
            let before = probe.params.clone();
            learn(&mut probe, &x, c, 0.0, eps);
            let mv = before
                .iter()
                .zip(&probe.params)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                mv < 1e3 * eps,
                "a row of weight {eps} moved the fit by {mv}"
            );
            if under_now {
                under += 1;
            } else {
                over += 1;
            }
        }
        let before = m.params.clone();
        learn(&mut m, &x, c, 1.0, 1.0);
        if near {
            let mv = before
                .iter()
                .zip(&m.params)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            crossing = crossing.max(mv);
        }
    }
    assert!(under > 10 && over > 10, "{under} {over}");
    assert!(crossing <= ordinary, "{crossing} against {ordinary}");
    assert_eq!(m.solve_failures(), 0);
}

/// DESIGN 4: the ridge's age is 1 after every batch fit installed and a
/// restart, `λ a` after a row that ages the fit (a learned row, a gap, a
/// null label), unchanged by a row with no clock step, and saved.
#[test]
fn the_ridge_ages_with_the_rows() {
    let h = 20.0;
    let lam = 0.5f64.powf(1.0 / h);
    let mut m = Multinomial::new(cfg3(h)).unwrap();
    let mut s = 9u64;
    while !m.started() {
        let (x, c) = draw(&mut s, 1.0, None);
        learn(&mut m, &x, c, 1.0, 1.0);
        if !m.started() {
            assert_eq!(m.ridge_age, 1.0, "the start holds it whole");
        }
    }
    let (x, c) = draw(&mut s, 1.0, None);
    let a = m.ridge_age;
    learn(&mut m, &x, c, 1.0, 1.0);
    assert_eq!(m.ridge_age, a * lam);
    let a = m.ridge_age;
    m.step(&x, &[None], 3.0, 1.0);
    let lam3 = m.cfg.decay.factor(3.0);
    assert_eq!(m.ridge_age, a * lam3, "a null label of three units");
    let a = m.ridge_age;
    learn(&mut m, &x, c, 0.0, 0.0);
    assert_eq!(m.ridge_age, a, "no clock step");
    let back = Multinomial::restore(&m.state()).unwrap();
    assert_eq!(back.ridge_age, m.ridge_age);
    // A gap past the line: a restart, its row the first again.
    learn(&mut m, &x, c, 40.0 * h, 1.0);
    assert_eq!(m.restarts(), 1);
    assert_eq!(m.ridge_age, 1.0);
}

/// The tries of a start under a half-life of `h` rows on rows drawn at
/// slopes of `scale` from `seed`: each converged try's replay statistic and
/// whether the plateau stood, and whether the start committed, within
/// 4,200 rows.
fn start_tries(h: f64, scale: f64, seed: u64, refused: bool) -> (Vec<(f64, bool)>, bool) {
    let mut m = Multinomial::new(cfg3(h)).unwrap();
    m.work.hook.replay_refused = refused;
    let mut s = seed;
    for _ in 0..4_200 {
        if m.start.done {
            break;
        }
        let (x, c) = draw(&mut s, scale, None);
        learn(&mut m, &x, c, 1.0, 1.0);
    }
    (m.work.hook.tries.clone(), m.start.done)
}

/// Recheck N1 (2026-12-20): while the start waits, its recursion keeps the
/// ridge whole, as each try's batch fit does, so the replay reads the
/// recursion's own error. The decayed objective is `λ L_{t−1} + row +
/// ridge`, and `L'_{t−1} = −ridge'` at the last step, so the step adds the
/// ridge's gradient back at `1 − λ`. Taking the last step's ridge whole
/// instead let it fade between tries: at twice the slopes and half-lives
/// of 100 and 300 rows, the replay from the third try (192 rows) on read
/// up to 2.19 over these 8 streams, growing with each try (1.71 at h = 300
/// from the fourth); with the ridge whole it reads at most 0.60 from the
/// fourth try on. The batch fit on the buffered rows is the
/// oracle; the replay statistic is the recursion's distance from it in
/// its own standard errors.
#[test]
fn the_start_waits_on_its_batch_fits_objective() {
    let mut worst: f64 = 0.0;
    let mut worst_late: f64 = 0.0;
    for h in [100.0, 300.0] {
        for seed in 0..4u64 {
            let (tries, _) = start_tries(h, 2.0, 870 + seed, true);
            assert!(tries.len() >= 6, "h {h} seed {seed}: {tries:?}");
            // With `first_check(n_frame = 8) = 16`, `tries[4]` is 256 rows and
            // `tries[5..]` starts at 512 rows (old broken ridge fade gave 2.19).
            for &(l, _) in &tries[4..] {
                worst = worst.max(l);
            }
            for &(l, _) in &tries[5..] {
                worst_late = worst_late.max(l);
            }
        }
    }
    assert!(worst <= 0.80 && worst_late <= 0.65, "{worst} {worst_late}");
}

/// Recheck N1, its consequence: at a half-life of 300 rows and twice the
/// slopes the start commits on its replay, before the decay's plateau
/// would end it, in 3 of these 4 streams (the fourth's replay passes where
/// its leverage or level rules do not yet hold). With the ridge's fade read
/// as the recursion's error, every one waited for the plateau.
#[test]
fn a_decayed_start_commits_on_its_replay() {
    let mut by_replay = 0;
    for seed in 0..8u64 {
        let (tries, done) = start_tries(300.0, 2.0, 870 + seed, false);
        assert!(done, "seed {seed}: {tries:?}");
        let &(l, plateau) = tries.last().unwrap();
        assert!(l <= refit_rule::REPLAY_CUT, "seed {seed}: {tries:?}");
        by_replay += usize::from(!plateau && l <= refit_rule::REPLAY_CUT);
    }
    assert!(by_replay >= 3, "{by_replay}");
}

/// Recheck section 6: a step whose factorization fails is no step, so the
/// prior's pull keeps the decay since the last step taken, and the next
/// step that succeeds adds the prior back over both rows.
#[test]
fn a_failed_step_keeps_the_prior_s_pull() {
    let h = 50.0;
    let lam = 0.5f64.powf(1.0 / h);
    let mut m = Multinomial::new(cfg3(h)).unwrap();
    let mut s = 31u64;
    while !m.started() {
        let (x, c) = draw(&mut s, 1.0, None);
        learn(&mut m, &x, c, 1.0, 1.0);
    }
    for _ in 0..20 {
        let (x, c) = draw(&mut s, 1.0, None);
        learn(&mut m, &x, c, 1.0, 1.0);
    }
    assert_eq!(m.pull, 0.0);
    let failures = m.solve_failures;
    m.work.hook.factor_fails = true;
    let (x, c) = draw(&mut s, 1.0, None);
    learn(&mut m, &x, c, 1.0, 1.0);
    assert_eq!(m.solve_failures, failures + 1);
    assert_eq!(m.pull, 1.0 - lam, "the failed row's decay is kept");
    m.work.hook.factor_fails = false;
    let (x, c) = draw(&mut s, 1.0, None);
    learn(&mut m, &x, c, 1.0, 1.0);
    assert_eq!(m.pull, 0.0);
}

/// DESIGN 5 and 8: a declared class no row takes holds its probability at
/// the mean row near the share its floor gives it, `κ/W` (within a factor
/// of 3, at half-lives of 20 and 100 over 6,000 rows), every parameter
/// finite and no step failing. While it is empty no coefficient is
/// reported, and a row served has it at a small share; once the rows place
/// every class at the defaults there is no top-up.
#[test]
fn an_empty_class_holds_at_its_floor() {
    for h in [20.0, 100.0] {
        let mut m = Multinomial::new(cfg3(h)).unwrap();
        let mut s = 13u64;
        for t in 0..6_000 {
            let (x, c) = draw(&mut s, 1.0, Some(1));
            let st = learn(&mut m, &x, c, 1.0, 1.0);
            assert!(!m.reports(), "h {h}: row {t}");
            assert!(st.pred[2].is_nan() || st.pred[2] < 0.2, "h {h}: row {t}");
            assert!(m.params.iter().all(|p| p.is_finite()));
        }
        assert!(m.started());
        assert_eq!(m.solve_failures(), 0, "h {h}");
        let mut w = Work::default();
        augment(true, &m.mean, &mut w.xt);
        fit::softmax(&m.params, 4, &w.xt, &[], &mut w.z, &mut w.p);
        let kappa = kappa_of(&m);
        let total: f64 = m.class_w.iter().sum();
        let share = kappa[1] / total;
        let ratio = w.p[1] / share;
        assert!(
            (1.0 / 3.0..3.0).contains(&ratio),
            "h {h}: {} against {share}",
            w.p[1]
        );
        // The class comes: a fit that places it reads no top-up.
        let mut served = 0;
        for _ in 0..2_000 {
            let (x, c) = draw(&mut s, 1.0, None);
            let k = kappa_of(&m);
            if m.reports() {
                assert!(k.iter().all(|&v| v == 0.0), "h {h}: reported at {k:?}");
            }
            let st = learn(&mut m, &x, c, 1.0, 1.0);
            served += usize::from(st.pred.iter().all(|v| v.is_finite()));
        }
        assert!(served > 500, "h {h}: {served}");
    }
}

/// DESIGN 6: without decay a declared class no row takes sits within a
/// decade of the batch optimum's probability at the mean row after 3,000
/// rows (the prior's objective, its pseudo-rows `R/C` of a row on that
/// class): the full information is the pseudo-row's own curvature.
#[test]
fn an_empty_class_without_decay_follows_the_batch_optimum() {
    let mut m = Multinomial::new(cfg3(f64::INFINITY)).unwrap();
    let mut s = 17u64;
    let rows: Vec<(Vec<f64>, usize)> = (0..3_000).map(|_| draw(&mut s, 1.0, Some(2))).collect();
    for (x, c) in &rows {
        learn(&mut m, x, *c, 1.0, 1.0);
    }
    let kappa = kappa_of(&m);
    assert!(kappa[2] > 0.0 && kappa[0] == 0.0);
    let (mut ridge, b, v) = (Vec::new(), buffer(&rows), vec![1.0; rows.len()]);
    Multinomial::ridge_into(&m.cfg, m.unit(), &m.mean, &m.spread, &mut ridge);
    let prob = Problem {
        icpt: true,
        k: 3,
        nc: 3,
        n_off: 0,
        rows: &b,
        width: 6,
        v: &v,
        prior: Prior {
            weight: kappa.iter().sum(),
            kappa: &kappa,
            age: 1.0,
            mean: &m.mean,
            off: &[],
            ridge: &ridge,
        },
        s_cut: m.cfg.s_cut(),
        frozen: None,
    };
    let opt = prob.fit(&m.params);
    assert!(opt.converged);
    let mut w = Work::default();
    augment(true, &m.mean, &mut w.xt);
    fit::softmax(&m.params, 4, &w.xt, &[], &mut w.z, &mut w.p);
    let rec = w.p[2];
    fit::softmax(&opt.params, 4, &w.xt, &[], &mut w.z, &mut w.p);
    let ratio = rec / w.p[2];
    assert!((0.1..10.0).contains(&ratio), "{rec} against {}", w.p[2]);
}

/// DESIGN 11: classes no noise separates, under a half-life: every
/// parameter finite and no step failing over 10,000 rows, the gate
/// withholding as the slopes grow, and a contrary row moving the fit by a
/// bounded step.
#[test]
fn a_separated_stream_stays_finite_and_is_withheld() {
    let mut m = Multinomial::new(cfg3(50.0)).unwrap();
    let mut s = 19u64;
    let mut late_served = 0;
    for t in 0..10_000 {
        let x = vec![normal(&mut s), normal(&mut s), normal(&mut s)];
        let c = usize::from(x[0] > 0.0) + usize::from(x[0] > 1.0);
        let st = learn(&mut m, &x, c, 1.0, 1.0);
        assert!(m.params.iter().all(|p| p.is_finite()), "row {t}");
        if t >= 9_000 {
            late_served += usize::from(st.pred[0].is_finite());
        }
    }
    assert_eq!(m.solve_failures(), 0);
    assert!(late_served < 200, "{late_served}");
    let before = m.params.clone();
    learn(&mut m, &[2.0, 0.0, 0.0], 0, 1.0, 1.0);
    let mv = before
        .iter()
        .zip(&m.params)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let big = before.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    assert!(mv.is_finite() && mv < 0.5 * big.max(10.0), "{mv} on {big}");
}

/// D1: after a gap of 4 to 1,200 half-lives (or the same stretch of null
/// labels), on an ordinary first row and on a surprising one, the fit comes
/// back: no coefficient runs away, and within 600 rows the served rows'
/// log loss is the truth's within 0.1. Before, at a half-life of 200 rows
/// and gaps of 15 half-lives or more, 7 streams of 8 ran to log losses of
/// 450 on a surprising first row.
#[test]
#[ignore = "extended: 24 streams of 1,500 rows"]
fn a_gap_comes_back() {
    let h = 200.0;
    for gap in [4.0, 15.0, 60.0, 1_200.0] {
        for null in [false, true] {
            for surprise in [false, true] {
                let mut m = Multinomial::new(cfg3(h)).unwrap();
                let mut s = 23u64;
                for _ in 0..800 {
                    let (x, c) = draw(&mut s, 1.0, None);
                    learn(&mut m, &x, c, 1.0, 1.0);
                }
                if null {
                    for _ in 0..(gap * h) as usize {
                        let (x, _) = draw(&mut s, 1.0, None);
                        m.step(&x, &[None], 1.0, 1.0);
                    }
                }
                let d = if null { 1.0 } else { gap * h };
                let (x, c) = if surprise {
                    (vec![3.0, 7.0, 1.0], 2)
                } else {
                    draw(&mut s, 1.0, None)
                };
                learn(&mut m, &x, c, d, 1.0);
                let (mut loss, mut truth, mut n) = (0.0, 0.0, 0);
                for t in 0..700 {
                    let (x, c) = draw(&mut s, 1.0, None);
                    let st = learn(&mut m, &x, c, 1.0, 1.0);
                    let big = m.params.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
                    assert!(
                        big < 20.0,
                        "gap {gap} null {null} surprise {surprise}: {big}"
                    );
                    if t >= 100 && st.pred[0].is_finite() {
                        loss -= st.pred[1 + c].ln();
                        let z: Vec<f64> = BETA3
                            .iter()
                            .map(|b| b[0] + b[1] * x[0] + b[2] * x[1] + b[3] * x[2])
                            .collect();
                        let lz = z.iter().map(|v| v.exp()).sum::<f64>().ln();
                        truth -= z[c] - lz;
                        n += 1;
                    }
                }
                assert!(n > 300, "gap {gap}: {n} served");
                let excess = (loss - truth) / n as f64;
                assert!(
                    excess < 0.1,
                    "gap {gap} null {null} surprise {surprise}: {excess}"
                );
            }
        }
    }
}

/// D1, the line's two sides: a gap whose aged history is just over one
/// row of its own does not restart; just under, it does, and the model is
/// then a new one fed the rows from that row on, to the bit.
#[test]
fn the_restart_line_has_two_sides() {
    let h = 20.0;
    let feed = |m: &mut Multinomial, s: &mut u64, n: usize| {
        for _ in 0..n {
            let (x, c) = draw(s, 1.0, None);
            learn(m, &x, c, 1.0, 1.0);
        }
    };
    let mut m = Multinomial::new(cfg3(h)).unwrap();
    let mut s = 29u64;
    feed(&mut m, &mut s, 600);
    assert!(m.started());
    // `λ W = 1` at a gap of `h log2 W`.
    let edge = h * m.w_label.log2();
    let (x, c) = draw(&mut s, 1.0, None);
    let mut over = m.clone();
    learn(&mut over, &x, c, edge * (1.0 - 1e-9), 1.0);
    assert_eq!(over.restarts(), 0);
    let mut under = m.clone();
    learn(&mut under, &x, c, edge * (1.0 + 1e-9), 1.0);
    assert_eq!(under.restarts(), 1);
    // A restart is a new stream from its row on: a new model fed that row,
    // with its clock step, then the same rows.
    let mut new = Multinomial::new(cfg3(h)).unwrap();
    learn(&mut new, &x, c, edge * (1.0 + 1e-9), 1.0);
    let (mut s1, mut s2) = (31u64, 31u64);
    for _ in 0..400 {
        let (x, c) = draw(&mut s1, 1.0, None);
        let a = learn(&mut under, &x, c, 1.0, 1.0);
        let (x2, c2) = draw(&mut s2, 1.0, None);
        let b = learn(&mut new, &x2, c2, 1.0, 1.0);
        let same = a
            .pred
            .iter()
            .zip(&b.pred)
            .all(|(p, q)| p.to_bits() == q.to_bits());
        assert!(same, "{:?} against {:?}", a.pred, b.pred);
    }
    assert_eq!(under.params, new.params);
}

/// D1: a stream that never reaches the line runs to the bit as it did
/// with no line at all, gaps and null stretches short of it included.
#[test]
fn a_stream_short_of_the_line_is_untouched() {
    let h = 30.0;
    let run = |no_restart: bool| {
        let mut m = Multinomial::new(cfg3(h)).unwrap();
        m.work.hook.no_restart = no_restart;
        let mut s = 37u64;
        let mut out = Vec::new();
        for t in 0..2_000 {
            let (x, c) = draw(&mut s, 1.0, None);
            let d = if t % 500 == 499 { 3.0 * h } else { 1.0 };
            let y = if t % 300 < 20 { None } else { Some(c as f64) };
            let w = [1.0, 0.5, 2.0, 0.0][t % 4];
            let st = m.step(&x, &[y], d, w);
            out.extend(st.pred.iter().map(|v| v.to_bits()));
        }
        assert_eq!(m.restarts(), 0);
        (out, m.params)
    };
    assert_eq!(run(false), run(true));
}

/// Fable's A1: a history the line reads in the weights' own units. A
/// stream of weights `1e-4` whose weights' own size reads 1 (no state of
/// this model is written without it, but `glm`'s states of earlier schemas
/// load so) does not start again on its next row: its history weighs far
/// more than that row. (The fit then moves by the prior's unit, which reads
/// 1 too; only the restart is this line's.)
#[test]
fn light_weights_never_read_as_no_history() {
    let mut m = Multinomial::new(cfg3(200.0)).unwrap();
    let mut s = 41u64;
    for _ in 0..1_500 {
        let (x, c) = draw(&mut s, 1.0, None);
        learn(&mut m, &x, c, 1.0, 1e-4);
    }
    assert!(m.start.tried > 0, "the line is read");
    m.own_size = Vec::new();
    let (x, c) = draw(&mut s, 1.0, None);
    learn(&mut m, &x, c, 1.0, 1e-4);
    assert_eq!(m.restarts(), 0);
    // Without the second clause it would have: the history, `λ W`, is
    // under the 1 the size reads.
    assert!(m.cfg.decay.factor(1.0) * m.w_label < 1.0);
}

/// Fable's A2: a gap while the start waits, after a try has installed a fit
/// that can be served, restarts it too: no served row is far off after the
/// gap. And the mark is one try: a dense stream at a half-life of 1.1 rows
/// never starts again (from the second buffered row it would, on every
/// other row, and never try).
#[test]
fn a_gap_while_the_start_waits_restarts_it() {
    let h = 200.0;
    let mut m = Multinomial::new(cfg3(h)).unwrap();
    let mut s = 43u64;
    while m.start.tried == 0 {
        let (x, c) = draw(&mut s, 1.0, None);
        learn(&mut m, &x, c, 1.0, 1.0);
    }
    assert!(!m.started() && m.start.installed);
    let (x, c) = (vec![3.0, 7.0, 1.0], 2);
    learn(&mut m, &x, c, 50.0 * h, 1.0);
    assert_eq!(m.restarts(), 1);
    assert!(!m.start.installed && m.buffered() == 1);
    for _ in 0..600 {
        let (x, c) = draw(&mut s, 1.0, None);
        let st = learn(&mut m, &x, c, 1.0, 1.0);
        if st.pred[0].is_finite() {
            assert!(st.pred[1 + c] > 1e-4, "{:?}", st.pred);
        }
        assert!(m.params.iter().all(|p| p.abs() < 20.0));
    }
    for h in [1.1, 1.5, 3.0] {
        let mut m = Multinomial::new(cfg3(h)).unwrap();
        let mut s = 47u64;
        for _ in 0..400 {
            let (x, c) = draw(&mut s, 1.0, None);
            learn(&mut m, &x, c, 1.0, 1.0);
        }
        assert_eq!(m.restarts(), 0, "h {h}");
    }
}

/// D2: short half-lives are served. The start commits at the decay's
/// plateau, and the gate serves a fit its rows place: at half-lives of 10
/// and 20 rows the first row served comes within 400 rows, and a fifth of
/// the rows after it are served (before, half-lives of 5 to 20 rows waited
/// 5,461 rows for the room).
#[test]
fn short_half_lives_are_served() {
    for h in [10.0, 20.0] {
        let mut m = Multinomial::new(MultinomialCfg {
            n_features: 1,
            n_classes: 3,
            decay: Decay::Halflife(h),
            ..MultinomialCfg::default()
        })
        .unwrap();
        let mut s = 53u64;
        let (mut first, mut served) = (None, 0);
        for t in 0..2_000 {
            let x = normal(&mut s);
            let z = [0.0, 0.8 * x, -0.6 * x + 0.2];
            let lz = z.iter().map(|v: &f64| v.exp()).sum::<f64>();
            let u = unif(&mut s) * lz;
            let c = if u < 1.0 {
                0
            } else if u < 1.0 + z[1].exp() {
                1
            } else {
                2
            };
            let st = learn(&mut m, &[x], c, 1.0, 1.0);
            if st.pred[0].is_finite() {
                first.get_or_insert(t);
                served += 1;
            }
        }
        let first = first.expect("never served");
        assert!(first < 400, "h {h}: first served at {first}");
        assert!(served > (2_000 - first) / 5, "h {h}: {served}");
    }
}

/// The gate: a row far off the learned rows, along a direction the classes'
/// scores hardly tell apart, is withheld where a row at their mean is
/// served; `max_se` of `inf` serves both. The factor it reads after a row that aged the state
/// without a step, formed from the state, is the step's to the bit.
#[test]
fn the_gate_reads_the_row() {
    let mut m = Multinomial::new(cfg3(f64::INFINITY)).unwrap();
    let mut s = 59u64;
    for _ in 0..600 {
        let (x, c) = draw(&mut s, 1.0, None);
        learn(&mut m, &x, c, 1.0, 1.0);
    }
    assert!(m.start.installed && m.reports());
    let mean = m.mean.clone();
    let far = [40.0, -60.0, 20.0];
    assert_eq!(m.predict(&mean, 0.0).withheld, Reason::None);
    assert_eq!(m.predict(&far, 0.0).withheld, Reason::NotIdentified);
    let free = MultinomialCfg {
        max_se: f64::INFINITY,
        ..m.cfg.clone()
    };
    let mut open = m.clone();
    open.cfg = free;
    assert_eq!(open.predict(&far, 0.0).withheld, Reason::None);
    // The cached factor against the one formed from the state (lower triangle to the bit).
    let cached = m.work.ld.clone();
    assert!(m.work.read_ok);
    let mut fresh = Work::default();
    assert!(m.form_factor(&mut fresh));
    let f = m.cfg.n_frame();
    for j in 0..f {
        for i in j..f {
            assert_eq!(cached[(i, j)].to_bits(), fresh.ld[(i, j)].to_bits());
        }
    }
}

/// An offset the same for every class moves no probability, and an offset
/// that varies with the row and the class is read as a known part of each
/// class's score: a stream whose classes carry one is fitted to its true
/// coefficients with it, and away from them without it.
#[test]
fn offsets_are_known_utilities() {
    let truth = [[0.0, 0.0], [0.3, 0.7], [-0.4, -0.5]];
    let row_of = |s: &mut u64| {
        let x = normal(s);
        let o = [0.0, 1.5 * normal(s), 1.5 * normal(s)];
        let z: Vec<f64> = (0..3)
            .map(|c| truth[c][0] + truth[c][1] * x + o[c])
            .collect();
        let lz: f64 = z.iter().map(|v| v.exp()).sum();
        let u = unif(s) * lz;
        let mut acc = 0.0;
        let mut y = 2;
        for (c, v) in z.iter().enumerate() {
            acc += v.exp();
            if u < acc {
                y = c;
                break;
            }
        }
        (x, o, y)
    };
    let base = MultinomialCfg {
        n_features: 1,
        n_classes: 3,
        ..MultinomialCfg::default()
    };
    let mut with = Multinomial::new(MultinomialCfg {
        offset: true,
        ..base.clone()
    })
    .unwrap();
    let mut without = Multinomial::new(base.clone()).unwrap();
    let mut s = 61u64;
    for _ in 0..8_000 {
        let (x, o, y) = row_of(&mut s);
        learn(&mut with, &[x, o[0], o[1], o[2]], y, 1.0, 1.0);
        learn(&mut without, &[x], y, 1.0, 1.0);
    }
    let theta = |p: &[f64]| [p[2] - p[0], p[3] - p[1], p[4] - p[0], p[5] - p[1]];
    let want = [0.3, 0.7, -0.4, -0.5];
    let got = theta(&with.params);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 0.1, "{got:?}");
    }
    let off = theta(&without.params);
    assert!(
        off.iter().zip(&want).any(|(g, w)| (g - w).abs() > 0.1),
        "{off:?}"
    );
    // A common offset cancels.
    let mut plain = Multinomial::new(base.clone()).unwrap();
    let mut common = Multinomial::new(MultinomialCfg {
        offset: true,
        ..base
    })
    .unwrap();
    let mut s = 67u64;
    for _ in 0..1_000 {
        let (x, o, y) = row_of(&mut s);
        let a = learn(&mut plain, &[x], y, 1.0, 1.0);
        let b = learn(&mut common, &[x, o[1], o[1], o[1]], y, 1.0, 1.0);
        for (p, q) in a.pred.iter().zip(&b.pred) {
            assert!(
                (p.is_nan() && q.is_nan()) || (p - q).abs() < 1e-9,
                "{p} {q}"
            );
        }
    }
}

/// The second-order term reads the fit's variance at the rows' decay share
/// times their own size, `ρ u`, a ratio whose numerator is `Σw²` with each
/// weight's decay squared: two models that differ only in that sum take a
/// row differently. So does a row of half the history's weight, or of all
/// of it, since neither outweighs the history beyond what `f64` holds.
#[test]
fn a_row_reads_the_decay_share_of_the_history_beside_it() {
    let mut m = Multinomial::new(cfg3(500.0)).unwrap();
    let mut s = 61u64;
    for _ in 0..3000 {
        let (x, c) = draw(&mut s, 1.0, None);
        learn(&mut m, &x, c, 1.0, 1.0);
    }
    assert!(m.started());
    let held = m.cfg.decay.factor(1.0) * m.w_label;
    let mut other = m.clone();
    other.class_w2 *= 0.5;
    for _ in 0..8 {
        let (x, c) = draw(&mut s, 1.0, None);
        let step = |mut at: Multinomial, w: f64| {
            learn(&mut at, &x, c, 1.0, w);
            assert_eq!(at.restarts(), m.restarts());
            at.params
        };
        for w in [0.5 * held, held] {
            let (a, b) = (step(m.clone(), w), step(other.clone(), w));
            assert_ne!(a, m.params, "the row of weight {w} moved nothing");
            assert_ne!(a, b, "weight {w}");
        }
    }
}
