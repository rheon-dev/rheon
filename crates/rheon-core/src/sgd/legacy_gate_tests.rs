//! The unstable rate's gate, as a state saved before the step's cap keeps
//! it (review 584, M6-1; `Sgd::legacy`): the gate's tests from before the
//! cap, each on a model made as such a state loads -- the gains kept, the
//! rate uncapped, the earlier rules -- so the gate goes on as the build that
//! wrote the state ran it (docs/PLAN.md task 278, D8; tasks 282, 314, 316,
//! 347).

use super::*;

/// A model as a state saved before the cap loads: the gate's sums kept and
/// the earlier rules ([`Sgd::legacy`]).
fn gated(c: SgdCfg) -> Result<Sgd, String> {
    let mut m = Sgd::new(c)?;
    m.legacy = true;
    m.warmup.keep_rules_before_584();
    if m.cfg.target_spread && caps_rate(&m.cfg) {
        m.gain = vec![StepGain::default(); m.cfg.n_targets];
    }
    Ok(m)
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn cfg(loss: SgdLoss, schedule: LearningRate, learning_rate: f64) -> SgdCfg {
    SgdCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(300.0),
        loss,
        learning_rate,
        schedule,
        l2: 0.0,
        min_weight: 3.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: true,
        strict_binary: false,
        huber_scale: if matches!(loss, SgdLoss::Huber { .. }) {
            crate::HuberScale::Mad
        } else {
            crate::HuberScale::Rms
        },
        huber_scale_decay: None,
        refit_rows: 0,
        target_spread: true,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// Three features at their own levels and scales, a target at `level` with
/// uniform noise and, every 23rd row, an outlier of +40: no libm on the
/// path, so the bits are every platform's.
fn rows(n: usize, level: f64) -> Vec<Row> {
    let mut s = 5u64;
    (0..n)
        .map(|i| {
            let x = [
                0.5 + lcg(&mut s),
                -2.0 + 3.0 * lcg(&mut s),
                4.0 + 0.5 * lcg(&mut s),
            ];
            let out = if i % 23 == 7 { 40.0 } else { 0.0 };
            let y = level + 0.3 + 1.5 * x[0] - 0.7 * x[1] + 2.0 * x[2] + 0.5 * lcg(&mut s) + out;
            (x, y)
        })
        .collect()
}

type Row = ([f64; 3], f64);

/// The step gain the gate reads, by hand: `q = lr·(w·c·|z̃|² + l2)` a
/// stepped row, without a scaler `z̃ = [1, x]`, the sums decayed by
/// `2^(-1/100)`, and a prediction withheld while `Σq² > 2·Σq` from the
/// rows before. At a constant rate past the bound it withholds nearly every
/// row; under `inv_scaling` from the same rate its first rows, until the
/// rate has fallen; at a stable rate none. `predict` withholds the rows
/// `step` does.
#[test]
fn the_gate_reads_the_step_gains_mean_square_against_their_mean() {
    let rows = rows(3000, 0.0);
    let cases = [
        (
            "constant past the bound",
            LearningRate::Constant,
            0.15,
            2900,
        ),
        (
            "inv_scaling",
            LearningRate::InvScaling { power: 1.0 },
            0.15,
            1,
        ),
        ("stable", LearningRate::Constant, 0.005, 0),
    ];
    for (what, schedule, lr, at_least) in cases {
        let c = SgdCfg {
            standardize: false,
            l2: 0.001,
            min_weight: 0.0,
            ..cfg(SgdLoss::Squared, schedule, lr)
        };
        let mut m = gated(c.clone()).unwrap();
        let (mut q1, mut q2, mut n, mut w_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut withheld = 0;
        let mut released_after = false;
        for (i, (x, y)) in rows.iter().enumerate() {
            let want = q2 > 2.0 * q1;
            let ahead = m.predict(x, 1.0).pred[0];
            let pred = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert_eq!(
                ahead.to_bits(),
                pred.to_bits(),
                "{what}, row {i}: predict and step"
            );
            let gated = want;
            assert_eq!(pred.is_nan(), want, "{what}, row {i}");
            assert_eq!(m.unstable(), {
                // The row just learned joins the sums the next row reads.
                let lam = c.decay.factor(1.0);
                let lr_row = match schedule {
                    LearningRate::InvScaling { power } => lr / (1.0 + lam * w_sum).powf(power),
                    _ => lr,
                };
                if i > 0 {
                    let zz = 1.0 + x.iter().map(|v| v * v).sum::<f64>();
                    // Bounded as it enters: at most the larger of 2 and
                    // four times the mean before it; the first whole.
                    let q = lr_row * (zz + c.l2);
                    let q = if n > 0.0 {
                        q.min(f64::max(2.0, 4.0 * q1 / n))
                    } else {
                        q
                    };
                    q1 = GAIN_DECAY * q1 + q;
                    q2 = GAIN_DECAY * q2 + q * q;
                    n = GAIN_DECAY * n + 1.0;
                }
                w_sum = lam * w_sum + 1.0;
                q2 > 2.0 * q1
            });
            withheld += usize::from(gated);
            released_after |= withheld > 0 && !gated;
        }
        println!("{what}: {withheld} rows withheld");
        assert!(withheld >= at_least, "{what}: {withheld}");
        if at_least == 0 {
            assert_eq!(withheld, 0, "{what}");
        }
        if matches!(schedule, LearningRate::InvScaling { .. }) {
            assert!(
                released_after,
                "{what}: the gate never let a row through again"
            );
        }
    }
}

/// Each gain after the first enters bounded at the larger of 2 and four
/// times the running mean before it, `q̂ = min(q, max(2, 4·Σq/n))`: at a
/// mean of 1 a gain of 10 enters as 4, and at a mean of a quarter a gain of
/// 3 enters as the floor, 2. The first enters whole, at most the cap; one
/// that is not a number enters at the bound; a gain of 0 leaves the sums
/// alone.
#[test]
fn each_gain_enters_bounded_by_four_times_the_mean_before_it() {
    let at = |q: f64, n: f64| StepGain {
        q,
        q2: q * q,
        n,
        resting: false,
        rested: 0,
    };
    assert_eq!(at(1.0, 1.0).bounded(10.0), 4.0);
    assert_eq!(at(3.0, 2.0).bounded(10.0), 6.0);
    assert_eq!(at(1.0, 1.0).bounded(3.0), 3.0);
    assert_eq!(at(0.25, 1.0).bounded(3.0), 2.0);
    assert_eq!(at(0.25, 1.0).bounded(1.5), 1.5);
    assert_eq!(at(0.25, 1.0).bounded(f64::NAN), 2.0);
    assert_eq!(StepGain::default().bounded(10.0), 10.0);
    assert_eq!(StepGain::default().bounded(1e300), GAIN_CAP);
    let mut g = at(1.0, 1.0);
    g.learn(0.0, false);
    assert_eq!(g, at(1.0, 1.0));
    g.learn(10.0, false);
    assert_eq!(
        g,
        StepGain {
            q: GAIN_DECAY + 4.0,
            q2: GAIN_DECAY + 16.0,
            n: GAIN_DECAY + 1.0,
            resting: false,
            rested: 1,
        }
    );
}

/// The gate is the output's alone: a model whose gains are forced past the
/// bound learns every row as one whose gains are not -- the coefficients,
/// the residual scale and its sketch, the target's spread -- and only its
/// predictions are withheld (docs/PLAN.md task 278, D10's rule).
#[test]
fn the_gate_moves_nothing_the_fit_learns() {
    let rows = rows(400, 100.0);
    let c = cfg(
        SgdLoss::Huber { delta: 1.345 },
        LearningRate::Constant,
        0.05,
    );
    let mut free = gated(c.clone()).unwrap();
    let mut gated = gated(c).unwrap();
    gated.gain[0] = StepGain {
        q: 0.0,
        q2: 1e300,
        n: 1.0,
        resting: false,
        rested: 0,
    };
    let mut withheld = 0;
    for (x, y) in &rows {
        let a = free.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let b = gated.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        withheld += usize::from(a.is_finite() && b.is_nan());
    }
    assert!(withheld > 390, "{withheld} rows withheld");
    assert_eq!(free.beta, gated.beta);
    assert_eq!((&free.sig2, &free.wsig), (&gated.sig2, &gated.wsig));
    assert_eq!(free.mad, gated.mad);
    assert_eq!(free.spread, gated.spread);
}

/// The state's step gains are checked against its cfg as it is read: kept
/// exactly under `target_spread` with a shared rate and a loss with a
/// curvature.
#[test]
fn a_state_whose_gains_disagree_with_its_cfg_is_refused() {
    let m = gated(cfg(SgdLoss::Squared, LearningRate::Constant, 0.05)).unwrap();
    assert_eq!(m.gain.len(), 1);
    let bytes = rmp_serde::to_vec_named(&m).unwrap();
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let rmpv::Value::Map(entries) = &mut v else {
        panic!("a map")
    };
    let gain = entries
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some("gain"))
        .unwrap();
    gain.1 = rmpv::Value::Array(vec![]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &v).unwrap();
    let err = rmp_serde::from_slice::<Sgd>(&bytes)
        .unwrap_err()
        .to_string();
    assert!(err.contains("its saved learning-rate state"), "{err}");
    for (what, c, kept) in [
        (
            "adagrad",
            cfg(SgdLoss::Squared, LearningRate::AdaGrad, 0.1),
            0,
        ),
        (
            "quantile",
            cfg(SgdLoss::Quantile { tau: 0.5 }, LearningRate::Constant, 0.1),
            0,
        ),
        (
            "off",
            SgdCfg {
                target_spread: false,
                ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.1)
            },
            0,
        ),
        (
            "logistic",
            cfg(SgdLoss::Logistic, LearningRate::Constant, 0.1),
            1,
        ),
    ] {
        assert_eq!(gated(c).unwrap().gain.len(), kept, "{what}");
    }
}

/// Task 281 (mutants): each step gain, by hand, as a number rather than
/// the gate's verdict alone: `q = lr·(w·c·|z̃|² + l2)` with `z̃ = [1, x]`
/// and `c` the loss's curvature at the row's prediction -- 1 under the
/// squared loss, 1 inside the Huber cut and 0 outside it, `p` under the
/// Poisson link, `p(1 − p)` under the logistic -- the sums decayed by
/// `2^(-1/100)` a stepped row. The weights are uneven and `l2` is not 0,
/// so the curvature, the weight, the row's length and the ridge each move
/// `q` on their own.
#[test]
fn each_step_gain_is_the_rate_times_the_curvature_along_the_row() {
    let rows = rows(400, 0.0);
    let cases = [
        ("squared", SgdLoss::Squared),
        ("huber", SgdLoss::Huber { delta: 1.345 }),
        ("poisson", SgdLoss::Poisson),
        ("logistic", SgdLoss::Logistic),
    ];
    for (what, loss) in cases {
        let c = SgdCfg {
            standardize: false,
            l2: 0.01,
            min_weight: 0.0,
            ..cfg(loss, LearningRate::Constant, 0.002)
        };
        let lr = c.learning_rate;
        let mut m = gated(c.clone()).unwrap();
        let (mut q1, mut q2, mut n) = (0.0f64, 0.0f64, 0.0f64);
        let (mut learned, mut inside, mut outside) = (0usize, 0usize, 0usize);
        let mut s = 17u64;
        for (i, (x, y)) in rows.iter().enumerate() {
            // A target each loss teaches from: a count, a label, or the
            // stream's own.
            let y = match loss {
                SgdLoss::Poisson => (y.abs() / 4.0).floor(),
                SgdLoss::Logistic => f64::from(*y > 10.0),
                _ => *y,
            };
            let w = 0.5 + lcg(&mut s).abs();
            let first = m.level.first().is_some_and(|lv| lv.w == 0.0);
            let p = m.link(dot(&m.beta[0], 1, x));
            let scale = m.scale(0);
            m.step(x, &[Some(y)], 1.0, w);
            // Held awake: this reads each gain's arithmetic, and a calm gate
            // rests (`the_calm_gate_rests_and_wakes_on_a_wide_residual`).
            if let Some(g) = m.gain.first_mut() {
                g.resting = false;
            }
            // The level's first row takes the whole residual and nothing
            // else: no step, no gain.
            if first {
                continue;
            }
            let curvature = match loss {
                SgdLoss::Squared => 1.0,
                SgdLoss::Huber { delta } => {
                    let within = scale.is_none_or(|sc| (p - y).abs() <= delta * sc);
                    if within {
                        inside += 1;
                    } else {
                        outside += 1;
                    }
                    f64::from(within)
                }
                SgdLoss::Poisson => p,
                SgdLoss::Logistic => p * (1.0 - p),
                _ => unreachable!(),
            };
            let zz = 1.0 + x.iter().map(|v| v * v).sum::<f64>();
            let q = lr * (w * curvature * zz + c.l2);
            let q = if n > 0.0 {
                q.min(f64::max(2.0, 4.0 * q1 / n))
            } else {
                q
            };
            q1 = GAIN_DECAY * q1 + q;
            q2 = GAIN_DECAY * q2 + q * q;
            n = GAIN_DECAY * n + 1.0;
            learned += 1;
            let g = m.gain[0];
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
            assert!(
                close(g.q, q1) && close(g.q2, q2) && g.n.to_bits() == n.to_bits(),
                "{what}, row {i}: the gains {g:?}, by hand ({q1}, {q2}, {n})"
            );
        }
        assert!(learned > 390, "{what}: {learned} rows stepped");
        if matches!(loss, SgdLoss::Huber { .. }) {
            assert!(
                inside > 100 && outside > 5,
                "{what}: {inside} rows inside the cut, {outside} outside"
            );
        }
    }
}

/// Task 281 (mutants): `unstable_targets` is each target's own verdict: a
/// target at a rate past its bound and one that never learned (its target
/// always null) read `[true, false]`; a fresh model `[false, false]`; a
/// model that keeps no gains (AdaGrad's per-slot rate) nothing.
#[test]
fn each_target_has_its_own_verdict() {
    let rows = rows(300, 0.0);
    let mut m = gated(SgdCfg {
        n_targets: 2,
        standardize: false,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.15)
    })
    .unwrap();
    assert_eq!(m.unstable_targets(), vec![false, false]);
    for (x, y) in &rows {
        m.step(x, &[Some(*y), None], 1.0, 1.0);
    }
    assert_eq!(m.unstable_targets(), vec![true, false]);
    assert!(m.unstable());
    let ada = gated(cfg(SgdLoss::Squared, LearningRate::AdaGrad, 0.1)).unwrap();
    assert!(ada.unstable_targets().is_empty());
}

/// The gate's verdict under the recursion without the bound: `q` and `q²`
/// whole, at most [`GAIN_CAP`], over `qs`; the rows withheld from `from`.
fn unbounded_withheld(qs: &[f64], from: usize) -> usize {
    let (mut q1, mut q2) = (0.0f64, 0.0f64);
    let mut withheld = 0;
    for (i, &q) in qs.iter().enumerate() {
        withheld += usize::from(i >= from && q2 > 2.0 * q1);
        let q = q.min(GAIN_CAP);
        q1 = GAIN_DECAY * q1 + q;
        q2 = GAIN_DECAY * q2 + q * q;
    }
    withheld
}

/// One wide row cannot hold the output: its gain enters bounded at the
/// larger of 2 and four times the running mean, and a gain at 2 adds
/// `q² − 2q = 0` to the margin. On raw features at a stable rate, a row
/// whose first feature is 100 or 1e4, after 300 or 1,000 rows, withholds no
/// row after it; whole, its gain held the output for hundreds to thousands
/// of rows (the recursion without the bound, on the same gains, is the
/// evidence the row is wide enough to). The first gain has no mean to be
/// wide against and enters whole: as the first stepped row (the first
/// learned row sets the level and steps nothing) the same row withholds as
/// the unbounded recursion does.
#[test]
fn a_wide_row_moves_the_verdict_by_a_bounded_amount() {
    let base = rows(4000, 0.0);
    for spike in [100.0, 1e4] {
        for at in [1usize, 300, 1000] {
            let c = SgdCfg {
                standardize: false,
                min_weight: 0.0,
                ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.002)
            };
            let mut m = gated(c).unwrap();
            let mut qs = Vec::new();
            let mut withheld = 0;
            for (i, (x, y)) in base.iter().enumerate() {
                let mut x = *x;
                if i == at {
                    x[0] = spike;
                }
                let first = m.level[0].w == 0.0;
                let pred = m.step(&x, &[Some(*y)], 1.0, 1.0).pred[0];
                withheld += usize::from(i > at && pred.is_nan());
                if !first {
                    qs.push(0.002 * (1.0 + x.iter().map(|v| v * v).sum::<f64>()));
                }
            }
            let whole = unbounded_withheld(&qs, at);
            println!("spike {spike} at {at}: {withheld} withheld, {whole} unbounded");
            assert!(whole > 300, "spike {spike} at {at}: {whole} rows unbounded");
            if at == 1 {
                assert_eq!(
                    withheld, whole,
                    "spike {spike}: the first gain enters whole"
                );
            } else {
                assert_eq!(withheld, 0, "spike {spike} at row {at}");
            }
        }
    }
}

/// A rate that passes the bound mid-stream is withheld within two of the
/// gate's half-lives (100 stepped rows each): raw features scaled by 5
/// from row 2,000 put a stable rate's gains (about 0.1) past 2, and the
/// gate trips within 200 rows of it and withholds nearly every row after.
#[test]
fn a_rate_past_the_bound_trips_within_two_half_lives() {
    let base = rows(3000, 0.0);
    let c = SgdCfg {
        standardize: false,
        min_weight: 0.0,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.005)
    };
    let mut m = gated(c).unwrap();
    let mut first = None;
    let mut withheld = 0;
    for (i, (x, y)) in base.iter().enumerate() {
        let x = if i >= 2000 { x.map(|v| 5.0 * v) } else { *x };
        let pred = m.step(&x, &[Some(*y)], 1.0, 1.0).pred[0];
        if pred.is_nan() {
            assert!(i >= 2000, "row {i} withheld at the stable rate");
            first.get_or_insert(i);
            withheld += 1;
        }
    }
    let first = first.expect("the gate tripped");
    println!("tripped {} rows after; {withheld} withheld", first - 2000);
    assert!(first - 2000 <= 200, "tripped {} rows after", first - 2000);
    assert!(
        withheld >= 3000 - first - 50,
        "{withheld} withheld from row {first}"
    );
}

/// A refused row leaves a resting gate as it found it (task 316, review
/// 11's S1-1): neither its rest count `rested`, which says when the next
/// probe falls, nor `resting`, which a residual past `WAKE_SPREADS` of the
/// target's spread, or a probe's gain past `PROBE_WAKE` times the resting
/// mean, would otherwise clear. Inside the input bound a row's gradient
/// overflows only on a fit thrown far off, so the resting model's slopes
/// are set by hand to two such fits. At a slope of `1e200`, a row at
/// `x = 1e100` and a weight of `1e100` is predicted at `1e300`, a residual
/// that wakes the gate, and its slope gradient is `inf`: `1e500` from `x`
/// itself, and from a held fit's standardized `z` too, which a scaler that
/// takes the row in bounds by about the root of its rows. At slopes
/// of `±1e300`, a row at `x = 1e10` is predicted at `inf − inf`, not a
/// number: no residual wakes the gate, but a probe of the row's gain would.
/// Each is tried off a probe's row and on one.
#[test]
fn a_refused_step_leaves_a_resting_gate_as_it_was() {
    let rows = rows(1200, 0.0);
    let rested = resting(&rows[..1000]);
    let zero = [0.0; 3];
    refused_rows_leave_the_gate(&rested, |m| {
        let p = eta(m, &zero);
        m.step(&zero, &[Some(p)], 1.0, 1.0);
    });
}

/// The same once a scaler has warmed up and the fit is held in the
/// caller's units, where the step is mapped into them by the row's map and
/// refused there, on its own path (task 347: the gate's rest count and
/// wake are undone on each path a step is refused on, so each has a test).
/// The walk to (or off) a probe's row takes the stream's own rows.
#[test]
fn a_refused_held_step_leaves_a_resting_gate_as_it_was() {
    let rows = rows(2000, 0.0);
    let mut m = gated(SgdCfg {
        min_weight: 0.0,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.002)
    })
    .unwrap();
    let mut stream = rows.iter().cycle();
    for (x, y) in stream.by_ref().take(1000) {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let mut walked = 0;
    while !m.gain[0].resting || (m.gain[0].rested + 1).is_multiple_of(PROBE_ROWS) {
        walked += 1;
        assert!(
            walked <= AWAKE_ROWS + PROBE_ROWS,
            "the gate neither rested nor left a probe's row"
        );
        let (x, y) = stream.next().expect("a cycle");
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(
        m.warmup.switched(),
        "the fit is not held in the caller's units"
    );
    refused_rows_leave_the_gate(&m, |m| {
        let (x, y) = stream.next().expect("a cycle");
        m.step(x, &[Some(*y)], 1.0, 1.0);
    });
}

/// From `rested`, a resting model whose next row is not a probe's, each of
/// the two refused rows of [`a_refused_step_leaves_a_resting_gate_as_it_was`]
/// off a probe's row and on one, walked there by `walk`'s rows.
fn refused_rows_leave_the_gate(rested: &Sgd, mut walk: impl FnMut(&mut Sgd)) {
    for probe_row in [false, true] {
        let mut m = rested.clone();
        m.cfg.clip_gradient = f64::INFINITY;
        let mut walked = 0;
        while (m.gain[0].rested + 1).is_multiple_of(PROBE_ROWS) != probe_row {
            walk_to_a_probe(&mut walked);
            walk(&mut m);
            assert!(m.gain[0].resting);
        }
        for (what, slopes, x, w) in [
            ("wide", [1e200, 0.0, 0.0], [1e100, 0.0, 0.0], 1e100),
            ("not a number", [1e300, -1e300, 0.0], [1e10, 1e10, 0.0], 1.0),
        ] {
            let mut m = m.clone();
            m.beta[0][1..].copy_from_slice(&slopes);
            let p = eta(&m, &x);
            if what == "wide" {
                assert!(p.abs() > WAKE_SPREADS * m.unit(0), "{what}: p {p}");
            } else {
                assert!(p.is_nan(), "{what}: p {p}");
            }
            let (beta, gate) = (m.beta.clone(), m.gain[0]);
            m.step(&x, &[Some(0.0)], 1.0, w);
            assert_eq!(
                m.beta, beta,
                "{what}, probe {probe_row}: the row was not refused"
            );
            assert_eq!(
                m.gain[0], gate,
                "{what}, probe {probe_row}: the refused row moved the resting gate"
            );
        }
    }
}

/// A calm gate rests (task 314): once its sums hold `REST_WEIGHT` of rows
/// and their mean square is at most their mean, a stable rate's gate takes
/// no more gains -- its sums stand still, and it serves every row -- but a
/// probe's every `PROBE_ROWS` rows, until a probe or a residual past
/// `WAKE_SPREADS` of the target's spread wakes it. The waking row's gain
/// and the ones after join the sums, and the gate rests again once it has
/// taken `AWAKE_ROWS` of them and is calm.
#[test]
fn the_calm_gate_rests_and_wakes_on_a_wide_residual() {
    let rows = rows(3000, 0.0);
    let c = SgdCfg {
        standardize: false,
        min_weight: 0.0,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.002)
    };
    let mut m = gated(c).unwrap();
    let mut rested_at = None;
    let mut woke = None;
    let mut rested_again = None;
    let mut probed = 0;
    for (i, (x, y)) in rows.iter().enumerate() {
        let before = m.gain[0];
        // A wide residual at row 1,500: the target 100 times its spread off.
        let wide = i == 1500;
        let yv = if wide {
            y + 100.0 * m.spread.band(0, 1.0)
        } else {
            *y
        };
        let pred = m.step(x, &[Some(yv)], 1.0, 1.0).pred[0];
        assert!(
            i == 0 || pred.is_finite(),
            "row {i} withheld at a stable rate"
        );
        let after = m.gain[0];
        if before.resting && after.resting {
            assert_eq!(
                (after.q, after.q2, after.n),
                (before.q, before.q2, before.n),
                "row {i}"
            );
        }
        if before.resting && !after.resting && !wide {
            // Woken by a probe, on a probe's row, its gain taken.
            assert_eq!((before.rested + 1) % PROBE_ROWS, 0, "row {i}");
            assert_eq!(after.rested, 1, "row {i}");
            probed += 1;
        }
        if after.resting && rested_at.is_none() {
            rested_at = Some(i);
            assert!(after.n >= REST_WEIGHT && after.q2 <= after.q, "{after:?}");
        }
        if wide {
            assert!(before.resting, "the gate rested before row 1,500");
            assert!(after.n > before.n, "the waking row's gain joined the sums");
            woke = Some(i);
        }
        if woke.is_some() && rested_again.is_none() && after.resting && i > 1500 {
            rested_again = Some(i);
        }
    }
    let rested_at = rested_at.expect("the gate rested");
    println!(
        "rested at row {rested_at}, woke at {woke:?}, rested again at {rested_again:?}; \
         {probed} probes woke it"
    );
    assert!(rested_at <= 260, "rested at row {rested_at}");
    // Awake for `AWAKE_ROWS` gains after it woke, then calm again.
    let awake = AWAKE_ROWS as usize;
    assert!(
        rested_again.is_some_and(|r| (1500 + awake - 1..=1500 + 2 * awake).contains(&r)),
        "{rested_again:?}"
    );
}

/// Under Huber a residual that wakes a resting gate is past the cut, where
/// the loss has no curvature, so the waking row's gain is 0 and the sums
/// skip it (task 316, review 11's S1-3): the gate wakes with its sums and
/// its count of gains, `rested`, where they were, 0, and the first gain it
/// takes is the next row's inside the cut, which counts 1 and moves the
/// sums.
#[test]
fn a_huber_gate_wakes_on_a_wide_residual_without_its_gain() {
    let rows = rows(2000, 0.0);
    let c = SgdCfg {
        standardize: false,
        min_weight: 0.0,
        ..cfg(
            SgdLoss::Huber { delta: 1.345 },
            LearningRate::Constant,
            0.002,
        )
    };
    let mut m = gated(c).unwrap();
    let mut woke = false;
    for (i, (x, y)) in rows.iter().enumerate() {
        let before = m.gain[0];
        if i < 1500 || !before.resting || woke {
            m.step(x, &[Some(*y)], 1.0, 1.0);
            if woke && m.gain[0].n != before.n {
                assert_eq!(
                    m.gain[0].rested, 1,
                    "row {i}: the first gain after the wake"
                );
                return;
            }
            continue;
        }
        // The target 100 of its spreads off, on a row no probe falls on.
        if (before.rested + 1).is_multiple_of(PROBE_ROWS) {
            m.step(x, &[Some(*y)], 1.0, 1.0);
            continue;
        }
        let band = m.spread.band(0, 1.0);
        let cut = 1.345 * m.scale(0).expect("a residual scale");
        assert!(WAKE_SPREADS * band > cut, "band {band}, cut {cut}");
        m.step(x, &[Some(y + 100.0 * band)], 1.0, 1.0);
        let after = m.gain[0];
        assert!(
            !after.resting,
            "row {i}: the wide residual let the gate rest"
        );
        assert_eq!(after.rested, 0, "row {i}: the waking row counted a gain");
        assert_eq!(
            (after.q, after.q2, after.n),
            (before.q, before.q2, before.n),
            "row {i}: the waking row's gain of 0 joined the sums"
        );
        woke = true;
    }
    panic!("the gate never rested by row 1,500, or took no gain after it woke");
}

/// A resting gate probes every `PROBE_ROWS`-th row's gain (task 314), and
/// wakes where it passes `PROBE_WAKE` times the resting mean: features
/// scaled by 1.5 from row 2,000 raise a stable rate's gains 2.25 times,
/// with no residual near `WAKE_SPREADS` of the target's spread, and the
/// gate is awake within two probes.
#[test]
fn a_resting_gate_wakes_on_a_probe() {
    let rows = rows(3000, 0.0);
    let c = SgdCfg {
        standardize: false,
        min_weight: 0.0,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.002)
    };
    let mut m = gated(c).unwrap();
    let mut woke = None;
    for (i, (x, y)) in rows.iter().enumerate() {
        let x = if i >= 2000 { x.map(|v| 1.5 * v) } else { *x };
        if i == 2000 {
            assert!(m.gain[0].resting, "rested before the rows widen");
        }
        let p = m.predict(&x, 1.0).pred[0];
        let band = m.spread.band(0, 1.0);
        m.step(&x, &[Some(*y)], 1.0, 1.0);
        if i >= 2000 && woke.is_none() && !m.gain[0].resting {
            assert!(
                (y - p).abs() <= WAKE_SPREADS * band,
                "row {i}: a residual woke it"
            );
            woke = Some(i);
        }
    }
    let woke = woke.expect("the gate woke");
    println!("woke {} rows after the rows widened", woke - 2000);
    assert!(
        woke - 2000 < 2 * PROBE_ROWS as usize,
        "woke {} rows after",
        woke - 2000
    );
}

/// Only a gate in the target's units rests: under the Poisson and logistic
/// losses no residual is in the spread's units to wake it, so their gates
/// take every gain, as before (task 314).
#[test]
fn a_gate_outside_the_targets_units_never_rests() {
    let rows = rows(2000, 0.0);
    for (what, loss) in [
        ("poisson", SgdLoss::Poisson),
        ("logistic", SgdLoss::Logistic),
    ] {
        let c = SgdCfg {
            standardize: false,
            min_weight: 0.0,
            ..cfg(loss, LearningRate::Constant, 0.002)
        };
        let mut m = gated(c).unwrap();
        let mut n_last = 0.0;
        for (i, (x, y)) in rows.iter().enumerate() {
            let y = match loss {
                SgdLoss::Poisson => (y.abs() / 4.0).floor(),
                _ => f64::from(*y > 10.0),
            };
            m.step(x, &[Some(y)], 1.0, 1.0);
            assert!(!m.gain[0].resting, "{what}, row {i}");
            n_last = m.gain[0].n;
        }
        assert!(n_last > REST_WEIGHT, "{what}: {n_last}");
    }
}

/// The prediction `step` reads for the squared loss without a scaler,
/// `b_0 + b·x` by the model's own sum, which `predict` would withhold
/// while the gate is unstable.
fn eta(m: &Sgd, x: &[f64]) -> f64 {
    dot(&m.beta[0], 1, x)
}

/// A model on `rows`' stable stream whose gate rests, and whose next row is
/// not a probe's: rows of residual 0 at `x = 0` move it there, each one's
/// gain, `lr` alone, far under the resting mean (task 315).
fn resting(rows: &[Row]) -> Sgd {
    let mut m = gated(SgdCfg {
        standardize: false,
        min_weight: 0.0,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.002)
    })
    .unwrap();
    for (x, y) in rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let zero = [0.0; 3];
    let mut walked = 0;
    while !m.gain[0].resting || (m.gain[0].rested + 1).is_multiple_of(PROBE_ROWS) {
        walked += 1;
        assert!(
            walked <= AWAKE_ROWS + PROBE_ROWS,
            "the gate neither rested nor left a probe's row"
        );
        let p = eta(&m, &zero);
        m.step(&zero, &[Some(p)], 1.0, 1.0);
    }
    m
}

/// One more row of a walk to (or off) a probe's row: a resting gate's rows
/// count up to its next probe within `PROBE_ROWS` of them, so a longer walk
/// is a gate whose count does not move as resting says, and fails here
/// rather than walking for ever (task 318: under the CI mutant that lets a
/// resting gate take every gain but a probe's, `rested` cycles through even
/// numbers, and the unbounded walks hung).
fn walk_to_a_probe(walked: &mut u32) {
    *walked += 1;
    assert!(
        *walked <= PROBE_ROWS,
        "{walked} rows and no probe's row: the rest count does not move by one a row"
    );
}

/// A resting gate wakes on a residual past `WAKE_SPREADS` of the target's
/// spread, and on no residual at it or below it (task 315; the survivors
/// `-` → `/` and `>` → `>=` of task 314's wake). The residual `y − p` is
/// put on the bound to the bit: `p` is below the bound's binade, so `y − p`
/// rounds onto the bound's grid and one `y` lands on it, and the doubles
/// either side of that `y` land one step below and above it. Off a probe's
/// row, the gate at and below the bound lets the row pass with its sums
/// unmoved; past it, it wakes and takes the row's gain.
///
/// Waking changes what the model does after: the rows that follow have a
/// residual of 0, so no residual wakes either gate again, and a gain of
/// 5.4, past the bound of 2, on every row but the resting gate's probes,
/// which see a gain of `lr` at `x = 0`. The woken gate takes those gains
/// and withholds its predictions within a few dozen rows; the gate at the
/// bound, still resting, never sees them, and serves every row.
#[test]
fn a_resting_gate_wakes_on_a_residual_past_its_bound_and_not_at_it() {
    let rows = rows(1200, 0.0);
    let m = resting(&rows[..1000]);
    let x = rows[1000].0;
    let p = eta(&m, &x);
    let bound = WAKE_SPREADS * m.unit(0);
    assert!(bound > 1.0 && p.abs() < bound / 4.0, "p {p}, bound {bound}");
    let mut on = p + bound;
    let mut tries = 0;
    while on - p != bound {
        on = if on - p < bound {
            on.next_up()
        } else {
            on.next_down()
        };
        tries += 1;
        assert!(tries < 64, "no y puts the residual on the bound");
    }
    let (below, past) = (on.next_down(), on.next_up());
    assert!(below - p < bound && past - p > bound, "{below} {on} {past}");
    let mut at = None;
    for (what, y) in [("below", below), ("at", on), ("past", past)] {
        let mut m = m.clone();
        let before = m.gain[0];
        assert!(before.resting && !(before.rested + 1).is_multiple_of(PROBE_ROWS));
        let pred = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        assert_eq!(pred, p, "{what}: the row's prediction");
        let after = m.gain[0];
        if what == "past" {
            assert!(!after.resting, "past the bound, the gate rests");
            assert_eq!(after.rested, 1, "the waking row's gain");
            assert!(after.n > before.n, "the waking row's gain joined the sums");
            let mut rest = at.take().expect("the gate at the bound");
            the_rows_after(&mut rest, &mut m);
        } else {
            assert!(after.resting, "{what} the bound, the gate woke");
            assert_eq!(after.rested, before.rested + 1, "{what}");
            assert_eq!(
                (after.q, after.q2, after.n),
                (before.q, before.q2, before.n),
                "{what}: a resting gate's sums moved"
            );
            if what == "at" {
                at = Some(m);
            }
        }
    }
}

/// [`a_resting_gate_wakes_on_a_residual_past_its_bound_and_not_at_it`]'s
/// rows after the wake, the same for both models: a residual of 0 each, at
/// `x = 0` where the resting gate probes, else at a gain of 5.4.
fn the_rows_after(rest: &mut Sgd, woke: &mut Sgd) {
    let (zero, wide) = ([0.0; 3], [30.0; 3]);
    let mut withheld = None;
    for i in 0..400 {
        let x = if (rest.gain[0].rested + 1).is_multiple_of(PROBE_ROWS) {
            zero
        } else {
            wide
        };
        let p = eta(rest, &x);
        let out = rest.step(&x, &[Some(p)], 1.0, 1.0).pred[0];
        assert_eq!(out, p, "row {i}: the resting gate withheld or moved");
        assert!(rest.gain[0].resting, "row {i}: the resting gate woke");
        let p = eta(woke, &x);
        let out = woke.step(&x, &[Some(p)], 1.0, 1.0).pred[0];
        if out.is_nan() {
            withheld.get_or_insert(i);
        } else {
            assert_eq!(out, p, "row {i}");
        }
    }
    let withheld = withheld.expect("the woken gate withheld no row");
    println!("the woken gate withheld from row {withheld} after the wake");
    assert!(woke.gain[0].unstable(), "the woken gate ended stable");
}

/// A probe wakes a resting gate where its gain passes `PROBE_WAKE` times
/// the resting sums' mean, and not where it is that to the bit (task 315;
/// the survivor `>` → `>=`). At `x = 0` the probe's gain is `lr·w`, so a
/// row's weight `w` puts it on `2·q/n` exactly; the next double of `w` puts
/// it past. At the edge the probe is let pass: the gate rests on and its
/// sums stand still.
#[test]
fn a_probe_at_twice_the_resting_mean_lets_the_gate_rest() {
    let rows = rows(1000, 0.0);
    let mut m = resting(&rows);
    let zero = [0.0; 3];
    let mut walked = 0;
    while !(m.gain[0].rested + 1).is_multiple_of(PROBE_ROWS) {
        walk_to_a_probe(&mut walked);
        let p = eta(&m, &zero);
        m.step(&zero, &[Some(p)], 1.0, 1.0);
        assert!(m.gain[0].resting);
    }
    let lr = m.cfg.learning_rate;
    let g = m.gain[0];
    let edge = PROBE_WAKE * g.q / g.n;
    // The probe's gain as `step` forms it: `lr·(w·c·|z̃|² + l2)`, with
    // `c = 1`, `|z̃|² = 1` and `l2 = 0`.
    let gain = |w: f64| lr * (w * 1.0 * 1.0 + 0.0);
    let mut w = edge / lr;
    let mut tries = 0;
    while gain(w) != edge {
        w = if gain(w) < edge {
            w.next_up()
        } else {
            w.next_down()
        };
        tries += 1;
        assert!(tries < 64, "no weight puts the probe on the edge");
    }
    let mut past = w.next_up();
    while gain(past) == edge {
        past = past.next_up();
    }
    for (what, w) in [("at", w), ("past", past)] {
        let mut m = m.clone();
        let p = eta(&m, &zero);
        m.step(&zero, &[Some(p)], 1.0, w);
        let after = m.gain[0];
        if what == "at" {
            assert!(after.resting, "a probe at the edge woke the gate");
            assert_eq!((after.q, after.q2, after.n), (g.q, g.q2, g.n));
        } else {
            assert!(!after.resting, "a probe past the edge let the gate rest");
            assert!(after.n > g.n, "the waking probe's gain joined the sums");
        }
    }
}

/// STATE-3: impossible `StepGain` invariants (including `resting: true` with
/// `n: 0.0`, which divides `0.0 / 0.0` on a probe) and impossible `sgd`
/// weights are refused on both `Sgd::restore` and serde deserialization.
#[test]
fn state_3_an_impossible_step_gain_is_refused_on_load() {
    let mut calm = gated(SgdCfg {
        standardize: false,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.002)
    })
    .unwrap();
    for (x, y) in rows(260, 0.0) {
        calm.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(calm.gain[0].resting && calm.gain[0].n >= REST_WEIGHT);
    assert!(Sgd::restore(&calm.state()).is_ok());
    let calm_bytes = rmp_serde::to_vec_named(&calm).unwrap();
    assert!(rmp_serde::from_slice::<Sgd>(&calm_bytes).is_ok());

    // Underflow of q^2 at tiny gain leaves q > 0, q2 == 0, n > 0: legal.
    let mut tiny_q = gated(cfg(SgdLoss::Squared, LearningRate::Constant, 0.05)).unwrap();
    tiny_q.gain[0] = StepGain {
        q: 1e-200,
        q2: 0.0,
        n: 1.0,
        resting: false,
        rested: 1,
    };
    assert!(Sgd::restore(&tiny_q.state()).is_ok());
    let tiny_bytes = rmp_serde::to_vec_named(&tiny_q).unwrap();
    assert!(rmp_serde::from_slice::<Sgd>(&tiny_bytes).is_ok());

    let bad_gains = [
        (
            "resting with n = 0",
            StepGain {
                q: 0.0,
                q2: 0.0,
                n: 0.0,
                resting: true,
                rested: 0,
            },
        ),
        (
            "resting below REST_WEIGHT",
            StepGain {
                q: 1.0,
                q2: 0.5,
                n: 10.0,
                resting: true,
                rested: 0,
            },
        ),
        (
            "resting while q2 > q",
            StepGain {
                q: 1.0,
                q2: 2.0,
                n: REST_WEIGHT,
                resting: true,
                rested: 0,
            },
        ),
        (
            "nonzero q with n = 0",
            StepGain {
                q: 1.0,
                q2: 1.0,
                n: 0.0,
                resting: false,
                rested: 0,
            },
        ),
        (
            "nonzero q, zero q2 with n = 0",
            StepGain {
                q: 1.0,
                q2: 0.0,
                n: 0.0,
                resting: false,
                rested: 0,
            },
        ),
        (
            "nonzero q2 with q = 0",
            StepGain {
                q: 0.0,
                q2: 1.0,
                n: 1.0,
                resting: false,
                rested: 0,
            },
        ),
        (
            "negative q",
            StepGain {
                q: -1.0,
                q2: 1.0,
                n: 1.0,
                resting: false,
                rested: 0,
            },
        ),
        (
            "negative q2",
            StepGain {
                q: 1.0,
                q2: -1.0,
                n: 1.0,
                resting: false,
                rested: 0,
            },
        ),
        (
            "negative n",
            StepGain {
                q: 1.0,
                q2: 1.0,
                n: -1.0,
                resting: false,
                rested: 0,
            },
        ),
        (
            "NaN q",
            StepGain {
                q: f64::NAN,
                q2: 0.0,
                n: 1.0,
                resting: false,
                rested: 0,
            },
        ),
        (
            "infinite n",
            StepGain {
                q: 1.0,
                q2: 1.0,
                n: f64::INFINITY,
                resting: false,
                rested: 0,
            },
        ),
    ];
    let base_m = gated(cfg(SgdLoss::Squared, LearningRate::Constant, 0.05)).unwrap();
    assert!(
        Sgd::restore(&base_m.state()).is_ok(),
        "fresh zero StepGain (n = q = q2 = 0) restores cleanly"
    );
    for (what, g) in bad_gains {
        let mut damaged = base_m.clone();
        damaged.gain[0] = g;
        match Sgd::restore(&damaged.state()) {
            Err(crate::StateError::Invalid(e)) => {
                assert!(e.contains("learning-rate state"), "{what}: {e}");
            }
            other => panic!("{what} restore: {other:?}"),
        }
        let bytes = rmp_serde::to_vec_named(&damaged).unwrap();
        let err = rmp_serde::from_slice::<Sgd>(&bytes)
            .unwrap_err()
            .to_string();
        assert!(err.contains("learning-rate state"), "{what} serde: {err}");
    }
}

/// The gains and the target's spread go through a save and a load: the
/// restored model withholds and fits as the one that went on.
#[test]
fn the_gains_and_the_spread_survive_a_save() {
    let rows = rows(300, 0.0);
    let mut m = gated(SgdCfg {
        standardize: false,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.15)
    })
    .unwrap();
    for (x, y) in &rows[..150] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.unstable(), "past the bound by row 150");
    let mut back = Sgd::restore(&m.state()).unwrap();
    for (x, y) in &rows[150..] {
        let a = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        let b = back.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(m.coefficients(), back.coefficients());
}

/// A row whose step is refused, for a gradient that is not a finite number,
/// teaches nothing: not the coefficients, and not the level's weight or the
/// unstable rate's sums either, which learn only where the step is taken.
/// Without a clip, a row at `x = 1e100` whose prediction is already near
/// `1e298` has a slope gradient of `inf`; the row before it, whose step was
/// taken, moved the level and the gains, so both paths are live.
#[test]
fn a_refused_step_moves_neither_the_level_nor_the_gains() {
    let mut m = gated(SgdCfg {
        standardize: false,
        min_weight: 0.0,
        clip_gradient: f64::INFINITY,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.01)
    })
    .unwrap();
    m.step(&[1.0, 1.0, 1.0], &[Some(1.0)], 1.0, 1.0);
    let (level, gain) = (m.level[0], m.gain[0]);
    m.step(&[1e100, 0.0, 0.0], &[Some(1e100)], 1.0, 1.0);
    assert_ne!(m.level[0], level, "the taken step's level");
    assert_ne!(m.gain[0], gain, "the taken step's gain");
    let (beta, level, gain) = (m.beta.clone(), m.level[0], m.gain[0]);
    m.step(&[1e100, 0.0, 0.0], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.beta, beta, "the refused row moved the fit");
    assert_eq!(m.level[0], level, "the refused row moved the level");
    assert_eq!(m.gain[0], gain, "the refused row entered the gains");
}

/// A row learned late, behind newer ones, enters the level of a state saved
/// before the cap at the weight it is handed, as the build that wrote the
/// state took it, in the sums and in the step; the rules since take its own.
#[test]
fn a_late_row_enters_the_level_at_the_weight_it_is_handed() {
    let c = SgdCfg {
        decay: Decay::Halflife(1.0),
        standardize: false,
        ..cfg(SgdLoss::Squared, LearningRate::Constant, 0.01)
    };
    // A row of weight 1 at a target of 1, then one of weight 2 at a target
    // of 3, two half-lives late, on features that are all 0: the intercept
    // is the level's running mean.
    for (mut m, used) in [
        (gated(c.clone()).unwrap(), 0.5),
        (Sgd::new(c).unwrap(), 2.0),
    ] {
        let what = if m.legacy {
            "saved before the cap"
        } else {
            "since"
        };
        m.step(&[0.0; 3], &[Some(1.0)], 1.0, 1.0);
        m.hold_row_age(0.25, 2.0);
        m.step(&[0.0; 3], &[Some(3.0)], 0.0, 0.5);
        assert_eq!(
            (m.level[0].w, m.level[0].w2),
            (1.0 + used, 1.0 + used * used),
            "{what}"
        );
        let mean = (1.0 + used * 3.0) / (1.0 + used);
        assert!(
            (m.beta[0][0] - mean).abs() < 1e-14,
            "{what}: {} against {mean}",
            m.beta[0][0]
        );
    }
}
