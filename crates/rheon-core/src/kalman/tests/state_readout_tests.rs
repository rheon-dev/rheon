//! The saved state's checks and what a state saved without the tied-instant
//! marks gets, the coefficient readout, the weight scale of a calibrated
//! filter and the drift measured at it, the live slots, the map from the
//! anchor, and the shared weight's Kish size.

use super::*;

/// A filter whose weights are read as the noise's: `obs_var` unknown, `P`
/// in units of the noise.
fn calibrated(k: usize, m: usize) -> Kalman {
    let mut c = cfg(k, m, vec![10.0]);
    c.noise_units = true;
    c.calibrated_noise = true;
    Kalman::new(c).unwrap()
}

/// The row counts and the tied-instant marks are each checked on their own:
/// a state one short in either is refused.
#[test]
fn a_state_short_in_its_row_counts_or_instant_marks_is_refused() {
    let mut m = calibrated(2, 2);
    m.step(&[0.5, -0.5], &[Some(1.0), Some(2.0)], 0.0, 1.0);
    m.step(&[0.1, 0.3], &[Some(0.0), Some(1.0)], 1.0, 1.0);
    assert!(reread(&m, |_| {}).is_ok(), "the control");
    for field in ["wn", "observed_at_instant"] {
        let err = reread(&m, |v| shorten(v, field)).unwrap_err();
        assert!(err.contains("wrong shape"), "{field}: {err}");
    }
}

/// The marks a state saved without them gets: an instant holds an observed
/// target where no clock has passed for its covariance and a target it
/// holds has weight.
#[test]
fn an_older_states_marks_need_a_weight_and_no_clock_since() {
    let load = |share_p: bool, wj: [f64; 2], elapsed: &[f64]| {
        let mut m = calibrated(2, 2);
        m.cfg.share_p = share_p;
        let m = Kalman::new(m.cfg).unwrap();
        let v = KalmanV4 {
            cfg: m.cfg.clone(),
            stats: m.stats.clone(),
            anchor_hi: m.anchor_hi.clone(),
            anchor_lo: m.anchor_lo.clone(),
            anchor_scale: m.anchor_scale.clone(),
            beta: m.beta.clone(),
            p: m.p.clone(),
            basis: m.basis.clone(),
            sig2: m.sig2.clone(),
            wsig: m.wsig.clone(),
            wj: wj.to_vec(),
            form: m.form,
            moments_gap: None,
            smoother: None,
            wn: m.wn.clone(),
            wr: m.wr.clone(),
            observed_at_instant: Vec::new(),
            elapsed: elapsed.to_vec(),
            kish: Default::default(),
            gate: Default::default(),
        };
        Kalman::try_from(v).unwrap().observed_at_instant
    };
    // A covariance each: the target with no weight has no mark, though no
    // clock has passed.
    assert_eq!(load(false, [0.0, 2.0], &[0.0, 0.0]), [false, true]);
    assert_eq!(load(false, [2.0, 2.0], &[0.0, 3.0]), [true, false]);
    // One covariance over both: either target's weight marks it, none not.
    assert_eq!(load(true, [0.0, 0.0], &[0.0]), [false]);
    assert_eq!(load(true, [0.0, 2.0], &[0.0]), [true]);
    assert_eq!(load(true, [2.0, 2.0], &[0.0]), [true]);
    assert_eq!(load(true, [2.0, 2.0], &[4.0]), [false]);
}

/// A row of coefficients written into a buffer is the row `coefficients`
/// gives; a row that is not there, or a buffer of another length, is left
/// alone.
#[test]
fn a_coefficient_row_is_the_one_coefficients_gives() {
    for standardize in [true, false] {
        let mut c = cfg(2, 2, vec![50.0]);
        c.standardize = standardize;
        let m = fit(c, 40, 3);
        let rows = m.coefficients();
        assert!(rows.iter().flatten().any(|b| *b != 0.0));
        for (j, row) in rows.iter().enumerate() {
            let mut dst = vec![7.0; 3];
            assert!(m.coefficient_row_into(j, &mut dst), "{standardize} {j}");
            assert_eq!(&dst, row, "{standardize} {j}");
        }
        for (j, len) in [(2, 3), (0, 2), (0, 4)] {
            let mut dst = vec![7.0; len];
            assert!(
                !m.coefficient_row_into(j, &mut dst),
                "{standardize} {j} {len}"
            );
            assert_eq!(dst, vec![7.0; len], "{standardize} {j} {len}");
        }
    }
}

/// The weight scale is the mean weight of the rows that observed a target,
/// and there is none before a row, or where the weight has decayed to 0
/// though its row count has not.
#[test]
fn the_weight_scale_is_a_mean_weight_above_0() {
    let mut m = calibrated(2, 1);
    let scale = |m: &mut Kalman, wj: f64, wn: f64| {
        (m.wj[0], m.wn[0]) = (wj, wn);
        m.weight_scale(0)
    };
    assert_eq!(scale(&mut m, 0.0, 0.0), None);
    assert_eq!(scale(&mut m, 8.0, 2.0), Some(4.0));
    assert_eq!(scale(&mut m, 0.0, 1.0), None);
}

/// A derived drift is `sigma2 (ln 2 / h)²` over the weight scale `w̄`; an
/// explicit `q` is absolute.
#[test]
fn a_derived_drift_is_measured_at_the_weight_scale() {
    let rate = std::f64::consts::LN_2 / 10.0;
    for (obs_var, sigma2) in [(Some(2.0), 2.0), (None, 1.0)] {
        for q in [None, Some(vec![0.5, 0.25, 0.125])] {
            let mut m = calibrated(2, 1);
            m.cfg.obs_var = obs_var;
            m.cfg.noise_units = obs_var.is_none();
            m.cfg.q = q.clone();
            (m.wj[0], m.wn[0]) = (8.0, 2.0);
            let mut out = vec![0.0; 3];
            m.q_scaled_into(2.0, 0, &mut out);
            match q {
                Some(q) if obs_var.is_some() => assert_eq!(out, q),
                // In units of the noise an explicit `q` is over `sigma2`.
                Some(q) => assert_eq!(out, q.iter().map(|q| q / 2.0).collect::<Vec<_>>()),
                None => {
                    for &v in &out {
                        let want = sigma2 * rate * rate / 4.0;
                        assert!((v - want).abs() <= 1e-15 * want, "{v} {want}");
                    }
                }
            }
        }
    }
}

/// A slot is live where a covariance has a variance for it or a target a
/// coefficient, over every covariance and target; and with one of each the
/// two are read straight off.
#[test]
fn a_slot_is_live_where_any_covariance_or_target_holds_it() {
    let marks = |m: &mut Kalman| {
        let before = ONE_COVARIANCE_MARKS.with(std::cell::Cell::get);
        m.mark_live::<false>();
        (
            m.live.clone(),
            ONE_COVARIANCE_MARKS.with(std::cell::Cell::get) - before,
        )
    };
    // One covariance, one target.
    let mut m = Kalman::new(cfg(2, 1, vec![10.0])).unwrap();
    m.p[0] = vec![0.0; 9];
    (m.p[0][0], m.p[0][8]) = (1.0, 1.0);
    m.beta[0] = vec![0.0; 3];
    assert_eq!(marks(&mut m), (vec![true, false, true], 1));
    m.beta[0][1] = 5.0;
    m.p[0] = vec![0.0; 9];
    assert_eq!(marks(&mut m), (vec![false, true, false], 1));
    // One covariance, two targets: the second target's coefficient counts.
    for share_p in [true, false] {
        let mut c = cfg(2, 2, vec![10.0]);
        c.share_p = share_p;
        let mut m = Kalman::new(c).unwrap();
        for p in &mut m.p {
            p.fill(0.0);
        }
        for b in &mut m.beta {
            b.fill(0.0);
        }
        m.beta[1][2] = 5.0;
        assert_eq!(marks(&mut m), (vec![false, false, true], 0), "{share_p}");
    }
}

/// The map from the anchor is `a_i = s_i / s^a_i`, `c_i = (m_i − m^a_i) /
/// s^a_i` with `s_i` the standard deviation, 1 for a feature that has not
/// varied; from eight slopes that all vary it is formed in a vector loop.
#[test]
fn the_map_reads_a_feature_that_has_not_varied_at_a_scale_of_1() {
    for (n, constant) in [(9, None), (9, Some(3)), (3, None), (3, Some(2))] {
        let k = n + 1;
        let mut m = Kalman::new(cfg(n, 1, vec![100.0])).unwrap();
        let mut s = 17u64;
        for t in 0..30 {
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    if constant == Some(i + 1) {
                        5.0
                    } else {
                        lcg(&mut s) * (i + 1) as f64
                    }
                })
                .collect();
            m.step(
                &x,
                &[Some(lcg(&mut s))],
                if t == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        // An anchor of round numbers, so each entry has its own quotient.
        m.anchor_scale = vec![2.0; k];
        m.anchor_hi = vec![0.25; k];
        m.anchor_lo = vec![0.0; k];
        let (mut a, mut c) = (vec![0.0; k], vec![0.0; k]);
        let before = VECTOR_MAPS.with(std::cell::Cell::get);
        m.map_into_values(&mut a, &mut c);
        let vector = VECTOR_MAPS.with(std::cell::Cell::get) - before;
        assert_eq!(
            vector,
            usize::from(n >= 8 && constant.is_none()),
            "{n} {constant:?}"
        );
        assert_eq!((a[0], c[0]), (1.0, 0.0));
        let (means, lows, vars) = m.stats.parts();
        for i in 1..k {
            let s = if constant == Some(i) {
                assert_eq!(vars[i], 0.0);
                1.0
            } else {
                assert!(vars[i] > 0.0);
                vars[i].sqrt()
            };
            assert_eq!(a[i], s / 2.0, "{n} {constant:?} slot {i}");
            assert_eq!(c[i], ((means[i] - 0.25) + lows[i]) / 2.0, "{n} slot {i}");
        }
    }
}

/// Under the default floor the gate reads Kish's size of every row learned,
/// `(Σw)² / Σw²`: rows of one weight meet a floor of 3 from the fourth on,
/// and a row of a hundred times their weight takes the size back to 1.
#[test]
fn the_shared_weights_kish_size_is_kept_row_by_row() {
    let mut c = cfg(1, 1, vec![10.0]);
    c.min_weight = 3.0;
    c.decay = Decay::Halflife(1e9);
    let mut m = Kalman::new(c).unwrap();
    m.set_min_weight_kish(true);
    let mut s = 4u64;
    let weights = [1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 1.0];
    let (mut w, mut w2) = (0.0, 0.0);
    let mut seen = Vec::new();
    for (t, &weight) in weights.iter().enumerate() {
        let x = [lcg(&mut s)];
        let step = m.step(
            &x,
            &[Some(lcg(&mut s))],
            if t == 0 { 0.0 } else { 1.0 },
            weight,
        );
        let kish: f64 = if w2 > 0.0 { w * w / w2 } else { 0.0 };
        assert_eq!(!step.pred[0].is_nan(), kish >= 3.0, "row {t}: Kish {kish}");
        seen.push(!step.pred[0].is_nan());
        w += weight;
        w2 += weight * weight;
    }
    assert_eq!(seen, [false, false, false, true, true, true, false]);
}
