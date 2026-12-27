//! The settings' bytes and bounds, and what the model reports of itself: the
//! filtered state and parameters, against the textbook Kalman filter on the
//! full innovation covariance (faer's LU) and against hand-counted values.

use super::*;
use crate::oracle;

/// A one-factor, one-lag model of three series at given parameters.
fn given() -> DynamicFactorParams {
    DynamicFactorParams {
        loadings: vec![0.9, -0.6, 0.4],
        intercepts: vec![0.3, -1.0, 2.0],
        variances: vec![0.5, 0.8, 0.3],
        transition: vec![0.7],
    }
}

fn cfg(n: usize, r: usize, p: usize, intercept: bool) -> DynamicFactorCfg {
    DynamicFactorCfg {
        n_targets: n,
        n_factors: r,
        factor_order: p,
        fit_intercept: intercept,
        params: None,
        smooth_lag: None,
        decay: Decay::Lam(1.0),
        min_weight: 0.0,
        max_state_bytes: None,
    }
}

fn given_model() -> DynamicFactor {
    DynamicFactor::new(DynamicFactorCfg {
        params: Some(given()),
        ..cfg(3, 1, 1, true)
    })
    .unwrap()
}

fn rows(n: usize) -> Vec<Vec<f64>> {
    let mut u = 11u64;
    let mut next = move || {
        u = u
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((u >> 11) as f64 + 0.5) / (1u64 << 53) as f64 * 4.0 - 2.0
    };
    (0..n).map(|_| (0..3).map(|_| next()).collect()).collect()
}

/// The textbook filter of [`given`] on the state `[f_t, f_{t−1}]`, from the
/// stationary covariance, one observed row of all three series at a time:
/// `(a, P)` after each, and the predictions before each.
fn textbook(ys: &[Vec<f64>]) -> Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let prm = given();
    let phi = prm.transition[0];
    let var = 1.0 / (1.0 - phi * phi);
    let (mut a, mut p) = (vec![0.0, 0.0], vec![var, phi * var, phi * var, var]);
    let t = [phi, 0.0, 1.0, 0.0];
    let mul = |x: &[f64], y: &[f64], n: usize, k: usize, m: usize| -> Vec<f64> {
        (0..n * m)
            .map(|at| {
                (0..k)
                    .map(|l| x[(at / m) * k + l] * y[l * m + at % m])
                    .sum()
            })
            .collect()
    };
    let tt = [t[0], t[2], t[1], t[3]];
    let z: Vec<f64> = prm.loadings.iter().flat_map(|&l| [l, 0.0]).collect();
    let zt: Vec<f64> = (0..6).map(|at| z[(at % 3) * 2 + at / 3]).collect();
    ys.iter()
        .map(|y| {
            let ap = mul(&t, &a, 2, 2, 1);
            let mut pp = mul(&mul(&t, &p, 2, 2, 2), &tt, 2, 2, 2);
            pp[0] += 1.0;
            let pred: Vec<f64> = (0..3)
                .map(|i| prm.intercepts[i] + prm.loadings[i] * ap[0])
                .collect();
            let v: Vec<f64> = y.iter().zip(&pred).map(|(a, b)| a - b).collect();
            let zp = mul(&z, &pp, 3, 2, 2);
            let mut f = mul(&zp, &zt, 3, 2, 3);
            for i in 0..3 {
                f[i * 3 + i] += prm.variances[i];
            }
            // Kᵀ = F⁻¹ Z P⁻.
            let kt = oracle::solve_columns(&f, &zp, 2);
            let k: Vec<f64> = (0..6).map(|at| kt[(at % 3) * 2 + at / 3]).collect();
            a = ap
                .iter()
                .zip(mul(&k, &v, 2, 3, 1))
                .map(|(x, d)| x + d)
                .collect();
            p = pp
                .iter()
                .zip(mul(&k, &zp, 2, 3, 2))
                .map(|(x, d)| x - d)
                .collect();
            (a.clone(), p.clone(), pred)
        })
        .collect()
}

fn near(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}: {got:?} {want:?}"
        );
    }
}

fn opt(y: &[f64]) -> Vec<Option<f64>> {
    y.iter().map(|&v| Some(v)).collect()
}

/// `filtered` is the textbook filter's mean and covariance after each row,
/// and `fit` the parameters the filter runs at.
#[test]
fn the_filtered_pair_and_the_fit_are_the_textbook_filters() {
    let mut m = given_model();
    let ys = rows(20);
    let want = textbook(&ys);
    for (y, (a, p, pred)) in ys.iter().zip(&want) {
        let out = m.step(&[], &opt(y), 1.0, 1.0);
        near(&out.pred[..3], pred, 1e-12, "predictions");
        let (ga, gp) = m.filtered();
        near(ga, a, 1e-12, "mean");
        near(gp, p, 1e-12, "covariance");
    }
    let fit = m.fit().expect("given parameters");
    let g = given();
    assert_eq!(fit.lam, g.loadings);
    assert_eq!(fit.mu, g.intercepts);
    assert_eq!(fit.s2, g.variances);
    assert_eq!(fit.tr, g.transition);
    assert!(
        DynamicFactor::new(cfg(3, 1, 1, true))
            .unwrap()
            .fit()
            .is_none()
    );
}

/// The flat vector is `n r` loadings, `n` intercepts with an intercept, `n`
/// variances and `r² p` transition entries, in that order.
#[test]
fn the_flat_parameters_are_counted_and_split_in_statsmodels_order() {
    let (n, r, p) = (5, 2, 3);
    for (intercept, len) in [(true, 32), (false, 27)] {
        assert_eq!(DynamicFactorParams::flat_len(n, r, p, intercept), len);
        let flat: Vec<f64> = (0..len).map(|v| v as f64).collect();
        let prm = DynamicFactorParams::from_flat(&flat, n, r, p, intercept).unwrap();
        let part = |from: usize, k: usize| flat[from..from + k].to_vec();
        let icpt = if intercept { n } else { 0 };
        assert_eq!(prm.loadings, part(0, n * r));
        assert_eq!(prm.intercepts, part(n * r, icpt));
        assert_eq!(prm.variances, part(n * r + icpt, n));
        assert_eq!(prm.transition, part(n * r + icpt + n, r * r * p));
        assert!(DynamicFactorParams::from_flat(&flat[1..], n, r, p, intercept).is_none());
    }
}

/// A given parameter that is not a number is refused as such, whichever of
/// the loadings, intercepts or transition holds it.
#[test]
fn a_parameter_that_is_not_finite_is_refused_wherever_it_is() {
    for bad in [f64::NAN, f64::INFINITY] {
        let edits: [fn(&mut DynamicFactorParams, f64); 3] = [
            |p, v| p.loadings[1] = v,
            |p, v| p.intercepts[2] = v,
            |p, v| p.transition[0] = v,
        ];
        for edit in edits {
            let mut prm = given();
            edit(&mut prm, bad);
            let e = DynamicFactor::new(DynamicFactorCfg {
                params: Some(prm),
                ..cfg(3, 1, 1, true)
            })
            .unwrap_err();
            assert!(e.contains("must be finite numbers"), "{bad}: {e}");
        }
    }
}

/// The settings are taken at the fewest bytes they need and refused one
/// short: the state the settings fix and, where the parameters are
/// estimated, the rows of the start's first try (`max(q + 1, r p + 1) + 1 =
/// 5` here, three values and a weight, a decay and a break flag each).
#[test]
fn the_cap_holds_the_fixed_state_and_the_first_trys_rows_to_the_byte() {
    let c = cfg(3, 2, 1, true);
    let fixed = c.fixed_bytes().unwrap();
    // The start's test, `3 n + 2` numbers, and its rows.
    let buffer = 8 * (3 * 3 + 1) + 5 * (3 + 3) * 8;
    let mut at = c.clone();
    at.max_state_bytes = Some(fixed + buffer);
    DynamicFactor::new(at.clone()).unwrap();
    at.max_state_bytes = Some(fixed + buffer - 1);
    let e = DynamicFactor::new(at).unwrap_err();
    assert!(
        e.contains(&format!(
            "its start at least {buffer} more for its test and the 5 rows"
        )),
        "{e}"
    );
    // At given parameters there is no start and no buffer.
    let mut given_cfg = DynamicFactorCfg {
        params: Some(given()),
        ..cfg(3, 1, 1, true)
    };
    let fixed = given_cfg.fixed_bytes().unwrap();
    given_cfg.max_state_bytes = Some(fixed);
    DynamicFactor::new(given_cfg.clone()).unwrap();
    given_cfg.max_state_bytes = Some(fixed - 1);
    let e = DynamicFactor::new(given_cfg).unwrap_err();
    assert!(e.contains(&format!("takes {fixed} bytes past")), "{e}");
    assert!(!e.contains("start"), "{e}");
}

/// The buffer holds as many rows as the cap leaves after the fixed state:
/// series that share nothing never start, and the buffer stops growing
/// there.
#[test]
fn the_start_buffers_as_many_rows_as_the_cap_leaves_room_for() {
    let mut c = cfg(3, 1, 1, true);
    // The state the settings fix and the start's test.
    let fixed = c.fixed_bytes().unwrap() + 8 * (3 * 3 + 1);
    let mut probe = DynamicFactor::new(c.clone()).unwrap();
    let ys = rows(100);
    probe.step(&[], &opt(&ys[0]), 1.0, 1.0);
    let row = probe.state_bytes() - fixed;
    assert!(row > 0);
    let room = 40;
    c.max_state_bytes = Some(fixed + room * row + row - 1);
    assert_eq!(c.buffer_rows() as u64, room);
    let mut m = DynamicFactor::new(c).unwrap();
    for y in &ys {
        m.step(&[], &opt(y), 1.0, 1.0);
        assert!(!m.started(), "independent series");
    }
    assert_eq!(m.state_bytes(), fixed + room * row);
}

/// A long step while the start buffers is kept whole: the row holds the
/// clock's decay since the last one, not one held back for statistics that
/// are not yet there.
#[test]
fn a_long_step_while_the_start_buffers_is_kept_whole() {
    let mut c = cfg(3, 1, 1, true);
    c.decay = Decay::Halflife(1.0);
    let mut m = DynamicFactor::new(c).unwrap();
    let ys = rows(2);
    m.step(&[], &opt(&ys[0]), 1.0, 1.0);
    m.step(&[], &opt(&ys[1]), 100.0, 1.0);
    let held = &m.start.as_ref().unwrap().rows;
    let width = held.len() / 2;
    let f = held[width + 1];
    assert!((f / (-100.0f64).exp2() - 1.0).abs() < 1e-12, "{f}");
}

/// A two-factor model of three series: `coefficients` reads each series'
/// intercept, its two loadings and its variance, and NaN before the start is
/// accepted.
#[test]
fn coefficients_are_each_series_intercept_loadings_and_variance() {
    let prm = DynamicFactorParams {
        loadings: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        intercepts: vec![7.0, 8.0, 9.0],
        variances: vec![0.5, 0.25, 0.125],
        transition: vec![0.5, 0.0, 0.0, 0.5],
    };
    let m = DynamicFactor::new(DynamicFactorCfg {
        params: Some(prm),
        ..cfg(3, 2, 1, true)
    })
    .unwrap();
    assert_eq!(
        m.coefficients(),
        vec![
            vec![7.0, 1.0, 2.0, 0.5],
            vec![8.0, 3.0, 4.0, 0.25],
            vec![9.0, 5.0, 6.0, 0.125],
        ]
    );
    let waiting = DynamicFactor::new(cfg(3, 2, 1, true)).unwrap();
    let c = waiting.coefficients();
    assert_eq!(c.len(), 3);
    assert!(
        c.iter()
            .all(|s| s.len() == 4 && s.iter().all(|v| v.is_nan()))
    );
}

/// A given-parameter model withholds each series' prediction until its
/// weight before the row reaches `min_weight`, the factors until the shared
/// one does; a read carries the weight it was made at.
#[test]
fn predictions_and_factors_wait_for_the_weight_the_floor_asks() {
    let mut m = DynamicFactor::new(DynamicFactorCfg {
        params: Some(given()),
        min_weight: 3.5,
        ..cfg(3, 1, 1, true)
    })
    .unwrap();
    let ys = rows(6);
    for (i, y) in ys.iter().enumerate() {
        let read = m.predict_with(&[], &opt(y), 1.0);
        let out = m.step(&[], &opt(y), 1.0, 1.0);
        assert_eq!((read.n_eff, out.n_eff), (i as f64, i as f64), "row {i}");
        let held = i < 4;
        for k in 0..4 {
            assert_eq!(out.pred[k].is_nan(), held, "row {i}, slot {k}");
            assert_eq!(read.pred[k].is_nan(), held, "row {i}, slot {k}");
        }
    }
    // The floor a bank reads at moves neither way past the weight it holds.
    let y = opt(&ys[0]);
    let n_eff = m.n_eff();
    let at = m.predict_with_floor(&[], &y, 1.0, n_eff);
    assert!(at.pred.iter().all(|v| v.is_finite()), "{:?}", at.pred);
    let over = m.predict_with_floor(&[], &y, 1.0, n_eff.next_up());
    assert!(over.pred.iter().all(|v| v.is_nan()), "{:?}", over.pred);
}

/// Three series sharing one persistent factor, so that the start is accepted.
fn common_factor_rows(n: usize) -> Vec<Vec<f64>> {
    let mut u = 5u64;
    let mut normal = move || {
        u += 1;
        crate::philox::normal(crate::philox::philox4x64([u, 0, 0, 0], [3, 9])[0])
    };
    let mut f = 0.0;
    (0..n)
        .map(|_| {
            f = 0.8 * f + normal();
            [1.0, -0.8, 0.6]
                .iter()
                .map(|l| l * f + 0.3 * normal())
                .collect()
        })
        .collect()
}

/// A row of weight 0 after a long clock step ages the weights as the next row
/// will find them: the floor is read against the aged weight, the shared one
/// and each series' own.
#[test]
fn a_floor_is_read_against_the_weight_as_the_clock_has_aged_it() {
    let mut c = cfg(3, 1, 1, true);
    c.decay = Decay::Halflife(200.0);
    let mut m = DynamicFactor::new(c).unwrap();
    let ys = common_factor_rows(400);
    for y in &ys {
        m.step(&[], &opt(y), 1.0, 1.0);
    }
    assert!(m.started(), "the start is accepted on a common factor");
    m.step(&[], &opt(&ys[0]), 100.0, 0.0);
    // Half-life 200: a step of 100 keeps `2^-1/2` of the weight.
    let (fresh, aged) = (m.w, m.n_eff());
    assert!(
        (aged / fresh - 0.5f64.sqrt()).abs() < 1e-12,
        "{aged} {fresh}"
    );
    let y = opt(&ys[1]);
    let at = m.predict_with_floor(&[], &y, 1.0, aged.next_down());
    assert!(at.pred.iter().all(|v| v.is_finite()), "{:?}", at.pred);
    let over = m.predict_with_floor(&[], &y, 1.0, aged.next_up());
    assert!(over.pred.iter().all(|v| v.is_nan()), "{:?}", over.pred);
}

/// Two series are the fewest a common factor can be shared by: they are
/// taken, and fewer are refused for that.
#[test]
fn two_series_are_the_fewest_taken() {
    DynamicFactor::new(cfg(2, 1, 1, true)).unwrap();
    for n in [0, 1] {
        let e = DynamicFactor::new(cfg(n, 1, 1, true)).unwrap_err();
        assert!(e.contains("at least 2 series"), "{n}: {e}");
    }
}

/// A one-factor model of three series, started on a common factor.
fn started(cfg: DynamicFactorCfg) -> DynamicFactor {
    let mut m = DynamicFactor::new(cfg).unwrap();
    for y in common_factor_rows(400) {
        m.step(&[], &opt(&y), 1.0, 1.0);
    }
    assert!(m.started(), "the start is accepted on a common factor");
    m
}

/// The M-step's new origin and scale of the factors are applied to every
/// block of the filtered state, the lag block with the current one:
/// `c a' = a − δ` and `c² P' = P` with `c C` and `δ` the M-step's.
#[test]
fn the_m_step_moves_the_lag_block_with_the_current_one() {
    let m = started(cfg(3, 1, 1, true));
    let s = m.cfg.shape();
    let mut after = m.clone();
    // One heavy row added to the sums, so that the M-step moves the factors'
    // scale: the filter is unmoved until it does.
    let y = [3.0, -2.0, 1.5];
    let (a, p, prm) = (after.a.clone(), after.p.clone(), after.prm.clone());
    after.stats.add(&s, 40.0, &y, &a, &p, &prm);
    let mut w = em::Work::default();
    assert!(after.maximize(&s, &mut w, &mut Default::default()));
    let (c, delta) = (w.rot.c()[0], w.delta[0]);
    assert!((c - 1.0).abs() > 1e-6, "the scale moved: {c}");
    for k in 0..2 {
        let (got, want) = (c * after.a[k], m.a[k] - delta);
        assert!(
            (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "block {k}"
        );
        for j in 0..2 {
            let (got, want) = (c * c * after.p[k * 2 + j], m.p[k * 2 + j]);
            assert!((got - want).abs() <= 1e-12 * want.abs(), "P[{k},{j}]");
        }
    }
}

/// The smoothed factors are withheld while the weight before the row is
/// under `min_weight`, and from the row where it reaches it they are shown.
#[test]
fn smoothed_factors_wait_for_the_floor_too() {
    let mut m = DynamicFactor::new(DynamicFactorCfg {
        params: Some(given()),
        smooth_lag: Some(1),
        min_weight: 3.0,
        ..cfg(3, 1, 1, true)
    })
    .unwrap();
    let mut sm = crate::Smoothed::default();
    for (i, y) in rows(6).iter().enumerate() {
        let out = m.step(&[], &opt(y), 1.0, 1.0);
        assert!(m.smoothed_into(&mut sm));
        // Row 0 has nothing to smooth; rows under the floor show nothing.
        let shown = i >= 3;
        assert_eq!(out.pred[4].is_finite(), shown, "row {i}");
        assert_eq!(sm.emitted, [shown], "row {i}");
    }
}

/// The bytes the model is counted at are its state's, and it names what it
/// reads and reports: the series, no features, a prediction and a factor
/// each, and with a smoother a smoothed factor more.
#[test]
fn the_model_names_its_bytes_and_its_shape() {
    let m = DynamicFactor::new(cfg(3, 1, 1, true)).unwrap();
    assert_eq!(m.grown_bytes(), Some(m.state_bytes()));
    assert_eq!((m.n_targets(), m.n_features(), m.n_outputs()), (3, 0, 4));
    let s = DynamicFactor::new(DynamicFactorCfg {
        smooth_lag: Some(2),
        ..cfg(3, 1, 1, true)
    })
    .unwrap();
    assert_eq!(s.n_outputs(), 5);
    let mut w = Vec::new();
    assert!(s.target_n_eff_into(&mut w));
    assert_eq!(w, [0.0; 3]);
    let mut m = given_model();
    m.step(&[], &[Some(1.0), None, Some(2.0)], 1.0, 0.5);
    assert!(m.target_n_eff_into(&mut w));
    assert_eq!(w, [0.5, 0.0, 0.5]);
}

/// A bank's read at a floor of its own is the model's read at that floor,
/// settled or not.
#[test]
fn a_read_at_a_floor_is_the_read_at_min_weight_of_that_floor() {
    let mut m = given_model();
    for y in rows(5) {
        m.step(&[], &opt(&y), 1.0, 1.0);
    }
    let y = opt(&rows(1)[0]);
    let want = m.predict_with(&[], &y, 1.0);
    for floor in [0.0, 6.0] {
        let want = if floor > 5.0 {
            Vec::from([f64::NAN; 4])
        } else {
            want.pred.clone()
        };
        let a = m.predict_with_floor(&[], &y, 1.0, floor);
        let b = m.predict_settled_with_floor(&[], &y, 1.0, floor);
        for (got, what) in [(a, "floor"), (b, "settled")] {
            assert_eq!(got.n_eff, 5.0, "{what}");
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got.pred), bits(&want), "{what} at {floor}");
        }
    }
}

/// A saved state restores, and one whose parameters, buffer or smoother are
/// not of its shape is refused, each alone.
#[test]
fn a_saved_state_of_the_wrong_shape_is_refused_each_way_alone() {
    let refused = |m: &DynamicFactor, edit: &dyn Fn(&mut DynamicFactor), what: &str| {
        let mut bad = m.clone();
        edit(&mut bad);
        let e = DynamicFactor::restore(&bad.state()).expect_err(what);
        assert!(e.to_string().contains("wrong shape"), "{what}: {e}");
    };
    let mut fixed = given_model();
    for y in rows(5) {
        fixed.step(&[], &opt(&y), 1.0, 1.0);
    }
    DynamicFactor::restore(&fixed.state()).unwrap();
    refused(&fixed, &|m| _ = m.prm.lam.pop(), "a loading short");
    refused(&fixed, &|m| _ = m.prm.mu.pop(), "an intercept short");
    refused(&fixed, &|m| _ = m.prm.s2.pop(), "a variance short");
    refused(&fixed, &|m| _ = m.prm.tr.pop(), "a transition short");
    refused(
        &fixed,
        &|m| m.start = Some(start::Start::new(&m.shape())),
        "a start at given parameters",
    );
    // Five series buffering, the rows eight numbers each.
    let mut waiting = DynamicFactor::new(cfg(5, 1, 1, true)).unwrap();
    for y in rows(6) {
        let y: Vec<Option<f64>> = [y[0], y[1], y[2], y[0], y[1]].map(Some).to_vec();
        waiting.step(&[], &y, 1.0, 1.0);
    }
    DynamicFactor::restore(&waiting.state()).unwrap();
    refused(
        &waiting,
        &|m| m.start.as_mut().unwrap().rows.extend([0.0; 2]),
        "a buffer not whole rows",
    );
    refused(
        &waiting,
        &|m| {
            m.cfg.max_state_bytes = Some(m.cfg.fixed_bytes().unwrap() + 8 * (3 * 5 + 1) + 4 * 8 * 8)
        },
        "a buffer past the cap's rows",
    );
    let smoothed = started(DynamicFactorCfg {
        smooth_lag: Some(2),
        ..cfg(3, 1, 1, true)
    });
    DynamicFactor::restore(&smoothed.state()).unwrap();
    refused(
        &smoothed,
        &|m| m.ring.as_mut().unwrap().lag = 3,
        "a ring of another lag",
    );
    refused(
        &smoothed,
        &|m| m.ring.as_mut().unwrap().slots[0].c.push(0.0),
        "a slot not of the state's size",
    );
}

fn is_stable(r: usize, p: usize, tr: &[f64]) -> bool {
    let s = Shape::new(r + 1, r, p, true);
    filter::stable(&s, tr, &mut Vec::new(), &mut Vec::new())
}

/// A VAR is stable where every root of its companion is inside the unit
/// circle. With roots chosen: `f_t = (x + y) f_{t−1} − x y f_{t−2} + η`
/// has roots `x` and `y`, and two such series side by side, each with its
/// own two, have all four.
#[test]
fn a_var_is_stable_where_its_roots_are_inside_the_circle() {
    let one = |x: f64, y: f64| [x + y, -x * y];
    let cases = [
        (0.5, -0.3, true),
        (0.9, 0.9, true),
        (-0.95, 0.2, true),
        (1.1, 0.2, false),
        (-1.05, -0.4, false),
        (1.0, 0.5, false),
    ];
    for (x, y, stable) in cases {
        assert_eq!(is_stable(1, 2, &one(x, y)), stable, "roots {x}, {y}");
        let [a1, a2] = one(x, y);
        let [b1, b2] = one(0.3, 0.1);
        // r = 2, p = 2, row-major `[A_1, A_2]` for each factor.
        let tr = [a1, 0.0, a2, 0.0, 0.0, b1, 0.0, b2];
        assert_eq!(is_stable(2, 2, &tr), stable, "two factors, roots {x}, {y}");
    }
    assert!(!is_stable(1, 1, &[-1.5]), "a root of -1.5");
    assert!(is_stable(1, 1, &[-0.5]));
    assert!(!is_stable(1, 1, &[f64::NAN]));
}

/// A power past `10^150` is not stable, even where a later power would
/// vanish: a nilpotent `A` with an entry of `2·10^150` is refused.
#[test]
fn a_power_past_1e150_is_not_stable() {
    assert!(is_stable(2, 1, &[0.0, 0.5, 0.0, 0.0]));
    assert!(!is_stable(2, 1, &[0.0, 2e150, 0.0, 0.0]));
}

fn stationary(r: usize, tr: &[f64]) -> Option<Vec<f64>> {
    filter::stationary(&Shape::new(r + 1, r, 1, true), tr)
}

/// A unit root is not stable: its powers stay at norm 1.
#[test]
fn a_unit_root_is_not_stable() {
    assert!(!is_stable(1, 1, &[1.0]));
    assert!(!is_stable(1, 1, &[-1.0]));
}

/// The cutoffs are past `10^150`, not at it: a nilpotent `A` whose squared
/// norm is `10^300` to the bit is followed to its vanishing square, and one
/// whose stationary covariance holds `10^150` to the bit has one.
#[test]
fn the_cutoffs_are_past_1e150_and_not_at_it() {
    let (a, b) = (1e150, 1.2194330274671777e142);
    assert_eq!(a * a + b * b, 1e300);
    let tr = [0.0, a, b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(is_stable(3, 1, &tr));
    let (c, d) = (1e75, 1.3479973333575245e67);
    assert_eq!(1.0 + (c * c + d * d), 1e150);
    let tr = [0.0, c, d, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let p = stationary(3, &tr).expect("at the cutoff");
    assert_eq!(p[0], 1e150 + 1.0);
}

/// A stationary covariance past `10^150` is refused, as a VAR that is not
/// stationary is.
#[test]
fn a_stationary_covariance_past_1e150_is_refused() {
    assert!(stationary(2, &[0.0, 1e80, 0.0, 0.0]).is_none());
    assert!(stationary(2, &[0.0, 1e70, 0.0, 0.0]).is_some());
}

/// The factor's diagonal is the root of its pivot, rounded once, and a pivot
/// is judged against its own diagonal entry: `[[1e-6, 1e-3], [1e-3, 1]]`
/// less `1e-11` of the second pivot is refused, being `1e-11` of its
/// diagonal of 1, however small its neighbour.
#[test]
fn a_pivot_is_the_root_of_what_is_left_and_judged_against_its_diagonal() {
    let mut l = Vec::new();
    assert!(lin::chol(&[2.0], 1, &mut l));
    assert_eq!(l[0], 2.0f64.sqrt());
    let a01 = 1e-3 * (1.0 - 5e-12);
    assert!(!lin::chol(&[1e-6, a01, a01, 1.0], 2, &mut l));
    let a01 = 1e-3 * (1.0 - 5e-10);
    assert!(lin::chol(&[1e-6, a01, a01, 1.0], 2, &mut l));
}

/// A symmetrized matrix is the mean of it and its transpose: each pair off
/// the diagonal averaged, the diagonal left, however large.
#[test]
fn symmetrize_averages_the_pairs_and_leaves_the_diagonal() {
    let mut a = [f64::MAX, 2.0, 4.0, f64::MAX];
    lin::symmetrize(&mut a, 2);
    assert_eq!(a, [f64::MAX, 3.0, 3.0, f64::MAX]);
}

/// Where the next row's prediction covariance has no factor (here `P = 0`,
/// so the lag has no variance), the step back cannot cross: the slot holds
/// a gain of zero and the filtered mean, and the smoother emits it.
#[test]
fn a_step_back_that_cannot_cross_holds_the_filtered_mean() {
    // Two lags: the state is three long.
    let s = Shape::new(2, 1, 2, false);
    let prm = Params {
        lam: vec![1.0, 0.5],
        mu: vec![0.0; 2],
        s2: vec![1.0; 2],
        tr: vec![0.5, 0.1],
    };
    let mut ring = smooth::Ring::new(1);
    ring.filtered();
    let (a, p) = ([1.5, -0.5, 0.25], [0.0; 9]);
    ring.link(
        &s,
        &prm,
        &a,
        &p,
        &mut filter::Work::default(),
        &mut smooth::Back::default(),
    );
    assert!(ring.shaped(&s));
    assert_eq!(ring.slots[0].j, [0.0; 9]);
    assert_eq!(ring.slots[0].c, a);
    let mut out = [f64::NAN];
    let label = ring.back(&s, &[9.0, 9.0, 9.0], &mut out, &mut smooth::Back::default());
    assert_eq!((label, out), (Some(None), [1.5]));
}
