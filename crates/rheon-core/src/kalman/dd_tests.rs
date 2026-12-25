//! The filter's ageing and its kernels against their definitions: the plan
//! `coef_half_life`'s discount makes, `min(2^(d / (2 h)), sqrt(cap / P_ii))`
//! a slot; explicit `q`; a covariance sized and sized again; the quadratic
//! form the next row's leverage reads; and the SIMD lanes at every length.

use super::*;

/// What a scratch buffer holds where nothing was written to it.
const UNWRITTEN: f64 = -7.0;

fn filter(intercept: bool, k: usize, half_life: Vec<f64>, standardize: bool) -> Kalman {
    Kalman::new(KalmanCfg {
        n_features: k - usize::from(intercept),
        n_targets: 1,
        fit_intercept: intercept,
        decay: Decay::Halflife(200.0),
        half_life,
        q: None,
        obs_var: Some(1.0),
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    })
    .unwrap()
}

/// The covariance with `d` down its diagonal and zeros elsewhere (in
/// `FACTOR` form, the factor itself).
fn diagonal(d: &[f64]) -> Vec<f64> {
    let k = d.len();
    let mut p = vec![0.0; k * k];
    for i in 0..k {
        p[i * k + i] = d[i];
    }
    p
}

/// The plan over one clock step, with the two scratch buffers it was handed:
/// the diagonal it read and the per-slot factors.
fn plan<const FACTOR: bool>(
    m: &Kalman,
    p: &[f64],
    d_clock: f64,
    cap: f64,
    f: Option<f64>,
) -> (DiscountPlan, Vec<f64>, Vec<f64>) {
    let k = m.cfg.k_total();
    let (a, c, phi) = (vec![1.0; k], vec![0.0; k], vec![1.0; k]);
    let (mut diag, mut scale) = (vec![UNWRITTEN; k], vec![UNWRITTEN; k]);
    let mut g = vec![0.0; k];
    let made = m.discount_factors_with_f::<FACTOR>(
        p, d_clock, cap, &a, &c, &phi, &mut diag, &mut scale, &mut g, f,
    );
    (made, diag, scale)
}

fn uniform(made: &DiscountPlan) -> f64 {
    match made {
        DiscountPlan::Uniform(s) => *s,
        _ => panic!("not a uniform discount"),
    }
}

/// A standardized filter whose intercept alone is sized, well under the cap:
/// the fast path decides it from the covariance's diagonal, and neither the
/// diagonal in current coordinates nor the per-slot factors are formed.
#[test]
fn an_intercept_sized_alone_is_discounted_without_reading_the_current_diagonal() {
    let m = filter(true, 3, vec![10.0], true);
    let (made, diag, scale) = plan::<false>(&m, &diagonal(&[1.0, 0.0, 0.0]), 1.0, 1000.0, None);
    assert_eq!(uniform(&made), (1.0f64 / 20.0).exp2());
    assert_eq!(diag, vec![UNWRITTEN; 3]);
    assert_eq!(scale, vec![UNWRITTEN; 3]);
}

/// A clock step too small to move the factor off 1 discounts nothing.
#[test]
fn a_step_whose_factor_rounds_to_one_is_no_discount() {
    let m = filter(true, 3, vec![10.0], false);
    let (made, ..) = plan::<false>(&m, &diagonal(&[1.0, 1.0, 1.0]), 1e-18, 1000.0, None);
    assert!(matches!(made, DiscountPlan::Noop));
}

/// Two slopes past the trace bound under a cap, the intercept diffuse: two
/// slots with a finite half-life, so the eigen-direction cap decides.
#[test]
fn two_sized_slopes_under_an_open_intercept_go_to_the_eigen_cap() {
    let m = filter(true, 3, vec![10.0], true);
    let (made, ..) = plan::<false>(&m, &diagonal(&[0.0, 600.0, 600.0]), 1.0, 1000.0, None);
    assert!(matches!(made, DiscountPlan::Eigen));
}

/// One sized slot, past the cap, and one unsized: the sized one is held where
/// it is and the unsized one is left alone, which is no discount at all, and
/// no eigen-direction question.
#[test]
fn one_slot_past_the_cap_and_one_unsized_discount_nothing() {
    let m = filter(false, 2, vec![10.0], false);
    let (made, _, scale) = plan::<false>(&m, &diagonal(&[5000.0, 0.0]), 1.0, 1000.0, None);
    assert!(matches!(made, DiscountPlan::Noop));
    assert_eq!(scale, vec![1.0, 1.0]);
}

/// Per-slot half-lives: the same one for two slots is one factor,
/// `2^(d / (2 h))`; different ones are factors of their own.
#[test]
fn per_slot_half_lives_make_one_factor_only_where_they_agree() {
    let p = diagonal(&[1.0, 2.0]);
    let same = filter(false, 2, vec![10.0, 10.0], false);
    let (made, ..) = plan::<false>(&same, &p, 1.0, f64::INFINITY, None);
    assert_eq!(uniform(&made), (1.0f64 / 20.0).exp2());

    let differ = filter(false, 2, vec![10.0, 20.0], false);
    let (made, _, scale) = plan::<false>(&differ, &p, 1.0, f64::INFINITY, None);
    assert!(matches!(made, DiscountPlan::General { coupled: false }));
    assert_eq!(scale, vec![(1.0f64 / 20.0).exp2(), (1.0f64 / 40.0).exp2()]);
}

/// A factor's entry is a standard deviation, held under `sqrt(cap)`: the
/// factor `f` where `d f` is under it, `sqrt(cap) / d` where it is not, the
/// two told apart down to a part in `10^12`.
#[test]
fn a_factor_slot_is_scaled_up_to_the_square_root_of_the_cap_and_no_further() {
    let m = filter(false, 1, vec![10.0], false);
    let (d, cap) = (40.0, 10_000.0);
    let held = 100.0 / 40.0;
    for f in [4.0, 2.5125, 2.5 * (1.0 + 5e-13)] {
        let (made, ..) = plan::<true>(&m, &[d], 1.0, cap, Some(f));
        assert_eq!(uniform(&made), held, "f = {f}");
    }
    let (made, ..) = plan::<true>(&m, &[d], 1.0, cap, Some(2.0));
    assert_eq!(uniform(&made), 2.0);
}

/// A covariance's entry is a variance, held under the cap: the factor `f`
/// where `d f²` is under it, `sqrt(cap / d)` where it is not.
#[test]
fn a_covariance_slot_is_scaled_up_to_the_cap_and_no_further() {
    let m = filter(false, 1, vec![10.0], false);
    let cap = 100.0;
    for (d, f) in [(10.0, 4.0), (40.0, 8.0), (25.0, 2.0 * (1.0 + 2.5e-13))] {
        let (made, ..) = plan::<false>(&m, &[d], 1.0, cap, Some(f));
        assert_eq!(uniform(&made), (cap / d).sqrt(), "d = {d}, f = {f}");
    }
}

/// Where `cap / d` is past the doubles, the factor is still `sqrt(cap / d)`,
/// taken as the ratio of the two roots.
#[test]
fn a_cap_past_a_slot_by_more_than_the_doubles_span_still_bounds_it() {
    let m = filter(false, 1, vec![10.0], false);
    let (made, ..) = plan::<false>(&m, &[1e-100], 1.0, 1e300, Some(1e250));
    assert!((uniform(&made) / 1e200 - 1.0).abs() < 1e-12);
}

/// Reversion that leaves nothing of a slot is recorded once, at the first
/// clock step that does it.
#[test]
fn a_reversion_underflow_keeps_the_first_step_that_hit_it() {
    let mut m = filter(true, 3, vec![10.0], true);
    m.cfg.revert_half_life = vec![1.0];
    let row = |m: &mut Kalman, d: f64| {
        m.step(&[1.0, 2.0], &[Some(1.0)], d, 1.0);
    };
    row(&mut m, 0.0);
    row(&mut m, 1e6);
    row(&mut m, 2e6);
    assert_eq!(m.revert_underflow(), Some((1e6, 1.0)));
}

/// The factor `2^(d / (2 h))` is kept for one finite half-life shared by the
/// slots, and there is none to keep otherwise.
#[test]
fn a_shared_finite_half_life_has_one_cached_factor() {
    let mut shared = filter(false, 2, vec![10.0], false);
    for d in [1.0, 3.0, 1.0] {
        assert_eq!(
            shared.cached_scalar_discount_f(d),
            Some((d / 20.0).exp2()),
            "d = {d}"
        );
    }
    for half_life in [vec![f64::INFINITY], vec![10.0, 20.0]] {
        let mut m = filter(false, 2, half_life.clone(), false);
        assert_eq!(m.cached_scalar_discount_f(1.0), None, "{half_life:?}");
    }
}

/// `M Δ Mᵀ` for the map `M = [[1, c_1, c_2], [0, a_1, 0], [0, 0, a_2]]` from
/// the anchor's coordinates to the current ones.
fn in_current_coordinates(delta: &[f64], a: &[f64], c: &[f64]) -> Vec<f64> {
    let k = a.len();
    let map = |i: usize, j: usize| {
        if i == j {
            a[i]
        } else if i == 0 {
            c[j]
        } else {
            0.0
        }
    };
    let mut out = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            for r in 0..k {
                for s in 0..k {
                    out[i * k + j] += map(i, r) * delta[r * k + s] * map(j, s);
                }
            }
        }
    }
    out
}

/// Explicit `q` over a step `d` adds `q_i d` to each sized slot's variance in
/// current coordinates, and nothing else: not to a slot unsized before the
/// step, and not to a diffuse intercept.
#[test]
fn process_noise_is_diagonal_in_current_coordinates() {
    let (q, d) = ([0.3, 0.5, 0.7], 2.0);
    let a = [1.0, 2.0, 4.0];
    let c = [0.0, 3.0, -5.0];
    for (sized, open) in [
        ([true, true, true], false),
        ([true, true, false], false),
        ([false, true, true], true),
    ] {
        let mut m = filter(true, 3, vec![10.0], true);
        m.cfg.q = Some(q.to_vec());
        m.map_a = a.to_vec();
        m.map_c = c.to_vec();
        let before = vec![9.0, 1.0, 1.0, 1.0, 8.0, 1.0, 1.0, 1.0, 7.0];
        m.p[0] = before.clone();
        m.add_process_noise::<false>(0, 1.0, d, open, &sized);
        let delta: Vec<f64> = m.p[0].iter().zip(&before).map(|(x, y)| x - y).collect();
        let got = in_current_coordinates(&delta, &a, &c);
        // A diffuse intercept is left as it is: its row and column take
        // nothing, and its current value has no variance to speak of.
        let from = usize::from(open);
        if open {
            for j in 0..3 {
                assert_eq!((delta[j], delta[j * 3]), (0.0, 0.0), "intercept, {j}");
            }
        }
        for i in from..3 {
            for j in from..3 {
                let noisy = i == j && sized[i];
                let want = if noisy { q[i] * d } else { 0.0 };
                assert!(
                    (got[i * 3 + j] - want).abs() < 1e-12,
                    "sized {sized:?}, open {open}, ({i}, {j}): {} for {want}",
                    got[i * 3 + j]
                );
            }
        }
    }
}

/// A covariance whose every slot is sized is read off its diagonal; one with
/// an unsized slot is gone through slot by slot.
#[test]
fn a_sized_covariance_is_settled_by_its_diagonal() {
    let loops = |p: &[f64]| {
        let mut m = filter(true, 3, vec![10.0], true);
        // Rows, so that the filter holds its features' anchors.
        for i in 0..3 {
            let v = f64::from(i);
            m.step(&[v, v * v], &[Some(v)], 1.0, 1.0);
        }
        m.p[0] = p.to_vec();
        let before = SIZING_LOOPS.with(std::cell::Cell::get);
        m.size_slots(0, 1.0, true);
        SIZING_LOOPS.with(std::cell::Cell::get) - before
    };
    assert_eq!(loops(&diagonal(&[1.0, 2.0, 3.0])), 0);
    assert_eq!(loops(&diagonal(&[1.0, 2.0, 0.0])), 1);
}

/// A covariance sized again takes `p0` times the noise over the stream's mean
/// row weight, `p0 / w` in units of the noise, on every slot.
#[test]
fn a_covariance_sized_again_takes_the_prior_at_the_rows_weight_scale() {
    let (p0, r, w) = (3.0, 2.0, 4.0);
    for standardize in [false, true] {
        for obs_var in [None, Some(r)] {
            let mut m = filter(true, 3, vec![10.0], standardize);
            m.cfg.obs_var = obs_var;
            m.cfg.p0 = p0;
            for i in 0..6 {
                let v = f64::from(i);
                m.step(&[v, v * v], &[Some(v)], 1.0, 1.0);
            }
            m.wj = vec![w * 5.0];
            m.wn = vec![5.0];
            m.live = vec![false; 3];
            m.size_again(0);
            let want = p0 * obs_var.unwrap_or(1.0) / w;
            for i in 0..3 {
                assert!(
                    (m.p[0][i * 3 + i] - want).abs() < 1e-12,
                    "standardize {standardize}, obs_var {obs_var:?}, slot {i}: {} for {want}",
                    m.p[0][i * 3 + i]
                );
            }
        }
    }
}

/// Under explicit `q`, the quadratic form the next row's leverage reads is
/// `z' P z` plus `q_i d z_i²` for each sized slot, `q` over the noise `r` in
/// units of the noise; a diffuse intercept and an unsized slot add nothing.
#[test]
fn the_prior_quadratic_form_adds_the_noise_of_sized_slots_alone() {
    let (q, d, r) = ([0.3, 0.5, 0.7], 2.0, 4.0);
    let z = [1.0, 2.0, -3.0];
    for diag in [
        [1.0, 2.0, 3.0],
        [0.0, 2.0, 3.0],
        [1.0, 2.0, 0.0],
        [1.0, 0.0, 3.0],
    ] {
        let mut m = filter(true, 3, vec![10.0], false);
        m.cfg.q = Some(q.to_vec());
        m.cfg.obs_var = None;
        m.p[0] = diagonal(&diag);
        let mut want = 0.0;
        for i in 0..3 {
            want += diag[i] * z[i] * z[i];
            if diag[i] != 0.0 {
                want += q[i] / r * d * z[i] * z[i];
            }
        }
        let mut bufs = KalBufs::default();
        let got = m.prior_quad(0, &z[1..], d, r, &mut bufs);
        assert!((got - want).abs() < 1e-12 * want, "{diag:?}: {got} {want}");
    }
}

/// Under `coef_half_life` it is `z' P⁻ z` for the `P⁻` the next row's step
/// ages the covariance to, where the slots are discounted unevenly: with the
/// intercept coupled to the slopes, by the discount or by reversion too, and
/// uncoupled, without `standardize`.
#[test]
fn the_prior_quadratic_form_is_of_the_covariance_the_step_ages_to() {
    for (standardize, revert) in [
        (true, vec![f64::INFINITY]),
        (true, vec![f64::INFINITY, 50.0, 30.0]),
        (false, vec![f64::INFINITY]),
    ] {
        let half_life = vec![f64::INFINITY, 40.0, f64::INFINITY];
        let mut m = filter(true, 3, half_life, standardize);
        m.cfg.revert_half_life = revert.clone();
        m.cfg.p0 = 1e6;
        for i in 0..20 {
            let t = f64::from(i);
            let x = [3.0 + (0.7 * t).sin(), -2.0 + (1.3 * t).cos()];
            m.step(&x, &[Some(x[0] - 2.0 * x[1])], 1.0, 1.0);
        }
        let (x, d) = ([2.0, -5.0], 7.0);
        let mut aged = m.clone();
        aged.age_state::<false>(d);
        let (mut z, mut live, mut za) = (Vec::new(), Vec::new(), Vec::new());
        aged.anchored_in(&x, &mut z, &mut live, &mut za);
        let mut want = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                want += za[i] * aged.p[0][i * 3 + j] * za[j];
            }
        }
        let mut bufs = KalBufs::default();
        let r = m.readiness_noise(0);
        let got = m.prior_quad(0, &x, d, r, &mut bufs);
        assert!(
            (got - want).abs() < 1e-9 * want,
            "{standardize} {revert:?}: {got} {want}"
        );
    }
}

/// `n` values of both signs, none zero, a different run of them per `seed`.
fn values(n: usize, seed: f64) -> Vec<f64> {
    (0..n)
        .map(|i| (1.7 * i as f64 + seed).sin() * 3.0 + 0.01)
        .collect()
}

/// The lane kernel of the standardization map is `a = sqrt(var) / s_a` and
/// `c = ((m - hi) + (m_lo - lo)) / s_a`, at every length, the lanes' rest too.
#[test]
fn the_standardization_maps_lanes_are_their_definition_at_every_length() {
    for n in 1..=19 {
        let var: Vec<f64> = values(n, 0.1).iter().map(|v| v * v).collect();
        let (m, m_lo) = (values(n, 0.2), values(n, 0.3));
        let (hi, lo) = (values(n, 0.4), values(n, 0.5));
        let sa: Vec<f64> = values(n, 0.6).iter().map(|v| v.abs() + 0.5).collect();
        let (mut a, mut c) = (vec![0.0; n], vec![0.0; n]);
        map_off1_simd(&var, &m, &m_lo, &hi, &lo, &sa, &mut a, &mut c);
        for j in 0..n {
            assert_eq!(a[j], var[j].sqrt() / sa[j], "n {n}, a[{j}]");
            let want = ((m[j] - hi[j]) + (m_lo[j] - lo[j])) / sa[j];
            assert_eq!(c[j], want, "n {n}, c[{j}]");
        }
    }
}

/// The gain's lanes: `gain = P z / S`, and `b += gain * error` where the
/// coefficients take the row.
#[test]
fn the_gains_lanes_are_their_definition_at_every_length() {
    let (s_inn, err) = (3.0, -0.7);
    for k in 1..=19 {
        let pz = values(k, 0.2);
        for learns in [false, true] {
            let mut gain = vec![0.0; k];
            let mut beta = values(k, 0.9);
            crate::shrink::dispatch_simd(GainAndBetaLanes {
                pz: &pz,
                gain: &mut gain,
                beta: learns.then_some(beta.as_mut_slice()),
                s_inn,
                err,
            });
            let before = values(k, 0.9);
            for i in 0..k {
                let g = pz[i] / s_inn;
                assert_eq!(gain[i], g, "k {k}, gain[{i}]");
                let want = if learns {
                    before[i] + g * err
                } else {
                    before[i]
                };
                assert_eq!(beta[i], want, "k {k}, beta[{i}]");
            }
        }
    }
}

/// A row is taken out of `P` as `P_ij -= gain_j (P z)_i` below the diagonal
/// and `gain_i (P z)_j` from it on, in lanes from eight slots.
#[test]
fn a_row_is_taken_from_the_covariance_alike_in_lanes_and_without() {
    for k in 1..=19 {
        let (gain, pz) = (values(k, 0.2), values(k, 0.7));
        let mut p = values(k * k, 0.4);
        let mut want = p.clone();
        for i in 0..k {
            for j in 0..k {
                want[i * k + j] -= if j < i {
                    gain[j] * pz[i]
                } else {
                    gain[i] * pz[j]
                };
            }
        }
        let before = TAKE_ROW_LANES.with(std::cell::Cell::get);
        take_the_row(&mut p, &gain, &pz);
        let lanes = TAKE_ROW_LANES.with(std::cell::Cell::get) - before;
        assert_eq!(p, want, "k {k}");
        assert_eq!(lanes, usize::from(k >= 8), "k {k}");
    }
}

/// The symmetric matrix-vector product is each row's sum from the left, at
/// every length: whole tiles of lanes, lanes left over and entries left over.
#[test]
fn the_symmetric_product_is_each_rows_sum_from_the_left() {
    for k in 1..=40 {
        let z = values(k, 0.3);
        let raw = values(k * k, 0.8);
        let mut p = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                p[i * k + j] = raw[i.max(j) * k + i.min(j)];
            }
        }
        let mut out = vec![0.0; k];
        matvec_sym(&p, &z, &mut out);
        for j in 0..k {
            let want = (0..k).fold(0.0, |s, i| s + p[i * k + j] * z[i]);
            if k >= 8 {
                assert_eq!(out[j], want, "k {k}, out[{j}]");
            } else {
                assert!((out[j] - want).abs() < 1e-12, "k {k}, out[{j}]");
            }
        }
    }
}
