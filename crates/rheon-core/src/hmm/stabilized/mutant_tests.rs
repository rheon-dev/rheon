//! Tests of stabilized forgetting's own state: what it takes, when the factor
//! form moves, and what a loaded one must hold.

use super::*;

fn plain(d: usize) -> Stabilized {
    Stabilized::new(2.0, d, Decay::Lam(1.0), 1e-3, None)
}

/// A state of three coordinates under the pooled target, seeded.
fn pooled() -> Stabilized {
    let mut st = plain(3).with_pooled();
    st.seed_with(&[1.0, 2.0, 3.0], &[0.1, 0.2, 0.3], 4.0);
    st
}

fn shaped() -> Shape {
    let matrix = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0];
    Shape::of(&matrix, 1, 3, false).unwrap()
}

/// A seeding takes finite variances and covariances at a weight above 0, and
/// nothing otherwise.
#[test]
fn a_seeding_takes_only_finite_numbers_of_some_weight() {
    let st = pooled();
    assert_eq!(st.scale(), (&[1.0, 2.0, 3.0][..], 4.0));
    assert_eq!(st.cross(), [0.1, 0.2, 0.3]);
    for (scale, cross, w) in [
        ([5.0, 6.0, 7.0], [0.4, 0.5, 0.6], 0.0),
        ([5.0, f64::NAN, 7.0], [0.4, 0.5, 0.6], 2.0),
        ([5.0, 6.0, 7.0], [0.4, f64::INFINITY, 0.6], 2.0),
    ] {
        let mut other = st.clone();
        other.seed_with(&scale, &cross, w);
        assert_eq!(other, st, "{scale:?} {cross:?} {w}");
    }
    // Without the covariances, the variances alone are taken.
    let mut other = st.clone();
    other.seed_with(&[5.0, 6.0, 7.0], &[], 2.0);
    assert_eq!(other.scale(), (&[5.0, 6.0, 7.0][..], 2.0));
    assert_eq!(other.cross(), st.cross());
}

/// The first row is the scale, whole; a row after it is held to `c ψ` a
/// coordinate; and a row whose cross products leave the doubles ages `V`
/// alone.
#[test]
fn a_rows_squares_are_held_to_the_scale_there_is() {
    let mut st = plain(1);
    st.observe(1.0, 1.0, &[100.0]);
    let first = 100.0 * INV_KAPPA;
    assert_eq!(st.scale(), (&[first][..], 1.0));
    st.observe(1.0, 1.0, &[1e9]);
    let want = first + 0.5 * (CAP * first * INV_KAPPA - first);
    let got = st.scale().0[0];
    assert!((got - want).abs() <= 1e-9 * want, "{got} against {want}");

    for bad in [f64::INFINITY, f64::NAN] {
        let mut st = pooled();
        st.eo = vec![1.0, bad, 1.0];
        st.observe(1.0, 1.0, &[1.0, 2.0, 3.0]);
        assert_eq!(st.scale(), (&[1.0, 2.0, 3.0][..], 4.0), "{bad}");
    }
}

/// The pooled correlation as factored is due a move once its summed steps
/// reach a quarter of `τ`.
#[test]
fn a_drift_of_a_quarter_of_tau_is_due() {
    let mut st = pooled();
    st.hold_all();
    for (drift, due) in [(TAU / 4.0, true), ((TAU / 4.0).next_down(), false)] {
        let mut st = st.clone();
        st.drift = drift;
        assert_eq!(st.drift(), drift);
        assert_eq!(st.age(1.0, false), (false, due), "{drift}");
    }
}

/// The spread of the coordinates' ratios a move waits for is `2τ/√κ`, `κ` the
/// factored correlation's largest eigenvalue over its least; 0 where it has
/// no positive least one, and there is none to wait for without it.
#[test]
fn the_spread_cut_is_two_tau_over_the_correlations_condition() {
    let cut = |corr: &[f64]| {
        let mut st = pooled();
        st.hold_all();
        st.held_corr = corr.to_vec();
        st.set_spread_cut();
        st.spread_cut
    };
    // Eigenvalues 1.6, 1 and 0.4, the pair in either place: κ = 4.
    for corr in [
        [1.0, 0.6, 1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.6, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.0, 0.6, 1.0],
    ] {
        let got = cut(&corr);
        assert!((got - TAU).abs() < 1e-12, "{corr:?}: {got}");
    }
    // Eigenvalues 3, 1 and -1.
    assert_eq!(cut(&[1.0, 2.0, 1.0, 0.0, 0.0, 1.0]), 0.0);
    assert_eq!(cut(&[]), f64::INFINITY);
    let mut st = plain(3);
    st.seed_with(&[1.0; 3], &[], 1.0);
    st.hold_all();
    assert_eq!(st.spread_cut, f64::INFINITY);
}

/// The factor form's prior is the given shape, the factored correlation under
/// the pooled target, and none otherwise; a state is bounded but where a
/// build before the bound kept it.
#[test]
fn the_factored_priors_matrix_is_named_by_the_states_kind() {
    let mut st = plain(3);
    assert!(st.held_tri(0).is_none() && st.bounded());
    st.set_unbounded_for_test();
    assert!(!st.bounded());
    let mut st = pooled();
    st.hold_all();
    assert_eq!(st.held_tri(0).map(<[f64]>::len), Some(6));
    let st = Stabilized::new(2.0, 3, Decay::Lam(1.0), 1e-3, Some(shaped()));
    assert_eq!(st.held_tri(0).map(<[f64]>::len), Some(6));
    assert!(Shape::of_spherical(&[2.0, 2.0], 2).is_none());
    assert_eq!(Shape::of_spherical(&[1.0, 2.0], 2).unwrap().diag(1), [2.0]);
}

/// The flags are written from the last one that says something, `shaped`
/// before `bounded`: a bounded state writes both, and a shaped one of a build
/// before the bound its shape.
#[test]
fn a_saved_state_writes_each_flag_up_to_the_last_it_needs() {
    let keys = |st: &Stabilized| {
        let v = serde_json::to_value(st).unwrap();
        (v.get("shaped").cloned(), v.get("bounded").cloned())
    };
    let yes = |b| Some(serde_json::Value::Bool(b));
    assert_eq!(keys(&plain(3)), (yes(false), yes(true)));
    let mut st = Stabilized::new(2.0, 3, Decay::Lam(1.0), 1e-3, Some(shaped()));
    assert_eq!(keys(&st), (yes(true), yes(true)));
    st.set_unbounded_for_test();
    assert_eq!(keys(&st), (yes(true), None));
    let mut st = plain(3);
    st.set_unbounded_for_test();
    assert_eq!(keys(&st), (None, None));
}

/// A loaded state under the pooled target is taken only by a configuration
/// that takes it, with no shape, and with each of its parts whole.
#[test]
fn a_loaded_pooled_state_is_refused_where_any_one_part_is_damaged() {
    #[derive(Clone)]
    struct Parts {
        held: Vec<f64>,
        cross: Vec<f64>,
        corr: Vec<f64>,
        drift: f64,
        weight: f64,
        shaped: bool,
        shape: bool,
        cfg: bool,
    }
    let built = |p: Parts| {
        let mut st = Stabilized::from(Saved {
            scale: vec![1.0, 2.0, 3.0],
            scale_weight: 4.0,
            factored_prior: p.held,
            shaped: p.shaped,
            bounded: true,
            pooled: Some(SavedPooled {
                cross: p.cross,
                factored_corr: p.corr,
                drift: p.drift,
                corr_weight: p.weight,
            }),
        });
        let shape = p.shape.then(shaped);
        st.rebuild(2.0, 3, Decay::Lam(1.0), 1e-3, shape, p.cfg)
    };
    let fresh = Parts {
        held: Vec::new(),
        cross: vec![0.1; 3],
        corr: Vec::new(),
        drift: 0.0,
        weight: 4.0,
        shaped: false,
        shape: false,
        cfg: true,
    };
    let factored = Parts {
        held: vec![2.0; 3],
        corr: vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        drift: 0.01,
        ..fresh.clone()
    };
    for good in [&fresh, &factored] {
        assert!(built(good.clone()));
        let damage: [(&str, fn(&mut Parts)); 11] = [
            ("a shape", |p| p.shape = true),
            ("a shaped state", |p| {
                p.shape = true;
                p.shaped = true;
            }),
            ("a configuration without it", |p| p.cfg = false),
            ("short covariances", |p| {
                p.cross.pop();
            }),
            ("a covariance that is no number", |p| p.cross[1] = f64::NAN),
            ("a correlation too many", |p| p.corr.push(0.0)),
            ("a correlation that is no number", |p| {
                p.corr.resize(if p.held.is_empty() { 1 } else { 6 }, 0.0);
                p.corr[0] = f64::NAN;
            }),
            ("a drift below 0", |p| p.drift = -1.0),
            ("a drift that is no number", |p| p.drift = f64::NAN),
            ("a weight below 0", |p| p.weight = -1.0),
            ("an endless weight", |p| p.weight = f64::INFINITY),
        ];
        for (what, edit) in damage {
            let mut p = good.clone();
            edit(&mut p);
            assert!(!built(p), "{what}, held {}", good.held.len());
        }
    }
    // A correlation is held exactly where a prior is factored.
    let mut p = factored.clone();
    p.corr.clear();
    assert!(!built(p));
}
