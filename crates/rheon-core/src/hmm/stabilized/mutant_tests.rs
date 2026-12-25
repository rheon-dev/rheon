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
        type Damage = (&'static str, fn(&mut Parts));
        let damage: [Damage; 11] = [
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

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs(),
            "{what}: {got:?} against {want:?}"
        );
    }
}

/// Under the pooled target each row moves `ŝ` and `Ŝ` its share `w/V` of the
/// way to its own, a clipped coordinate's cross products scaled by both
/// coordinates' `√(cψ/e)`; `V` decays at the slow rate, and the factor
/// form's summed steps grow by each share.
#[test]
fn a_pooled_rows_products_move_the_scale_by_its_share() {
    for factored in [false, true] {
        let mut st = Stabilized::new(2.0, 3, Decay::Halflife(1.0), 1e-3, None).with_pooled();
        st.seed_with(&[1.0, 2.0, 3.0], &[0.1, 0.2, 0.3], 4.0);
        if factored {
            st.hold_all();
        }
        let (mut scale, mut cross) = ([1.0, 2.0, 3.0], [0.1, 0.2, 0.3]);
        let (mut v, mut drift) = (4.0, 0.0);
        let mut targets = st.pooled_tri().unwrap().to_vec();
        for (t, (e, eo, w, d_clock)) in [
            ([0.5, 4.0, 2.0], [0.4, -0.2, 0.6], 1.0, 1.0),
            // Two coordinates past `c ψ`, then all three.
            ([50.0, 1.0, 90.0], [7.0, 60.0, 8.0], 2.0, 3.0),
            ([80.0, 90.0, 99.0], [80.0, 85.0, 90.0], 1.0, 1.0),
            ([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0.0, 5.0),
        ]
        .into_iter()
        .enumerate()
        {
            let psi = scale;
            st.eo = eo.to_vec();
            st.observe(d_clock, w, &e);
            let next = 0.5f64.powf(d_clock / 10.0) * v + w;
            if w > 0.0 {
                let b = w / next;
                let mut r = [1.0; 3];
                for i in 0..3 {
                    let cap = CAP * psi[i];
                    let mut taken = e[i];
                    if taken > cap {
                        r[i] = (cap / taken).sqrt();
                        taken = cap;
                    }
                    scale[i] += b * (taken * INV_KAPPA - scale[i]);
                }
                for (at, (i, j)) in [(1, 0), (2, 0), (2, 1)].into_iter().enumerate() {
                    cross[at] += b * (r[i] * r[j] * eo[at] * INV_KAPPA - cross[at]);
                }
                if factored {
                    drift += b;
                }
            }
            v = next;
            let what = format!("row {t}, factored {factored}");
            close(st.scale().0, &scale, &what);
            close(st.cross(), &cross, &what);
            assert!((st.scale().1 - v).abs() < 1e-12, "{what}");
            assert!((st.drift() - drift).abs() < 1e-12, "{what}");
            // The co-moments' target follows every learned row; the factor
            // form's waits for a move.
            let now = st.pooled_tri().unwrap();
            if w > 0.0 {
                assert_eq!(now == &targets[..], factored, "{what}");
            } else {
                assert_eq!(now, &targets[..], "{what}");
            }
            targets = now.to_vec();
        }
    }
}

/// A move is due once a factored coordinate is more than `τ` from its target,
/// or their ratios are further apart than the correlation's condition allows.
#[test]
fn a_factored_prior_is_due_past_tau_from_its_target() {
    let mut st = plain(3);
    st.seed_with(&[1.0; 3], &[], 1.0);
    st.hold_all();
    assert_eq!(st.held, [2.0; 3]);
    let (low, high) = ((1.0 - TAU) * 2.0, (1.0 + TAU) * 2.0);
    for (h, due) in [
        (low, false),
        (low.next_down(), true),
        (high, false),
        (high.next_up(), true),
    ] {
        let mut st = st.clone();
        st.held[1] = h;
        assert_eq!(st.age(1.0, false), (false, due), "{h}");
        assert_eq!(st.age(1.0, true), (true, true));
    }
    let mut aged = st.clone();
    assert_eq!(aged.age(0.5, false), (false, true));
    assert_eq!(aged.held, [1.0; 3]);
    for (cut, held, due) in [
        (0.0, [2.0, 2.0, 2.0], false),
        (0.01, [2.0, 2.0, 2.0], false),
        (0.01, [2.0, 1.96, 2.0], true),
        (0.05, [2.0, 1.96, 2.0], false),
    ] {
        let mut st = st.clone();
        st.spread_cut = cut;
        st.held = held.to_vec();
        assert_eq!(st.age(1.0, false), (false, due), "{cut} {held:?}");
    }
}

/// A move takes every coordinate to its target, or `τ/2` above it, says what
/// each moved by, and hands the matrix before and after under a shape or the
/// pooled target; the stand a zero-weight row found is put back whole.
#[test]
fn a_move_takes_every_coordinate_to_its_target() {
    for (all, lift) in [(true, 1.0), (false, 1.0 + 0.5 * TAU)] {
        let mut kinds = vec![
            ("plain", plain(3)),
            ("pooled", plain(3).with_pooled()),
            (
                "shaped",
                Stabilized::new(2.0, 3, Decay::Lam(1.0), 1e-3, Some(shaped())),
            ),
        ];
        for (name, st) in &mut kinds {
            st.seed_with(&[1.0, 4.0, 9.0], &[0.5, 0.25, 0.75], 4.0);
            st.hold_all();
            st.age(0.5, false);
            let before = st.held.clone();
            let was = st.held_corr.clone();
            // The scale moves on, and the correlation with it.
            st.eo = vec![3.0, -1.0, 2.0];
            st.observe(1.0, 4.0, &[2.0, 3.0, 4.0]);
            let goal: Vec<f64> = st.psi().iter().map(|p| 2.0 * p * lift).collect();
            st.settle_all(all);
            let what = format!("{name} {all}");
            assert_eq!(st.held, goal, "{what}");
            let moved: Vec<f64> = goal.iter().zip(&before).map(|(g, h)| g - h).collect();
            assert_eq!(st.moves(), moved, "{what}");
            assert_eq!(st.drift(), 0.0, "{what}");
            let roots = |v: &[f64]| v.iter().map(|x| x.sqrt()).collect::<Vec<_>>();
            match *name {
                "plain" => {
                    assert!(st.moved_tris(0).is_none(), "{what}");
                    assert!(st.roots().0.is_empty() && st.roots().1.is_empty());
                }
                _ => {
                    assert_eq!(st.roots().0, roots(&before), "{what}");
                    assert_eq!(st.roots().1, roots(&goal), "{what}");
                    let shape = st.shape().map(|g| g.tri(0).to_vec());
                    let (old, new) = st.moved_tris(0).unwrap();
                    match shape {
                        Some(g) => assert!(old == g && new == g, "{what}"),
                        None => {
                            assert_eq!(old, was, "{what}");
                            assert_ne!(new, was, "{what}");
                            assert_eq!(new, st.held_corr, "{what}");
                        }
                    }
                }
            }
            let cut = st.spread_cut;
            st.put_back(vec![5.0; 3], was.clone(), 0.25);
            assert_eq!((&st.held[..], &st.held_corr), (&[5.0; 3][..], &was));
            assert_eq!(st.drift(), 0.25, "{what}");
            assert_eq!(st.spread_cut != cut, *name == "pooled", "{what}");
        }
    }
}

/// A coordinate whose floor underflows to 0 and whose row is 0 there is not
/// held to anything: its cross products stay 0.
#[test]
fn a_row_of_zeros_at_a_floor_of_zero_leaves_the_covariances_numbers() {
    let mut st = plain(3).with_pooled();
    st.seed_with(&[0.0, 1e-300, 1e-300], &[0.0; 3], 4.0);
    assert_eq!(st.psi()[0], 0.0);
    st.eo = vec![0.0; 3];
    st.observe(1.0, 1.0, &[0.0, 1e-300, 1e-300]);
    assert_eq!(st.cross(), [0.0; 3]);
}
