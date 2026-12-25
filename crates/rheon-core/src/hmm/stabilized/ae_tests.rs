//! What a stabilized prior holds: its equality, its written layout, and the
//! step the pooled correlation is moved by.

use super::*;
use crate::hmm::Hmm;

/// A named change to a state.
type Change<T> = (&'static str, fn(&mut T));

/// A prior of a 13-feature factored model under the pooled target, after
/// `rows` rows, with the model.
fn fed(rows: usize) -> Hmm {
    let c = crate::hmm::tests_factor::wide(13, Decay::Halflife(200.0));
    let mut m = Hmm::new(c).unwrap();
    for (x, dt) in &crate::hmm::tests_factor::blobs(13, rows, 17) {
        crate::OnlineModel::step(&mut m, x, &[], *dt, 1.0);
    }
    m
}

#[test]
fn priors_differing_in_any_one_field_are_not_equal() {
    let base = (**fed(120).stabilized.as_ref().unwrap()).clone();
    assert_eq!(base.clone(), base);
    let changes: [fn(&mut Stabilized); 11] = [
        |s| s.prior_rows += 1.0,
        |s| s.scale[0] += 1.0,
        |s| s.scale_w += 1.0,
        |s| s.held.push(1.0),
        |s| s.shaped = !s.shaped,
        |s| s.bounded = !s.bounded,
        |s| s.pooled = !s.pooled,
        |s| s.cross.push(1.0),
        |s| s.held_corr.push(1.0),
        |s| s.drift += 1.0,
        |s| s.corr_w += 1.0,
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut other = base.clone();
        change(&mut other);
        assert!(other != base, "field {i}");
    }
}

/// The names a written prior holds.
fn keys(s: &Stabilized) -> Vec<String> {
    let bytes = rmp_serde::to_vec_named(s).unwrap();
    match rmpv::decode::read_value(&mut &bytes[..]).unwrap() {
        rmpv::Value::Map(m) => m
            .into_iter()
            .map(|(k, _)| k.as_str().unwrap().to_string())
            .collect(),
        other => panic!("not a map: {other}"),
    }
}

/// Each flag is written where it or a later one holds, and reads back.
#[test]
fn a_prior_writes_its_flags_as_a_suffix() {
    let base = (**fed(120).stabilized.as_ref().unwrap()).clone();
    let first = ["scale", "scale_weight", "factored_prior"];
    for (shaped, bounded, pooled) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (false, false, true),
        (true, false, true),
        (false, true, true),
    ] {
        let mut s = base.clone();
        (s.shaped, s.bounded, s.pooled) = (shaped, bounded, pooled);
        let mut want: Vec<&str> = first.to_vec();
        if shaped || bounded || pooled {
            want.push("shaped");
        }
        if bounded || pooled {
            want.push("bounded");
        }
        if pooled {
            want.push("pooled");
        }
        assert_eq!(keys(&s), want, "{shaped} {bounded} {pooled}");
        let bytes = rmp_serde::to_vec_named(&s).unwrap();
        let back: Stabilized = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(
            (back.shaped, back.bounded, back.pooled),
            (shaped, bounded, pooled)
        );
    }
}

/// The pooled correlation as factored is moved once the steps `w / V` summed
/// since the last move reach a quarter of `τ`, so no more than one row's step
/// past it is ever left.
#[test]
fn the_pooled_correlation_moves_at_a_quarter_of_tau() {
    let c = crate::hmm::tests_factor::wide(13, Decay::Halflife(200.0));
    let mut m = Hmm::new(c).unwrap();
    let due = 1.0 / 64.0;
    let mut most = 0.0f64;
    for (i, (x, dt)) in crate::hmm::tests_factor::blobs(13, 2000, 17)
        .iter()
        .enumerate()
    {
        crate::OnlineModel::step(&mut m, x, &[], *dt, 1.0);
        let Some(st) = m.stabilized.as_deref() else {
            continue;
        };
        if i < 500 {
            continue;
        }
        let b = 1.0 / st.scale_w;
        assert!(
            st.drift() < due + b,
            "row {i}: {} with a step of {b}",
            st.drift()
        );
        most = most.max(st.drift());
    }
    assert!(most > 0.8 * due, "{most}");
}

/// A valid prior of the 13-feature model, its parts read back as a restore
/// reads them, and the model.
fn loaded() -> (Stabilized, Hmm) {
    let m = fed(120);
    let bytes = rmp_serde::to_vec_named(m.stabilized.as_deref().unwrap()).unwrap();
    (rmp_serde::from_slice(&bytes).unwrap(), m)
}

fn rebuild(s: &mut Stabilized, pooled_cfg: bool, shape: Option<Shape>) -> bool {
    s.rebuild(13.0, 13, Decay::Halflife(200.0), 1.0, shape, pooled_cfg)
}

/// A restore takes a prior that fits its model, and refuses each part that
/// cannot be this model's.
#[test]
fn a_prior_of_another_model_is_refused() {
    let (good, _) = loaded();
    assert!(good.pooled && !good.held.is_empty());
    assert!(rebuild(&mut good.clone(), true, None));
    let changes: [Change<Stabilized>; 13] = [
        ("scale's length", |s| s.scale.push(1.0)),
        ("held's length", |s| s.held.truncate(3)),
        ("scale below 0", |s| s.scale[2] = -1.0),
        ("held not finite", |s| s.held[2] = f64::INFINITY),
        ("weight below 0", |s| s.scale_w = -1.0),
        ("shaped with no shape", |s| s.shaped = true),
        ("cross's length", |s| s.cross.truncate(2)),
        ("cross not finite", |s| s.cross[1] = f64::NAN),
        ("correlation's length", |s| s.held_corr.truncate(5)),
        ("correlation not finite", |s| s.held_corr[1] = f64::INFINITY),
        ("drift below 0", |s| s.drift = -1.0),
        ("drift not finite", |s| s.drift = f64::NAN),
        ("correlation's weight below 0", |s| s.corr_w = -1.0),
    ];
    for (what, change) in changes {
        let mut s = good.clone();
        change(&mut s);
        assert!(!rebuild(&mut s, true, None), "{what}");
    }
    assert!(!rebuild(&mut good.clone(), false, None), "no pooled target");
    let shape = Shape::of(&[2.0, 0.0, 0.0, 1.0].repeat(2), 2, 2, false);
    assert!(
        !rebuild(&mut good.clone(), true, shape),
        "pooled with a shape"
    );
    // Without held factors a correlation is kept in no form.
    let mut s = good.clone();
    s.held.clear();
    s.held_corr.clear();
    assert!(rebuild(&mut s, true, None));
}

/// `R_ij = k S_ij / sqrt(psi_i psi_j)` with `k = V / (V + P0)`, and the target
/// `P0 k S_ij` beside `P0 psi_i` on the diagonal.
#[test]
fn the_correlation_and_its_target_come_from_the_pooled_products() {
    let (mut s, _) = loaded();
    assert!(rebuild(&mut s, true, None));
    for v in [0.0, 7.5] {
        s.corr_w = v;
        s.refresh_corr();
        s.refresh_target();
        let keep = v / (v + s.prior_rows);
        let d = s.scale.len();
        for i in 0..d {
            for j in 0..i {
                let c = s.cross[strict_at(i) + j];
                let want = keep * c / (s.psi[i] * s.psi[j]).sqrt();
                let got = s.corr[crate::ewcov::row_at(i) + j];
                assert!((got - want).abs() <= 1e-12 * want.abs(), "{v} {i} {j}");
                let want = s.prior_rows * keep * c;
                let got = s.target[crate::ewcov::row_at(i) + j];
                assert!((got - want).abs() <= 1e-12 * want.abs(), "{v} {i} {j}");
            }
            assert_eq!(s.corr[crate::ewcov::row_at(i) + i], 1.0);
            assert_eq!(s.target[crate::ewcov::row_at(i) + i], s.p0psi[i]);
        }
    }
}

/// A move is due past a spread of `2 tau / sqrt(kappa)`, `kappa` the factored
/// correlation's eigenvalue ratio: at every row where it has no positive
/// least one, never where none is factored.
#[test]
fn the_spread_cut_is_read_from_the_factored_correlation_s_condition() {
    let (mut s, _) = loaded();
    assert!(rebuild(&mut s, true, None));
    let d = s.scale.len();
    let full = |tri: &[f64]| -> Vec<f64> {
        (0..d * d)
            .map(|ij| {
                let (i, j) = (ij / d, ij % d);
                let (hi, lo) = (i.max(j), i.min(j));
                tri[crate::ewcov::row_at(hi) + lo]
            })
            .collect()
    };
    let values = crate::oracle::sym_eigen(&full(&s.held_corr)).0;
    let hi = values.iter().cloned().fold(f64::MIN, f64::max);
    let lo = values.iter().cloned().fold(f64::MAX, f64::min);
    assert!(lo > 0.0 && hi > 1.2 * lo, "{lo} {hi}");
    let want = 2.0 * TAU / (hi / lo).sqrt();
    s.set_spread_cut();
    assert!(
        (s.spread_cut - want).abs() <= 1e-9 * want,
        "{} {want}",
        s.spread_cut
    );
    // A correlation of 2 between two coordinates: no positive least value.
    let mut bad = s.clone();
    bad.held_corr[crate::ewcov::row_at(1)] = 2.0;
    bad.set_spread_cut();
    assert_eq!(bad.spread_cut, 0.0);
    let mut none = s.clone();
    none.held_corr.clear();
    none.set_spread_cut();
    assert_eq!(none.spread_cut, f64::INFINITY);
    let mut off = s.clone();
    off.pooled = false;
    off.set_spread_cut();
    assert_eq!(off.spread_cut, f64::INFINITY);
}

#[test]
fn the_prior_says_whether_it_bounds_and_how_far_it_has_drifted() {
    let (mut s, _) = loaded();
    s.bounded = true;
    assert!(s.bounded());
    s.bounded = false;
    assert!(!s.bounded());
    for d in [0.0, 0.25, 7.0] {
        s.drift = d;
        assert_eq!(s.drift(), d);
    }
}
