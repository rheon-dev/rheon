//! What a stabilized prior holds: its equality, its written layout, and the
//! step the pooled correlation is moved by.

use super::*;
use crate::hmm::Hmm;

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
