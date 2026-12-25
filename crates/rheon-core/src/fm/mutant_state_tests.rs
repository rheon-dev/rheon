//! What an `Fm`'s state is equal to, and when a target's spread is known
//! (mutation testing of `fm.rs`).

use super::*;

/// One part of the state, by name, and a change to it alone.
type Change = (&'static str, fn(&mut Fm));

/// Two models are equal where every part of their state is: a change to any
/// one of them alone parts them.
#[test]
fn models_part_on_any_one_part_of_the_state() {
    let mut m = Fm::new(FmCfg {
        n_features: 3,
        n_factors: 2,
        ..FmCfg::default()
    })
    .unwrap();
    for i in 0..20 {
        let t = f64::from(i);
        m.step(
            &[t.sin(), t.cos(), 1.0],
            &[Some(t.sin() * t.cos())],
            1.0,
            1.0,
        );
    }
    assert_eq!(m.clone(), m);
    let changed: [Change; 9] = [
        ("cfg", |m| m.cfg.seed += 1),
        ("beta", |m| m.beta[0][1] += 1.0),
        ("latent", |m| m.latent[0][0] += 1.0),
        ("scaler", |m| m.scaler.weight += 1.0),
        ("target", |m| m.target[0].mean += 1.0),
        ("w_sum", |m| m.w_sum += 1.0),
        ("w_target", |m| m.w_target[0] += 1.0),
        ("kish", |m| m.set_min_weight_kish(true)),
        ("own_size", |m| m.own_size = vec![2.0]),
    ];
    for (what, change) in changed {
        let mut other = m.clone();
        change(&mut other);
        assert_ne!(other, m, "{what}");
    }
}

/// A target that has shown no spread has none known, at a level of 0 too,
/// where the level's rounding asks nothing of it.
#[test]
fn a_target_with_no_spread_has_none_known() {
    let still = Target {
        mean: 0.0,
        var: 0.0,
        mad: 0.0,
        crowd: 0.01,
        ..Target::default()
    };
    assert!(!still.known());
    // Spread enough over rows enough, at the same level: known.
    let spread = Target {
        var: 1.0,
        mad: 0.8,
        ..still
    };
    assert!(spread.known());
}

/// A latent no pair reads takes no step: with one feature there is no pair,
/// and a ridge on the latents leaves it exactly where the same stream without
/// one does -- only the feature's units move it, when its scale becomes known.
#[test]
fn a_latent_no_pair_reads_is_left_where_a_ridge_is_not() {
    let c = |l2_latent| FmCfg {
        n_features: 1,
        n_factors: 3,
        l2_latent,
        ..FmCfg::default()
    };
    let fitted = |l2_latent: f64| {
        let mut m = Fm::new(c(l2_latent)).unwrap();
        for i in 0..50 {
            let t = f64::from(i);
            m.step(&[t.sin()], &[Some(2.0 * t.sin() + 1.0)], 1.0, 1.0);
        }
        assert!(m.target[0].pair > 0.0, "the pairs' unit is known");
        m
    };
    let (ridged, free) = (fitted(0.5), fitted(0.0));
    assert_eq!(ridged.latent, free.latent);
    // The settings read back as given.
    assert_eq!(ridged.cfg(), &c(0.5));
}

/// Field-aware, the block of a field's only feature for its own field is read
/// by no pair: a ridge on the latents leaves it as no ridge does.
#[test]
fn a_fields_only_features_own_block_takes_no_step() {
    let fitted = |l2_latent: f64| {
        let mut m = Fm::new(FmCfg {
            n_features: 3,
            n_factors: 2,
            fields: Some(vec![0, 1, 1]),
            l2_latent,
            ..FmCfg::default()
        })
        .unwrap();
        for i in 0..60 {
            let t = f64::from(i);
            let x = [t.sin(), (0.7 * t).cos(), (1.9 * t).sin()];
            m.step(&x, &[Some(x[0] * x[1] + x[2])], 1.0, 1.0);
        }
        assert!(m.target[0].pair > 0.0, "the pairs' unit is known");
        m
    };
    let (ridged, free) = (fitted(0.5), fitted(0.0));
    // Feature 0's block for its own field, 0: the first two numbers.
    assert_eq!(ridged.latent[0][..2], free.latent[0][..2]);
    // Its block for the other field is read, and the ridge moves it.
    assert_ne!(ridged.latent[0][2..4], free.latent[0][2..4]);
}

/// Before the target's spread is known the pairs are not read: features of
/// tiny spread, a row far past them, and the score is the linear one, where
/// the pairs' sum of squares would overflow.
#[test]
fn the_pairs_are_not_read_before_their_unit_is_known() {
    let mut m = Fm::new(FmCfg {
        n_features: 2,
        n_factors: 2,
        ..FmCfg::default()
    })
    .unwrap();
    for i in 0..60 {
        let s = if i % 2 == 0 { 1e-99 } else { -1e-99 };
        let t = if i % 4 < 2 { 1e-99 } else { -1e-99 };
        // A target that stands still has no spread, so no unit for the pairs.
        m.step(&[s, t], &[Some(1.0)], 1.0, 1.0);
    }
    assert!(m.scaler.is_known(0) && m.scaler.is_known(1));
    assert_eq!(m.target[0].pair, 0.0);
    assert_eq!(m.predict(&[1e100, 1e100], 1.0).pred[0], 1.0);
}

/// A target that has learned nothing starts again as it began.
#[test]
fn starting_again_on_a_target_that_learned_nothing_changes_nothing() {
    let c = FmCfg {
        n_features: 3,
        n_factors: 2,
        ..FmCfg::default()
    };
    let mut m = Fm::new(c.clone()).unwrap();
    m.restart(0);
    assert_eq!(m, Fm::new(c).unwrap());
}
