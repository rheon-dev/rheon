//! What `kmeans` keeps and reports, against the definitions it states: its
//! saved form, its equality, the refusals of a damaged state, the extra
//! outputs, the running inertia and the exact halving of its powers of two.

use super::*;
use crate::OnlineModel;

fn cfg(k: usize) -> KMeansCfg {
    KMeansCfg {
        n_features: 2,
        k,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        warm_rows: 4,
        seed_rule: SeedRule::First,
        seed: 0,
        update_every_rows: 1,
        split_merge: 0.0,
        split_merge_every_rows: 1,
        dead_frac: 0.0,
        standardize: false,
        scale_floor: 0.0,
        warm_clock: None,
        update_every: None,
        split_merge_every: None,
        centers: None,
        learn: true,
        emit_distances: false,
        emit_inertia: false,
        emit_radius: false,
        max_state_bytes: None,
    }
}

/// Fixed centres at (0, 0) and (10, 0), taught rows of weight 1.
fn fixed(change: impl FnOnce(&mut KMeansCfg)) -> KMeans {
    let mut c = cfg(2);
    c.centers = Some(vec![vec![0.0, 0.0], vec![10.0, 0.0]]);
    c.learn = false;
    change(&mut c);
    KMeans::new(c).unwrap()
}

/// Saving and reading back a value through the state file's encoding, the
/// whole of the bytes read.
fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(v: &T) -> T {
    let bytes = rmp_serde::to_vec_named(v).unwrap();
    let mut read = std::io::Cursor::new(&bytes[..]);
    let got = T::deserialize(&mut rmp_serde::Deserializer::new(&mut read)).unwrap();
    assert_eq!(read.position() as usize, bytes.len(), "bytes left over");
    got
}

/// A configuration comes back whole whatever of its optional settings are
/// written, each alone and together.
#[test]
fn a_configuration_of_any_options_round_trips() {
    for bits in 0..256u32 {
        let on = |i: u32| bits & (1 << i) != 0;
        let mut c = cfg(2);
        c.centers = on(0).then(|| vec![vec![0.0, 0.0], vec![1.0, 1.0]]);
        c.learn = !on(1);
        c.emit_distances = on(2);
        c.emit_inertia = on(3);
        c.emit_radius = on(4);
        c.warm_clock = on(5).then_some(30.0);
        c.update_every = on(6).then_some(20.0);
        c.split_merge_every = on(7).then_some(40.0);
        assert_eq!(round_trip(&c), c, "{bits:08b}");
    }
}

/// A model on the clock with rows buffered, and one with every optional
/// field set, comes back whole.
#[test]
fn a_model_of_any_optional_field_round_trips() {
    let mut c = cfg(2);
    c.warm_clock = Some(100.0);
    c.update_every = Some(7.0);
    c.split_merge_every = Some(9.0);
    let mut spanned = KMeans::new(c).unwrap();
    for i in 0..3 {
        spanned.stamp_next(Stamp::Ns(i * 1_000_000_000));
        spanned.step(&[i as f64, 1.0], &[], 1.0, 1.0);
    }
    assert!(spanned.clusters.is_empty() && spanned.warm_first.is_some());
    let mut every = spanned.clone();
    every.over = Some(5);
    every.warned = true;
    every.solve_failures = 3;
    let mut counted = spanned.clone();
    counted.set_min_weight_kish(true);
    for m in [spanned, every, counted] {
        assert_eq!(round_trip(&m), m);
    }
    let mut inertia = fixed(|c| c.emit_inertia = true);
    inertia.step(&[1.0, 0.0], &[], 1.0, 1.0);
    assert_eq!(round_trip(&inertia), inertia);
}

/// A named change to one part of a model.
type Change = (&'static str, fn(&mut KMeans));

/// Two models that differ in any one kept part are not equal.
#[test]
fn a_change_in_any_part_makes_two_models_differ() {
    let mut base = fixed(|c| c.emit_inertia = true);
    base.step(&[1.0, 0.0], &[], 1.0, 1.0);
    base.buf = vec![vec![1.0, 2.0]];
    base.buf_w = vec![1.0];
    assert_eq!(base, base.clone());
    let changes: Vec<Change> = vec![
        ("cfg", |m| m.cfg.seed += 1),
        ("moments", |m| m.moments.w += 1.0),
        ("mw", |m| m.mw[0] += 1.0),
        ("clusters", |m| m.clusters.truncate(1)),
        ("rows", |m| m.rows[0] += 1),
        ("batch", |m| m.batch.truncate(1)),
        ("buf", |m| m.buf[0][0] += 1.0),
        ("buf_w len", |m| m.buf_w.push(1.0)),
        ("buf_w", |m| m.buf_w[0] += 1.0),
        ("far", |m| m.far.truncate(1)),
        ("far_rows", |m| m.far_rows[0] += 1),
        ("far_factor", |m| m.far_factor += 1.0),
        ("r2_typical", |m| m.r2_typical += 1.0),
        ("far_cut", |m| m.far_cut = 123.0),
        ("window_w", |m| m.window_w += 1.0),
        ("since", |m| m.since += 1),
        ("since_sm", |m| m.since_sm += 1),
        ("n_merges", |m| m.n_merges += 1),
        ("n_dead", |m| m.n_dead += 1),
        ("solve_failures", |m| m.solve_failures += 1),
        ("place", |m| m.place = Some(Place::default())),
        ("warm_first", |m| m.warm_first = Some(Stamp::Ns(4))),
        ("since_update", |m| m.since_update = Some(Since::default())),
        ("since_split", |m| m.since_split = Some(Since::default())),
        ("over", |m| m.over = Some(1)),
        ("warned", |m| m.warned = !m.warned),
        ("inertia", |m| m.inertia = None),
        ("warning", |m| m.warning = Some(1)),
        ("cap_for_test", |m| m.cap_for_test = Some(1)),
        ("kish", |m| m.set_min_weight_kish(true)),
    ];
    for (what, change) in changes {
        let mut other = base.clone();
        change(&mut other);
        assert_ne!(base, other, "{what}");
    }
}

/// A state with one part that does not fit its settings is refused, and the
/// whole state of fixed centres is read.
#[test]
fn a_state_with_one_part_amiss_is_refused() {
    let mut base = fixed(|c| c.emit_inertia = true);
    base.step(&[1.0, 0.0], &[], 1.0, 1.0);
    let restored = |m: &KMeans| KMeans::restore(&m.state());
    assert!(restored(&base).is_ok());
    let changes: Vec<Change> = vec![
        ("moments", |m| m.moments.mean.push(0.0)),
        ("kish", |m| {
            m.kish.set_on(true, &[1.0, 1.0]);
        }),
        ("centres", |m| {
            m.clusters.truncate(1);
            m.batch.truncate(1);
            m.far.truncate(1);
            m.rows.truncate(1);
            m.far_rows.truncate(1);
        }),
        ("inertia gone", |m| m.inertia = None),
        ("inertia mean", |m| {
            m.inertia.as_mut().unwrap().mean = f64::NAN
        }),
        ("inertia weight", |m| {
            m.inertia.as_mut().unwrap().w = f64::INFINITY
        }),
        ("inertia negative", |m| m.inertia.as_mut().unwrap().w = -1.0),
        ("since_update", |m| m.since_update = Some(Since::default())),
        ("since_split", |m| m.since_split = Some(Since::default())),
        ("place", |m| m.place = Some(Place::default())),
    ];
    for (what, change) in changes {
        let mut bad = base.clone();
        change(&mut bad);
        assert!(restored(&bad).is_err(), "{what}");
    }
    // A weight of 0 in the inertia is a whole state.
    let mut zero = base.clone();
    zero.inertia.as_mut().unwrap().w = 0.0;
    assert!(restored(&zero).is_ok());
    // A model without inertia, holding one, is refused too.
    let mut plain = fixed(|_| {});
    plain.inertia = Some(KMeansInertia { mean: 0.0, w: 1.0 });
    assert!(restored(&plain).is_err());
}

/// The outputs are `cluster`, `dist`, `dist_second`, a distance per centre
/// if asked, the inertia if asked, and the four radius outputs if asked.
#[test]
fn the_number_of_outputs_is_what_is_asked() {
    for bits in 0..8u32 {
        let on = |i: u32| bits & (1 << i) != 0;
        let m = fixed(|c| {
            c.emit_distances = on(0);
            c.emit_inertia = on(1);
            c.emit_radius = on(2);
        });
        let want = 3 + 2 * usize::from(on(0)) + usize::from(on(1)) + 4 * usize::from(on(2));
        assert_eq!(m.n_outputs(), want, "{bits:03b}");
        assert_eq!(m.n_features(), 2);
        assert_eq!(m.n_targets(), 0);
    }
}

/// Each extra output is written where its flag asks, alone or with others:
/// the distance to each centre, the inertia so far, and the read cluster's
/// radius, weight, scaled distance and far mark.
#[test]
fn each_extra_output_is_its_definition() {
    for bits in 1..8u32 {
        let on = |i: u32| bits & (1 << i) != 0;
        let mut m = fixed(|c| {
            c.emit_distances = on(0);
            c.emit_inertia = on(1);
            c.emit_radius = on(2);
        });
        let (x, earlier) = ([3.0, 4.0], [10.0, 6.0]);
        m.step(&earlier, &[], 1.0, 2.0);
        // Centre 1 took the row, so it moved to it: (10, 6) with weight 2.
        m.clusters = vec![
            ClusterSummary::at(vec![0.0, 0.0], 5.0, 9.0),
            ClusterSummary::at(vec![10.0, 0.0], 7.0, 4.0),
        ];
        m.far_cut = 16.0;
        let pred = m.predict(&x, 1.0).pred;
        let (d0, d1) = (5.0, (49.0f64 + 16.0).sqrt());
        assert_eq!(pred[..3], [0.0, d0, d1], "{bits:03b}");
        let mut at = 3;
        if on(0) {
            assert_eq!(pred[at..at + 2], [d0, d1], "{bits:03b}");
            at += 2;
        }
        if on(1) {
            // One earlier row, 6 from centre 1 and of weight 2.
            assert_eq!(pred[at], 2.0 * 36.0, "{bits:03b}");
            at += 1;
        }
        if on(2) {
            assert_eq!(pred[at..at + 4], [3.0, 5.0, d0 / 3.0, 1.0], "{bits:03b}");
        }
    }
}

/// The inertia is the decayed weighted sum of the squared distances to the
/// nearest centre, read before the row is added.
#[test]
fn the_inertia_is_the_decayed_sum_of_squared_distances() {
    let halflife = 3.0;
    let mut m = fixed(|c| {
        c.emit_inertia = true;
        c.decay = Decay::Halflife(halflife);
    });
    m.cfg.learn = true;
    let (mut mean_w, mut sum) = (0.0, 0.0f64);
    let rows = [
        ([1.0, 1.0], 1.0),
        ([9.0, 2.0], 0.5),
        ([4.0, 0.0], 3.0),
        ([12.0, 1.0], 1.0),
        ([0.5, -2.0], 2.0),
    ];
    for (x, w) in rows {
        let out = m.step(&x, &[], 1.0, w);
        assert!((out.pred[3] - sum).abs() <= 1e-12 * (1.0 + sum), "{sum}");
        let lam = 0.5f64.powf(1.0 / halflife);
        let d = out.pred[1];
        sum = sum * lam + w * d * d;
        mean_w = mean_w * lam + w;
    }
    let held = m.inertia.unwrap();
    assert!((held.w - mean_w).abs() < 1e-12);
    assert!((held.mean * held.w - sum).abs() < 1e-9);
}

/// A distance whose square is past the doubles adds its row's weight to the
/// inertia and no square.
#[test]
fn a_square_past_the_doubles_adds_no_square_to_the_inertia() {
    let mut m = fixed(|c| c.emit_inertia = true);
    m.step(&[2.0, 0.0], &[], 1.0, 1.0);
    let before = m.inertia.unwrap();
    // A steep metric puts the square, not the distance, past the doubles.
    m.mw = vec![1e300; 2];
    m.step(&[1e10, 0.0], &[], 1.0, 2.0);
    let after = m.inertia.unwrap();
    assert_eq!(after.mean, before.mean);
    assert_eq!(after.w, before.w + 2.0);
}

/// A state on the row clock holds no span's rows; a span holds the rows of its
/// warm-up until it is seeded, a row's bytes more for the next.
#[test]
fn a_span_holds_its_warm_up_rows_until_it_seeds() {
    let mut plain = KMeans::new(cfg(2)).unwrap();
    plain.step(&[1.0, 2.0], &[], 1.0, 1.0);
    assert_eq!((plain.held_state(), plain.state_row_bytes()), (None, None));
    assert_eq!(plain.own_reason(), crate::Reason::WarmRows);

    let mut c = cfg(2);
    c.warm_clock = Some(3.0);
    let mut m = KMeans::new(c).unwrap();
    for i in 0..2 {
        m.stamp_next(Stamp::Ns(i * 1_000_000_000));
        m.step(&[i as f64, 1.0], &[], 1.0, 1.0);
    }
    assert!(m.clusters.is_empty());
    let row = m.warm_bytes(3) - m.warm_bytes(2);
    assert!(row > 0);
    assert_eq!(m.held_state(), Some((m.warm_bytes(2), m.warm_cap())));
    assert_eq!(m.state_row_bytes(), Some(row));
    assert_eq!(m.own_reason(), crate::Reason::WarmRows);
    for i in 2..12 {
        m.stamp_next(Stamp::Ns(i * 1_000_000_000));
        m.step(&[i as f64, 1.0], &[], 1.0, 1.0);
    }
    assert!(!m.clusters.is_empty());
    assert_eq!((m.held_state(), m.state_row_bytes()), (None, None));
    assert_eq!(m.own_reason(), crate::Reason::None);
}

/// The warned mark and the cap are kept as set.
#[test]
fn the_warned_mark_and_the_cap_are_kept() {
    let mut m = KMeans::new(cfg(2)).unwrap();
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
    m.set_state_cap(Some(123));
    assert_eq!(m.warm_cap(), 123);
}

/// With the default floor reading Kish's size the model keeps `Σw²`, and
/// reports the size; with it off, neither.
#[test]
fn the_kish_size_is_kept_and_reported_while_it_is_read() {
    let mut m = KMeans::new(cfg(2)).unwrap();
    let mut out = vec![9.0];
    assert!(!m.min_weight_kish() && !m.target_kish_into(&mut out));
    assert!(out.is_empty());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    m.step(&[1.0, 2.0], &[], 1.0, 2.0);
    m.step(&[2.0, 1.0], &[], 1.0, 2.0);
    assert!(m.target_kish_into(&mut out));
    assert!((out[0] - 2.0).abs() < 1e-12, "{out:?}");
}

/// Under `min_weight` the assignment is withheld, and past it given.
#[test]
fn a_prediction_is_withheld_under_min_weight() {
    let mut m = fixed(|c| c.min_weight = 3.0);
    m.step(&[1.0, 0.0], &[], 1.0, 1.0);
    assert!(m.predict(&[1.0, 0.0], 1.0).pred[0].is_nan());
    for _ in 0..3 {
        m.step(&[1.0, 0.0], &[], 1.0, 1.0);
    }
    assert_eq!(m.predict(&[1.0, 0.0], 1.0).pred[0], 0.0);
}

/// `split_pow2` is `frexp`, and `scale_pow2` is `ldexp`.
#[test]
fn the_powers_of_two_split_and_scale_exactly() {
    let xs = [
        1.0,
        0.5,
        0.75,
        1.5,
        3.0,
        0.1,
        1e300,
        1e-300,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE / 8.0,
        f64::from_bits(1),
        f64::from_bits(0x000f_0000_0000_0001),
    ];
    for x in xs {
        let (m, e) = split_pow2(x);
        let (want_m, want_e) = libm::frexp(x);
        assert_eq!((m, e), (want_m, i64::from(want_e)), "{x:e}");
    }
    let es: [i64; 18] = [
        -5000, -2100, -1900, -1100, -1075, -1074, -1040, -1023, -1022, -1021, -1, 0, 1, 1023, 1024,
        1025, 1500, 2100,
    ];
    for x in [1.0, 0.5, 0.75, 1.5, 3.0, 1.0 / 1024.0] {
        for e in es {
            let want = libm::ldexp(x, i32::try_from(e).unwrap());
            assert_eq!(scale_pow2(x, e), want, "{x} 2^{e}");
        }
    }
}

/// Past 512 buffered rows an ageing rescales in O(1), leaving the stored
/// weights; at 512 it multiplies each.
#[test]
fn a_long_buffer_is_aged_without_touching_its_weights() {
    for (len, lazy) in [
        (KMeans::EXACT_AGE_LIMIT, false),
        (KMeans::EXACT_AGE_LIMIT + 1, true),
    ] {
        let mut m = KMeans::new(cfg(2)).unwrap();
        m.buf_w = vec![3.0; len];
        m.age_buf_w(0.5);
        assert_eq!(m.buf_w[0], if lazy { 3.0 } else { 1.5 }, "{len}");
        assert_eq!(m.effective_buf_w(len - 1), 1.5, "{len}");
    }
}

/// The lazy scale stays in [0.5, 1) through any number of ageings, the
/// weights read as their exact product, and a row pushed reads as given.
#[test]
fn the_lazy_scale_stays_normalized() {
    let mut m = KMeans::new(cfg(2)).unwrap();
    m.buf_w = vec![1.0; KMeans::EXACT_AGE_LIMIT + 1];
    m.age_buf_w(0.5);
    assert_eq!(m.buf_age.scale, 0.5);
    for step in 0..3000 {
        m.age_buf_w(0.75);
        let s = m.buf_age.scale;
        assert!((0.5..1.0).contains(&s), "{s} at {step}");
    }
    m.push_buf_w(7.0);
    let last = m.buf_w.len() - 1;
    assert_eq!(m.effective_buf_w(last), 7.0);
    // 0.5 · 0.75^3000 is far below the smallest normal double.
    assert_eq!(m.effective_buf_w(0), 0.0);
    let ln = 0.5f64.ln() + 3000.0 * 0.75f64.ln();
    assert!(ln < -700.0);
}

/// Rows that do not age a long warm-up leave the buffer as it is: no scale,
/// and no exponent kept a row.
#[test]
fn an_undecayed_warm_up_keeps_no_scale() {
    let mut c = cfg(2);
    c.warm_rows = 1_000;
    let mut m = KMeans::new(c).unwrap();
    for i in 0..600u32 {
        m.step(&[f64::from(i % 5), 1.0], &[], 1.0, 1.0);
    }
    assert!(m.clusters.is_empty() && m.buf_w.len() == 600);
    assert!(m.buf_age.is_identity() && m.buf_age.exps.is_empty());
    assert_eq!(m.buf_w[599], 1.0);
}
