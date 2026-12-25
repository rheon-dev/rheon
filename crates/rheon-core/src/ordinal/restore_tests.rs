use super::*;

/// A state in the middle of its start: two features and an offset, three
/// classes, two rows buffered and one frozen out of the buffer.
fn mid_start() -> Ordinal {
    let mut m = Ordinal::new(OrdinalCfg {
        n_features: 2,
        offset: true,
        ..OrdinalCfg::default()
    })
    .unwrap();
    let np = m.cfg.n_params();
    assert_eq!((m.cfg.buffer_width(), np), (6, 4));
    // `[x1, x2, offset, class, weight, decay]`.
    m.start.rows = vec![
        0.5, -1.0, 0.0, 0.0, 1.0, 1.0, //
        -0.5, 1.0, 0.0, 2.0, 2.0, 0.5,
    ];
    m.start.frozen = 1;
    m.start.frozen_gram = vec![0.0; np * (np + 1) / 2];
    m.start.frozen_score = vec![0.0; np];
    m.start.learned = 3;
    m.step_at = vec![0.0; np];
    m
}

fn whole(f: impl FnOnce(&mut Ordinal)) -> bool {
    let mut m = mid_start();
    f(&mut m);
    m.check_restored().is_ok()
}

/// The sums' shapes are the settings': each a length, and the buffer whole
/// rows within its room.
#[test]
fn a_state_of_another_shape_is_damaged() {
    assert!(whole(|_| {}));
    assert!(whole(|m| m.step_at.clear()));
    type Break = fn(&mut Ordinal);
    let shapes: [(&str, Break); 17] = [
        ("params", |m| m.params.push(0.0)),
        ("gram", |m| m.gram.push(0.0)),
        ("mean", |m| m.mean.push(0.0)),
        ("spread", |m| m.spread.push(0.0)),
        ("class_w", |m| m.class_w.push(0.0)),
        ("kish", |m| m.kish.set_on(true, &[1.0, 1.0])),
        ("own_size", |m| m.own_size = vec![1.0, 1.0]),
        ("part of a row", |m| m.start.rows.push(0.0)),
        ("frozen gram", |m| m.start.frozen_gram.push(0.0)),
        ("frozen score", |m| m.start.frozen_score.push(0.0)),
        ("frozen past learned", |m| m.start.frozen = 4),
        ("gram with none frozen", |m| {
            m.start.frozen = 0;
            m.start.frozen_score.clear();
        }),
        ("score with none frozen", |m| {
            m.start.frozen = 0;
            m.start.frozen_gram.clear();
        }),
        ("done with rows", |m| {
            m.start.done = true;
            m.start.frozen = 0;
            m.start.frozen_gram.clear();
            m.start.frozen_score.clear();
        }),
        ("done with rows frozen", |m| {
            m.start.done = true;
            m.start.rows.clear();
        }),
        ("step_at", |m| m.step_at.push(0.0)),
        ("own_size of 0", |m| m.own_size = vec![0.0]),
    ];
    for (what, f) in shapes {
        assert!(!whole(f), "{what}");
    }
    assert!(whole(|m| m.start.frozen = 3), "as many frozen as learned");
    assert!(
        whole(|m| {
            m.start.done = true;
            m.start.rows.clear();
            m.start.frozen = 0;
            m.start.frozen_gram.clear();
            m.start.frozen_score.clear();
        }),
        "done and empty"
    );
    assert!(whole(|m| {
        m.start.frozen = 0;
        m.start.frozen_gram.clear();
        m.start.frozen_score.clear();
    }));
}

/// The buffer's rows and the frozen ones' room fit the cap's rows, at the
/// cap and not one past it.
#[test]
fn a_buffer_past_its_room_is_damaged() {
    let room = 2 + u64::from(mid_start().frozen_room());
    let cap = |rows: u64| 8 * 6 * rows;
    assert!(whole(|m| m.cfg.max_state_bytes = Some(cap(room))));
    assert!(!whole(|m| m.cfg.max_state_bytes = Some(cap(room - 1))));
}

/// Every number is one a stream writes: finite, a weight or sum of at least
/// 0, a share in `[0, 1]`, a product of decays above 0.
#[test]
fn a_state_holding_a_value_no_stream_writes_is_damaged() {
    type Set = fn(&mut Ordinal, f64);
    let finite: [(&str, Set); 6] = [
        ("params", |m, v| m.params[0] = v),
        ("gram", |m, v| m.gram[1] = v),
        ("mean", |m, v| m.mean[2] = v),
        ("step_at", |m, v| m.step_at[1] = v),
        ("frozen gram", |m, v| m.start.frozen_gram[2] = v),
        ("frozen score", |m, v| m.start.frozen_score[3] = v),
    ];
    for (what, set) in finite {
        for v in [f64::NAN, f64::INFINITY] {
            assert!(!whole(|m| set(m, v)), "{what} {v}");
        }
        assert!(whole(|m| set(m, -3.0)), "{what}");
    }
    let non_negative: [(&str, Set); 5] = [
        ("spread", |m, v| m.spread[1] = v),
        ("w_sum", |m, v| m.w_sum = v),
        ("w_label", |m, v| m.w_label = v),
        ("class_w2", |m, v| m.class_w2 = v),
        ("w_d2", |m, v| m.w_d2 = v),
    ];
    for (what, set) in non_negative {
        for v in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(!whole(|m| set(m, v)), "{what} {v}");
        }
        assert!(whole(|m| set(m, 0.0)), "{what}");
    }
    assert!(!whole(|m| m.class_w[1] = -1.0));
    let shares: [(&str, Set); 2] = [
        ("pull", |m, v| m.pull = v),
        ("ridge_age", |m, v| m.ridge_age = v),
    ];
    for (what, set) in shares {
        for v in [-0.5, 1.5, f64::NAN] {
            assert!(!whole(|m| set(m, v)), "{what} {v}");
        }
        assert!(whole(|m| set(m, 0.0)) && whole(|m| set(m, 1.0)), "{what}");
    }
    for v in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(!whole(|m| m.start.decay = v), "decay {v}");
    }
    let tried: [(&str, Set); 2] = [
        ("decay_tried", |m, v| m.start.decay_tried = v),
        ("decay_mid", |m, v| m.start.decay_mid = v),
    ];
    for (what, set) in tried {
        for v in [0.0, -1.0, f64::NAN] {
            assert!(!whole(|m| set(m, v)), "{what} {v}");
        }
        assert!(whole(|m| set(m, f64::INFINITY)), "{what}");
    }
    // A buffered row: finite features and offset, a class index, a weight
    // above 0 and its decay above 0.
    for (at, v) in [
        (0, f64::NAN),
        (2, f64::INFINITY),
        (3, -1.0),
        (3, 1.5),
        (3, 3.0),
        (4, 0.0),
        (4, f64::INFINITY),
        (5, 0.0),
    ] {
        assert!(!whole(|m| m.start.rows[at] = v), "row {at} {v}");
    }
    assert!(whole(|m| m.start.rows[3] = 0.0));
    assert!(whole(|m| m.start.rows[3 + 6] = 2.0));
}
