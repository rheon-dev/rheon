//! What a restored state must hold: each damage is refused, the values at the
//! edge of what a stream writes are taken, and equality reads every part of
//! the state.

use super::tests::rows;
use super::*;
use crate::OnlineModel;

fn truth3() -> Vec<Vec<f64>> {
    vec![
        vec![0.5, 1.0, -0.5],
        vec![-0.3, -1.0, 0.8],
        vec![-0.2, 0.0, -0.3],
    ]
}

/// Two features, three classes, `n` rows learned with a half-life.
fn fed(n: usize) -> Multinomial {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 2,
        n_classes: 3,
        decay: Decay::Halflife(5000.0),
        ..MultinomialCfg::default()
    })
    .unwrap();
    for (x, y) in rows(17, n, &truth3()) {
        m.step(&x, &[Some(y as f64)], 1.0, 1.0);
    }
    m
}

fn taken(m: &Multinomial) -> bool {
    Multinomial::restore(&m.state()).is_ok()
}

type Damage = fn(&mut Multinomial);

/// A waiting start's buffer and a committed model each restore; every part of
/// the wrong shape is refused.
#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let waiting = fed(3);
    assert!(!waiting.started() && waiting.buffered() > 0);
    let done = fed(3000);
    assert!(done.started());
    assert!(taken(&waiting) && taken(&done));
    let damages: [Damage; 12] = [
        |m| {
            m.params.pop();
        },
        |m| m.info.push(0.0),
        |m| m.mean.push(0.0),
        |m| m.spread.push(0.0),
        |m| m.class_w.push(0.0),
        |m| m.step_at = vec![0.0; 1],
        |m| {
            m.kish.set_on(false, &[]);
            m.kish.set_on(true, &[1.0; 2]);
        },
        |m| m.own_size = vec![1.0; 2],
        |m| m.start.rows.push(1.0),
        |m| {
            m.start.frozen = 0;
            m.start.frozen_info = vec![0.0];
        },
        |m| {
            m.start.frozen = 0;
            m.start.frozen_score = vec![0.0];
        },
        |m| {
            m.start.frozen = 1;
            m.start.frozen_info = vec![0.0; 21];
            m.start.frozen_score = vec![0.0; 5];
        },
    ];
    for (i, damage) in damages.iter().enumerate() {
        let mut bad = waiting.clone();
        damage(&mut bad);
        assert!(!taken(&bad), "damage {i}");
    }
    // A committed start holds neither rows nor frozen sums.
    let mut bad = done.clone();
    bad.start.rows = waiting.start.rows.clone();
    assert!(!taken(&bad));
    let mut bad = done.clone();
    bad.start.frozen = 1;
    bad.start.frozen_info = vec![0.0; 21];
    bad.start.frozen_score = vec![0.0; 6];
    assert!(!taken(&bad));
    // A frozen row's sums in the fit's frame, beside the buffer.
    let mut ok = waiting.clone();
    ok.start.frozen = 1;
    ok.start.frozen_info = vec![0.0; 21];
    ok.start.frozen_score = vec![0.0; 6];
    assert!(taken(&ok));
    // The room holds the rows buffered and the frozen sums' share of it.
    let mut full = waiting.clone();
    full.start.frozen = 1;
    full.start.frozen_info = vec![0.0; 21];
    full.start.frozen_score = vec![0.0; 6];
    let width = full.cfg.buffer_width();
    let room = full.cfg.room_rows() as usize - full.frozen_room() as usize;
    let row = full.start.rows[..width].to_vec();
    while full.start.rows.len() < room * width {
        full.start.rows.extend_from_slice(&row);
    }
    assert!(taken(&full));
    full.start.rows.extend_from_slice(&row);
    assert!(!taken(&full));
}

/// A number no stream writes is refused wherever the state holds it.
#[test]
fn a_value_no_stream_writes_is_refused() {
    let m = fed(3);
    assert!(taken(&m));
    let damages: [Damage; 29] = [
        |m| m.params[0] = f64::INFINITY,
        |m| m.info[0] = f64::NAN,
        |m| m.step_at = vec![f64::NAN; 9],
        |m| m.mean[1] = f64::INFINITY,
        |m| m.spread[0] = -1.0,
        |m| m.class_w[1] = -1.0,
        |m| m.class_w2 = -1.0,
        |m| m.w_d2 = f64::NAN,
        |m| m.w_sum = -1.0,
        |m| m.w_label = f64::INFINITY,
        |m| m.pull = -0.5,
        |m| m.pull = 1.5,
        |m| m.ridge_age = -0.5,
        |m| m.ridge_age = 1.5,
        |m| m.start.decay = 0.0,
        |m| m.start.decay = f64::INFINITY,
        |m| m.start.decay_tried = f64::NAN,
        |m| m.start.decay_tried = 0.0,
        |m| m.start.decay_mid = f64::NAN,
        |m| m.start.decay_mid = 0.0,
        |m| {
            m.start.frozen = 1;
            m.start.frozen_info = vec![f64::NAN; 21];
            m.start.frozen_score = vec![0.0; 6];
        },
        |m| m.start.rows[0] = f64::NAN,
        |m| m.start.rows[1] = f64::INFINITY,
        |m| m.start.rows[2] = -1.0,
        |m| m.start.rows[2] = 0.5,
        |m| m.start.rows[2] = 3.0,
        |m| m.start.rows[3] = 0.0,
        |m| m.start.rows[3] = f64::INFINITY,
        |m| m.start.rows[4] = 0.0,
    ];
    for (i, damage) in damages.iter().enumerate() {
        let mut bad = m.clone();
        damage(&mut bad);
        assert!(!taken(&bad), "damage {i}");
    }
}

/// The values at the edges of those ranges are a stream's.
#[test]
fn the_edges_of_the_ranges_are_taken() {
    let m = fed(3);
    let edges: [Damage; 9] = [
        |m| m.pull = 0.0,
        |m| m.pull = 1.0,
        |m| m.ridge_age = 0.0,
        |m| m.ridge_age = 1.0,
        |m| m.spread[0] = 0.0,
        |m| m.w_sum = 0.0,
        |m| m.start.rows[2] = 2.0,
        |m| m.start.decay_tried = f64::INFINITY,
        |m| m.start.decay_mid = f64::MIN_POSITIVE,
    ];
    for (i, edge) in edges.iter().enumerate() {
        let mut at = m.clone();
        edge(&mut at);
        assert!(taken(&at), "edge {i}");
    }
}

/// Every part of the state tells two models apart; the scratch and the unsaid
/// notice do not.
#[test]
fn models_are_equal_where_their_state_is() {
    let m = fed(3);
    assert!(m == m.clone());
    let changes: [Damage; 17] = [
        |m| m.cfg.min_weight += 1.0,
        |m| m.params[0] += 1.0,
        |m| m.info[0] += 1.0,
        |m| m.w_sum += 1.0,
        |m| m.w_label += 1.0,
        |m| m.class_w[0] += 1.0,
        |m| m.class_w2 += 1.0,
        |m| m.w_d2 += 1.0,
        |m| m.set_min_weight_kish(!m.min_weight_kish()),
        |m| m.own_size = vec![2.0],
        |m| m.mean[0] += 1.0,
        |m| m.spread[0] += 1.0,
        |m| m.pull += 0.5,
        |m| m.ridge_age *= 0.5,
        |m| m.step_at = vec![1.0; 9],
        |m| m.start.learned += 1,
        |m| m.solve_failures += 1,
    ];
    for (i, change) in changes.iter().enumerate() {
        let mut other = m.clone();
        change(&mut other);
        assert!(other != m && m != other, "change {i}");
    }
    let mut same = m.clone();
    same.room_notice = !same.room_notice;
    assert!(same == m);
}
