//! What a restored state must hold: each damage is refused, and the values at
//! the edge of what a stream writes are taken.

use super::tests::{cfg, stream};
use super::*;
use crate::OnlineModel;

/// Two targets, two features, brackets on the second, `rows` rows learned.
fn waiting(rows: usize) -> Tobit {
    let mut m = Tobit::new(TobitCfg {
        n_targets: 2,
        brackets: vec![false, true],
        max_state_bytes: Some(1 << 16),
        ..cfg(2, Some(0.0), None)
    })
    .unwrap();
    for (x, y) in stream(2, rows, 5, Some(0.0), None) {
        // A bracketed target's ends follow every target's value.
        m.step(&x, &[Some(y), None, Some(y - 0.5), Some(y + 0.5)], 1.0, 1.0);
    }
    m
}

/// A model with a fit that still holds its rows, some frozen into sums.
fn sliding() -> Tobit {
    let mut m = Tobit::new(TobitCfg {
        max_state_bytes: Some(1 << 13),
        ..cfg(2, Some(0.0), None)
    })
    .unwrap();
    for (i, (x, y)) in stream(2, 4000, 9, Some(0.0), None).into_iter().enumerate() {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if m.start[0].frozen > 0 && !m.start[0].done {
            return m;
        }
        assert!(i < 3999, "never froze a block");
    }
    unreachable!()
}

fn taken(m: &Tobit) -> bool {
    Tobit::restore(&m.state()).is_ok()
}

type Damage = fn(&mut Tobit);

/// Every vector a target has one entry of must hold one for each target, and
/// each target's fit and sums must agree with the settings' shape.
#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let m = waiting(300);
    assert!(taken(&m));
    assert!(m.started(0) && m.started(1), "both targets have a fit");
    let damages: [Damage; 16] = [
        |m| m.psi.push(Vec::new()),
        |m| m.gram.push(Vec::new()),
        |m| m.score.push(Vec::new()),
        |m| m.exact.push(0.0),
        |m| m.start.push(Start::new()),
        |m| m.w_target.push(0.0),
        |m| m.exact_w.push(0.0),
        |m| m.exact_w2.push(0.0),
        |m| m.w2.push(0.0),
        |m| m.kinds.push([0; 5]),
        |m| {
            m.psi[0].pop();
        },
        |m| {
            m.gram[1].pop();
        },
        |m| {
            m.score[0].push(0.0);
        },
        |m| m.own_size = vec![1.0],
        |m| {
            m.kish.set_on(false, &[]);
            m.kish.set_on(true, &[1.0; 3]);
        },
        |m| m.psi[1].clear(),
    ];
    for (i, damage) in damages.iter().enumerate() {
        let mut bad = m.clone();
        damage(&mut bad);
        assert!(!taken(&bad), "damage {i}");
    }
}

/// A target with no fit holds no sums at all; one with a fit holds them all.
#[test]
fn a_target_without_a_fit_holds_no_sums() {
    let m = waiting(2);
    assert!(!m.started(0) && m.psi[0].is_empty());
    assert!(taken(&m));
    let damages: [Damage; 3] = [
        |m| m.gram[0] = vec![0.0; 6],
        |m| m.score[0] = vec![0.0; 3],
        |m| m.exact[0] = 1.0,
    ];
    for (i, damage) in damages.iter().enumerate() {
        let mut bad = m.clone();
        damage(&mut bad);
        assert!(!taken(&bad), "damage {i}");
    }
}

/// The buffer holds whole rows, none once committed; the frozen rows' sums
/// come with a count of them and in the fit's shape.
#[test]
fn a_damaged_buffer_is_refused() {
    let m = sliding();
    assert!(taken(&m));
    let damages: [Damage; 8] = [
        |m| {
            m.start[0].rows.pop();
        },
        |m| m.start[0].done = true,
        |m| m.start[0].frozen = 0,
        |m| {
            m.start[0].frozen = 0;
            m.start[0].frozen_gram.clear();
        },
        |m| {
            m.start[0].frozen = 0;
            m.start[0].frozen_score.clear();
        },
        |m| {
            m.start[0].frozen_gram.pop();
        },
        |m| {
            m.start[0].frozen_score.pop();
        },
        |m| m.start[0].frozen_gram.clear(),
    ];
    for (i, damage) in damages.iter().enumerate() {
        let mut bad = m.clone();
        damage(&mut bad);
        assert!(!taken(&bad), "damage {i}");
    }
    let mut committed = m.clone();
    committed.start[0].done = true;
    committed.start[0].rows.clear();
    assert!(taken(&committed));
}

/// A number no stream writes is refused wherever the state holds it.
#[test]
fn a_value_no_stream_writes_is_refused() {
    let m = sliding();
    assert!(taken(&m));
    let damages: [Damage; 31] = [
        |m| m.psi[0][0] = f64::NAN,
        |m| m.psi[0][3] = 0.0,
        |m| m.psi[0][3] = -1.0,
        |m| m.gram[0][0] = f64::INFINITY,
        |m| m.score[0][1] = f64::NAN,
        |m| m.w_sum = -1.0,
        |m| m.w_sum = f64::NAN,
        |m| m.w_target[0] = -1.0,
        |m| m.exact[0] = -1.0,
        |m| m.exact_w[0] = f64::INFINITY,
        |m| m.exact_w2[0] = -1.0,
        |m| m.w2[0] = f64::NAN,
        |m| m.start[0].rows[0] = f64::NAN,
        |m| m.start[0].rows[3] = 3.0,
        |m| m.start[0].rows[3] = 7.0,
        |m| m.start[0].rows[4] = -1.0,
        |m| m.start[0].frozen_gram[0] = f64::NAN,
        |m| m.start[0].frozen_score[0] = f64::INFINITY,
        |m| m.start[0].frozen_exact = -1.0,
        |m| m.start[0].frozen_w = f64::NAN,
        |m| m.start[0].decay = f64::INFINITY,
        |m| m.start[0].decay = f64::NAN,
        |m| m.start[0].decay = 0.0,
        |m| m.start[0].decay = -0.5,
        |m| m.start[0].decay = 1.5,
        |m| m.start[0].kept = 1.5,
        |m| m.start[0].kept = -0.5,
        |m| m.start[0].kept_mid = 1.5,
        |m| m.start[0].kept_mid = -0.5,
        |m| m.start[0].held_kinds = 0x10,
        |m| {
            m.start[0].retry_from = m.start[0].learned + 1;
        },
    ];
    for (i, damage) in damages.iter().enumerate() {
        let mut bad = m.clone();
        damage(&mut bad);
        assert!(!taken(&bad), "damage {i}");
    }
}

/// The values at the edges of those ranges are a stream's: a weight of 0 in
/// the buffer, a decay or a kept share of 1, a share of 0, every kind held,
/// a retry from the last row and no weight at all.
#[test]
fn the_edges_of_the_ranges_are_taken() {
    let m = sliding();
    let edges: [Damage; 9] = [
        |m| m.start[0].rows[4] = 0.0,
        |m| m.start[0].decay = 1.0,
        |m| m.start[0].kept = 0.0,
        |m| m.start[0].kept_mid = 1.0,
        |m| m.start[0].held_kinds = 0x0f,
        |m| m.start[0].retry_from = m.start[0].learned,
        |m| m.w_sum = 0.0,
        |m| m.psi[0][3] = f64::MIN_POSITIVE,
        |m| m.start[0].frozen_w = 0.0,
    ];
    for (i, edge) in edges.iter().enumerate() {
        let mut at = m.clone();
        edge(&mut at);
        assert!(taken(&at), "edge {i}");
    }
}

/// A bracket's row in the buffer has its ends in order, where the settings
/// take brackets at all.
#[test]
fn a_brackets_buffered_row_has_its_ends_in_order() {
    let mut m = waiting(3);
    // Rows of two features, `t`, `t₂`, the kind and the weight.
    let width = m.cfg.design().width();
    assert_eq!(width, 6);
    assert!(m.start[1].rows.len() >= width && !m.started(1));
    m.start[1].rows[4] = INTERVAL;
    m.start[1].rows[2] = 1.0;
    m.start[1].rows[3] = 2.0;
    assert!(taken(&m));
    for (lo, hi) in [(2.0, 2.0), (3.0, 2.0)] {
        let mut bad = m.clone();
        bad.start[1].rows[2] = lo;
        bad.start[1].rows[3] = hi;
        assert!(!taken(&bad), "{lo} {hi}");
    }
}

/// Every part of the fit and its sums tells two models apart; the scratch
/// and the unsaid notice do not.
#[test]
fn models_are_equal_where_their_state_is() {
    let m = sliding();
    assert!(m == m.clone());
    let changes: [Damage; 15] = [
        |m| m.cfg.min_weight += 1.0,
        |m| m.psi[0][0] += 1.0,
        |m| m.gram[0][0] += 1.0,
        |m| m.score[0][0] += 1.0,
        |m| m.exact[0] += 1.0,
        |m| m.start[0].learned += 1,
        |m| m.exact_w[0] += 1.0,
        |m| m.exact_w2[0] += 1.0,
        |m| m.w2[0] += 1.0,
        |m| m.w_sum += 1.0,
        |m| m.w_target[0] += 1.0,
        |m| m.set_min_weight_kish(!m.min_weight_kish()),
        |m| m.own_size = vec![2.0],
        |m| m.solve_failures += 1,
        |m| m.kinds[0][0] += 1,
    ];
    for (i, change) in changes.iter().enumerate() {
        let mut other = m.clone();
        change(&mut other);
        assert!(other != m && m != other, "change {i}");
    }
    let mut same = m.clone();
    same.room_notice = Some(7);
    same.work.w.clear();
    assert!(same == m);
}

/// The keys a value is saved under, in msgpack as the state is.
fn keys<T: serde::Serialize>(v: &T) -> Vec<String> {
    let bytes = rmp_serde::to_vec_named(v).unwrap();
    let map = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let mut out: Vec<String> = map
        .as_map()
        .unwrap()
        .iter()
        .map(|(k, _)| k.as_str().unwrap().to_owned())
        .collect();
    out.sort();
    out
}

/// A field at its empty value is not written, and one away from it is, by
/// name, so that it loads as it was.
#[test]
fn a_start_writes_the_fields_it_moved() {
    assert_eq!(keys(&Start::new()), Vec::<String>::new());
    let all = Start {
        rows: vec![1.0],
        decay: 0.5,
        learned: 1,
        tried: 1,
        kept: 0.5,
        kept_mid: 0.5,
        frozen: 1,
        frozen_gram: vec![1.0],
        frozen_score: vec![1.0],
        frozen_exact: 1.0,
        frozen_w: 1.0,
        dropped: 1,
        done: true,
        passes: 1,
        at_room: true,
        wait: Wait::NotConverged,
        held_kinds: 1,
        retry_from: 1,
    };
    let mut want = [
        "rows",
        "decay",
        "learned",
        "tried",
        "kept",
        "kept_mid",
        "frozen",
        "frozen_gram",
        "frozen_score",
        "frozen_exact",
        "frozen_w",
        "dropped",
        "done",
        "passes",
        "at_room",
        "wait",
        "held_kinds",
        "retry_from",
    ];
    want.sort_unstable();
    assert_eq!(keys(&all), want);
    let bytes = rmp_serde::to_vec_named(&all).unwrap();
    assert_eq!(rmp_serde::from_slice::<Start>(&bytes).unwrap(), all);
    // A count of rows whose step found no factor is written once there is one.
    let mut m = waiting(2);
    assert!(!keys(&m).contains(&"solve_failures".to_owned()));
    m.solve_failures = 3;
    assert!(keys(&m).contains(&"solve_failures".to_owned()));
}
