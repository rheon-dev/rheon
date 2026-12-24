//! `holt` states that a release before schema 76 saved, loaded and not yet
//! stepped: the weight the trend's gain reads was a count by rows, and is
//! held below 0 until the target's next learned row puts it on the clock
//! (under a fixed form, a share it is read by). A
//! model of this build never holds one of its own, so each is made as a load
//! makes it, from a state said to be schema 75's, and saved before a row.

use super::*;

const H: f64 = 20.0;

fn loaded_from_75(cfg: HoltCfg) -> Holt {
    let mut state = run(cfg).state();
    state.schema_version = 75;
    Holt::restore(&state).unwrap()
}

/// 30 rows of two targets, the last row's clock 58 and both learned there or
/// at 55.
fn run(cfg: HoltCfg) -> Holt {
    let mut m = Holt::new(HoltCfg {
        n_targets: 2,
        level_half_life: H,
        trend_half_life: 4.0 * H,
        ..cfg
    })
    .unwrap();
    for i in 0..30u32 {
        let up = 0.25 * f64::from(i);
        // Alternate steps of 1 and 3, and a second target with gaps.
        let d = if i == 0 {
            0.0
        } else {
            f64::from(1 + 2 * (i % 2))
        };
        let y = [
            Some(up + f64::from(i * 7 % 5)),
            (i % 4 != 1).then_some(3.0 - up),
        ];
        m.step(&[], &y, d, 1.0 + f64::from(i % 3));
    }
    m
}

/// The warm start's, in `w_trend`.
fn warm_loaded() -> Holt {
    loaded_from_75(HoltCfg {
        min_weight: 3.0,
        ..Default::default()
    })
}

/// A known start's, the second of each `gain_w` pair: minus the share of the
/// slope that is the rows' own, their count over the one held. This build
/// keeps no count of theirs, so it is put back, a half and two thirds of it.
fn known_loaded() -> Holt {
    edited(
        HoltCfg {
            start: HoltStart::Known,
            initial_level: vec![0.5, 3.0],
            initial_trend: vec![0.1, -0.1],
            damping_half_life: 2.0 * H,
            ..Default::default()
        },
        |holt| {
            let held: Vec<f64> = items(entry(holt, "gain_w"))
                .iter_mut()
                .map(|pair| items(pair)[1].as_f64().unwrap())
                .collect();
            let rows = items(entry(holt, "w_trend"));
            for ((rows, held), share) in rows.iter_mut().zip(held).zip([0.5, 2.0 / 3.0]) {
                *rows = rmpv::Value::F64(share * held);
            }
        },
    )
}

/// A heuristic start's, fitted a few half-lives ago: the share of a settled
/// clock it has seen since, below 0. Schema 75 began the level's weight at one
/// row of weight 1 a clock unit, `λ^T/(1 − λ)`, and what is left of that dates
/// the start; this build keeps none, so it is put back.
fn heuristic_loaded() -> Holt {
    edited(
        HoltCfg {
            start: HoltStart::Heuristic,
            ..Default::default()
        },
        |holt| {
            let weights = items(entry(holt, "gain_w"));
            for (pair, last) in weights.iter_mut().zip([58.0, 55.0]) {
                let level = &mut items(pair)[0];
                let began = 0.5f64.powf((1.0 + last) / H) / (1.0 - 0.5f64.powf(1.0 / H));
                *level = rmpv::Value::F64(level.as_f64().unwrap() + began);
            }
        },
    )
}

/// [`loaded_from_75`], the model's fields edited in the state's bytes first.
fn edited(cfg: HoltCfg, edit: impl FnOnce(&mut rmpv::Value)) -> Holt {
    let mut state = run(cfg).state();
    state.schema_version = 75;
    let bytes = rmp_serde::to_vec_named(&state).unwrap();
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    edit(entry(entry(&mut v, "model"), "Holt"));
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &v).unwrap();
    Holt::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap()
}

pub(super) fn warm() -> Case {
    case!(
        "holt_slopes_by_rows",
        "Holt",
        Holt,
        warm_loaded(),
        0,
        Targets::Linear(2),
        0
    )
}

pub(super) fn known() -> Case {
    case!(
        "holt_known_slopes_by_rows",
        "Holt",
        Holt,
        known_loaded(),
        0,
        Targets::Linear(2),
        0
    )
}

pub(super) fn heuristic() -> Case {
    case!(
        "holt_heuristic_slopes_by_rows",
        "Holt",
        Holt,
        heuristic_loaded(),
        0,
        Targets::Linear(2),
        0
    )
}

fn entry<'a>(v: &'a mut rmpv::Value, key: &str) -> &'a mut rmpv::Value {
    let rmpv::Value::Map(pairs) = v else {
        panic!("{key}: not in a map");
    };
    &mut pairs
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some(key))
        .unwrap()
        .1
}

fn items(v: &mut rmpv::Value) -> &mut Vec<rmpv::Value> {
    let rmpv::Value::Array(items) = v else {
        panic!("not an array");
    };
    items
}
