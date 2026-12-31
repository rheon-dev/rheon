//! `quantile`'s served level (PLAN 889): a part of `mod.rs`, kept apart to hold
//! that file under the repository's size cap for a source file.

use super::*;

/// The state 2.2.0 wrote of `quantile_refit_done`, whose residuals it did not
/// keep.
mod older {
    include!("../state_fixtures/v75/quantile_refit_done.rs");
}

/// A `quantile` whose rows wait and are learned together: those of a block are
/// predicted at one place, and learned a unit on. A row whose second feature
/// falls in a quarter of its range opens the next, so where the next row is can
/// be told from the state and the row.
struct Waiting<const NS: bool> {
    model: Robust,
    at: i32,
}

/// A place on the clock, whole nanoseconds or as a numeric column has it.
fn place<const NS: bool>(at: i32) -> Stamp {
    if NS {
        Stamp::Ns(at.into())
    } else {
        Stamp::Raw(at.into(), 0.0)
    }
}

impl<const NS: bool> Run for Waiting<NS> {
    fn step(&mut self, r: &Row) -> Out {
        self.at += i32::from((8.0 * r.x[1]).floor().rem_euclid(4.0) == 0.0);
        self.model
            .hold_places(place::<NS>(self.at), place::<NS>(self.at + 1));
        out_of(self.model.step(&r.x, &r.y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.model.state()
    }
}

/// The run goes on in the block the state has open, whose first row was learned
/// a unit after the place of all of it.
fn restore_waiting<const NS: bool>(s: &State) -> Result<Box<dyn Run>, String> {
    let model = Robust::restore(s).map_err(|e| e.to_string())?;
    // Read out of the bytes: a model does not say where it is.
    let mut v = rmp_serde::to_vec_named(s)
        .map_err(|e| e.to_string())
        .and_then(|b| rmpv::decode::read_value(&mut &b[..]).map_err(|e| e.to_string()))?;
    for key in ["model", "Robust", "level", "", "blocks", "until"] {
        v = match v {
            rmpv::Value::Map(m) => m
                .into_iter()
                .find(|(k, _)| k.as_str() == Some(key))
                .map(|e| e.1),
            rmpv::Value::Array(a) => a.into_iter().next(),
            _ => None,
        }
        .ok_or_else(|| format!("no {key}"))?;
    }
    let mut until = Vec::new();
    rmpv::encode::write_value(&mut until, &v).map_err(|e| e.to_string())?;
    let at = match rmp_serde::from_slice(&until).map_err(|e| e.to_string())? {
        Stamp::Ns(ns) => ns as i32 - 1,
        Stamp::Raw(v, _) => v as i32 - 1,
        other => return Err(format!("no place of these runs: {other:?}")),
    };
    Ok(Box::new(Waiting::<NS> { model, at }))
}

/// The rows wait for each other, and the level is read from the residuals from
/// the first row on.
fn waiting<const NS: bool>(tau: f64) -> Box<dyn Run> {
    let model = Robust::new(RobustCfg {
        huber_scale: rheon_core::HuberScale::Mad,
        min_weight_holds_learning: false,
        mad_anchor: true,
        decay: Decay::Halflife(200.0),
        ..robust_cfg(RobustLoss::Quantile { tau })
    });
    Box::new(Waiting::<NS> {
        model: model.unwrap(),
        at: 0,
    })
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Learned late, a block open and a bet begun at a design effect over 1,
        // after a jump whose bets let rows go.
        Case {
            name: "quantile_waiting",
            variant: "Robust",
            build: || waiting::<true>(0.9),
            restore: restore_waiting::<true>,
            n_features: K,
            targets: Targets::Stepped(2, 150),
            before: 230,
        },
        // Values past the ends of the store's buckets, on both sides.
        Case {
            name: "quantile_spread",
            variant: "Robust",
            build: || waiting::<false>(0.75),
            restore: restore_waiting::<false>,
            n_features: K,
            targets: Targets::Spread(2),
            before: 120,
        },
        // Without scales, and saved between two solves.
        case!(
            "quantile_raw",
            "Robust",
            Robust,
            Robust::new(RobustCfg {
                huber_scale: rheon_core::HuberScale::Mad,
                min_weight_holds_learning: false,
                mad_anchor: true,
                standardize: false,
                refit_rows: 20,
                solve_every: 1e9,
                max_rows_between_solves: 7,
                ..robust_cfg(RobustLoss::Quantile { tau: 0.75 })
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            40
        ),
        // A state from before the level, gone on with: the weight of the rows
        // its store never had, and the level they are at.
        case!(
            "quantile_older",
            "Robust",
            Robust,
            {
                let kept = rheon_testkit::decode_state(&older::FIXTURE.bytes()).unwrap();
                Robust::restore(&kept).unwrap()
            },
            K,
            Targets::Linear(2),
            12
        ),
    ]
}
