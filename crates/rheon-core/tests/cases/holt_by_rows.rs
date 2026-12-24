//! `holt` states that a release before schema 76 saved, loaded and not yet
//! stepped: the weight the trend's gain reads was a count by rows, and is
//! held below 0 until the target's next learned row puts it on the clock. A
//! model of this build never holds one of its own, so each is made as a load
//! makes it, from a state said to be schema 75's, and saved before a row.

use rheon_core::*;

const H: f64 = 20.0;

fn loaded_from_75(cfg: HoltCfg) -> Holt {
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
    let mut state = m.state();
    state.schema_version = 75;
    Holt::restore(&state).unwrap()
}

/// The warm start's, in `w_trend`.
pub fn warm() -> Holt {
    loaded_from_75(HoltCfg {
        min_weight: 3.0,
        ..Default::default()
    })
}

/// A known start's, the second of each `gain_w` pair.
pub fn known() -> Holt {
    loaded_from_75(HoltCfg {
        start: HoltStart::Known,
        initial_level: vec![0.5, 3.0],
        initial_trend: vec![0.1, -0.1],
        damping_half_life: 2.0 * H,
        ..Default::default()
    })
}
