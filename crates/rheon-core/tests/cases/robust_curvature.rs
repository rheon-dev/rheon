//! `huber` and `quantile` under the default ridge's own scales (schema 78,
//! PLAN 1088 and 1089): a part of `mod.rs`, kept apart to hold that file under
//! the repository's size cap for a source file.

use super::*;

/// The first feature is a uniform about 0 or about 2, and one this far from
/// both is a wild value, a row in sixty: few enough that the Gram starts
/// without one.
const WILD: f64 = 1.97;

/// A model fed a wild value of its first feature now and then, which the
/// target has no part of: the row enters a `quantile` fit's Gram at its own
/// curvature, at a step or at the refit's rebuild, and `huber`'s at its weight.
struct WildRows(Robust);

impl Run for WildRows {
    fn step(&mut self, r: &Row) -> Out {
        let mut x = r.x.clone();
        if (x[0] - 1.0).abs() > WILD {
            x[0] *= 1e4;
        }
        out_of(self.0.step(&x, &r.y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

/// A model whose targets lie on one line of the features on nine rows of ten,
/// so that the fit is that line, those rows' residuals are the solve's own
/// error, and the state holds its size.
struct LineRows(Robust);

impl Run for LineRows {
    fn step(&mut self, r: &Row) -> Out {
        let on_the_line = (r.x[0] * 37.0).fract().abs() > 0.1;
        // Uniform about 0, off the other feature's low bits.
        let off = 4.0 * (r.x[1] * 53.0).fract().abs() - 2.0;
        let line = 1.0 + 2.0 * r.x[0] - r.x[1];
        let y: Vec<_> = (r.y.iter())
            .map(|y| y.map(|_| if on_the_line { line } else { line + off }))
            .collect();
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn restore_line(s: &State) -> Result<Box<dyn Run>, String> {
    Robust::restore(s)
        .map(|m| Box::new(LineRows(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

fn line(cfg: RobustCfg) -> Box<dyn Run> {
    let mut model = Robust::new(cfg).unwrap();
    model.set_ridge_by_curvature(true).unwrap();
    Box::new(LineRows(model))
}

fn refitted(cfg: RobustCfg) -> RobustCfg {
    RobustCfg {
        refit_rows: 130,
        ..cfg
    }
}

fn restore_wild(s: &State) -> Result<Box<dyn Run>, String> {
    Robust::restore(s)
        .map(|m| Box::new(WildRows(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

/// The form a spec writes: the MAD's band, `min_weight` the output's alone.
fn spec_cfg(loss: RobustLoss) -> RobustCfg {
    RobustCfg {
        huber_scale: rheon_core::HuberScale::Mad,
        min_weight_holds_learning: false,
        mad_anchor: true,
        standardize: false,
        decay: Decay::Halflife(200.0),
        ..robust_cfg(loss)
    }
}

fn quantile_cfg(tau: f64) -> RobustCfg {
    spec_cfg(RobustLoss::Quantile { tau })
}

fn wild(cfg: RobustCfg) -> Box<dyn Run> {
    let mut model = Robust::new(cfg).unwrap();
    model.set_ridge_by_curvature(true).unwrap();
    Box::new(WildRows(model))
}

pub(super) fn cases() -> Vec<Case> {
    let case = |name, build, targets, before| Case {
        name,
        variant: "Robust",
        build,
        restore: restore_wild,
        n_features: K,
        targets: Targets::Noisy(targets),
        before,
    };
    vec![
        // Scales and entries on the stream.
        case("quantile_curvature", || wild(quantile_cfg(0.9)), 2, 100),
        // Through the origin, saved between two solves.
        case(
            "quantile_curvature_origin",
            || {
                wild(RobustCfg {
                    fit_intercept: false,
                    solve_every: 1e9,
                    max_rows_between_solves: 7,
                    ..quantile_cfg(0.25)
                })
            },
            2,
            109,
        ),
        // The refit in the continuation, a wild row among those it holds, and
        // behind it.
        case(
            "quantile_curvature_refit",
            || {
                wild(RobustCfg {
                    refit_rows: 130,
                    ..quantile_cfg(0.9)
                })
            },
            2,
            155,
        ),
        case(
            "quantile_curvature_refit_done",
            || {
                wild(RobustCfg {
                    refit_rows: 130,
                    ..quantile_cfg(0.9)
                })
            },
            2,
            175,
        ),
        // `huber`'s refit in the continuation, over two feature sets.
        case(
            "huber_curvature_sets",
            || {
                wild(RobustCfg {
                    refit_rows: 90,
                    feature_sets: vec![("both".into(), vec![0, 1]), ("one".into(), vec![1])],
                    ..spec_cfg(RobustLoss::Huber { delta: 1.5 })
                })
            },
            2,
            105,
        ),
        // A norm that gives a row no weight, which its scales have none of.
        case(
            "huber_curvature_tukey",
            || {
                let delta = HuberNorm::Tukey.default_delta();
                wild(RobustCfg {
                    norm: HuberNorm::Tukey,
                    emit_scale: true,
                    refit_rows: 30,
                    ..spec_cfg(RobustLoss::Huber { delta })
                })
            },
            2,
            120,
        ),
        // A target on a line: a level on it, and a scale of none. Each long
        // past the refit: `huber`'s passes near the line by a part each.
        Case {
            restore: restore_line,
            ..case(
                "quantile_curvature_line",
                || line(refitted(quantile_cfg(0.6))),
                2,
                1_500,
            )
        },
        Case {
            restore: restore_line,
            ..case(
                "huber_curvature_line",
                || line(refitted(spec_cfg(RobustLoss::Huber { delta: 1.5 }))),
                2,
                1_500,
            )
        },
    ]
}
