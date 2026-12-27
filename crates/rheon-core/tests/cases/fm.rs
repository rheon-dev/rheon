//! Core state fixture cases for the factorization machine (`fm`, PLAN
//! 813, 902): the plain machine, the field-aware one at a constant rate and
//! without an intercept (no centre written), the logistic loss (no target
//! spread written), and the default floor on Kish's size; every case on the
//! cases' uneven weights, so each target's own size is written. The
//! coefficients are in one of two units: a feature's own, once its scale is
//! known, and its standard deviations until then. `fm`, `fm_ffm` and
//! `fm_logistic` are saved with every scale known; `fm_kish`, at the shared
//! `decay()`, with none, its targets' `σ_0` set and the scales known a few
//! rows into the continuation; `fm_start`, a few rows
//! in, with neither; `fm_run`, inside a run of rows a feature's bound holds
//! back, with the bar the next has to pass. The regression cases' targets carry an
//! interaction, `1.5·x0·x1`, the structure a factorization machine is for.
//! Kept apart from `cases/mod.rs` to hold that file under the repository's
//! source-size cap.

use super::*;

/// A model fed each target plus `1.5·x0·x1`.
struct Pairs<M>(M);

impl<M: OnlineModel> Run for Pairs<M> {
    fn step(&mut self, r: &Row) -> Out {
        let pair = 1.5 * r.x[0] * r.x[1];
        let y: Vec<Option<f64>> = r.y.iter().map(|v| v.map(|v| v + pair)).collect();
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn restore_pairs<M: OnlineModel + 'static>(s: &State) -> Result<Box<dyn Run>, String> {
    M::restore(s)
        .map(|m| Box::new(Pairs(m)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

/// [`Pairs`], the first feature and the last target [`FAR`] off from the second
/// row before the save to the fourth after: a run each one's bound holds back,
/// saved part way.
struct Wild {
    of: Pairs<Fm>,
    row: usize,
}

/// How far `fm_run`'s run is, some 700 of the feature's standard deviations:
/// past its bound, and no further than the pairs' sum can be read alike on two
/// platforms. That sum is half a difference of squares, each growing as the
/// square of this where the score grows as it, so at 1e4 one ulp of the
/// latents moved the score by `2e-12` of itself, past the bound another
/// platform's fixture is held to; here it moves it by under `1e-13`.
const FAR: f64 = 1e3;

/// The rows before `fm_run`'s save.
const RUN: usize = 80;

impl Run for Wild {
    fn step(&mut self, r: &Row) -> Out {
        let mut r = r.clone();
        if (RUN - 2..RUN + 4).contains(&self.row) {
            r.x[0] += FAR;
            if let Some(y) = r.y.last_mut() {
                *y = y.map(|y| y + FAR);
            }
        }
        self.row += 1;
        self.of.step(&r)
    }

    fn state(&self) -> State {
        self.of.state()
    }
}

fn fm_cfg() -> FmCfg {
    FmCfg {
        n_features: K,
        n_targets: 2,
        // Long enough for uneven weights to make the scales known.
        decay: Decay::Halflife(60.0),
        n_factors: 3,
        l2: 0.01,
        l2_latent: 0.01,
        init_scale: 0.1,
        seed: 3,
        min_weight: 3.0,
        ..FmCfg::default()
    }
}

fn pairs(name: &'static str, build: fn() -> Box<dyn Run>, before: usize) -> Case {
    Case {
        name,
        variant: "Fm",
        build,
        restore: restore_pairs::<Fm>,
        n_features: K,
        targets: Targets::Linear(2),
        before,
    }
}

/// At the shared, shorter memory, where the scales are known later than
/// `σ_0` is.
fn kish() -> Fm {
    let mut m = Fm::new(FmCfg {
        decay: decay(),
        ..fm_cfg()
    })
    .unwrap();
    m.set_min_weight_kish(true);
    m
}

fn ffm_cfg() -> FmCfg {
    FmCfg {
        fields: Some(vec![0, 1]),
        fit_intercept: false,
        schedule: LearningRate::Constant,
        learning_rate: 0.1,
        ..fm_cfg()
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        pairs("fm", || Box::new(Pairs(Fm::new(fm_cfg()).unwrap())), 80),
        pairs(
            "fm_start",
            || Box::new(Pairs(Fm::new(fm_cfg()).unwrap())),
            6,
        ),
        pairs(
            "fm_ffm",
            || Box::new(Pairs(Fm::new(ffm_cfg()).unwrap())),
            80,
        ),
        pairs("fm_kish", || Box::new(Pairs(kish())), 30),
        Case {
            restore: |s| {
                Fm::restore(s)
                    .map(|m| {
                        let of = Pairs(m);
                        Box::new(Wild { of, row: RUN }) as Box<dyn Run>
                    })
                    .map_err(|e| e.to_string())
            },
            ..pairs(
                "fm_run",
                || {
                    let of = Pairs(Fm::new(fm_cfg()).unwrap());
                    Box::new(Wild { of, row: 0 })
                },
                RUN,
            )
        },
        case!(
            "fm_logistic",
            "Fm",
            Fm,
            Fm::new(FmCfg {
                n_targets: 1,
                loss: FmLoss::Logistic,
                schedule: LearningRate::InvScaling { power: 0.75 },
                ..fm_cfg()
            })
            .unwrap(),
            K,
            Targets::Binary,
            80
        ),
    ]
}
