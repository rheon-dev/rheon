//! Core state fixture cases for the factorization machine (`fm`, PLAN
//! 813): the plain machine, the field-aware one under AdaGrad (its sums
//! written), the logistic loss under inverse scaling, and the default
//! floor on Kish's size; every case on the cases' uneven weights, so each
//! target's own size is written. The regression cases' targets carry an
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

fn fm_cfg() -> FmCfg {
    FmCfg {
        n_features: K,
        n_targets: 2,
        decay: decay(),
        n_factors: 3,
        learning_rate: 0.05,
        l2: 0.01,
        l2_latent: 0.01,
        init_std: 0.2,
        seed: 3,
        min_weight: 3.0,
        ..FmCfg::default()
    }
}

fn pairs(name: &'static str, cfg: FmCfg, kish: bool) -> Case {
    Case {
        name,
        variant: "Fm",
        build: match (cfg.fields.is_some(), kish) {
            (false, false) => || Box::new(Pairs(Fm::new(fm_cfg()).unwrap())),
            (true, _) => || Box::new(Pairs(Fm::new(ffm_cfg()).unwrap())),
            (false, true) => || {
                let mut m = Fm::new(fm_cfg()).unwrap();
                m.set_min_weight_kish(true);
                Box::new(Pairs(m))
            },
        },
        restore: restore_pairs::<Fm>,
        n_features: K,
        targets: Targets::Linear(2),
        before: 40,
    }
}

fn ffm_cfg() -> FmCfg {
    FmCfg {
        fields: Some(vec![0, 1]),
        schedule: LearningRate::AdaGrad,
        learning_rate: 0.1,
        ..fm_cfg()
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        pairs("fm", fm_cfg(), false),
        pairs("fm_ffm_adagrad", ffm_cfg(), false),
        pairs("fm_kish", fm_cfg(), true),
        case!(
            "fm_logistic",
            "Fm",
            Fm,
            Fm::new(FmCfg {
                n_targets: 1,
                loss: FmLoss::Logistic,
                schedule: LearningRate::InvScaling { power: 0.5 },
                ..fm_cfg()
            })
            .unwrap(),
            K,
            Targets::Binary,
            40
        ),
    ]
}
