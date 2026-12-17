//! Windows without decay (PLAN 778, schema 75): a part of `mod.rs`, kept
//! apart to hold that file under the repository's size cap for a source
//! file.

use super::*;

/// A model fed each row's weight times 0.7: the cases' weights (2.5, 1,
/// 0.5) have squares whose sums are exact in binary, so a Kish sum's low
/// part would stay 0; at 0.7 of them the adds round, and the state holds
/// the low parts a window without decay keeps.
struct Scaled<M>(M);

/// The factor [`Scaled`] puts on each weight.
const SCALE: f64 = 0.7;

impl<M: OnlineModel> Run for Scaled<M> {
    fn step(&mut self, r: &Row) -> Out {
        out_of(self.0.step(&r.x, &r.y, r.d, SCALE * r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn restore_scaled<M: OnlineModel + 'static>(s: &State) -> Result<Box<dyn Run>, String> {
    let mut m = M::restore(s).map_err(|e| e.to_string())?;
    m.set_min_weight_kish(true);
    Ok(Box::new(Scaled(m)))
}

/// `m` under the default floor on Kish's size, as a bank sets it on a
/// model whose spec gives no `min_weight`.
fn kish_on<M: OnlineModel>(mut m: M) -> M {
    m.set_min_weight_kish(true);
    m
}

macro_rules! flat {
    ($name:literal, $variant:literal, $ty:ty, $build:expr, $k:expr, $targets:expr) => {
        Case {
            name: $name,
            variant: $variant,
            build: || Box::new(Scaled::<$ty>(kish_on($build))),
            restore: restore_scaled::<$ty>,
            n_features: $k,
            targets: $targets,
            before: 40,
        }
    };
}

fn flat() -> Decay {
    Decay::Halflife(f64::INFINITY)
}

/// Each model whose window subtracts a snapshot of its Kish sums, without
/// decay, so each sum is kept with what its adds left out and every
/// snapshot holds that low part: the regressions' Grams and target moments
/// (`lasso`, `ewridge` under `pairwise`), `ew_cov`'s accumulator,
/// `ew_class`'s classes in both shapes, `marginal`'s per-target sums.
pub(super) fn cases() -> Vec<Case> {
    vec![
        flat!(
            "lasso_window_flat",
            "Lasso",
            Lasso,
            Lasso::new(LassoCfg {
                decay: flat(),
                window: WINDOW.0,
                window_every: WINDOW.1,
                max_rows_between_snapshots: WINDOW.2,
                ..lasso_cfg()
            })
            .unwrap(),
            K,
            Targets::Linear(1)
        ),
        flat!(
            "ewridge_window_flat",
            "EwRidge",
            EwRidge,
            EwRidge::new(EwRidgeCfg {
                decay: flat(),
                window: WINDOW.0,
                window_every: WINDOW.1,
                max_rows_between_snapshots: WINDOW.2,
                ..ewridge_cfg()
            })
            .unwrap(),
            K,
            Targets::Linear(2)
        ),
        flat!(
            "ew_cov_window_flat",
            "EwCovModel",
            EwCovModel,
            EwCovModel::new(EwCovCfg {
                decay: flat(),
                bias: false,
                stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Corr],
                mahal_quantiles: Vec::new(),
                pca: 0,
                pca_every: 0.0,
                max_rows_between_pca: u32::MAX,
                lags: Vec::new(),
                window: WINDOW.0,
                window_every: WINDOW.1,
                max_rows_between_snapshots: WINDOW.2,
                ..ew_cov_cfg()
            })
            .unwrap(),
            3,
            Targets::None
        ),
        flat!(
            "ew_class_window_flat",
            "EwClass",
            EwClass,
            EwClass::new(EwClassCfg {
                decay: flat(),
                window: WINDOW.0,
                window_every: WINDOW.1,
                max_rows_between_snapshots: WINDOW.2,
                ..ew_class_cfg()
            })
            .unwrap(),
            K,
            Targets::Class(3)
        ),
        flat!(
            "ew_class_window_flat_diag",
            "EwClass",
            EwClass,
            EwClass::new(EwClassCfg {
                decay: flat(),
                covariance: Covariance::Diagonal,
                window: WINDOW.0,
                window_every: WINDOW.1,
                max_rows_between_snapshots: WINDOW.2,
                ..ew_class_cfg()
            })
            .unwrap(),
            K,
            Targets::Class(3)
        ),
        flat!(
            "marginal_window_flat",
            "Marginal",
            Marginal,
            Marginal::new(MarginalCfg {
                decay: flat(),
                window: WINDOW.0,
                window_every: WINDOW.1,
                max_rows_between_snapshots: WINDOW.2,
                ..marginal_cfg()
            })
            .unwrap(),
            K,
            Targets::Linear(2)
        ),
    ]
}
