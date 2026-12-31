//! The forms a window's two stacks of sums take in a state
//! (`rheon_core::Stacks`), one case each: a part of `mod.rs`, kept apart to
//! hold that file under the repository's size cap for a source file.
//!
//! The windowed cases beside `mod.rs`'s models run a coarse cadence, whose
//! state holds an open block and the closed ones pooled. Here every row is a
//! block of its own: with both stacks holding some, before any row has left
//! (no older stack), and with the older stack just drained, so that the next
//! row turns the window over. Under both cadences some rows come late, into
//! blocks the window already holds.

use super::*;

/// A model some of whose rows come late: a row of weight 0.5 is learned
/// [`BEHIND`] clock units behind the newest one, and the clock stays where
/// it is, as a stream learns a row whose label was long in coming.
struct Late<M> {
    model: M,
    clock: f64,
}

/// How far behind the newest row a late one is.
const BEHIND: f64 = 4.0;

impl<M: OnlineModel> Run for Late<M> {
    fn step(&mut self, r: &Row) -> Out {
        let late = r.w == 0.5;
        let (d, at) = if late {
            (0.0, self.clock - BEHIND)
        } else {
            (r.d, self.clock + r.d)
        };
        self.clock += d;
        self.model.stamp_next(Stamp::from(at));
        out_of(self.model.step(&r.x, &r.y, d, r.w))
    }

    fn state(&self) -> State {
        self.model.state()
    }
}

/// The clock of the state's window, where the model keeps it.
fn window_clock(s: &State) -> Option<f64> {
    fn under(v: &rmpv::Value, key: &str) -> Option<rmpv::Value> {
        v.as_map()?
            .iter()
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v.clone())
    }
    let bytes = rmp_serde::to_vec_named(s).ok()?;
    let v = rmpv::decode::read_value(&mut bytes.as_slice()).ok()?;
    let model = under(&v, "model")?.as_map()?.first()?.1.clone();
    under(&under(&model, "win")?, "clock")?.as_f64()
}

fn restore_late<M: OnlineModel + 'static>(s: &State) -> Result<Box<dyn Run>, String> {
    let model = M::restore(s).map_err(|e| e.to_string())?;
    let clock = window_clock(s).ok_or("the state's window keeps no clock")?;
    Ok(Box::new(Late { model, clock }))
}

macro_rules! stacks {
    ($name:literal, $variant:literal, $ty:ty, $build:expr, $k:expr, $targets:expr, $before:expr) => {
        Case {
            name: $name,
            variant: $variant,
            build: || {
                Box::new(Late::<$ty> {
                    model: $build,
                    clock: 0.0,
                })
            },
            restore: restore_late::<$ty>,
            n_features: $k,
            targets: $targets,
            before: $before,
        }
    };
}

/// `ew_cov` over twelve clock units, a block every `every` of them, or one a
/// row.
fn ew_cov(every: Option<f64>) -> EwCovModel {
    EwCovModel::new(EwCovCfg {
        stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Cov],
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: WINDOW.0,
        window_every: every,
        max_rows_between_snapshots: None,
        ..ew_cov_cfg()
    })
    .unwrap()
}

/// `marginal` over the same, `lags` of it or none.
fn marginal(every: Option<f64>, lags: Vec<usize>) -> Marginal {
    Marginal::new(MarginalCfg {
        cross_lags: lags.last().map(|&l| vec![l]),
        lags,
        window: WINDOW.0,
        window_every: every,
        max_rows_between_snapshots: None,
        ..marginal_cfg()
    })
    .unwrap()
}

/// `ew_class` over the same, whole classes or their variances alone.
fn ew_class(every: Option<f64>, covariance: Covariance) -> EwClass {
    EwClass::new(EwClassCfg {
        covariance,
        window: WINDOW.0,
        window_every: every,
        max_rows_between_snapshots: None,
        ..ew_class_cfg()
    })
    .unwrap()
}

/// `ewridge` over the same, its targets' Grams parted where a row lacks one.
fn ewridge(every: Option<f64>) -> EwRidge {
    EwRidge::new(EwRidgeCfg {
        target_gaps: TargetGaps::OwnRows,
        window: WINDOW.0,
        window_every: every,
        max_rows_between_snapshots: None,
        ..ewridge_cfg()
    })
    .unwrap()
}

/// `ewridge` a block a row, one Gram for every target whatever is absent,
/// beside a parent's prior, whose size reads each target's mean weight.
fn ewridge_prior() -> EwRidge {
    let mut m = EwRidge::new(EwRidgeCfg {
        feature_sets: Vec::new(),
        target_gaps: TargetGaps::Pairwise,
        window: WINDOW.0,
        window_every: None,
        max_rows_between_snapshots: None,
        prior_weight: Some(3.0),
        prior_include_intercept: true,
        ..ewridge_cfg()
    })
    .unwrap();
    m.set_dynamic_prior(Some(vec![vec![0.2, 1.2, -0.6], vec![-0.4, 2.4, -1.1]]))
        .unwrap();
    m
}

/// `lasso` over the same.
fn lasso(every: Option<f64>) -> Lasso {
    Lasso::new(LassoCfg {
        n_targets: 2,
        target_gaps: TargetGaps::OwnRows,
        window: WINDOW.0,
        window_every: every,
        max_rows_between_snapshots: None,
        ..lasso_cfg()
    })
    .unwrap()
}

/// The rows before each save, a late one among the last: at a block a row and
/// at a coarse cadence, with both stacks holding some; before any row has
/// left; and with the older stack drained and the next row due to turn the
/// window over.
const ROWS: usize = 34;
const COARSE: usize = 53;
const FILLING: usize = 8;
const DUE: usize = 49;

pub(super) fn cases() -> Vec<Case> {
    vec![
        stacks!(
            "ew_cov_window_late",
            "EwCovModel",
            EwCovModel,
            ew_cov(WINDOW.1),
            3,
            Targets::None,
            COARSE
        ),
        stacks!(
            "ew_cov_window_rows",
            "EwCovModel",
            EwCovModel,
            ew_cov(None),
            3,
            Targets::None,
            ROWS
        ),
        stacks!(
            "ew_cov_window_rows_filling",
            "EwCovModel",
            EwCovModel,
            ew_cov(None),
            3,
            Targets::None,
            FILLING
        ),
        stacks!(
            "ew_cov_window_rows_due",
            "EwCovModel",
            EwCovModel,
            ew_cov(None),
            3,
            Targets::None,
            DUE
        ),
        stacks!(
            "marginal_window_late",
            "Marginal",
            Marginal,
            marginal(WINDOW.1, vec![]),
            K,
            Targets::JoiningFrom(2, 30),
            COARSE
        ),
        stacks!(
            "marginal_window_rows",
            "Marginal",
            Marginal,
            marginal(None, vec![]),
            K,
            Targets::JoiningFrom(2, 30),
            ROWS
        ),
        stacks!(
            "marginal_window_rows_filling",
            "Marginal",
            Marginal,
            marginal(None, vec![]),
            K,
            Targets::JoiningFrom(2, 30),
            FILLING
        ),
        stacks!(
            "marginal_window_rows_due",
            "Marginal",
            Marginal,
            marginal(None, vec![]),
            K,
            Targets::JoiningFrom(2, 30),
            DUE
        ),
        // A block a row beside lag moments, whose rows come in order.
        case!(
            "marginal_window_rows_lags",
            "Marginal",
            Marginal,
            marginal(None, vec![1, 2]),
            K,
            Targets::JoiningFrom(2, 30),
            ROWS
        ),
        stacks!(
            "ew_class_window_late",
            "EwClass",
            EwClass,
            ew_class(WINDOW.1, Covariance::Full),
            K,
            Targets::Class(3),
            COARSE
        ),
        stacks!(
            "ew_class_window_rows",
            "EwClass",
            EwClass,
            ew_class(None, Covariance::Full),
            K,
            Targets::Class(3),
            ROWS
        ),
        stacks!(
            "ew_class_window_rows_filling",
            "EwClass",
            EwClass,
            ew_class(None, Covariance::Full),
            K,
            Targets::Class(3),
            FILLING
        ),
        stacks!(
            "ew_class_window_rows_due",
            "EwClass",
            EwClass,
            ew_class(None, Covariance::Full),
            K,
            Targets::Class(3),
            DUE
        ),
        stacks!(
            "ew_class_window_rows_diag",
            "EwClass",
            EwClass,
            ew_class(None, Covariance::Diagonal),
            K,
            Targets::Class(3),
            ROWS
        ),
        // The second target joins at row 30: the older blocks hold one Gram and
        // the newer ones a Gram a target.
        stacks!(
            "ewridge_window_late",
            "EwRidge",
            EwRidge,
            ewridge(WINDOW.1),
            K,
            Targets::JoiningFrom(2, 30),
            COARSE
        ),
        stacks!(
            "ewridge_window_rows",
            "EwRidge",
            EwRidge,
            ewridge(None),
            K,
            Targets::JoiningFrom(2, 30),
            ROWS
        ),
        stacks!(
            "ewridge_window_rows_filling",
            "EwRidge",
            EwRidge,
            ewridge(None),
            K,
            Targets::JoiningFrom(2, 30),
            FILLING
        ),
        stacks!(
            "ewridge_window_rows_due",
            "EwRidge",
            EwRidge,
            ewridge(None),
            K,
            Targets::JoiningFrom(2, 30),
            DUE
        ),
        stacks!(
            "ewridge_window_rows_prior",
            "EwRidge",
            EwRidge,
            ewridge_prior(),
            K,
            Targets::JoiningFrom(2, 30),
            ROWS
        ),
        stacks!(
            "lasso_window_late",
            "Lasso",
            Lasso,
            lasso(WINDOW.1),
            K,
            Targets::JoiningFrom(2, 30),
            COARSE
        ),
        stacks!(
            "lasso_window_rows",
            "Lasso",
            Lasso,
            lasso(None),
            K,
            Targets::JoiningFrom(2, 30),
            ROWS
        ),
        stacks!(
            "lasso_window_rows_filling",
            "Lasso",
            Lasso,
            lasso(None),
            K,
            Targets::JoiningFrom(2, 30),
            FILLING
        ),
        stacks!(
            "lasso_window_rows_due",
            "Lasso",
            Lasso,
            lasso(None),
            K,
            Targets::JoiningFrom(2, 30),
            DUE
        ),
    ]
}
