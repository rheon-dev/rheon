//! Enum dispatch over every model kind the bank can run (`AnyModel`).
//! Split out of `stream.rs` to keep every source file under the repository cap.

use super::*;

/// Enum dispatch over the models the bank can run (serde-friendly).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnyModel {
    EwRidge(Box<EwRidge>),
    Rls(Box<Rls>),
    Lasso(Box<Lasso>),
    Kalman(Box<Kalman>),
    Robust(Box<Robust>),
    Ftrl(Box<Ftrl>),
    EwCov(Box<EwCovModel>),
    Sgd(Box<Sgd>),
    Pa(Box<Pa>),
    Holt(Box<Holt>),
    KMeans(Box<KMeans>),
    Gmm(Box<rheon_core::Gmm>),
    Micro(Box<Micro>),
    EwClass(Box<EwClass>),
    SeqTest(Box<SeqTest>),
    Marginal(Box<Marginal>),
    Deco(Box<Deco>),
    Rcov(Box<Rcov>),
    Hmm(Box<Hmm>),
    CorrChange(Box<CorrChange>),
    Bocpd(Box<Bocpd>),
    Audit(Box<rheon_core::Audit>),
    Glm(Box<rheon_core::Glm>),
    Expectile(Box<rheon_core::Expectile>),
    Hawkes(Box<rheon_core::Hawkes>),
    Garch(Box<rheon_core::Garch>),
    DistFit(Box<crate::stream::DistFitRows>),
    Dcc(Box<rheon_core::Dcc>),
    Realized(Box<rheon_core::Realized>),
    Pca(Box<rheon_core::StreamPca>),
    PowerVariation(Box<rheon_core::PowerVariation>),
    TDigest(Box<rheon_core::TDigestModel>),
    DdSketch(Box<rheon_core::DdSketchModel>),
    EwmMoments(Box<rheon_core::EwmMoments>),
    Ar(Box<rheon_core::Ar>),
    VectorAr(Box<rheon_core::VectorAr>),
    Spectral(Box<rheon_core::Spectral>),
    Isotonic(Box<rheon_core::Isotonic>),
    KnnRegressor(Box<rheon_core::KnnRegressor>),
    KnnClassifier(Box<rheon_core::KnnClassifier>),
    Krls(Box<rheon_core::Krls>),
    Dependence(Box<rheon_core::Dependence>),
    HoeffdingTreeClassifier(Box<rheon_core::HoeffdingTreeClassifier>),
    HoeffdingTreeRegressor(Box<rheon_core::HoeffdingTreeRegressor>),
    AmfClassifier(Box<rheon_core::AmfClassifier>),
    AmfRegressor(Box<rheon_core::AmfRegressor>),
    HatClassifier(Box<rheon_core::HatClassifier>),
    HatRegressor(Box<rheon_core::HatRegressor>),
    ArfClassifier(Box<rheon_core::ArfClassifier>),
    ArfRegressor(Box<rheon_core::ArfRegressor>),
    OnlineBaggingClassifier(Box<rheon_core::BaggingClassifierModel>),
    OnlineBaggingRegressor(Box<rheon_core::BaggingRegressorModel>),
    OnlineBoostingClassifier(Box<rheon_core::BoostingClassifierModel>),
    SgtClassifier(Box<rheon_core::SgtClassifier>),
    SgtRegressor(Box<rheon_core::SgtRegressor>),
    AmRules(Box<rheon_core::AmRules>),
    Bandit(Box<rheon_core::Bandit>),
    Fm(Box<rheon_core::Fm>),
    Multinomial(Box<rheon_core::Multinomial>),
    Ordinal(Box<rheon_core::Ordinal>),
    HalfSpaceTrees(Box<rheon_core::HalfSpaceTrees>),
    RandomCutForest(Box<rheon_core::RandomCutForest>),
    Sarima(Box<rheon_core::Sarima>),
    DynamicFactor(Box<rheon_core::DynamicFactor>),
    Tobit(Box<rheon_core::Tobit>),
}

/// A flush's shards, run on whichever pool the caller is in: the bank's
/// own (pool.rs), since every learning path runs inside it.
fn on_the_pool(count: usize) -> rheon_core::Shards<'static> {
    fn run(shards: &mut [rheon_core::MarginalShard<'_>]) {
        use rayon::prelude::*;
        shards
            .par_iter_mut()
            .for_each(rheon_core::MarginalShard::run);
    }
    rheon_core::Shards { count, run: &run }
}

/// Bind the boxed model of whichever variant `$self` is, then run `$body`.
///
/// Only for the methods that are the *same* call on every variant. Three of
/// `AnyModel`'s six are not — `solve_failures` groups the models that never
/// factorize, `coefficients` reshapes per model, and `restore` matches on
/// `ModelState` rather than on `Self` — and those stay written out, because a
/// macro that needed a per-variant escape hatch would be harder to read than
/// the match it replaced (docs/SIMPLIFICATION.md S3).
/// `$body` for the models that cut a window from snapshots of their running
/// sums (PLAN 688), `$else` for every other.
macro_rules! running_sum {
    ($self:expr, $m:ident => $body:expr, $else:expr) => {
        match $self {
            AnyModel::EwRidge($m) => $body,
            AnyModel::Lasso($m) => $body,
            AnyModel::Ar($m) => $body,
            AnyModel::VectorAr($m) => $body,
            AnyModel::EwCov($m) => $body,
            AnyModel::EwClass($m) => $body,
            AnyModel::Marginal($m) => $body,
            AnyModel::Spectral($m) => $body,
            _ => $else,
        }
    };
}

/// A copy `$body` makes of one of those models, as an [`AnyModel`].
macro_rules! running_sum_map {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            AnyModel::EwRidge($m) => $body.map(|c| AnyModel::EwRidge(Box::new(c))),
            AnyModel::Lasso($m) => $body.map(|c| AnyModel::Lasso(Box::new(c))),
            AnyModel::Ar($m) => $body.map(|c| AnyModel::Ar(Box::new(c))),
            AnyModel::VectorAr($m) => $body.map(|c| AnyModel::VectorAr(Box::new(c))),
            AnyModel::EwCov($m) => $body.map(|c| AnyModel::EwCov(Box::new(c))),
            AnyModel::EwClass($m) => $body.map(|c| AnyModel::EwClass(Box::new(c))),
            AnyModel::Marginal($m) => $body.map(|c| AnyModel::Marginal(Box::new(c))),
            AnyModel::Spectral($m) => $body.map(|c| AnyModel::Spectral(Box::new(c))),
            _ => None,
        }
    };
}

macro_rules! dispatch {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            AnyModel::EwRidge($m) => $body,
            AnyModel::Rls($m) => $body,
            AnyModel::Lasso($m) => $body,
            AnyModel::Kalman($m) => $body,
            AnyModel::Robust($m) => $body,
            AnyModel::Ftrl($m) => $body,
            AnyModel::EwCov($m) => $body,
            AnyModel::Sgd($m) => $body,
            AnyModel::Pa($m) => $body,
            AnyModel::Holt($m) => $body,
            AnyModel::KMeans($m) => $body,
            AnyModel::Gmm($m) => $body,
            AnyModel::Micro($m) => $body,
            AnyModel::EwClass($m) => $body,
            AnyModel::SeqTest($m) => $body,
            AnyModel::Marginal($m) => $body,
            AnyModel::Deco($m) => $body,
            AnyModel::Rcov($m) => $body,
            AnyModel::Hmm($m) => $body,
            AnyModel::CorrChange($m) => $body,
            AnyModel::Bocpd($m) => $body,
            AnyModel::Audit($m) => $body,
            AnyModel::Glm($m) => $body,
            AnyModel::Expectile($m) => $body,
            AnyModel::Hawkes($m) => $body,
            AnyModel::Garch($m) => $body,
            AnyModel::DistFit($m) => $body,
            AnyModel::Dcc($m) => $body,
            AnyModel::Realized($m) => $body,
            AnyModel::Pca($m) => $body,
            AnyModel::PowerVariation($m) => $body,
            AnyModel::TDigest($m) => $body,
            AnyModel::DdSketch($m) => $body,
            AnyModel::EwmMoments($m) => $body,
            AnyModel::Ar($m) => $body,
            AnyModel::VectorAr($m) => $body,
            AnyModel::Spectral($m) => $body,
            AnyModel::Isotonic($m) => $body,
            AnyModel::KnnRegressor($m) => $body,
            AnyModel::KnnClassifier($m) => $body,
            AnyModel::Krls($m) => $body,
            AnyModel::Dependence($m) => $body,
            AnyModel::HoeffdingTreeClassifier($m) => $body,
            AnyModel::HoeffdingTreeRegressor($m) => $body,
            AnyModel::AmfClassifier($m) => $body,
            AnyModel::AmfRegressor($m) => $body,
            AnyModel::HatClassifier($m) => $body,
            AnyModel::HatRegressor($m) => $body,
            AnyModel::ArfClassifier($m) => $body,
            AnyModel::ArfRegressor($m) => $body,
            AnyModel::OnlineBaggingClassifier($m) => $body,
            AnyModel::OnlineBaggingRegressor($m) => $body,
            AnyModel::OnlineBoostingClassifier($m) => $body,
            AnyModel::SgtClassifier($m) => $body,
            AnyModel::SgtRegressor($m) => $body,
            AnyModel::AmRules($m) => $body,
            AnyModel::Bandit($m) => $body,
            AnyModel::Fm($m) => $body,
            AnyModel::Multinomial($m) => $body,
            AnyModel::Ordinal($m) => $body,
            AnyModel::HalfSpaceTrees($m) => $body,
            AnyModel::RandomCutForest($m) => $body,
            AnyModel::Sarima($m) => $body,
            AnyModel::DynamicFactor($m) => $body,
            AnyModel::Tobit($m) => $body,
        }
    };
}

impl AnyModel {
    /// Mix the main accumulators toward a long-run twin, where the model has
    /// one (`session_shrink`). A no-op elsewhere.
    pub fn blend_toward_long_run(&mut self) {
        if let AnyModel::EwRidge(m) = self {
            m.blend_toward_long_run();
        }
    }

    /// Arm per-step pre/post dynamic priors on an `ewridge` model.
    pub fn set_step_priors_flat(&mut self, pre: Option<&[f64]>, post: Option<&[f64]>) {
        if let AnyModel::EwRidge(m) = self {
            m.set_step_priors_flat(pre, post);
        }
    }

    /// Clear any armed per-step dynamic priors on an `ewridge` model.
    pub fn clear_step_priors(&mut self) {
        if let AnyModel::EwRidge(m) = self {
            m.clear_step_priors();
        }
    }

    /// `&self` prediction with an optional cold-start `prior_pre` slice for
    /// `ewridge` scoring (`Bank::predict`); delegates to `predict_at_into`
    /// elsewhere.
    pub fn predict_at_with_prior_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        stamp: Option<Stamp>,
        prior_pre: Option<&[f64]>,
        out: &mut rheon_core::Step,
    ) {
        if let (AnyModel::EwRidge(m), Some(pre)) = (self, prior_pre) {
            if let Some(copy) = stamp.and_then(|s| m.read_copy_at(s)) {
                copy.predict_with_prior_into(x, d_clock, Some(pre), out);
            } else {
                m.predict_with_prior_into(x, d_clock, Some(pre), out);
            }
        } else {
            self.predict_at_into(x, y, d_clock, stamp, out);
        }
    }

    /// `&self` error-inflation gate with an optional cold-start `prior_pre`
    /// slice for `ewridge` scoring (`Bank::predict`). `kalman` reads its
    /// bound where its gate is on it (`Kalman::bound_gate_into`), else the
    /// row at its own `weight` (`Kalman::row_error_inflation_at`).
    pub fn error_inflation_gate_with_prior_into(
        &self,
        x: &[f64],
        (d_clock, weight): (f64, f64),
        prior_pre: Option<&[f64]>,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        if let AnyModel::Kalman(m) = self {
            m.bound_gate_into(out) || m.row_error_inflation_at(x, d_clock, Some(weight), out)
        } else if let (AnyModel::EwRidge(m), Some(pre)) = (self, prior_pre) {
            m.inflation_with_prior_into(Some(pre), out, limit)
        } else {
            self.error_inflation_gate_into(x, d_clock, out, limit)
        }
    }

    /// The noise gate's statistic per target for the coefficients a
    /// `prior_from` parent hands down, which belong to no row: what the gate
    /// reads of the fit alone, for the gate at `limit`. That is the gate's own
    /// statistic on every model whose gate ignores the row (`ewridge` with no
    /// window, with `prior_pre`, its own parent's prior; `rls`; `lasso`;
    /// `kalman` under the bound), and the row statistic's mean over the design
    /// where it reads the row (`glm`, and `kalman`'s per-row form of an older
    /// state). A windowed `ewridge`'s gate reads both, the fit and the row's
    /// own leverage (`EwRidge::gate_unless_moot`): only the fit's part is read
    /// here, so it hands down on rows whose features alone withhold it.
    /// `false` for a model without one.
    pub fn handover_inflation_into(
        &self,
        prior_pre: Option<&[f64]>,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        match self {
            AnyModel::EwRidge(m) => m.inflation_with_prior_into(prior_pre, out, limit),
            // `error_inflation_into` reads the fit's own memory once a start
            // gate has opened, where the gate itself stays open.
            AnyModel::Rls(m) => m.error_inflation_gate_into(&[], 0.0, out, limit),
            AnyModel::Kalman(m) => m.bound_gate_into(out) || m.error_inflation_into(out),
            _ => self.error_inflation_into(out),
        }
    }

    /// The slots whose fit an earlier build solved and kept no readiness of,
    /// which the noise gate serves until their next solve
    /// ([`rheon_core::EwRidge::unjudged_slots`]); none of any other model.
    pub fn unjudged_slots(&self) -> Vec<usize> {
        match self {
            AnyModel::EwRidge(m) => m.unjudged_slots(),
            _ => Vec::new(),
        }
    }

    /// Whether slot `s` holds a fit solved under a parent's prior
    /// ([`rheon_core::EwRidge::fit_under_prior`]); no other model takes one.
    pub fn fit_under_prior(&self, s: usize) -> bool {
        matches!(self, AnyModel::EwRidge(m) if m.fit_under_prior(s))
    }

    /// `&self` per-row error inflation with an optional cold-start `prior_pre`
    /// slice for `ewridge` scoring (`Bank::predict`). `kalman` reads the row
    /// at its own `weight` (`Kalman::row_error_inflation_at`).
    pub fn row_error_inflation_with_prior_into(
        &self,
        x: &[f64],
        (d_clock, weight): (f64, f64),
        prior_pre: Option<&[f64]>,
        out: &mut Vec<f64>,
    ) -> bool {
        if let AnyModel::Kalman(m) = self {
            m.row_error_inflation_at(x, d_clock, Some(weight), out)
        } else if let (AnyModel::EwRidge(m), Some(pre)) = (self, prior_pre) {
            m.row_error_inflation_with_prior_into(x, d_clock, Some(pre), out)
        } else {
            self.row_error_inflation_into(x, d_clock, out)
        }
    }

    pub fn step(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
    ) -> rheon_core::Step {
        dispatch!(self, m => m.step(x, y, d_clock, weight))
    }

    /// [`Self::step`], into `out` ([`OnlineModel::step_into`]): the same
    /// numbers, with `out`'s buffers reused where the model writes in place
    /// (docs/PLAN.md task 270, M-4).
    pub fn step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut rheon_core::Step,
    ) {
        dispatch!(self, m => m.step_into(x, y, d_clock, weight, out))
    }

    /// [`Self::step_into`], with a `marginal`'s pair work split into
    /// `shards` ranges of features and run on the pool a batch of rows at a
    /// time ([`rheon_core::Marginal::step_sharded`], docs/PLAN.md task
    /// 126). Every other model, and one shard, steps as `step_into` does.
    /// The rows a sharded step holds are learned by [`Self::flush`], which
    /// every run of rows ends with; the numbers are `step`'s to the bit.
    pub fn step_sharded_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        shards: usize,
        out: &mut rheon_core::Step,
    ) {
        match self {
            AnyModel::Marginal(m) if shards > 1 => {
                *out = m.step_sharded(x, y, d_clock, weight, &on_the_pool(shards));
            }
            _ => self.step_into(x, y, d_clock, weight, out),
        }
    }

    /// End a run of rows: learn every row a sharded step holds
    /// ([`Self::step_sharded_into`]).
    pub fn flush(&mut self, shards: usize) {
        if let AnyModel::Marginal(m) = self {
            m.flush(&on_the_pool(shards));
        }
    }

    /// Take the readiness shares of every solve an `ewridge`, `huber` or
    /// `quantile` left unread, dropping the factors they wait on
    /// ([`rheon_core::EwRidge::settle_readiness`], docs/PLAN.md tasks 140
    /// and 116). Once a stream's chunk is done, not once a run: a share
    /// costs a solve against the identity, about `k³`, and a chunk of a
    /// wide spec is many cache-sized runs (task 265).
    pub fn settle_readiness(&mut self) {
        match self {
            AnyModel::EwRidge(m) => m.settle_readiness(),
            AnyModel::Robust(m) => m.settle_readiness(),
            _ => {}
        }
    }

    /// The bytes the model's Huber refit buffers can hold at most
    /// (`refit_reservation`, docs/PLAN.md task 277): 0 for a model without
    /// the refit.
    pub fn refit_reservation(&self) -> usize {
        match self {
            AnyModel::Robust(m) => m.refit_reservation(),
            AnyModel::Sgd(m) => m.refit_reservation(),
            AnyModel::Marginal(m) => m.refit_reservation(),
            AnyModel::Glm(m) => m.refit_reservation(),
            AnyModel::Expectile(m) => m.refit_reservation(),
            _ => 0,
        }
    }

    /// Give the model's refits up, past its spec's `refit_budget`; a no-op
    /// for a model without the refit.
    pub fn refit_give_up(&mut self) {
        match self {
            AnyModel::Robust(m) => m.refit_give_up(),
            AnyModel::Sgd(m) => m.refit_give_up(),
            AnyModel::Marginal(m) => m.refit_give_up(),
            AnyModel::Glm(m) => m.refit_give_up(),
            AnyModel::Expectile(m) => m.refit_give_up(),
            _ => {}
        }
    }

    /// How each target's refit stands; empty for a model without it.
    pub fn refit_status(&self) -> Vec<rheon_core::RefitStatus> {
        match self {
            AnyModel::Robust(m) => m.refit_status(),
            AnyModel::Sgd(m) => m.refit_status(),
            AnyModel::Marginal(m) => m.refit_status(),
            AnyModel::Glm(m) => m.refit_status(),
            AnyModel::Multinomial(m) => m.refit_status(),
            AnyModel::Ordinal(m) => m.refit_status(),
            AnyModel::Expectile(m) => m.refit_status(),
            AnyModel::Tobit(m) => m.refit_status(),
            _ => Vec::new(),
        }
    }

    /// The step's answer without the step
    /// ([`OnlineModel::predict_with`]). `y` is passed because two models
    /// read a number out of the targets slot -- `bocpd`'s hazard column and
    /// `hmm`'s exogenous column -- and their answer depends on it; every
    /// other model ignores it, which is what makes `predict` out of sample.
    pub fn predict(&self, x: &[f64], y: &[Option<f64>], d_clock: f64) -> rheon_core::Step {
        dispatch!(self, m => m.predict_with(x, y, d_clock))
    }

    /// The model's window brought to the read of a row at `stamp`
    /// ([`OnlineModel::settle`]): the models that cut a window from
    /// snapshots of their running sums; every other model does nothing.
    pub fn settle(&mut self, stamp: Stamp) {
        running_sum!(self, m => m.settle(stamp), ())
    }

    /// [`Self::settle`] at the stamp the next step takes
    /// ([`OnlineModel::settle_step`]).
    pub fn settle_step(&mut self, d_clock: f64) {
        running_sum!(self, m => m.settle_step(d_clock), ())
    }

    /// The next step reads the model as it stands ([`OnlineModel::hold_settle`]).
    pub fn hold_settle(&mut self) {
        running_sum!(self, m => m.hold_settle(), ())
    }

    /// The next step's row is learned late, its weight aged by `age`
    /// ([`OnlineModel::hold_row_age`]).
    pub fn hold_row_age(&mut self, age: f64, clock: f64) {
        dispatch!(self, m => m.hold_row_age(age, clock))
    }

    /// Whether the model reads where a row was predicted and where it is
    /// learned ([`OnlineModel::hold_places`]): `quantile`, alone or as the
    /// base of a wrapper.
    pub fn reads_places(&self) -> bool {
        match self {
            AnyModel::Robust(m) => matches!(m.cfg().loss, rheon_core::RobustLoss::Quantile { .. }),
            AnyModel::OnlineBaggingRegressor(_) => true,
            _ => false,
        }
    }

    /// Where the next step's row was predicted and is learned
    /// ([`OnlineModel::hold_places`]).
    pub fn hold_places(&mut self, at: Stamp, learned: Stamp) {
        match self {
            AnyModel::Robust(m) => m.hold_places(at, learned),
            AnyModel::OnlineBaggingRegressor(m) => m.hold_places(at, learned),
            _ => {}
        }
    }

    /// Which window a read at `stamp` reads where it differs from the
    /// model's own ([`OnlineModel::read_key_at`]).
    pub fn read_key_at(&self, stamp: Stamp) -> Option<CutKey> {
        running_sum!(self, m => m.read_key_at(stamp), None)
    }

    /// Whether a read at `stamp` reads the copy `key` was made for
    /// ([`OnlineModel::read_key_holds`]).
    pub fn read_key_holds(&self, stamp: Stamp, key: &CutKey) -> bool {
        running_sum!(self, m => m.read_key_holds(stamp, key), false)
    }

    /// The copy a read at `stamp` reads ([`OnlineModel::read_copy_at`]).
    pub fn read_copy_at(&self, stamp: Stamp) -> Option<AnyModel> {
        running_sum_map!(self, m => m.read_copy_at(stamp))
    }

    /// [`Self::read_copy_at`], handed an earlier copy no longer read
    /// ([`OnlineModel::read_copy_reusing`]).
    pub fn read_copy_reusing(&self, stamp: Stamp, old: AnyModel) -> Option<AnyModel> {
        match (self, old) {
            (AnyModel::EwRidge(m), AnyModel::EwRidge(o)) => m
                .read_copy_reusing(stamp, *o)
                .map(|c| AnyModel::EwRidge(Box::new(c))),
            (m, _) => m.read_copy_at(stamp),
        }
    }

    /// The copy a field read after the row reads ([`OnlineModel::solved_copy`]).
    pub fn solved_copy(&self) -> Option<AnyModel> {
        running_sum_map!(self, m => m.solved_copy())
    }

    /// Whether the last read found the window empty
    /// ([`OnlineModel::window_emptied`]).
    pub fn window_emptied(&self) -> bool {
        running_sum!(self, m => m.window_emptied(), false)
    }

    /// [`Self::predict_into`] for a row whose stamp the stream knows: a
    /// model whose read decides a window's edge on the clock
    /// ([`ModelKind::reads_at_stamp`]) reads it at `stamp`, as a step would
    /// be handed it; every other model, and a row with no stamp, as
    /// `predict_into`.
    pub fn predict_at_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        stamp: Option<Stamp>,
        out: &mut rheon_core::Step,
    ) {
        match (self, stamp) {
            (AnyModel::EwmMoments(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::Hawkes(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::Expectile(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::Isotonic(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::KnnRegressor(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::KnnClassifier(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::DdSketch(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::CorrChange(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::Audit(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::Krls(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::Dependence(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::HalfSpaceTrees(m), Some(s)) => *out = m.predict_at(x, d_clock, s),
            (AnyModel::Realized(m), Some(s)) => *out = m.predict_at(x, y, d_clock, s),
            (AnyModel::PowerVariation(m), Some(s)) => *out = m.predict_at(x, y, d_clock, s),
            (_, Some(s)) if self.cuts_at_reads() => match self.read_copy_at(s) {
                Some(copy) => copy.predict_settled_into(x, y, d_clock, out),
                None => self.predict_settled_into(x, y, d_clock, out),
            },
            _ => self.predict_into(x, y, d_clock, out),
        }
    }

    /// Whether the model cuts a window from snapshots of its running sums
    /// at each read (PLAN 688): the eight running-sum models.
    pub fn cuts_at_reads(&self) -> bool {
        running_sum!(self, _m => true, false)
    }

    /// The read of a model settled at the row's stamp
    /// ([`OnlineModel::predict_settled_into`]).
    pub fn predict_settled_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        out: &mut rheon_core::Step,
    ) {
        dispatch!(self, m => m.predict_settled_into(x, y, d_clock, out))
    }

    /// [`Self::predict`] into the caller's step, which it overwrites in
    /// full ([`OnlineModel::predict_with_into`]).
    pub fn predict_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        out: &mut rheon_core::Step,
    ) {
        dispatch!(self, m => m.predict_with_into(x, y, d_clock, out))
    }

    /// [`Self::predict`] at another `min_weight` floor, set for the read and
    /// put back ([`OnlineModel::predict_with_floor`]): the prediction a
    /// floor withholds from the output, which the residual spread folds.
    pub fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> rheon_core::Step {
        dispatch!(self, m => m.predict_with_floor(x, y, d_clock, floor))
    }

    /// [`Self::predict_with_floor`] at `stamp` for models whose read decides
    /// a window's edge on the clock ([`ModelKind::reads_at_stamp`]).
    pub fn predict_with_floor_at(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        stamp: Option<Stamp>,
        floor: f64,
    ) -> rheon_core::Step {
        let Some(s) = stamp else {
            return self.predict_with_floor(x, y, d_clock, floor);
        };
        match self {
            AnyModel::EwmMoments(m) => m.predict_with_floor_at(x, d_clock, s, floor),
            AnyModel::Hawkes(m) => m.predict_with_floor_at(x, d_clock, s, floor),
            AnyModel::Expectile(m) => m.predict_with_floor_at(x, d_clock, s, floor),
            AnyModel::Isotonic(m) => m.predict_with_floor_at(x, d_clock, s, floor),
            AnyModel::KnnRegressor(m) => m.predict_with_floor_at(x, d_clock, s, floor),
            AnyModel::KnnClassifier(m) => m.predict_with_floor_at(x, d_clock, s, floor),
            AnyModel::DdSketch(m) => m.predict_at(x, d_clock, s),
            AnyModel::CorrChange(m) => m.predict_at(x, d_clock, s),
            AnyModel::Audit(m) => m.predict_at(x, d_clock, s),
            AnyModel::Krls(m) => m.predict_with_floor_at(x, y, d_clock, floor, s),
            AnyModel::Dependence(m) => m.predict_at(x, d_clock, s),
            AnyModel::Realized(m) => m.predict_at(x, y, d_clock, s),
            AnyModel::PowerVariation(m) => m.predict_at(x, y, d_clock, s),
            _ if self.cuts_at_reads() => match self.read_copy_at(s) {
                Some(mut copy) => copy.predict_settled_with_floor(x, y, d_clock, floor),
                None => self.predict_settled_with_floor(x, y, d_clock, floor),
            },
            _ => self.predict_with_floor(x, y, d_clock, floor),
        }
    }

    /// [`OnlineModel::predict_settled_with_floor`].
    pub fn predict_settled_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> rheon_core::Step {
        dispatch!(self, m => m.predict_settled_with_floor(x, y, d_clock, floor))
    }

    /// [`Self::predict_into`] for a row at raw clock `clock`
    /// ([`OnlineModel::predict_at_into`]), which a seasonal `holt` reads
    /// its phase from.
    pub fn predict_at_clock_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        clock: Option<ClockValue>,
        out: &mut rheon_core::Step,
    ) {
        dispatch!(self, m => m.predict_at_into(x, y, d_clock, clock, out))
    }

    /// Hand the model the row's raw clock ([`OnlineModel::clock_next`]); a
    /// no-op for every model but a seasonal `holt` and an `rcov` with a spot
    /// reading.
    pub fn clock_next(&mut self, clock: ClockValue) {
        dispatch!(self, m => m.clock_next(clock))
    }

    /// Tell the model of a row the stream passed over
    /// ([`OnlineModel::row_skipped`]); a no-op for every model but an `rcov`
    /// with a spot reading.
    pub fn row_skipped(&mut self, clock: Option<ClockValue>) {
        dispatch!(self, m => m.row_skipped(clock))
    }

    /// Drop the row-lagged state ([`OnlineModel::clear_lags`]); a no-op for
    /// a model that keeps none.
    pub fn clear_lags(&mut self) {
        dispatch!(self, m => m.clear_lags())
    }

    /// Hand the model the next learned row's stamp, its decayed clock held
    /// exactly ([`OnlineModel::stamp_next`], docs/PLAN.md task 175); a no-op
    /// for a model without a window.
    pub fn stamp_next(&mut self, stamp: Stamp) {
        dispatch!(self, m => m.stamp_next(stamp))
    }

    /// [`Self::stamp_next`], or [`Self::stamp_next_on_rows`] for `on_rows`,
    /// handed the copy a read of the same window made
    /// ([`OnlineModel::stamp_next_taking`]).
    pub fn stamp_next_taking(&mut self, stamp: Stamp, on_rows: bool, read: AnyModel) {
        match (self, read) {
            (AnyModel::EwRidge(m), AnyModel::EwRidge(c)) => m.stamp_next_taking(stamp, on_rows, *c),
            (m, _) if on_rows => m.stamp_next_on_rows(stamp),
            (m, _) => m.stamp_next(stamp),
        }
    }

    /// [`Self::stamp_next`] on a stream with no clock column
    /// ([`OnlineModel::stamp_next_on_rows`], task 278, D13).
    pub fn stamp_next_on_rows(&mut self, stamp: Stamp) {
        dispatch!(self, m => m.stamp_next_on_rows(stamp))
    }

    /// The next stepped row's clock label for a fixed-lag smoother
    /// ([`OnlineModel::label_next`]).
    pub fn label_next(&mut self, label: ClockValue) {
        dispatch!(self, m => m.label_next(label))
    }

    /// The predictions the next stepped row was served
    /// ([`OnlineModel::score_served_next`]).
    pub fn score_served_next(&mut self, served: &[f64]) {
        dispatch!(self, m => m.score_served_next(served))
    }

    /// The gate withheld `target` on the row just stepped
    /// ([`OnlineModel::hold_smoothed`]).
    pub fn hold_smoothed(&mut self, target: usize) {
        dispatch!(self, m => m.hold_smoothed(target))
    }

    /// Close the smoother on the clock's spans `now` reaches, using exact
    /// nanoseconds `len_ns` on temporal clocks.
    pub fn smooth_close_ns(&mut self, now: Stamp, delay: f64, len_ns: Option<i128>) {
        match self {
            AnyModel::Kalman(m) => m.span_close_at_ns(now, delay, len_ns),
            AnyModel::Hmm(m) => m.span_close_at_ns(now, delay, len_ns),
            _ => {}
        }
    }

    /// Set `smooth_span`'s exact nanosecond length for temporal clocks.
    pub fn span_set_ns(&mut self, ns: Option<i128>) {
        match self {
            AnyModel::Kalman(m) => m.span_set_ns(ns),
            AnyModel::Hmm(m) => m.span_set_ns(ns),
            _ => {}
        }
    }

    /// Close every observation still open in the `smooth_span` ring (e.g.
    /// before a stream reset).
    pub fn span_close_all(&mut self) {
        match self {
            AnyModel::Kalman(m) => m.span_close_all(),
            AnyModel::Hmm(m) => m.span_close_all(),
            _ => {}
        }
    }

    /// Carry previously closed `smooth_span` rows onto a freshly reset model.
    pub fn push_span_closed(&mut self, rows: Vec<rheon_core::SmoothedRow>) {
        match self {
            AnyModel::Kalman(m) => m.push_span_closed(rows),
            AnyModel::Hmm(m) => m.push_span_closed(rows),
            _ => {}
        }
    }

    /// The values the smoother on the clock closed
    /// ([`OnlineModel::take_span_smoothed`]).
    pub fn take_span_smoothed(&mut self, out: &mut Vec<rheon_core::SmoothedRow>) -> bool {
        dispatch!(self, m => m.take_span_smoothed(out))
    }

    /// What the row's fixed-lag smoother emitted
    /// ([`OnlineModel::smoothed_into`]).
    pub fn smoothed_into(&self, out: &mut rheon_core::Smoothed) -> bool {
        dispatch!(self, m => m.smoothed_into(out))
    }

    /// Bound the model's window ([`OnlineModel::set_window_budget`]).
    pub fn set_window_budget(&mut self, budget: Option<rheon_core::WindowBudget>) {
        dispatch!(self, m => m.set_window_budget(budget))
    }

    /// Run the model's Gram work on `threads` threads
    /// ([`OnlineModel::set_gram_threads`]).
    pub fn set_gram_threads(&mut self, threads: usize) {
        dispatch!(self, m => m.set_gram_threads(threads))
    }

    /// Set the model's window edge ([`OnlineModel::set_window_closed`]).
    pub fn set_window_closed(&mut self, closed: rheon_core::WindowClosed) {
        dispatch!(self, m => m.set_window_closed(closed))
    }

    /// The model's window ring as a shadow ([`OnlineModel::window_shadow`]).
    pub fn window_shadow(&self) -> Option<WindowShadow> {
        dispatch!(self, m => m.window_shadow())
    }

    /// [`OnlineModel::window_could_refuse`].
    pub fn window_could_refuse(&self, rows: usize) -> bool {
        dispatch!(self, m => m.window_could_refuse(rows))
    }

    /// [`OnlineModel::window_could_outgrow`].
    pub fn window_could_outgrow(
        &self,
        rows: usize,
        growth: rheon_core::WindowGrowth,
    ) -> Option<usize> {
        dispatch!(self, m => m.window_could_outgrow(rows, growth))
    }

    /// The default schedule in an explicit cadence's first period
    /// ([`OnlineModel::set_first_period_by_share`]).
    pub fn set_first_period_by_share(&mut self, on: bool) {
        dispatch!(self, m => m.set_first_period_by_share(on))
    }

    /// The noise gate's statistic and the warm-up rule with it
    /// ([`OnlineModel::set_inflation_form`]).
    pub fn set_inflation_form(&mut self, form: rheon_core::InflationForm) {
        dispatch!(self, m => m.set_inflation_form(form))
    }

    /// The noise gate's limit, for a model whose gate stays open once
    /// opened ([`OnlineModel::set_inflation_limit`]).
    pub fn set_inflation_limit(&mut self, limit: f64) {
        dispatch!(self, m => m.set_inflation_limit(limit))
    }

    /// Each slot's spread deflator before the row
    /// ([`OnlineModel::spread_inflation_into`]); `false` where the residuals
    /// are folded as they are.
    pub fn spread_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        dispatch!(self, m => m.spread_inflation_into(out))
    }

    /// The weight-share cadence ([`OnlineModel::set_solve_share`]).
    pub fn set_solve_share(&mut self, share: Option<f64>) {
        dispatch!(self, m => m.set_solve_share(share))
    }

    /// The weight-share cadence the model runs by ([`OnlineModel::solve_share`]).
    pub fn solve_share(&self) -> Option<f64> {
        dispatch!(self, m => m.solve_share())
    }

    /// A refusing budget's overrun ([`OnlineModel::window_over_budget`]).
    pub fn window_over_budget(&self) -> Option<(usize, rheon_core::Cadence)> {
        dispatch!(self, m => m.window_over_budget())
    }

    /// Whether this model kind can start its own fit again
    /// ([`Self::take_started_again`]): `rls`, and `krls` outside a window,
    /// whose prior is held in the factor its rows are folded into. Checked
    /// once per instance in `run_instance`, so every other kind skips it.
    #[inline]
    pub fn may_start_again(&self) -> bool {
        matches!(self, AnyModel::Rls(_) | AnyModel::Krls(_))
    }

    /// Whether the model started its fit again on a row learned since this
    /// was last read ([`rheon_core::Rls::take_started_again`]).
    #[inline]
    pub fn take_started_again(&mut self) -> bool {
        match self {
            AnyModel::Rls(m) => m.take_started_again(),
            AnyModel::Krls(m) => m.take_started_again(),
            _ => {
                #[cfg(test)]
                ASKED_IN_VAIN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                false
            }
        }
    }

    /// Whether this model kind implements a data-sized state-cap warning
    /// ([`OnlineModel::take_state_warning`]). Checked once per instance in
    /// `run_instance` so fixed-state models skip the per-row dispatch.
    #[inline]
    pub fn may_warn_state_cap(&self) -> bool {
        matches!(
            self,
            AnyModel::Audit(_)
                | AnyModel::Bocpd(_)
                | AnyModel::KMeans(_)
                | AnyModel::CorrChange(_)
                | AnyModel::Dcc(_)
                | AnyModel::DdSketch(_)
                | AnyModel::Dependence(_)
                | AnyModel::DistFit(_)
                | AnyModel::EwmMoments(_)
                | AnyModel::Expectile(_)
                | AnyModel::Garch(_)
                | AnyModel::Glm(_)
                | AnyModel::Hawkes(_)
                | AnyModel::Hmm(_)
                | AnyModel::Isotonic(_)
                | AnyModel::KnnRegressor(_)
                | AnyModel::KnnClassifier(_)
                | AnyModel::Kalman(_)
                | AnyModel::Krls(_)
                | AnyModel::Marginal(_)
                | AnyModel::PowerVariation(_)
                | AnyModel::Realized(_)
                | AnyModel::Robust(_)
                | AnyModel::Sgd(_)
                | AnyModel::AmfClassifier(_)
                | AnyModel::AmfRegressor(_)
                | AnyModel::HatClassifier(_)
                | AnyModel::HatRegressor(_)
                | AnyModel::ArfClassifier(_)
                | AnyModel::ArfRegressor(_)
                | AnyModel::OnlineBaggingClassifier(_)
                | AnyModel::OnlineBaggingRegressor(_)
                | AnyModel::OnlineBoostingClassifier(_)
                | AnyModel::SgtClassifier(_)
                | AnyModel::SgtRegressor(_)
                | AnyModel::AmRules(_)
        )
    }

    /// The state's bytes past half of the cap, taken
    /// ([`OnlineModel::take_state_warning`]).
    pub fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        dispatch!(self, m => m.take_state_warning())
    }

    /// The bytes a row would have taken the state to, past the cap
    /// ([`OnlineModel::state_over_cap`]).
    pub fn state_over_cap(&self) -> Option<(u64, u64)> {
        dispatch!(self, m => m.state_over_cap())
    }

    /// The group's cap, set again on a load ([`OnlineModel::set_state_cap`]).
    pub fn set_state_cap(&mut self, cap: Option<u64>) {
        dispatch!(self, m => m.set_state_cap(cap))
    }

    /// The half-cap latch ([`OnlineModel::state_warned`]).
    pub fn state_warned(&self) -> bool {
        dispatch!(self, m => m.state_warned())
    }

    /// Set the half-cap latch ([`OnlineModel::mark_state_warned`]).
    pub fn mark_state_warned(&mut self) {
        dispatch!(self, m => m.mark_state_warned())
    }

    /// The bytes held and the cap ([`OnlineModel::held_state`]).
    pub fn held_state(&self) -> Option<(u64, u64)> {
        dispatch!(self, m => m.held_state())
    }

    /// The bytes a grown state holds ([`OnlineModel::grown_bytes`]).
    pub fn grown_bytes(&self) -> Option<u64> {
        dispatch!(self, m => m.grown_bytes())
    }

    /// The bytes the bank's total counts this model at, beyond a fresh
    /// group's: its grown state ([`Self::grown_bytes`]), which for `huber`,
    /// `quantile` and `sgd` counts their refit buffers as they hold their
    /// rows; else the state its cap refuses past ([`Self::held_state`]),
    /// and a refit's buffer of rows while it waits, at the most it holds,
    /// the figure `refit_budget` reserves (`glm`, `expectile`, `marginal`).
    pub fn counted_bytes(&self) -> u64 {
        if let Some(grown) = self.grown_bytes() {
            return grown;
        }
        let held = self.held_state();
        // The reservation first: a model with no refit allocates nothing.
        let reserved = if held.is_none() {
            self.refit_reservation() as u64
        } else {
            0
        };
        let refit = if reserved > 0 && self.refit_status().iter().any(|s| !s.done) {
            reserved
        } else {
            0
        };
        held.map_or(0, |(h, _)| h).saturating_add(refit)
    }

    /// A hard window's snapshots' bytes ([`OnlineModel::window_bytes`]).
    pub fn window_bytes(&self) -> u64 {
        dispatch!(self, m => m.window_bytes())
    }

    /// The most a row adds ([`OnlineModel::state_row_bytes`]).
    pub fn state_row_bytes(&self) -> Option<u64> {
        dispatch!(self, m => m.state_row_bytes())
    }

    /// Sliding clock-span occupancy bound ([`OnlineModel::state_clock_span`]).
    pub fn state_clock_span(&self) -> Option<rheon_core::ClockSpanBound> {
        dispatch!(self, m => m.state_clock_span())
    }

    /// Each target's own weight, for the per-target warmup
    /// ([`OnlineModel::target_n_eff_into`]).
    pub fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        dispatch!(self, m => m.target_n_eff_into(out))
    }

    /// Whether the `min_weight` floor reads Kish's size
    /// ([`OnlineModel::min_weight_kish`]).
    pub fn min_weight_kish(&self) -> bool {
        dispatch!(self, m => m.min_weight_kish())
    }

    /// Have the `min_weight` floor read Kish's size or the weight
    /// ([`OnlineModel::set_min_weight_kish`]).
    pub fn set_min_weight_kish(&mut self, on: bool) {
        dispatch!(self, m => m.set_min_weight_kish(on))
    }

    /// Each target's Kish size before the row where the floor reads it
    /// ([`OnlineModel::target_kish_into`]).
    pub fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        dispatch!(self, m => m.target_kish_into(out))
    }

    /// The noise gate's statistic per slot
    /// ([`OnlineModel::error_inflation_into`]); `false` for a model
    /// without one.
    pub fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        dispatch!(self, m => m.error_inflation_into(out))
    }

    /// The same for the noise gate at `limit` on the row `x`, `d_clock`
    /// after the last, where a bound may stand in below it
    /// ([`OnlineModel::error_inflation_gate_into`]).
    pub fn error_inflation_gate_into(
        &self,
        x: &[f64],
        d_clock: f64,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        dispatch!(self, m => m.error_inflation_gate_into(x, d_clock, out, limit))
    }

    /// The same for one row's features
    /// ([`OnlineModel::row_error_inflation_into`]).
    pub fn row_error_inflation_into(&self, x: &[f64], d_clock: f64, out: &mut Vec<f64>) -> bool {
        dispatch!(self, m => m.row_error_inflation_into(x, d_clock, out))
    }

    pub fn row_gram_leverage_into(
        &self,
        x: &[f64],
        d_clock: f64,
        need_vec: bool,
        h_unit: &mut Vec<f64>,
        g_inv_x: &mut Vec<f64>,
        diag_g_inv: &mut Vec<f64>,
    ) -> bool {
        dispatch!(self, m => m.row_gram_leverage_into(x, d_clock, need_vec, h_unit, g_inv_x, diag_g_inv))
    }

    /// The coefficients' sampling variances
    /// ([`OnlineModel::coef_variance`]).
    pub fn coef_variance(&self) -> Option<rheon_core::CoefVariance> {
        dispatch!(self, m => m.coef_variance())
    }

    /// Slot `slot`'s penalty at a weight sum `w`
    /// ([`OnlineModel::bread_penalty_into`]).
    pub fn bread_penalty_into(&self, slot: usize, w: f64, out: &mut Vec<f64>) -> bool {
        dispatch!(self, m => m.bread_penalty_into(slot, w, out))
    }

    /// Each coefficient's data share ([`OnlineModel::support_coef`]), laid
    /// out like [`Self::coefficients`].
    pub fn support_coef(&self) -> Option<Vec<Vec<f64>>> {
        dispatch!(self, m => m.support_coef())
    }

    /// Each coefficient's data share as one list, slot after slot, written
    /// over `out` ([`OnlineModel::support_coef_into`]); `false` where there
    /// is none.
    pub fn support_coef_into(&self, out: &mut Vec<f64>) -> bool {
        dispatch!(self, m => m.support_coef_into(out))
    }

    /// Per-target Kish effective sample size behind `support_coef` (used by
    /// the undecayed ridge-dominance notice).
    pub fn support_kish(&self) -> Option<Vec<Option<f64>>> {
        dispatch!(self, m => m.support_kish())
    }

    /// Whether the model is still in its own warm-up: a standardizing `sgd`
    /// or `pa` whose scaler has not switched the fit to the caller's units
    /// ([`rheon_core::Warmup`]). Every other model has none.
    pub fn scaler_warming(&self) -> bool {
        match self {
            AnyModel::Sgd(m) => m.scaler_warming(),
            AnyModel::Pa(m) => m.scaler_warming(),
            _ => false,
        }
    }

    /// Complete a read without the step with the model's report of why
    /// it withholds ([`rheon_core::OnlineModel::report_read`]): its own
    /// wait, the nulls it names from the read, and its targets' weights
    /// where the read gave none.
    pub fn report_read(&self, step: &mut rheon_core::Step) {
        dispatch!(self, m => m.report_read(step))
    }

    /// Per target, whether its predictions are withheld because its recent
    /// steps say the learning rate is past its stability bound: `sgd`'s
    /// gate (`rheon_core::Sgd::unstable_targets`), read from the state, so
    /// it names the prediction the next row makes; empty for every other
    /// model, which takes no gradient step of a rate the caller sets (task
    /// 278, D8), and for an `sgd` this build makes, whose step's rate is
    /// capped instead: only a state saved before the cap keeps the gate
    /// (review 584, M6-1).
    pub fn unstable_targets(&self) -> Vec<bool> {
        match self {
            AnyModel::Sgd(m) if m.unstable() => m.unstable_targets(),
            _ => Vec::new(),
        }
    }

    /// First `(d_clock, revert_half_life)` on which a `kalman` filter's
    /// reversion factor `2^(-2 d_clock / r)` underflowed to `0.0`, if any.
    pub fn kalman_revert_underflow(&self) -> Option<(f64, f64)> {
        match self {
            AnyModel::Kalman(m) => m.revert_underflow(),
            _ => None,
        }
    }

    /// What went wrong in a model's solves, counted (docs/PLAN.md §7):
    /// `ewridge` and `robust` count their jittered or failed factorizations,
    /// `lasso` its coordinate descents that ran out of sweeps, `ew_class` the
    /// rows whose scoring met a failed factorization, `hmm` the rows its
    /// filter could not evaluate, `bocpd` the rows whose predictive could
    /// not be, `kmeans` and `hmm` the seeding's Lloyd runs that stopped at
    /// their cap short of a fixed point (task 278, D7), and `robust`'s Huber
    /// and `sgd(loss="huber")` the targets whose refit of their first rows
    /// took every IRLS pass (task 278). Every other model reports 0 because
    /// it counts nothing, not because nothing can fail: `kalman` inverts an
    /// innovation variance, and `ew_cov` solves for `mahal` and
    /// `partial_corr` (review 2026-09-12, S8).
    /// The solves [`Self::solve_failures`] is drawn from, where the model
    /// counts them: `lasso`'s coordinate descents, one per target and path
    /// point of each solve (review 584, P7-4). `None` elsewhere.
    pub fn solve_attempts(&self) -> Option<u64> {
        match self {
            AnyModel::Lasso(m) => Some(m.solve_attempts),
            _ => None,
        }
    }

    /// The trees' and the rules' own changes on a drift since the model
    /// began, for `summary()`: `(n_replaced, n_dropped)`. `arf_*`'s trees
    /// replaced and `hat_*`'s subtrees replaced by their alternates are
    /// `n_replaced`; `amrules`' rules dropped, the default rule among them,
    /// are `n_dropped`. `None` where the model keeps no such
    /// count.
    pub fn drift_changes(&self) -> (Option<u64>, Option<u64>) {
        match self {
            AnyModel::HoeffdingTreeClassifier(m) => (
                m.cfg().alternates.is_some().then(|| m.alternate_counts().1),
                None,
            ),
            AnyModel::HoeffdingTreeRegressor(m) => (
                m.cfg().alternates.is_some().then(|| {
                    (0..m.cfg().n_targets)
                        .map(|t| m.alternate_counts(t).1)
                        .sum()
                }),
                None,
            ),
            AnyModel::ArfClassifier(m) => (Some(m.n_drifts_detected()), None),
            AnyModel::ArfRegressor(m) => (Some(m.n_drifts_detected()), None),
            AnyModel::OnlineBaggingClassifier(m) => (Some(m.n_drifts_detected()), None),
            AnyModel::OnlineBaggingRegressor(m) => (Some(m.n_drifts_detected()), None),
            AnyModel::OnlineBoostingClassifier(m) => (Some(m.n_drifts_detected()), None),
            AnyModel::HatClassifier(m) => (Some(m.n_switch_alternate_trees()), None),
            AnyModel::HatRegressor(m) => (Some(m.n_switch_alternate_trees()), None),
            AnyModel::AmRules(m) => (None, Some(m.n_drifts_detected())),
            _ => (None, None),
        }
    }

    /// The rows `fm` held back from its coefficients, a feature past its
    /// bound ([`rheon_core::Fm::rows_passed_over`]), for `summary()`; `None`
    /// for every other model.
    pub fn rows_passed_over(&self) -> Option<u64> {
        match self {
            AnyModel::Fm(m) => Some(m.rows_passed_over()),
            _ => None,
        }
    }

    /// The times `bocpd`'s likeliest run became one that `prune_below` alone
    /// would have dropped ([`rheon_core::Bocpd::n_recovered`]), for
    /// `summary()`; `None` for every other model.
    pub fn n_recovered(&self) -> Option<u64> {
        match self {
            AnyModel::Bocpd(m) => m.n_recovered(),
            _ => None,
        }
    }

    /// The rows on which `bocpd`'s `max_state_bytes` took a run its
    /// `max_break_date_error` would have kept ([`rheon_core::Bocpd::n_capped`]),
    /// for `summary()`; `None` for every other model.
    pub fn n_capped(&self) -> Option<u64> {
        match self {
            AnyModel::Bocpd(m) => m.n_capped(),
            _ => None,
        }
    }

    /// `tobit`'s rows per target by kind ([`rheon_core::Tobit::row_kinds`]),
    /// for `check()`; `None` for every other model.
    pub fn row_kinds(&self) -> Option<Vec<[u64; 5]>> {
        match self {
            AnyModel::Tobit(m) => Some(m.row_kinds().to_vec()),
            _ => None,
        }
    }

    pub fn solve_failures(&self) -> u64 {
        match self {
            AnyModel::EwRidge(m) => m.solve_failures,
            AnyModel::Lasso(m) => m.solve_failures,
            AnyModel::Robust(m) => m.solve_failures,
            AnyModel::EwClass(m) => m.solve_failures,
            AnyModel::Hmm(m) => m.solve_failures,
            AnyModel::Bocpd(m) => m.solve_failures,
            AnyModel::Glm(m) => m.solve_failures(),
            AnyModel::Multinomial(m) => m.solve_failures(),
            AnyModel::Ordinal(m) => m.solve_failures(),
            AnyModel::Expectile(m) => m.solve_failures(),
            AnyModel::Tobit(m) => m.solve_failures(),
            AnyModel::KMeans(m) => m.solve_failures,
            AnyModel::Sgd(m) => m.solve_failures(),
            AnyModel::Marginal(m) => m.solve_failures(),
            AnyModel::Rls(_)
            | AnyModel::Kalman(_)
            | AnyModel::Ftrl(_)
            | AnyModel::EwCov(_)
            | AnyModel::Pa(_)
            | AnyModel::Fm(_)
            | AnyModel::Holt(_)
            | AnyModel::Micro(_)
            | AnyModel::SeqTest(_)
            | AnyModel::Deco(_)
            | AnyModel::Rcov(_)
            | AnyModel::CorrChange(_)
            | AnyModel::Audit(_)
            // Every read it withholds is a row's, not a failure.
            | AnyModel::Hawkes(_)
            | AnyModel::Garch(_)
            | AnyModel::DistFit(_)
            | AnyModel::Dcc(_)
            | AnyModel::Realized(_)
            | AnyModel::PowerVariation(_)
            | AnyModel::TDigest(_)
            | AnyModel::DdSketch(_)
            | AnyModel::Isotonic(_)
            | AnyModel::Krls(_)
            | AnyModel::Dependence(_)
            // A neighborhood the RBF cannot pass through is withheld as
            // not identified, a condition of the rows, no failure.
            | AnyModel::KnnRegressor(_)
            | AnyModel::KnnClassifier(_)
            // A term it withholds is withheld by its condition, no failure.
            | AnyModel::EwmMoments(_) => 0,
            // The components are withheld, never failed: the rotation has no
            // factorization to fail.
            | AnyModel::Pca(_) => 0,
            // Each fit counts its own; none withholds a row as a failure.
            | AnyModel::Ar(_)
            | AnyModel::VectorAr(_)
            | AnyModel::Spectral(_)
            | AnyModel::HoeffdingTreeClassifier(_)
            | AnyModel::HoeffdingTreeRegressor(_)
            | AnyModel::AmfClassifier(_)
            | AnyModel::AmfRegressor(_)
            | AnyModel::HatClassifier(_)
            | AnyModel::HatRegressor(_)
            | AnyModel::ArfClassifier(_)
            | AnyModel::ArfRegressor(_)
            | AnyModel::OnlineBaggingClassifier(_)
            | AnyModel::OnlineBaggingRegressor(_)
            | AnyModel::OnlineBoostingClassifier(_)
            | AnyModel::SgtClassifier(_)
            | AnyModel::SgtRegressor(_)
            | AnyModel::AmRules(_)
            | AnyModel::Bandit(_)
            | AnyModel::HalfSpaceTrees(_)
            | AnyModel::RandomCutForest(_)
            | AnyModel::Sarima(_)
            | AnyModel::DynamicFactor(_)
            // A component its start cannot identify withholds the start, and
            // a factorization that fails scores no row: neither fails.
            | AnyModel::Gmm(_) => 0,
        }
    }

    pub fn n_outputs(&self) -> usize {
        dispatch!(self, m => m.n_outputs())
    }

    pub fn n_features(&self) -> usize {
        dispatch!(self, m => m.n_features())
    }

    pub fn n_targets(&self) -> usize {
        dispatch!(self, m => m.n_targets())
    }

    /// The accumulated weight behind the model as it stands: what the next
    /// row's `n_eff` field reports (before that row's update).
    pub fn n_eff(&self) -> f64 {
        dispatch!(self, m => m.n_eff())
    }

    /// Row `j` of [`Self::coefficients`] written into `dst`, where the
    /// model has that row and it is `dst`'s length: `true` then, and
    /// `false`, with `dst` untouched, otherwise. A `prior_from` parent's
    /// coefficients are read twice a row, so the kinds that can be one
    /// (`ModelKind::has_linear_feature_coef`) read the row in place, with
    /// nothing allocated; the rest go through [`Self::coefficients`].
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        let copy = |row: Option<&Vec<f64>>, dst: &mut [f64]| match row {
            Some(r) if r.len() == dst.len() => {
                dst.copy_from_slice(r);
                true
            }
            _ => false,
        };
        match self {
            AnyModel::EwRidge(m) => copy(m.coefficients().and_then(|b| b.get(j)), dst),
            AnyModel::Rls(m) => copy(m.coefficients().get(j), dst),
            // As the next row is served: `quantile`'s level in its intercept.
            AnyModel::Robust(m) => m.served_row_into(j, dst),
            // Flattened to (target x path point) rows, as `coefficients`.
            AnyModel::Lasso(m) => copy(
                m.coefficients()
                    .and_then(|b| b.iter().flat_map(|per_t| per_t.iter()).nth(j)),
                dst,
            ),
            AnyModel::Kalman(m) => m.coefficient_row_into(j, dst),
            AnyModel::Ftrl(m) => m.coefficient_row_into(j, dst),
            AnyModel::Sgd(m) => m.coefficient_row_into(j, dst),
            AnyModel::Pa(m) => m.coefficient_row_into(j, dst),
            AnyModel::Fm(m) => m.coefficient_row_into(j, dst),
            AnyModel::Glm(m) => m.coefficient_row_into(j, dst),
            AnyModel::Expectile(m) => m.coefficient_row_into(j, dst),
            AnyModel::Tobit(m) => m.coefficient_row_into(j, dst),
            _ => {
                #[cfg(test)]
                ROWS_THROUGH_COEFFICIENTS.with(|n| n.set(n.get() + 1));
                copy(
                    self.coefficients().as_ref().and_then(|rows| rows.get(j)),
                    dst,
                )
            }
        }
    }

    pub fn coefficients(&self) -> Option<Vec<Vec<f64>>> {
        match self {
            AnyModel::EwRidge(m) => m.coefficients().map(|b| b.to_vec()),
            AnyModel::Rls(m) => Some(m.coefficients().to_vec()),
            // Flattened to (target x path point) rows, matching the pred slots.
            AnyModel::Lasso(m) => m
                .coefficients()
                .map(|b| b.iter().flat_map(|per_t| per_t.iter().cloned()).collect()),
            AnyModel::Kalman(m) => Some(m.coefficients()),
            // As the next row is served: `quantile`'s level in its intercept.
            AnyModel::Robust(m) => m.coefficients().map(|b| {
                let mut rows = b.to_vec();
                for (slot, row) in rows.iter_mut().enumerate() {
                    m.served_row_into(slot, row);
                }
                rows
            }),
            AnyModel::Ftrl(m) => Some(m.coefficients()),
            // ew_cov has no coefficients: its outputs are the statistics.
            AnyModel::EwCov(_) => None,
            AnyModel::Sgd(m) => Some(m.coefficients()),
            AnyModel::Pa(m) => Some(m.coefficients().to_vec()),
            AnyModel::Glm(m) => Some(m.coefficients()),
            // Absent until a target has a fit.
            AnyModel::Expectile(m) => m.has_fit().then(|| m.coefficients()),
            // Each target's intercept, slopes and `σ`: absent until a
            // target has a fit, and NaN for a target still without one.
            AnyModel::Tobit(m) => m.has_fit().then(|| m.coefficients()),
            AnyModel::Holt(m) => Some(m.coefficients()),
            // The centres, k rows of p; absent until seeded.
            AnyModel::KMeans(m) => m.coefficients(),
            // Each component's weight, mean and packed covariance, one row
            // each; absent until the start.
            AnyModel::Gmm(m) => m.coefficients(),
            // micro: one row per potential summary -- ragged, and absent
            // until there is one.
            AnyModel::Micro(m) => m.coefficients(),
            // The class means, one row per class (NaN for a class not seen).
            AnyModel::EwClass(m) => Some(m.coefficients()),
            // seqtest has no coefficients: its outputs are the e-values and
            // the counts they are staked on.
            AnyModel::SeqTest(_) => None,
            // marginal has no coefficients and no outputs: its pairs are
            // read from the state by `Bank::marginal`.
            AnyModel::Marginal(_) => None,
            // The levels themselves, one row: `coef_fields` names one slot
            // per correlation value, term `rho`.
            AnyModel::Deco(m) => Some(vec![m.rho().to_vec()]),
            // rcov has no coefficients: its value is the block it emits at
            // the group's close.
            AnyModel::Rcov(_) => None,
            // The state means, one row per state, as `ew_class` reports its
            // class means.
            // With a target, each regime's coefficients then its variance.
            AnyModel::Hmm(m) => Some(
                (0..m.cfg().k)
                    .map(|s| m.regime_fit(s).unwrap_or_else(|| m.state_means(s).to_vec()))
                    .collect(),
            ),
            // corrchange has no coefficients: its outputs are the test.
            AnyModel::CorrChange(_) => None,
            // bocpd has none either: its value is the run-length posterior.
            AnyModel::Bocpd(_) => None,
            // audit has none: its value is what it counted, read by
            // `Bank::audit`.
            AnyModel::Audit(_) => None,
            // `μ` and the `α`s, one row per node: `coef_fields` names them.
            AnyModel::Hawkes(m) => Some(m.coefficients()),
            // Each target's process parameters, then its shape.
            AnyModel::Garch(m) => Some(m.coefficients()),
            // dist_fit has none: its fit is `loc` and `scale`, in its output.
            AnyModel::DistFit(_) => None,
            // `a`, `b` and the asymmetric model's `g`, one row; not a number
            // before a learned model's start.
            AnyModel::Dcc(m) => Some(vec![m.coefficients()]),
            // realized has none: its outputs are the estimators.
            AnyModel::Realized(_) => None,
            // pca has none: its components are its output fields.
            AnyModel::Pca(_) => None,
            // power_variation has none: its outputs are the terms.
            AnyModel::PowerVariation(_) => None,
            // tdigest has none: its value is the levels it reads.
            AnyModel::TDigest(_) | AnyModel::DdSketch(_) => None,
            // ewm_moments has none: its outputs are the terms.
            AnyModel::EwmMoments(_) => None,
            // The constant, the lags, then the features, one row per
            // target; absent until a target has a fit.
            AnyModel::Ar(m) => m.coefficients(),
            AnyModel::VectorAr(m) => m.coefficients(),
            // Its value is the power it reports per row.
            AnyModel::Spectral(_) => None,
            // Its fit is a curve, read at each row's feature.
            AnyModel::Isotonic(_) => None,
            // Its estimate is read from the neighbors, no coefficients.
            AnyModel::KnnRegressor(_) | AnyModel::KnnClassifier(_) => None,
            // Its dual weights grow with the dictionary and have no fixed term layout.
            AnyModel::Krls(_) => None,
            AnyModel::Dependence(_) => None,
            // Trees have no linear coefficients.
            AnyModel::HoeffdingTreeClassifier(_) | AnyModel::HoeffdingTreeRegressor(_) => None,
            AnyModel::AmfClassifier(_) | AnyModel::AmfRegressor(_) => None,
            AnyModel::HatClassifier(_)
            | AnyModel::HatRegressor(_)
            | AnyModel::ArfClassifier(_)
            | AnyModel::ArfRegressor(_)
            | AnyModel::OnlineBaggingClassifier(_)
            | AnyModel::OnlineBaggingRegressor(_)
            | AnyModel::OnlineBoostingClassifier(_) => None,
            AnyModel::SgtClassifier(_) | AnyModel::SgtRegressor(_) => None,
            AnyModel::AmRules(_) => None,
            AnyModel::Bandit(m) => Some(m.coefficients()),
            AnyModel::Fm(m) => Some(m.coefficients()),
            // Each class's intercept and slopes, centred over the classes;
            // absent until the fit is reported, as no fit is read before.
            AnyModel::Multinomial(m) => m.reports().then(|| m.coefficients()),
            // The slopes, then the thresholds, statsmodels' order; absent
            // until the start commits, as no fit is read before.
            AnyModel::Ordinal(m) => m.reports().then(|| m.coefficients()),
            AnyModel::HalfSpaceTrees(_) | AnyModel::RandomCutForest(_) => None,
            // Each target's parameters, statsmodels' order; not a number
            // for a target whose start is not accepted yet, and absent, as
            // `ar`'s, until some target's is: `coef` is null or complete.
            AnyModel::Sarima(m) => {
                let c = m.coefficients();
                c.iter().flatten().any(|v| !v.is_nan()).then_some(c)
            }
            // Each series' intercept, loadings and variance; absent until
            // the start is accepted.
            AnyModel::DynamicFactor(m) => m.started().then(|| m.coefficients()),
        }
    }

    pub fn state(&self) -> State {
        dispatch!(self, m => m.state())
    }

    /// The model's configuration as built, as JSON: what
    /// [`crate::resolved_defaults_in`] reads every model default from. Refused
    /// where the JSON would not read back as the configuration, so an
    /// infinity written as `null` cannot be pinned as one (`faithful_json`).
    pub fn cfg_json<C: crate::Codec>(&self) -> Result<serde_json::Value, String> {
        let mut v = dispatch!(self, m => crate::defaults::faithful_json::<C, _>(m.cfg()))?;
        // `ftrl`'s state writes `standardize` only when on, so that a state
        // without it keeps its bytes (PLAN 569); the resolved settings name
        // the default all the same.
        if let (AnyModel::Ftrl(m), Some(o)) = (self, v.as_object_mut()) {
            o.entry("standardize")
                .or_insert(serde_json::Value::Bool(m.cfg().standardize));
            o.entry("max_step").or_insert_with(|| {
                let c = m.effective_max_step();
                if c.is_finite() {
                    serde_json::json!(c)
                } else {
                    serde_json::json!("inf")
                }
            });
        }
        // `expectile`'s writes it only when off, its default on (PLAN 607).
        if let (AnyModel::Expectile(m), Some(o)) = (self, v.as_object_mut()) {
            o.entry("standardize")
                .or_insert(serde_json::Value::Bool(m.cfg().standardize));
        }
        Ok(v)
    }
}

#[cfg(test)]
mod counted_tests {
    use super::*;

    fn built(model: &str) -> AnyModel {
        let spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "targets": ["y"], "features": ["a", "b"],
                "half_life": 20.0, "model": {model}}}"#
        ))
        .unwrap();
        crate::stream::build::build_one_for(&spec, Decay::Halflife(20.0), 0).unwrap()
    }

    /// A model whose refit buffers rows is counted at the most the buffer
    /// holds while the refit waits, and at nothing once it has run or been
    /// given up (`glm` and `expectile`, which keep no grown state); a model
    /// with no refit is counted at its held state, none here.
    #[test]
    fn a_waiting_refits_buffer_is_counted_until_it_is_done() {
        for model in [
            r#"{"type": "glm"}"#,
            r#"{"type": "expectile", "expectile": 0.9}"#,
        ] {
            let mut m = built(model);
            let reserved = m.refit_reservation() as u64;
            assert!(reserved > 0, "{model}");
            assert!(m.refit_status().iter().any(|s| !s.done), "{model}");
            assert_eq!(m.counted_bytes(), reserved, "{model}");
            m.refit_give_up();
            assert!(m.refit_status().iter().all(|s| s.done), "{model}");
            assert!(m.refit_reservation() > 0, "{model}");
            assert_eq!(m.counted_bytes(), 0, "{model}");
        }
        for model in [
            r#"{"type": "marginal"}"#,
            r#"{"type": "ewridge", "ridge": 1.0}"#,
        ] {
            assert_eq!(built(model).counted_bytes(), 0, "{model}");
        }
    }
}

#[cfg(test)]
mod wrapper_tests;

/// For the tests: the calls of [`AnyModel::take_started_again`] on a kind
/// that never starts again. A row asks only a kind that may
/// ([`AnyModel::may_start_again`]), so this stays 0.
#[cfg(test)]
pub(super) static ASKED_IN_VAIN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// The coefficient rows this thread read through [`AnyModel::coefficients`],
    /// a copy of every row, for [`AnyModel::coefficient_row_into`].
    static ROWS_THROUGH_COEFFICIENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "any_model_row_tests.rs"]
mod row_tests;
