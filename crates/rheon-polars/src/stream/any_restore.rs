//! `AnyModel`'s restore from a saved state.

use rheon_core::{ModelState, State, StateError};

use super::*;

impl AnyModel {
    pub fn restore(s: &State) -> Result<Self, StateError> {
        Self::restore_owned(s.clone())
    }

    /// [`Self::restore`] taking the state: `ewridge` and `ew_cov` move their
    /// model out of it, where the others copy it as `restore` does.
    pub fn restore_owned(s: State) -> Result<Self, StateError> {
        match &s.model {
            ModelState::EwRidge(_) => Ok(AnyModel::EwRidge(Box::new(EwRidge::restore_owned(s)?))),
            ModelState::EwCovModel(_) => {
                Ok(AnyModel::EwCov(Box::new(EwCovModel::restore_owned(s)?)))
            }
            _ => Self::restore_cloned(&s),
        }
    }

    fn restore_cloned(s: &State) -> Result<Self, StateError> {
        match &s.model {
            ModelState::EwRidge(_) => Ok(AnyModel::EwRidge(Box::new(EwRidge::restore(s)?))),
            ModelState::Rls(_) => Ok(AnyModel::Rls(Box::new(Rls::restore(s)?))),
            ModelState::Lasso(_) => Ok(AnyModel::Lasso(Box::new(Lasso::restore(s)?))),
            ModelState::Kalman(_) => Ok(AnyModel::Kalman(Box::new(Kalman::restore(s)?))),
            ModelState::Robust(_) => Ok(AnyModel::Robust(Box::new(Robust::restore(s)?))),
            ModelState::Ftrl(_) => Ok(AnyModel::Ftrl(Box::new(Ftrl::restore(s)?))),
            ModelState::EwCovModel(_) => Ok(AnyModel::EwCov(Box::new(EwCovModel::restore(s)?))),
            ModelState::Sgd(_) => Ok(AnyModel::Sgd(Box::new(Sgd::restore(s)?))),
            ModelState::Pa(_) => Ok(AnyModel::Pa(Box::new(Pa::restore(s)?))),
            ModelState::Holt(_) => Ok(AnyModel::Holt(Box::new(Holt::restore(s)?))),
            ModelState::KMeans(_) => Ok(AnyModel::KMeans(Box::new(KMeans::restore(s)?))),
            ModelState::Gmm(_) => Ok(AnyModel::Gmm(Box::new(rheon_core::Gmm::restore(s)?))),
            ModelState::Micro(_) => Ok(AnyModel::Micro(Box::new(Micro::restore(s)?))),
            ModelState::EwClass(_) => Ok(AnyModel::EwClass(Box::new(EwClass::restore(s)?))),
            ModelState::SeqTest(_) => Ok(AnyModel::SeqTest(Box::new(SeqTest::restore(s)?))),
            ModelState::Marginal(_) => Ok(AnyModel::Marginal(Box::new(Marginal::restore(s)?))),
            ModelState::Deco(_) => Ok(AnyModel::Deco(Box::new(Deco::restore(s)?))),
            ModelState::Rcov(_) => Ok(AnyModel::Rcov(Box::new(Rcov::restore(s)?))),
            ModelState::Hmm(_) => Ok(AnyModel::Hmm(Box::new(Hmm::restore(s)?))),
            ModelState::CorrChange(_) => {
                Ok(AnyModel::CorrChange(Box::new(CorrChange::restore(s)?)))
            }
            ModelState::Bocpd(_) => Ok(AnyModel::Bocpd(Box::new(Bocpd::restore(s)?))),
            ModelState::Audit(_) => Ok(AnyModel::Audit(Box::new(rheon_core::Audit::restore(s)?))),
            ModelState::Glm(_) => Ok(AnyModel::Glm(Box::new(rheon_core::Glm::restore(s)?))),
            ModelState::Expectile(_) => Ok(AnyModel::Expectile(Box::new(
                rheon_core::Expectile::restore(s)?,
            ))),
            ModelState::Hawkes(_) => {
                Ok(AnyModel::Hawkes(Box::new(rheon_core::Hawkes::restore(s)?)))
            }
            ModelState::Garch(_) => Ok(AnyModel::Garch(Box::new(rheon_core::Garch::restore(s)?))),
            ModelState::DistFit(_) => Ok(AnyModel::DistFit(Box::new(DistFitRows::restore(s)?))),
            ModelState::Dcc(_) => Ok(AnyModel::Dcc(Box::new(rheon_core::Dcc::restore(s)?))),
            ModelState::Realized(_) => Ok(AnyModel::Realized(Box::new(
                rheon_core::Realized::restore(s)?,
            ))),
            ModelState::StreamPca(_) => {
                Ok(AnyModel::Pca(Box::new(rheon_core::StreamPca::restore(s)?)))
            }
            ModelState::PowerVariation(_) => Ok(AnyModel::PowerVariation(Box::new(
                rheon_core::PowerVariation::restore(s)?,
            ))),
            ModelState::TDigest(_) => Ok(AnyModel::TDigest(Box::new(
                rheon_core::TDigestModel::restore(s)?,
            ))),
            ModelState::KnnRegressor(_) => Ok(AnyModel::KnnRegressor(Box::new(
                rheon_core::KnnRegressor::restore(s)?,
            ))),
            ModelState::KnnClassifier(_) => Ok(AnyModel::KnnClassifier(Box::new(
                rheon_core::KnnClassifier::restore(s)?,
            ))),
            ModelState::Isotonic(_) => Ok(AnyModel::Isotonic(Box::new(
                rheon_core::Isotonic::restore(s)?,
            ))),
            ModelState::DdSketch(_) => Ok(AnyModel::DdSketch(Box::new(
                rheon_core::DdSketchModel::restore(s)?,
            ))),
            ModelState::EwmMoments(_) => Ok(AnyModel::EwmMoments(Box::new(
                rheon_core::EwmMoments::restore(s)?,
            ))),
            ModelState::Ar(_) => Ok(AnyModel::Ar(Box::new(rheon_core::Ar::restore(s)?))),
            ModelState::VectorAr(_) => Ok(AnyModel::VectorAr(Box::new(
                rheon_core::VectorAr::restore(s)?,
            ))),
            ModelState::Spectral(_) => Ok(AnyModel::Spectral(Box::new(
                rheon_core::Spectral::restore(s)?,
            ))),
            ModelState::Krls(_) => Ok(AnyModel::Krls(Box::new(rheon_core::Krls::restore(s)?))),
            ModelState::Dependence(_) => Ok(AnyModel::Dependence(Box::new(
                rheon_core::Dependence::restore(s)?,
            ))),
            ModelState::HoeffdingTreeClassifier(_) => Ok(AnyModel::HoeffdingTreeClassifier(
                Box::new(rheon_core::HoeffdingTreeClassifier::restore(s)?),
            )),
            ModelState::HoeffdingTreeRegressor(_) => Ok(AnyModel::HoeffdingTreeRegressor(
                Box::new(rheon_core::HoeffdingTreeRegressor::restore(s)?),
            )),
            ModelState::AmfClassifier(_) => Ok(AnyModel::AmfClassifier(Box::new(
                rheon_core::AmfClassifier::restore(s)?,
            ))),
            ModelState::AmfRegressor(_) => Ok(AnyModel::AmfRegressor(Box::new(
                rheon_core::AmfRegressor::restore(s)?,
            ))),
            ModelState::HatClassifier(_) => Ok(AnyModel::HatClassifier(Box::new(
                rheon_core::HatClassifier::restore(s)?,
            ))),
            ModelState::HatRegressor(_) => Ok(AnyModel::HatRegressor(Box::new(
                rheon_core::HatRegressor::restore(s)?,
            ))),
            ModelState::ArfClassifier(_) => Ok(AnyModel::ArfClassifier(Box::new(
                rheon_core::ArfClassifier::restore(s)?,
            ))),
            ModelState::ArfRegressor(_) => Ok(AnyModel::ArfRegressor(Box::new(
                rheon_core::ArfRegressor::restore(s)?,
            ))),
            ModelState::OnlineBaggingClassifier(_) => {
                Ok(AnyModel::OnlineBaggingClassifier(Box::new(
                    <rheon_core::BaggingClassifierModel as rheon_core::OnlineModel>::restore(s)?,
                )))
            }
            ModelState::OnlineBaggingRegressor(_) => {
                Ok(AnyModel::OnlineBaggingRegressor(Box::new(
                    <rheon_core::BaggingRegressorModel as rheon_core::OnlineModel>::restore(s)?,
                )))
            }
            ModelState::OnlineBoostingClassifier(_) => {
                Ok(AnyModel::OnlineBoostingClassifier(Box::new(
                    <rheon_core::BoostingClassifierModel as rheon_core::OnlineModel>::restore(s)?,
                )))
            }
            ModelState::SgtClassifier(_) => Ok(AnyModel::SgtClassifier(Box::new(
                rheon_core::SgtClassifier::restore(s)?,
            ))),
            ModelState::SgtRegressor(_) => Ok(AnyModel::SgtRegressor(Box::new(
                rheon_core::SgtRegressor::restore(s)?,
            ))),
            ModelState::AmRules(_) => Ok(AnyModel::AmRules(Box::new(
                rheon_core::AmRules::restore(s)?,
            ))),
            ModelState::Fm(_) => Ok(AnyModel::Fm(Box::new(rheon_core::Fm::restore(s)?))),
            ModelState::Multinomial(_) => Ok(AnyModel::Multinomial(Box::new(
                rheon_core::Multinomial::restore(s)?,
            ))),
            ModelState::Ordinal(_) => Ok(AnyModel::Ordinal(Box::new(
                rheon_core::Ordinal::restore(s)?,
            ))),
            ModelState::Bandit(_) => {
                Ok(AnyModel::Bandit(Box::new(rheon_core::Bandit::restore(s)?)))
            }
            ModelState::HalfSpaceTrees(_) => Ok(AnyModel::HalfSpaceTrees(Box::new(
                rheon_core::HalfSpaceTrees::restore(s)?,
            ))),
            ModelState::RandomCutForest(_) => Ok(AnyModel::RandomCutForest(Box::new(
                rheon_core::RandomCutForest::restore(s)?,
            ))),
            ModelState::DynamicFactor(_) => Ok(AnyModel::DynamicFactor(Box::new(
                rheon_core::DynamicFactor::restore(s)?,
            ))),
            ModelState::Tobit(_) => Ok(AnyModel::Tobit(Box::new(rheon_core::Tobit::restore(s)?))),
            ModelState::Sarima(_) => {
                Ok(AnyModel::Sarima(Box::new(rheon_core::Sarima::restore(s)?)))
            }
            // A kind only rheon-core builds, such as `ew_cov`'s bare running
            // sums: its name is the code's, so the message does not print it.
            _ => Err(StateError::Invalid(format!(
                "it is damaged, since it holds a model of a kind no spec builds. {}",
                rheon_core::DAMAGED
            ))),
        }
    }
}
