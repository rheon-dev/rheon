//! A saved state's cap, where this version counts more bytes for what it
//! holds than the one that saved it did. The cap a state carries was its
//! run's (`max_state_bytes` is a setting of the run, not of the fit), and a
//! restore holds the state to it before the caller's takes its place, so a
//! state saved within a few bytes of its cap would be refused for bytes no
//! row added. The loader asks for the bytes and lifts the cap first.
//!
//! **An online wrapper** holds its members' reserves to its cap at the
//! restore, and a base that refits its first rows was given all its share of
//! the cap left beside its sums ([`crate::ensemble`]'s refit members): a
//! field added to the base's saved form since is past the share by its own
//! bytes, at the default cap as at any other. Nor is a wrapper's count as it
//! is built a bound on its count as it runs, to some tens of bytes, so the
//! version that saved a wrapper at the least cap it took may count it past
//! that cap. So a wrapper is asked at every schema, its bases restored first.

use crate::{DEFAULT_STATE_BYTES, ModelState, State};

/// The first schema whose trees keep each leaf's squared weights, which
/// their reserve counts.
const LEAF_SQUARES_FROM_SCHEMA: u32 = 73;

impl State {
    /// The least cap that holds a tree saved before its leaves kept squared
    /// weights, as this version counts it: a tree grown to its cap then is
    /// past it now. So of an online wrapper whose reserve, as this version
    /// counts it, is past the cap it carries. `None` for any other state.
    pub fn outgrown_bytes(&self) -> Option<u64> {
        self.wrapper_past_cap().or_else(|| self.tree_bytes())
    }

    /// A tree's least cap ([`Self::outgrown_bytes`]).
    fn tree_bytes(&self) -> Option<u64> {
        if self.schema_version >= LEAF_SQUARES_FROM_SCHEMA {
            return None;
        }
        match &self.model {
            ModelState::HoeffdingTreeClassifier(m) => Some(m.reserved_bytes()),
            ModelState::HoeffdingTreeRegressor(m) => Some(m.least_cap()),
            _ => None,
        }
    }

    /// An online wrapper's reserve over its bases as they restore, where it
    /// is past the cap the wrapper carries. `None` too where a base does not
    /// restore: the load refuses it in its own words.
    fn wrapper_past_cap(&self) -> Option<u64> {
        let (need, cap) = match &self.model {
            ModelState::OnlineBaggingClassifier(m) => m.reserve_at(self.schema_version)?,
            ModelState::OnlineBaggingRegressor(m) => m.reserve_at(self.schema_version)?,
            ModelState::OnlineBoostingClassifier(m) => m.reserve_at(self.schema_version)?,
            _ => return None,
        };
        (need > cap).then_some(need)
    }

    /// Raises the cap the state carries to what this version counts it at,
    /// where that is more ([`Self::outgrown_bytes`]), and for the kinds of
    /// [`Self::lift_cap`] to the run's `cap` too. A wrapper is left at the
    /// least that holds it: its members keep the shares they grew under until
    /// the run's own cap is set.
    pub fn lift_outgrown(&mut self, cap: u64) {
        match self.wrapper_past_cap() {
            Some(need) => match &mut self.model {
                ModelState::OnlineBaggingClassifier(m) => m.lift_cap(need),
                ModelState::OnlineBaggingRegressor(m) => m.lift_cap(need),
                ModelState::OnlineBoostingClassifier(m) => m.lift_cap(need),
                _ => {}
            },
            None => {
                let need = self.tree_bytes().unwrap_or(0);
                self.lift_cap(cap.max(need));
            }
        }
    }

    /// Raises the cap the state carries to `to` where it is below, for the
    /// kinds whose settings a later version counts more bytes for; never
    /// lowers one.
    pub fn lift_cap(&mut self, to: u64) {
        let own = |cap: Option<u64>| cap.unwrap_or(DEFAULT_STATE_BYTES);
        macro_rules! lift {
            ($m:expr) => {
                if own($m.cfg.max_state_bytes) < to {
                    $m.cfg.max_state_bytes = Some(to);
                }
            };
        }
        match &mut self.model {
            ModelState::Expectile(m) => lift!(m),
            ModelState::Hawkes(m) => lift!(m),
            ModelState::Isotonic(m) => lift!(m),
            ModelState::Spectral(m) => lift!(m),
            ModelState::TDigest(m) => lift!(m),
            ModelState::HoeffdingTreeClassifier(m) => lift!(m),
            ModelState::HoeffdingTreeRegressor(m) => lift!(m),
            ModelState::Hmm(m) if own(m.cfg.max_state_bytes()) < to => {
                crate::OnlineModel::set_state_cap(&mut **m, Some(to));
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "outgrown_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "outgrown_caps_tests.rs"]
mod caps_tests;

#[cfg(test)]
#[path = "outgrown_wrapper_tests.rs"]
mod wrapper_tests;
