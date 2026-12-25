//! A saved state's cap, where this version counts more bytes for what it
//! holds than the one that saved it did. The cap a state carries was its
//! run's (`max_state_bytes` is a setting of the run, not of the fit), and a
//! restore holds the state to it before the caller's takes its place, so a
//! state saved within a few bytes of its cap would be refused for bytes no
//! row added. The loader asks for the bytes and lifts the cap first.

use crate::{DEFAULT_STATE_BYTES, ModelState, State};

/// The first schema whose trees keep each leaf's squared weights, which
/// their reserve counts.
const LEAF_SQUARES_FROM_SCHEMA: u32 = 73;

impl State {
    /// The least cap that holds a tree saved before its leaves kept squared
    /// weights, as this version counts it: a tree grown to its cap then is
    /// past it now. `None` for any other state.
    pub fn outgrown_bytes(&self) -> Option<u64> {
        if self.schema_version >= LEAF_SQUARES_FROM_SCHEMA {
            return None;
        }
        match &self.model {
            ModelState::HoeffdingTreeClassifier(m) => Some(m.reserved_bytes()),
            ModelState::HoeffdingTreeRegressor(m) => Some(m.least_cap()),
            _ => None,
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
