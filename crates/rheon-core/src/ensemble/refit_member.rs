//! The bases that refit each target's first rows from a buffer (`glm`,
//! `huber`, `quantile`, `expectile`), as members of an online wrapper.
//!
//! **What a member reserves.** Such a model holds its first rows until its
//! refit runs, so its largest state is not its state after learning: beside
//! the sums, a buffer of up to its room of rows, given back once the refit
//! commits, and under a MAD scale the residual sketches that take the
//! buffer's place, whose buckets the residuals place within a fixed band.
//! A bank holds that buffer to a `refit_budget` of its own; a wrapper holds
//! it inside each member's share of `max_state_bytes`, since any member may
//! be replaced by a fresh copy on a drift, at any row, and refit again:
//!
//! ```text
//! F       = the sums' bytes, with nothing buffered (a fresh copy, its refit given up)
//! full    = F + max(9/8 B, sketches at their widest)      B the room's bytes, 8 a number
//! ```
//!
//! with 9/8 the most the compact encoding writes a number at. A wrapper
//! counts a member at `full` while its refit waits, and every member under
//! drift detectors, so the state never passes the cap ([`refit_bytes`]).
//!
//! **The room is a setting.** It is chosen where the base is built, to fit
//! a member's share beside `F` ([`refit_room`]), and is one of the settings
//! every member holds: a wrapper's cap that moves later does not resize it,
//! and a cap below `full` is refused.

use serde::Serialize;

use crate::ensemble::online_model_bytes;
use crate::model::OnlineModel;
use crate::{Expectile, Glm, HuberScale, Robust, RobustLoss};

/// Beyond a buffer's numbers, the headers and counters the encoding writes
/// a target's refit with.
const REFIT_HEADER_BYTES: u64 = 256;

/// What a room set after the count adds to a member and to the template: the
/// cap and the row count it is written as, 9 bytes each at most.
const ROOM_SETTINGS_BYTES: u64 = 4 * 9;

/// A model with a refit of its first rows.
pub(crate) trait RefitBase: OnlineModel + Serialize + Clone {
    /// The bytes its buffers hold at most, 8 a number; 0 with the refit off.
    fn room_bytes(&self) -> u64;
    /// Whether a target's refit still waits for its rows.
    fn waits(&self) -> bool;
    /// Give up every refit that has not begun.
    fn give_up(&mut self);
    /// What the model's own cap takes beside a room: the cap that gives its
    /// buffers `room` bytes is `room` and this.
    fn beside_room(&self) -> u64 {
        0
    }
    /// The bytes that replace the buffers once the refit ran, at most.
    fn after_bytes(&self) -> u64 {
        0
    }
}

macro_rules! refit_base {
    ($($ty:ty $({ $($own:tt)* })?),* $(,)?) => {
        $(
            impl RefitBase for $ty {
                fn room_bytes(&self) -> u64 {
                    self.refit_reservation() as u64
                }
                fn waits(&self) -> bool {
                    self.refit_status().iter().any(|s| !s.done)
                }
                fn give_up(&mut self) {
                    self.refit_give_up();
                }
                $($($own)*)?
            }
        )*
    };
}

refit_base!(
    Glm,
    Expectile {
        fn beside_room(&self) -> u64 {
            self.cfg().sums_bytes()
        }
    },
    Robust {
        /// A sketch's buckets lie within its band either side of its level
        /// (either side of the median on each sign, for `quantile`'s).
        fn after_bytes(&self) -> u64 {
            let cfg = self.cfg();
            if cfg.huber_scale != HuberScale::Mad {
                return 0;
            }
            let buckets = match cfg.loss {
                RobustLoss::Huber { .. } => 2 * 64 * u64::from(crate::MAD_BAND_OCTAVES) + 1,
                RobustLoss::Quantile { .. } => 2 * (2 * 32 * u64::from(crate::IQR_BAND_OCTAVES) + 1),
            };
            (cfg.n_targets as u64).saturating_mul(buckets.saturating_mul(9))
        }
    },
);

/// The bytes a fresh member holds with nothing buffered (`F`).
pub(crate) fn sums_bytes<M: RefitBase>(m: &M) -> u64 {
    let mut bare = m.clone();
    bare.give_up();
    online_model_bytes(&bare)
}

/// `full` for a fresh member `m` (the module docs).
pub(crate) fn refit_bytes<M: RefitBase>(m: &M) -> u64 {
    let room = m.room_bytes();
    let buffer = if room == 0 {
        0
    } else {
        room.saturating_add(room.div_ceil(8))
            .saturating_add((m.n_targets() as u64).saturating_mul(REFIT_HEADER_BYTES))
    };
    sums_bytes(m).saturating_add(buffer.max(m.after_bytes()))
}

/// The `max_state_bytes` under which a fresh member `m` gives its buffers the
/// room a share of `share` bytes leaves them, 8 bytes a number.
pub(crate) fn refit_room<M: RefitBase>(m: &M, share: u64) -> u64 {
    let headers = (m.n_targets() as u64)
        .saturating_mul(REFIT_HEADER_BYTES)
        .saturating_add(ROOM_SETTINGS_BYTES);
    let room = share.saturating_sub(sums_bytes(m)).saturating_sub(headers) / 9 * 8;
    room.saturating_add(m.beside_room()).max(1)
}
