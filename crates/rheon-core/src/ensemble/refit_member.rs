//! The bases that refit each target's first rows from a buffer (`glm`,
//! `huber`, `quantile`, `expectile`, and `sgd` under the Huber loss), as
//! members of an online wrapper.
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
//! With the refit off `B` is 0 and the sketches grow from the first row, with
//! nothing they take the place of, so a member is at `full` throughout.
//!
//! **The room is a setting.** It is chosen where the base is built, to fit
//! a member's share beside `F` ([`refit_room`]), and is one of the settings
//! every member holds: a wrapper's cap that moves later does not resize it,
//! and a cap below `full` is refused.

use serde::Serialize;

use crate::ensemble::online_model_bytes;
use crate::model::OnlineModel;
use crate::{Expectile, Glm, HuberScale, Robust, RobustLoss, Sgd};

/// Beyond a buffer's or a sketch's numbers, the headers and counters the
/// encoding writes a target's with.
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

/// Whether `m` may still come to hold what [`refit_bytes`] counts: its refit
/// waits, or it has none and its sketches grow.
pub(crate) fn may_grow<M: RefitBase>(m: &M) -> bool {
    m.waits() || (m.room_bytes() == 0 && m.after_bytes() > 0)
}

/// The bytes of `n` sketches of `|e|`, each of whose buckets lies within
/// the MAD's band either side of its level.
fn mad_bytes(n: usize) -> u64 {
    sketch_bytes(n, 2 * 64 * u64::from(crate::MAD_BAND_OCTAVES) + 1)
}

/// The bytes of `n` sketches of `buckets` numbers.
fn sketch_bytes(n: usize, buckets: u64) -> u64 {
    (n as u64).saturating_mul(buckets.saturating_mul(9))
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
        /// `quantile` keeps two sketches a target, its scale's and its
        /// level's, each with a band on either sign of the residual.
        fn after_bytes(&self) -> u64 {
            let cfg = self.cfg();
            if cfg.huber_scale != HuberScale::Mad {
                return 0;
            }
            match cfg.loss {
                RobustLoss::Huber { .. } => mad_bytes(cfg.n_targets),
                RobustLoss::Quantile { .. } => sketch_bytes(
                    cfg.n_targets.saturating_mul(2),
                    2 * (2 * 32 * u64::from(crate::IQR_BAND_OCTAVES) + 1),
                ),
            }
        }
    },
    Sgd {
        /// Kept under the Huber loss at a MAD scale alone.
        fn after_bytes(&self) -> u64 {
            mad_bytes(self.mad_sketch().len())
        }
    },
);

/// The bytes a fresh member holds with nothing buffered (`F`).
pub(crate) fn sums_bytes<M: RefitBase>(m: &M) -> u64 {
    let mut bare = m.clone();
    bare.give_up();
    online_model_bytes(&bare)
}

/// `full` for a fresh member `m` (the module docs); 0 for one with neither
/// a buffer nor a sketch, whose settings fix its size (`sgd` under any loss
/// but the Huber).
pub(crate) fn refit_bytes<M: RefitBase>(m: &M) -> u64 {
    let room = m.room_bytes();
    if room == 0 && m.after_bytes() == 0 {
        return 0;
    }
    let buffer = room.saturating_add(room.div_ceil(8));
    let headers = (m.n_targets() as u64).saturating_mul(REFIT_HEADER_BYTES);
    sums_bytes(m)
        .saturating_add(buffer.max(m.after_bytes()))
        .saturating_add(headers)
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

#[cfg(test)]
mod bytes_tests;
