//! How much of a tube's spread is rows that repeat the row before them
//! ([`super`]'s module docs, *A target that mostly repeats one value*).
//!
//! Per target, the last value learned and the weight of the rows in memory
//! that repeated the one before them, on the spread's own decay:
//!
//! ```text
//! R' = λ·R + w     where the row's y is the last one learned
//! R' = λ·R         where it is not, the first row among them
//! ```
//!
//! and the rows mostly repeat where `R > W/2`, `W` being the weight of them
//! all. That is the condition itself and no setting: where one value has more
//! than half the weight the median is that value, half of all deviations from
//! it are 0, and every scale that sets far rows aside reads 0 with them.
//! Nothing else in the stream says what its spread is but the rows off the
//! value, and a clamp would call those wild.
//!
//! The repeats are counted and not the rows at the commonest value, which a
//! pass of one row at a time does not know. At random a target that holds one
//! value on a share `p` of its rows repeats itself on `p²`, so it is over
//! half from `p = 0.71`; in runs, sooner.
//!
//! A row without the target ages the weight as it ages the memory, and one of
//! weight 0 does neither; the row before it is still the last one learned.
//! Two sides within [`TIE`] of the memory are a tie, and a tie is no
//! majority: added up in another unit of weight it would fall either way.
//!
//! **What is saved**: the last value of every target that has learned a row,
//! for whether the next one repeats it turns on it, and no other number of
//! the state says what it was; and `R` only where it is above 0, so a target
//! that never repeats writes the one number.
//!
//! A state saved before schema 78 has neither. At its next row that teaches,
//! the rows before it are taken to repeat by half, which is a tie, and the
//! rows from there on decide.

use serde::{Deserialize, Serialize};

use super::TIE;
use crate::EwDiag;

/// One target's last value learned, NaN before one, and `R` (the module docs).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(from = "Vec<Option<f64>>", into = "Vec<Option<f64>>")]
pub(super) struct Repeat {
    last: f64,
    weight: f64,
}

/// As they are saved, where no row yet is equal to itself.
impl PartialEq for Repeat {
    fn eq(&self, other: &Self) -> bool {
        Vec::from(*self) == Vec::from(*other)
    }
}

/// What [`Vec::from`] never writes has a weight of NaN, which
/// [`Repeats::fits`] refuses.
impl From<Vec<Option<f64>>> for Repeat {
    fn from(saved: Vec<Option<f64>>) -> Self {
        let (last, weight) = match saved[..] {
            [] => (None, 0.0),
            [Some(last)] => (Some(last), 0.0),
            [last, Some(weight)] if weight > 0.0 => (last, weight),
            _ => (None, f64::NAN),
        };
        let finite = last.is_none_or(f64::is_finite);
        Self {
            last: last.unwrap_or(f64::NAN),
            weight: if finite { weight } else { f64::NAN },
        }
    }
}

/// `[]` before a first row, `[last]` where none repeats, and `[last, R]`.
impl From<Repeat> for Vec<Option<f64>> {
    fn from(r: Repeat) -> Self {
        let last = (!r.last.is_nan()).then_some(r.last);
        if r.weight > 0.0 {
            vec![last, Some(r.weight)]
        } else {
            last.into_iter().map(Some).collect()
        }
    }
}

/// `weight` after a step, and 0 once it is under the normal floats: it would
/// stay at the least one for good, where it weighs nothing beside the memory.
#[inline]
fn aged(weight: f64, lam: f64) -> f64 {
    let weight = lam * weight;
    if weight < f64::MIN_POSITIVE {
        0.0
    } else {
        weight
    }
}

impl Repeat {
    /// Learns the row `y` at weight `w`, and gives `R` as it stood before:
    /// whether the rows before it mostly repeat is [`mostly_repeat`]'s, asked
    /// of a far row alone.
    #[inline]
    pub(super) fn learn(&mut self, y: f64, lam: f64, w: f64) -> f64 {
        let before = self.weight;
        if y == self.last {
            self.weight = aged(before, lam) + w;
        } else {
            self.last = y;
            if before > 0.0 {
                self.weight = aged(before, lam);
            }
        }
        before
    }

    /// The clock's step for a row that teaches the target nothing; `R` as it
    /// stood before.
    pub(super) fn age(&mut self, lam: f64) -> f64 {
        let before = self.weight;
        self.weight = aged(before, lam);
        before
    }
}

/// Whether rows of weight `memory`, `repeats` of it in rows that repeat the
/// one before them, mostly repeat.
#[inline]
pub(crate) fn mostly_repeat(repeats: f64, memory: f64) -> bool {
    2.0 * repeats > (1.0 + TIE) * memory
}

/// [`Repeat`] per target of a model that draws a tube: none before its first
/// row, nor in a state saved before schema 78 until its next, and none under
/// another loss.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct Repeats(Vec<Repeat>);

impl Repeats {
    /// The count's start, each target's from the rows its spread holds: none
    /// in a new stream, and otherwise a tie (the module docs).
    pub(super) fn start(spreads: &[EwDiag]) -> Self {
        let of = |s: &EwDiag| Repeat {
            last: f64::NAN,
            weight: 0.5 * s.n_eff(),
        };
        Self(spreads.iter().map(of).collect())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Target `j`'s, where there are any.
    #[inline]
    pub(super) fn of(&mut self, j: usize) -> Option<&mut Repeat> {
        self.0.get_mut(j)
    }

    /// Whether these are ones a stream of `n_targets` writes, or none.
    pub(crate) fn fits(&self, n_targets: usize) -> bool {
        let written = |r: &Repeat| r.weight.is_finite();
        self.is_empty() || (self.0.len() == n_targets && self.0.iter().all(written))
    }

    /// The most bytes these have yet to add to a saved state of `n_targets`,
    /// their field `name` with them.
    pub(crate) fn unheld_bytes(&self, n_targets: usize, name: &str) -> u64 {
        let full = Repeat {
            last: 1.0,
            weight: 1.0,
        };
        let most = crate::encoded_len::encoded_len_bound(&Self(vec![full; n_targets]));
        if self.is_empty() {
            most.saturating_add(crate::encoded_len::encoded_len_bound(name))
        } else {
            most.saturating_sub(crate::encoded_len::encoded_len_bound(self))
        }
    }
}

#[cfg(test)]
#[path = "repeats_tests.rs"]
mod tests;
