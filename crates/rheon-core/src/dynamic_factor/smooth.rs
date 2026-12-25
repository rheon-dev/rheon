//! The fixed-lag smoother of [`super::DynamicFactor`]: on each learned row,
//! the factors of the row `L` learned rows back, given every row up to this
//! one.
//!
//! With `a_s`, `P_s` the filtered pair after row `s` and `a⁻`, `P⁻` the
//! prediction row `s + 1`'s update starts from, the Rauch-Tung-Striebel step
//! back is `m_s = c_s + J_s m_{s+1}` with `J_s = P_s Tᵀ (P⁻)⁻¹` and `c_s =
//! a_s − J_s a⁻`, started from the filter's mean at the row that emits. A
//! step reads only row `s`'s pair and the smoothed mean at `s + 1`, so `L`
//! steps back from `t` are the whole-prefix smoother's mean at `t − L`,
//! exactly, at given parameters. The ring keeps `(c_s, J_s)` and row `s`'s
//! clock label for the last `L` rows (`8 L (m + m²)` bytes and the labels),
//! and the pass back is `O(L m²)` a row. Where `P⁻` has no Cholesky factor
//! the step back cannot cross: `J_s = 0`, `c_s = a_s`. A break (a session
//! change, a capped gap) empties the ring, as it restarts the filter.
//!
//! Nothing is fed back: every prediction and every EM statistic is the
//! filter's, with the smoother or without it.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::filter::{Params, Shape, Work};
use crate::ClockValue;

/// One row's step back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slot {
    pub label: Option<ClockValue>,
    pub c: Vec<f64>,
    pub j: Vec<f64>,
}

/// The pass back's working space, and the gain's.
#[derive(Debug, Clone, Default)]
pub struct Back {
    mean: Vec<f64>,
    next: Vec<f64>,
    gain: super::start::Gain,
}

/// The ring and the labels it needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ring {
    pub lag: usize,
    pub slots: VecDeque<Slot>,
    /// The label of the row about to be stepped (`label_next`).
    pub next: Option<ClockValue>,
    /// The label of the last row filtered.
    pub prev: Option<ClockValue>,
    /// Whether a row has been filtered since the start or the last break:
    /// the next row's step links back to it.
    pub linked: bool,
}

impl Ring {
    pub fn new(lag: usize) -> Self {
        Self {
            lag,
            slots: VecDeque::new(),
            next: None,
            prev: None,
            linked: false,
        }
    }

    pub fn shaped(&self, s: &Shape) -> bool {
        self.lag >= 1
            && self.slots.len() <= self.lag
            && self
                .slots
                .iter()
                .all(|x| x.c.len() == s.m && x.j.len() == s.m * s.m)
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.linked = false;
    }

    /// Before row `t`'s update: link the last filtered pair `a`, `p` to the
    /// prediction in `w` (recomputed here at `prm`).
    pub fn link(
        &mut self,
        s: &Shape,
        prm: &Params,
        a: &[f64],
        p: &[f64],
        w: &mut Work,
        back: &mut Back,
    ) {
        if !self.linked {
            return;
        }
        let m = s.m;
        // The slot that leaves a full ring holds the one that enters.
        let mut slot = if self.slots.len() == self.lag {
            self.slots.pop_front()
        } else {
            None
        }
        .unwrap_or_else(|| Slot {
            label: None,
            c: Vec::with_capacity(m),
            j: Vec::with_capacity(m * m),
        });
        slot.label = self.prev;
        slot.c.clear();
        slot.c.extend_from_slice(a);
        if super::start::smoother_gain(s, prm, a, p, w, &mut back.gain, &mut slot.j) {
            for i in 0..m {
                slot.c[i] -= (0..m).map(|k| slot.j[i * m + k] * w.a_pred[k]).sum::<f64>();
            }
        } else {
            slot.j.clear();
            slot.j.resize(m * m, 0.0);
        }
        self.slots.push_back(slot);
    }

    /// `α ← α − e`, `e = [δ, …, δ]`, in every slot: with each smoothed mean
    /// moved by `e`, `m_s = c_s + J_s m_{s+1}` holds for `c_s − (I − J_s) e`.
    pub fn shift(&mut self, s: &Shape, delta: &[f64]) {
        for slot in &mut self.slots {
            for (i, (c, j)) in slot.c.iter_mut().zip(slot.j.chunks_exact(s.m)).enumerate() {
                let je: f64 = j.iter().enumerate().map(|(k, v)| v * delta[k % s.r]).sum();
                *c -= delta[i % s.r] - je;
            }
        }
    }

    /// After row `t`'s update to `a`: the smoothed factors of the oldest
    /// slot into `out` (`r` of them) and its label, once the ring is full;
    /// `None` before.
    pub fn back(
        &self,
        s: &Shape,
        a: &[f64],
        out: &mut [f64],
        w: &mut Back,
    ) -> Option<Option<ClockValue>> {
        if self.slots.len() < self.lag {
            return None;
        }
        let m = s.m;
        let (mean, next) = (&mut w.mean, &mut w.next);
        mean.clear();
        mean.extend_from_slice(a);
        next.clear();
        next.resize(m, 0.0);
        for slot in self.slots.iter().rev() {
            for (i, nx) in next.iter_mut().enumerate() {
                *nx = slot.c[i] + (0..m).map(|k| slot.j[i * m + k] * mean[k]).sum::<f64>();
            }
            std::mem::swap(mean, next);
        }
        out[..s.r].copy_from_slice(&mean[..s.r]);
        self.slots.front().map(|x| x.label)
    }

    /// The row just filtered becomes the one the next links to.
    pub fn filtered(&mut self) {
        self.prev = self.next;
        self.linked = true;
    }
}
