//! Each target's data shares, `support_coef` ([`super`]'s module docs).

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::SpdFactor;
use crate::model::Fit;

/// One solve's data shares for one target, taken when something reads them
/// (docs/PLAN.md task 116): `A⁻¹`'s diagonal is `O(k³)` and a solve runs
/// every few rows, so it waits for a `coef` row, the summary, a save or the
/// end of the stream's chunk, as `ewridge`'s does (tasks 140 and 265). The
/// arithmetic is the same whenever it runs.
#[derive(Debug, Clone)]
pub(super) struct PendingShares {
    pub(super) factor: SpdFactor,
    /// The ridge.
    pub(super) lam: f64,
    /// What a raised system's diagonal took besides ([`crate::solve::raises`]), a kept
    /// column at a time; empty, and unallocated, for a system solved as
    /// given.
    pub(super) raised: Vec<f64>,
    /// Whether the solve took a step of refinement against the ridge
    /// ([`SpdFactor::solve_refined`]), so that it holds back `(λA⁻¹)²` of the
    /// fit and not `λA⁻¹`.
    pub(super) refined: bool,
    /// Per kept column, in the factor's order, the coefficient slot its
    /// share goes to.
    pub(super) to: Vec<usize>,
    /// The coefficients a target has, and whether the first is an
    /// intercept.
    pub(super) k: usize,
    pub(super) intercept: bool,
    /// The fit's feature set, `None` for every feature: kept only under
    /// sets, so a plain solve allocates nothing for it. A base of `k`
    /// shares allocated at every solve, read or not, cost a 20-feature
    /// `huber` solve 3% (docs/PLAN.md task 272 (e), R5-4).
    pub(super) set: Option<Vec<usize>>,
    pub(super) shares: OnceLock<Vec<f64>>,
}

impl PendingShares {
    /// Write into `out` the shares before any column's: NaN in the
    /// intercept's slot, which is not a share, and in a slot outside the
    /// fit's feature set (`set`, `None` for every feature), which has no
    /// coefficient to share, as `ewridge`'s sets have it; and 0 elsewhere, a
    /// column the solve dropped having none of the data's.
    pub(super) fn fill_base(out: &mut [f64], intercept: bool, set: Option<&[usize]>) {
        let off = usize::from(intercept);
        out.fill(0.0);
        if let Some(set) = set {
            for (i, v) in out.iter_mut().enumerate().skip(off) {
                if !set.contains(&(i - off)) {
                    *v = f64::NAN;
                }
            }
        }
        if intercept && let Some(first) = out.first_mut() {
            *first = f64::NAN;
        }
    }

    /// `1 − λ_j (A⁻¹)_jj` for each kept column, `λ_j` the ridge and what the
    /// system was raised by there, in its slot ([`super`]'s module doc). Of a
    /// refined solve, `1 − λ² (A⁻²)_jj`.
    pub(super) fn shares(&self) -> &[f64] {
        self.shares.get_or_init(|| {
            let mut out = vec![0.0; self.k];
            Self::fill_base(&mut out, self.intercept, self.set.as_deref());
            let (n, lam) = (self.to.len(), self.lam);
            let inv = if self.refined {
                let mut sq = self.factor.inverse_squared_diagonal(n);
                // One `λ` here, the other below.
                sq.iter_mut().for_each(|v| *v *= lam);
                sq
            } else {
                self.factor.inverse_diagonal(n)
            };
            for (i, (&slot, inv)) in self.to.iter().zip(inv).enumerate() {
                // NaN in the base is no share: the intercept, which the
                // sum-scale system solves with the slopes.
                if !out[slot].is_nan() {
                    let lam = self.lam + self.raised.get(i).copied().unwrap_or(0.0);
                    out[slot] = (1.0 - lam * inv).clamp(0.0, 1.0);
                }
            }
            out
        })
    }
}

/// Each target's data shares (`support_coef`): the ones stored, and per
/// target the last solve's while nothing has read them. A save writes the
/// shares a read would give, as [`Fit`] writes a fit, and two are equal on
/// those values, by their bits (the intercept's is NaN).
#[derive(Debug, Clone, Default)]
pub(super) struct Shares {
    pub(super) stored: Vec<Vec<f64>>,
    pub(super) pending: Vec<Option<PendingShares>>,
}

impl Shares {
    /// `n` targets of `k` coefficients: NaN, no fit, for a target the
    /// table had no room for -- all of them before the first solve.
    pub(super) fn shape(&mut self, n: usize, k: usize) {
        if self.stored.len() != n || self.stored.iter().any(|v| v.len() != k) {
            self.stored = vec![vec![f64::NAN; k]; n];
        }
        if self.pending.len() != n {
            self.pending = vec![None; n];
        }
    }

    /// Target `j` has no fit, so no shares: NaN.
    pub(super) fn unfit(&mut self, j: usize) {
        self.stored[j].fill(f64::NAN);
        self.pending[j] = None;
    }

    /// Whether slot `j` has no shares: no fit, or one withheld
    /// ([`Robust::slot_ill`]).
    #[inline]
    pub(super) fn none_of(&self, j: usize) -> bool {
        self.pending.get(j).is_none_or(Option::is_none)
            && (self.stored.get(j)).is_some_and(|v| v.iter().all(|s| s.is_nan()))
    }

    /// Every target's shares, a pending solve's taken.
    pub(super) fn settled(&self) -> Vec<Vec<f64>> {
        self.stored
            .iter()
            .enumerate()
            .map(|(j, v)| match self.pending.get(j) {
                Some(Some(p)) => p.shares().to_vec(),
                _ => v.clone(),
            })
            .collect()
    }

    /// Store every pending solve's shares and drop its factor.
    pub(super) fn settle(&mut self) {
        if self.pending.iter().any(Option::is_some) {
            self.stored = self.settled();
            self.pending.iter_mut().for_each(|p| *p = None);
        }
    }
}

impl Serialize for Shares {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Fit(self.settled()).serialize(s)
    }
}

impl<'de> Deserialize<'de> for Shares {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let stored = Fit::<Vec<Vec<f64>>>::deserialize(d)?.0;
        let pending = vec![None; stored.len()];
        Ok(Self { stored, pending })
    }
}

impl PartialEq for Shares {
    fn eq(&self, other: &Self) -> bool {
        Fit(self.settled()) == Fit(other.settled())
    }
}
