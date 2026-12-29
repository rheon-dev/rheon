//! What the last solve of an [`EwRidge`] left to be read: the systems kept
//! for a row's leverage ([`System`]), and the readiness statistics
//! ([`Readiness`]), a solve's shares held back until something reads them
//! ([`Pending`]).

use super::*;

/// One solved system, kept so a row's leverage can be read against the
/// factor its fit came from (docs/WARMUP-AND-CONVERGENCE.md §2.1): the
/// ridged, normalised sub-block the solve factorized, and how a feature row
/// is mapped into its space.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct System {
    /// Row-major `kk × kk`, as the solve formed it, what a refused system
    /// was raised by excluded ([`Solved::raise`]); the factor is rebuilt from
    /// it on load, raised again where it was.
    /// Symmetric, and kept as its lower triangle, the one the
    /// factorization reads, formed alone by the solve ([`Solved::a`]) and
    /// mirrored here: a system a build before task 294 saved, its upper
    /// triangle read from the co-moments' own, loads as its lower triangle
    /// mirrored, as the co-moments do ([`crate::LowerTriangle`]).
    pub(super) a: crate::LowerTriangle,
    /// The accumulator index (`z` slot) of each kept column.
    pub(super) z: Vec<usize>,
    /// The scale each kept column is divided by, and the mean subtracted.
    pub(super) s: Vec<f64>,
    pub(super) mean: Vec<f64>,
    /// Centred, the intercept eliminated: its share of the leverage is then
    /// the 1 of the mean.
    pub(super) centred: bool,
    /// See [`Solved::scale`]. The Gram the system was solved from was a
    /// field here, written at every solve and read nowhere; it left the
    /// state at schema 38 (review round 4, CA11).
    pub(super) scale: f64,
    #[serde(skip)]
    pub(super) inv_diag: CachedInvDiag,
    /// `tr(A⁻¹)`, the identification rule's screen, read once a solve.
    #[serde(skip)]
    pub(super) trace: CachedTrace,
    /// Shrunk intercept leverage share `W_j / (W_j + tau)` when a centred
    /// solve pools the intercept under `prior_weight`; omitted when `None`
    /// (`1.0`, preserving pre-existing state bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) intercept_weight: Option<f64>,
    /// The columns the standardiser dropped as constant, each its
    /// accumulator index and the value it held ([`Solved::flat`]): a row
    /// off that value is off the rows' span, which no form against `a`
    /// sees. Omitted when empty, as it is in every state saved before it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) flat: Vec<(usize, f64)>,
    /// The prior weight the solve added, `τ m_j`
    /// ([`EwRidge::prior_tau`]), where it is not `prior_weight` itself: the
    /// rows' mean weight moves on with the rows after the solve, and a
    /// read between solves takes this much prior back out of `a`
    /// ([`EwRidge::prior_gram_read`]). Saved, since a state saved between
    /// solves is read against this system once loaded. Omitted when `None`,
    /// as it is while every weight has been 0 or 1, and in every state saved
    /// before it, whose prior was `prior_weight` whatever the weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) prior_tau: Option<f64>,
}

crate::clone_fields!(System {
    a,
    z,
    s,
    mean,
    centred,
    scale,
    inv_diag,
    trace,
    intercept_weight,
    flat,
    prior_tau
});

/// Boxed vector of kept systems (`Option<Box<Vec<Option<System>>>>`) so fits
/// with `keep_factor = false` pay 8 B inline instead of 24 B while keeping the
/// exact wire encoding (`[]` when empty) and slice API.
#[derive(Default)]
#[allow(clippy::box_collection)]
pub(super) struct Systems(pub(super) Option<Box<Vec<Option<System>>>>);

impl Systems {
    #[inline]
    pub(super) fn as_slice(&self) -> &[Option<System>] {
        self.0.as_deref().map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(super) fn vec_mut(&mut self) -> &mut Vec<Option<System>> {
        self.0.get_or_insert_with(Box::default)
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.0 = None;
    }
}

impl std::ops::Deref for Systems {
    type Target = [Option<System>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for Systems {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_deref_mut().map_or(&mut [], Vec::as_mut_slice)
    }
}

impl std::fmt::Debug for Systems {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl Clone for Systems {
    fn clone(&self) -> Self {
        match self.0.as_deref() {
            Some(v) if !v.is_empty() => Self(Some(Box::new(v.clone()))),
            _ => Self(None),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        match (&mut self.0, source.0.as_deref()) {
            (Some(dst), Some(src)) if !src.is_empty() => (**dst).clone_from(src),
            (dst, Some(src)) if !src.is_empty() => *dst = Some(Box::new(src.clone())),
            (dst, _) => *dst = None,
        }
    }
}

impl PartialEq for Systems {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Serialize for Systems {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Systems {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = Vec::<Option<System>>::deserialize(deserializer)?;
        Ok(if v.is_empty() {
            Self(None)
        } else {
            Self(Some(Box::new(v)))
        })
    }
}

/// Model-local hollowed `Arc<Pending>` pool: same `Kept` semantics (not state,
/// ignored by `Clone`/`PartialEq`/`Debug`), plus `is_some()` so
/// `settle_readiness` and `solve_in` can transfer the box to/from `SOLVE_BUFS`
/// without allocating on an empty slot.
#[derive(Default)]
pub(super) struct KeptSpare(pub(super) Option<Box<Spare>>);

impl KeptSpare {
    #[inline]
    pub(super) fn is_some(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub(super) fn get(&mut self) -> &mut Spare {
        self.0.get_or_insert_with(Box::default)
    }

    #[inline]
    pub(super) fn take(&mut self) -> Self {
        Self(self.0.take())
    }
}

impl Clone for KeptSpare {
    fn clone(&self) -> Self {
        Self(None)
    }

    fn clone_from(&mut self, _: &Self) {}
}

impl PartialEq for KeptSpare {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for KeptSpare {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Kept")
    }
}

/// What the last solve left for the readiness statistics
/// (docs/WARMUP-AND-CONVERGENCE.md §2): per output slot (target-major, then
/// combo), the effective degrees of freedom the fit used and each
/// coefficient's data share; and, under `keep_factor`, the systems the
/// per-row leverage is read against.
#[derive(Debug, Serialize, Deserialize, Default)]
pub(super) struct Readiness {
    /// Per slot: an eliminated intercept counts 1, each kept slope its share.
    #[serde(default, with = "crate::humanfloat::vec_f64_or_tag")]
    pub(super) edf: Vec<f64>,
    /// Per slot, `k_total` long: NaN in the intercept slot and outside the
    /// slot's feature set, 0 for a column the standardiser dropped. Tagged
    /// in the human-readable export, since the intercept's NaN is the rule.
    #[serde(default, with = "crate::humanfloat::vec_vec_f64_or_tag")]
    pub(super) support: Vec<Vec<f64>>,
    /// Per `(gram, combo)`, `gram * n_combos + combo`; empty unless kept.
    pub(super) systems: Systems,
    /// Per slot, its index into `systems`.
    pub(super) system_of: Vec<usize>,
    /// Per slot, the last solve, until something reads its shares or the
    /// stream's chunk is done: while one is here, it is the slot's `edf`
    /// and `support`, computed on the first read, and the two stored above
    /// are an earlier solve's. Not state: a save writes the shares it would
    /// give (`serialize_settled`), and once a stream's rows of a chunk are
    /// learned the bank stores them and drops the factor
    /// ([`Readiness::settle`], through [`EwRidge::settle_readiness`]), so
    /// the memory lasts only while a stream's chunk runs (docs/PLAN.md
    /// tasks 140 and 265).
    #[serde(skip)]
    pub(super) pending: Vec<Option<Arc<Pending>>>,
    /// Pending solves nothing holds any more, emptied of their factors and
    /// kept to be written over by the next solve's ([`Spare`]). Not state.
    #[serde(skip)]
    pub(super) spare: KeptSpare,
}

crate::clone_fields!(Readiness {
    edf,
    support,
    systems,
    system_of,
    pending,
    spare
});

/// The pending solves a model has done with, each an `Arc` nothing else
/// holds, its factor moved to the working space and its lists empty but for
/// their capacity: a solve made one afresh at every solve, an allocation
/// for the `Arc` and one for each of its lists. Not state: kept in a
/// [`crate::window::Kept`], so a copy holds none.
#[derive(Default)]
pub(super) struct Spare(pub(super) Vec<Arc<Pending>>);

impl Spare {
    /// The most a model keeps: a pending solve's lists are a column's long.
    pub(super) const KEPT: usize = 64;

    /// `old`, a pending solve its slot is done with: its factor, where
    /// nothing else holds it, and the `Arc` kept to be written over. A solve
    /// another slot still holds is left to that slot.
    pub(super) fn take_factor(&mut self, mut old: Arc<Pending>) -> Option<SpdFactor> {
        let p = Arc::get_mut(&mut old)?;
        let factor = std::mem::replace(&mut p.factor, SpdFactor::hollow());
        p.proj = None;
        p.shares = OnceLock::new();
        if self.0.len() < Self::KEPT {
            self.0.push(old);
        }
        Some(factor)
    }

    /// A pending solve of these parts, written over a kept one where there
    /// is one: [`Pending`] as the solve built it, to the bit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pending(
        &mut self,
        factor: SpdFactor,
        lam: f64,
        lam_intercept: Option<f64>,
        lam_diag: impl Iterator<Item = f64>,
        to: impl Iterator<Item = Option<usize>>,
        edf0: f64,
        sup0: &[f64],
        proj: Option<Arc<ConstraintProj>>,
        cert: &mut Vec<f64>,
    ) -> Arc<Pending> {
        let mut arc = self.0.pop().unwrap_or_else(|| Arc::new(Pending::hollow()));
        let mut numbers = lam.is_finite()
            && lam_intercept.is_none_or(f64::is_finite)
            && factor.inverse_is_finite_in(cert);
        match Arc::get_mut(&mut arc) {
            Some(p) => {
                p.factor = factor;
                p.lam = lam;
                p.lam_intercept = lam_intercept;
                p.lam_diag.clear();
                p.lam_diag.extend(lam_diag);
                numbers &= p.lam_diag.iter().all(|v| v.is_finite());
                p.to.clear();
                p.to.extend(to);
                p.edf0 = edf0;
                p.sup0.clear();
                p.sup0.extend_from_slice(sup0);
                p.proj = proj;
                p.numbers = numbers;
                p.shares = OnceLock::new();
                arc
            }
            // Kept unique, so not reached: made afresh all the same.
            None => {
                let diag: Vec<f64> = lam_diag.collect();
                numbers &= diag.iter().all(|v| v.is_finite());
                Arc::new(Pending {
                    factor,
                    lam,
                    lam_intercept,
                    lam_diag: diag,
                    to: to.collect(),
                    edf0,
                    sup0: sup0.to_vec(),
                    proj,
                    numbers,
                    shares: OnceLock::new(),
                })
            }
        }
    }
}

/// One solve's shares, taken when something reads them (docs/PLAN.md task
/// 140). `A⁻¹`'s diagonal is `O(k³)` and a solve runs every few rows:
/// taken at every solve, it cost `ewridge` up to 21% of its throughput at
/// `k = 20` and 46% at `k = 50`. Something reads
/// it far less often: a `coef` row, by default one per group per chunk,
/// and the noise gate only while its bound cannot decide. The arithmetic is
/// the solve's, in its order, so the shares are the same bits whenever they
/// are taken.
#[derive(Debug)]
pub(super) struct Pending {
    pub(super) factor: SpdFactor,
    /// The penalty on the diagonal.
    pub(super) lam: f64,
    /// Distinct diagonal penalty for slot 0 when `ridge_scale` is true and
    /// `prior_include_intercept` is false.
    pub(super) lam_intercept: Option<f64>,
    /// Per-column diagonal penalties when non-uniform across columns
    /// (`ridge_relative` with an unstandardized dynamic prior, and a system
    /// the solve raised, [`Solved::raise`], whose raise is in them); empty
    /// otherwise.
    pub(super) lam_diag: Vec<f64>,
    /// Per kept column, in the factor's order: the accumulator slot its
    /// share goes to, or `None` for an intercept, which is not a share.
    pub(super) to: Vec<Option<usize>>,
    /// The degrees of freedom before any share: 1 for an eliminated
    /// intercept.
    pub(super) edf0: f64,
    /// `support` before any share: NaN outside the combo and in the
    /// intercept, 0 for a column the standardiser dropped.
    pub(super) sup0: Vec<f64>,
    /// Linear-constraint projection for constrained `edf` and `support_coef`.
    pub(super) proj: Option<Arc<ConstraintProj>>,
    /// Every share is sure to be a number: `lam` is finite and so is `A⁻¹`'s
    /// diagonal ([`SpdFactor::inverse_is_finite`]). A share can be NaN --
    /// no ridge and an inverse that overflowed make `1 − 0·∞` -- and then
    /// the exact ratio is infinite, which the bound would not say.
    pub(super) numbers: bool,
    pub(super) shares: OnceLock<(f64, Vec<f64>)>,
}

impl Pending {
    /// A pending solve with no factor and no lists, for [`Spare`] to write
    /// over.
    pub(super) fn hollow() -> Self {
        Self {
            factor: SpdFactor::hollow(),
            lam: 0.0,
            lam_intercept: None,
            lam_diag: Vec::new(),
            to: Vec::new(),
            edf0: 0.0,
            sup0: Vec::new(),
            proj: None,
            numbers: false,
            shares: OnceLock::new(),
        }
    }

    /// The effective degrees of freedom and every coefficient's data share,
    /// computed on the first read.
    pub(super) fn shares(&self) -> &(f64, Vec<f64>) {
        self.shares.get_or_init(|| {
            if let Some(proj) = &self.proj {
                let d = self.to.len();
                let q = proj.n_constraints();
                let inv_c = proj.projected_inverse_diagonal_spd(&self.factor);
                let p_diag = proj.oblique_proj_diag();
                let mut sup = self.sup0.clone();
                for (i2, to) in self.to.iter().enumerate() {
                    let lam_i = self.lam_diag.get(i2).copied().unwrap_or_else(|| {
                        if i2 == 0 {
                            self.lam_intercept.unwrap_or(self.lam)
                        } else {
                            self.lam
                        }
                    });
                    let share = (1.0 - p_diag[i2] - lam_i * inv_c[i2]).clamp(0.0, 1.0);
                    if let Some(zi) = *to {
                        sup[zi] = share;
                    }
                }
                let free = d.saturating_sub(q) as f64;
                let pen_trace = if !self.lam_diag.is_empty() {
                    self.lam_diag
                        .iter()
                        .zip(&inv_c)
                        .map(|(l, v)| l * v)
                        .sum::<f64>()
                } else {
                    match self.lam_intercept {
                        Some(l0) if !inv_c.is_empty() => {
                            l0 * inv_c[0] + self.lam * inv_c[1..].iter().sum::<f64>()
                        }
                        _ => self.lam * inv_c.iter().sum::<f64>(),
                    }
                };
                let edf = self.edf0 + (free - pen_trace).clamp(0.0, free);
                return (edf, sup);
            }
            self.shares_of(&self.inverse_diagonal())
        })
    }

    /// `A⁻¹`'s diagonal, which the shares are read from. A system of
    /// [`WIDE_SHARES`] columns or more whose inverse is sure to be numbers
    /// reads it as the squared norms of `L⁻¹`'s columns
    /// ([`SpdFactor::inverse_diagonal_columns`]), a sixth of the work and no
    /// farther from the exact diagonal; every other system as it always has,
    /// to the bit, an inverse that may overflow among them, so that where a
    /// share is not a number is the same.
    pub(super) fn inverse_diagonal(&self) -> Vec<f64> {
        let k = self.to.len();
        if self.numbers && k >= WIDE_SHARES {
            self.factor.inverse_diagonal_columns()
        } else {
            self.factor.inverse_diagonal(k)
        }
    }

    /// The effective degrees of freedom and the shares from `inv`, `A⁻¹`'s
    /// diagonal: `1 − λ_i (A⁻¹)_ii` a column, held to `[0, 1]`, and their
    /// sum over `edf0`.
    pub(super) fn shares_of(&self, inv: &[f64]) -> (f64, Vec<f64>) {
        let mut edf = self.edf0;
        let mut sup = self.sup0.clone();
        for (i2, to) in self.to.iter().enumerate() {
            let lam_i = self.lam_at(i2);
            let share = (1.0 - lam_i * inv[i2]).clamp(0.0, 1.0);
            edf += share;
            if let Some(zi) = *to {
                sup[zi] = share;
            }
        }
        (edf, sup)
    }

    /// Column `i2`'s penalty, what its system was raised by included.
    pub(super) fn lam_at(&self, i2: usize) -> f64 {
        self.lam_diag.get(i2).copied().unwrap_or_else(|| {
            if i2 == 0 {
                self.lam_intercept.unwrap_or(self.lam)
            } else {
                self.lam
            }
        })
    }

    /// Above or at the `edf` the shares would give, without taking them,
    /// where they are sure to be numbers: each is then in `[0, 1]`, and
    /// adding numbers no larger rounds to nothing larger, so `edf0 + k`
    /// bounds the computed sum too. `None` where a share might be NaN.
    pub(super) fn edf_bound(&self) -> Option<f64> {
        let q = self.proj.as_ref().map_or(0, |p| p.n_constraints());
        self.numbers
            .then_some(self.edf0 + self.to.len().saturating_sub(q) as f64)
    }
}

impl Readiness {
    /// Slot `s`'s effective degrees of freedom.
    pub(super) fn edf_at(&self, s: usize) -> f64 {
        match self.pending.get(s) {
            Some(Some(p)) => p.shares().0,
            _ => self.edf[s],
        }
    }

    /// Slot `s`'s data shares, `k_total` long.
    pub(super) fn support_at(&self, s: usize) -> &[f64] {
        match self.pending.get(s) {
            Some(Some(p)) => &p.shares().1,
            _ => &self.support[s],
        }
    }

    /// A bound on slot `s`'s `edf` when its shares have not been taken yet
    /// and are sure to be numbers; `None` when the exact value costs
    /// nothing more to read, or a bound could not stand in for it.
    pub(super) fn edf_bound_at(&self, s: usize) -> Option<f64> {
        match self.pending.get(s) {
            Some(Some(p)) if p.shares.get().is_none() => p.edf_bound(),
            _ => None,
        }
    }

    pub(super) fn has_pending(&self) -> bool {
        self.pending.iter().any(Option::is_some)
    }

    /// Slot `s` has no fit, so no shares and no system: what a combo
    /// skipped for no weight (review 2026-10-05, CA6), an empty window
    /// (review round 4, CA1) and a target with no row (CC1) leave.
    pub(super) fn clear(&mut self, s: usize, work: &mut FactorWork) {
        self.edf[s] = f64::NAN;
        self.support[s].fill(f64::NAN);
        self.set_pending(s, None, work);
        self.system_of[s] = usize::MAX;
    }

    /// Slot `s`'s pending solve becomes `p`. The factor the one it replaces
    /// waited on, once no other slot holds it, is kept in `work` for a
    /// later solve to write over.
    pub(super) fn set_pending(&mut self, s: usize, p: Option<Arc<Pending>>, work: &mut FactorWork) {
        if let Some(old) = std::mem::replace(&mut self.pending[s], p)
            && let Some(factor) = self.spare.get().take_factor(old)
        {
            work.give(factor);
        }
    }

    /// Take every pending solve's shares into the stored ones and drop the
    /// factors they were read from.
    pub(super) fn settle(&mut self) {
        for (s, slot) in self.pending.iter_mut().enumerate() {
            if let Some(p) = slot.take() {
                let (edf, sup) = p.shares();
                self.edf[s] = *edf;
                self.support[s].clone_from(sup);
                // The factor is dropped: a stream at rest holds none. The
                // `Arc` and its lists are kept for the next solve's.
                drop(self.spare.get().take_factor(p));
            }
        }
    }

    /// A copy with every pending solve's shares taken: what the state holds.
    pub(super) fn settled(&self) -> Self {
        let mut r = self.clone();
        r.settle();
        r
    }
}

/// `Readiness` as the state carries it: every pending solve's shares taken,
/// so a save writes the values a read would give, whenever it comes.
pub(super) fn serialize_settled<S: serde::Serializer>(
    r: &Readiness,
    s: S,
) -> Result<S::Ok, S::Error> {
    if r.has_pending() {
        r.settled().serialize(s)
    } else {
        r.serialize(s)
    }
}

/// Two floats are the same value when their bits are: the intercept's share
/// is NaN by definition, and `NaN != NaN` would make a model unequal to its
/// own clone.
pub(super) fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl PartialEq for Readiness {
    /// On the values a read gives: a pending solve's shares, not the stale
    /// ones stored beneath them.
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (settled_view(self), settled_view(other));
        same_bits(&a.edf, &b.edf)
            && a.support.len() == b.support.len()
            && a.support
                .iter()
                .zip(&b.support)
                .all(|(x, y)| same_bits(x, y))
            && a.systems == b.systems
            && a.system_of == b.system_of
    }
}

/// A `Readiness` as its values stand, borrowed where nothing is pending.
pub(super) fn settled_view(r: &Readiness) -> Cow<'_, Readiness> {
    if r.has_pending() {
        Cow::Owned(r.settled())
    } else {
        Cow::Borrowed(r)
    }
}

#[cfg(test)]
mod survivor_tests;
