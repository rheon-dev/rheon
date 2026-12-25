//! The warm-up under [`crate::InflationForm::Bound`]: the floor of the
//! first solve in Kish's size, and the deflator the residual spread is
//! folded by ([`crate::inflation`] has the statistic and its derivation).
//!
//! **The floor.** No solve is taken on fewer rows than unknowns: the first
//! waits for Kish's size `n_kish = (Σw)² / Σw²` to reach a row per
//! coefficient. A count of unknowns compared with a sum of weights, as the
//! floor was, made a row weight a count: a stream of weights `1e-3` never
//! solved, one of weights 100 solved on its first row. The floor is a cost
//! guard and nothing more; serving is the noise gate's, whose statistic is
//! infinite until `n_kish > edf + 1`.
//!
//! **The deflator.** Each slot's `eps = sqrt(1 + p / (n_kish - p - 1))`,
//! `p` the coefficients its solve determines: the intercept, the features of
//! its set, less its equality constraints. A column the standardiser drops
//! as constant still counts, and so deflates its early rows a little more;
//! `sigma = eps · sqrt(fold)` cancels the deflator wherever it is steady.

use super::*;
use crate::InflationForm;

use crate::inflation::KISH_ROUNDING;

impl EwRidge {
    /// Set the noise gate's statistic, the first solve's floor and the
    /// spread's fold ([`crate::InflationForm`]). A spec sets `Bound` on every
    /// model it builds; a state keeps it.
    pub fn set_inflation_form(&mut self, form: InflationForm) {
        self.inflation_form = form;
    }

    /// The form the model reads ([`Self::set_inflation_form`]).
    pub fn inflation_form(&self) -> InflationForm {
        self.inflation_form
    }

    /// The coefficients combo `c`'s solve determines: the intercept, the
    /// features of its set, less the equality constraints on them.
    pub(super) fn combo_coefficients(&self, c: usize) -> f64 {
        let cfg = &*self.cfg;
        let nr = cfg.ridge.len();
        let features = match cfg.feature_sets.get(c / nr.max(1)) {
            Some((_, set)) => set.len(),
            None => cfg.n_features,
        };
        let equalities = cfg.constraints.as_ref().map_or(0, |l| l.n_constraints())
            + cfg
                .constraint
                .as_ref()
                .map_or(0, |con| usize::from(con.sum.is_some()));
        (features + usize::from(cfg.fit_intercept)).saturating_sub(equalities) as f64
    }

    /// Whether Kish's size `n` reaches the floor of the first solve, a row
    /// per coefficient the solve determines: the most of any combo's
    /// ([`Self::combo_coefficients`]), so a column the Gram holds and no
    /// set solves on (`vector_ar`'s targets) is no unknown. No floor of its
    /// own under the identification rule or a prior, as the weight floor had
    /// none there: a prior determines every coefficient it is on, with
    /// bounds or without. `n` as computed, `W² / Q`, carries a
    /// few roundings: three rows of weight 0.01 read `2.9999999999999996`.
    /// A count is met within [`KISH_ROUNDING`] of it, so the floor falls on
    /// the same row at every scale of the weights.
    pub(super) fn kish_floor_met(&self, n: Option<f64>) -> bool {
        let own_none = self.identify_limit.is_some() || self.cfg.prior_weight.is_some();
        let unknowns = (0..self.cfg.n_combos())
            .map(|c| self.combo_coefficients(c))
            .fold(0.0, f64::max);
        own_none || n.is_some_and(|n| n >= unknowns * (1.0 - KISH_ROUNDING))
    }

    /// Target `j`'s Kish size on the accumulator, which a target's own
    /// first solve reads (a target that has just joined has all its rows in
    /// a window).
    pub(super) fn target_kish_acc(&self, j: usize) -> Option<f64> {
        self.acc.tm.n_kish_of(j, self.acc.wj[j])
    }

    /// Under `Bound`, whether the model's first solve may fall on this row:
    /// some Gram's Kish size at a row per coefficient, and the weight at
    /// `min_weight` where that holds learning back (no
    /// [`Self::set_min_weight_output_only`]). Read after the row is learned.
    pub(super) fn bound_first_solve_ready(&self) -> bool {
        let kish = self.gram_kish();
        let reached = (0..self.acc.grams.grams.len()).any(|g| self.kish_floor_met(kish.of(g)));
        reached && (self.min_weight_output_only || self.n_eff() >= self.cfg.min_weight)
    }

    /// Under `Bound`, whether Gram `g`'s solve waits: no reader of it has a
    /// fit, and its Kish size is short of a row per coefficient, the floor
    /// of the first solve. A Gram once solved is not held to it again.
    pub(super) fn first_solve_shut(
        &self,
        kish: &GramKish<'_>,
        g: usize,
        readers: &[usize],
    ) -> bool {
        if self.kish_floor_met(kish.of(g)) {
            return false;
        }
        let nc = self.cfg.n_combos();
        readers.iter().all(|&j| {
            self.beta.as_ref().is_none_or(|b| {
                b.0[j * nc..(j + 1) * nc]
                    .iter()
                    .all(|slot| slot.iter().any(|v| v.is_nan()))
            })
        })
    }

    /// Under `Bound`, the targets a row carrying `y` might give their own
    /// first solve: carried, below the floor before the row, and with no
    /// fit. Empty, with no allocation, on every row past the warm-up.
    pub(super) fn first_solve_candidates(&self, y: &[Option<f64>], weight: f64) -> Vec<usize> {
        debug_assert_eq!(
            self.all_fit,
            self.beta
                .as_ref()
                .is_some_and(|b| b.0.iter().all(|slot| slot.iter().all(|v| !v.is_nan())))
        );
        if self.all_fit || !(weight > 0.0 && weight.is_finite()) {
            return Vec::new();
        }
        let nc = self.cfg.n_combos();
        let fit = |j: usize| {
            self.beta.as_ref().is_some_and(|b| {
                b[j * nc..(j + 1) * nc]
                    .iter()
                    .all(|slot| slot.iter().all(|v| !v.is_nan()))
            })
        };
        (0..self.cfg.n_targets)
            .filter(|&j| y[j].is_some() && !fit(j) && !self.kish_floor_met(self.target_kish_acc(j)))
            .collect()
    }

    /// Whether any of `candidates` reached the floor with the row just
    /// learned: the row its own first solve falls on.
    pub(super) fn any_candidate_reached(&self, candidates: &[usize]) -> bool {
        candidates
            .iter()
            .any(|&j| self.kish_floor_met(self.target_kish_acc(j)))
    }

    /// Per target, Kish's size the noise gate reads
    /// ([`Self::inflation_with_prior_into`]), written over `b.sizes`: a
    /// target's own under `target_gaps="pairwise"`, its Gram's otherwise,
    /// the window's where there is one. In the lists `b` keeps, so a reader
    /// on every row allocates nothing.
    fn gate_sizes_into(&self, b: &mut DeflatorBufs) {
        if self.cfg.target_gaps == TargetGaps::Pairwise {
            self.pairwise_sizes_into(&mut b.sizes, &mut b.wj);
            return;
        }
        let m = self.cfg.n_targets;
        let of = &self.acc.grams.of;
        b.sizes.clear();
        if let Some(win) = self.win.as_ref()
            && let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0)
            && self.acc.window_kish_into(&old.acc, f, &mut b.kish)
        {
            b.sizes
                .extend((0..m).map(|j| b.kish.get(of[j]).copied().flatten()));
            return;
        }
        let grams = &self.acc.grams.grams;
        b.sizes.extend((0..m).map(|j| grams[of[j]].n_kish()));
    }

    /// Whether some slot has no fit, a coefficient NaN: the rows on which
    /// [`Self::first_solve_shut`] may hold a Gram's solve.
    pub(super) fn some_slot_unfit(&self) -> bool {
        debug_assert_eq!(
            self.all_fit,
            self.beta
                .as_ref()
                .is_some_and(|b| b.0.iter().all(|slot| slot.iter().all(|v| !v.is_nan())))
        );
        !self.all_fit
    }

    /// The deflators of `sig2`'s fold, the first slot's of each target, as
    /// the state stands before the row is learned, at the sizes the gate
    /// reads: none (every one 1) off the bound, and 1 for a target read
    /// under a hierarchical prior ([`Self::read_under_prior`]).
    /// In lists lent from the thread ([`DEFLATOR_BUFS`]) only when needed,
    /// and set back when the value drops.
    pub(super) fn sig2_deflators(&self, bound: bool) -> Sig2Deflators {
        if !bound {
            return Sig2Deflators::Uniform(1.0);
        }
        if self.cfg.prior_weight.is_some() {
            let m = self.cfg.n_targets;
            if (0..m).all(|j| self.read_under_prior(j)) {
                return Sig2Deflators::Uniform(1.0);
            }
            let mut b = DEFLATOR_BUFS.take().unwrap_or_default();
            self.gate_sizes_into(&mut b);
            let p = self.combo_coefficients(0);
            let DeflatorBufs { eps, sizes, .. } = &mut *b;
            eps.clear();
            eps.extend(sizes.iter().enumerate().map(|(j, n)| self.eps_of(j, p, *n)));
            return Sig2Deflators::Bufs(Some(b));
        }
        if self.win.is_none() {
            if self.cfg.target_gaps != TargetGaps::Pairwise {
                let grams = &self.acc.grams.grams;
                // Single shared Gram (the common case, including multi-target
                // models with no missing targets): one `n_kish` and one `sqrt`,
                // held as a scalar with no TLS lend.
                if grams.len() == 1 {
                    let p = self.combo_coefficients(0);
                    let eps = grams[0]
                        .n_kish()
                        .map_or(f64::INFINITY, |n| crate::bound_ratio(p, n));
                    return Sig2Deflators::Uniform(eps);
                }
                // A few targets across multiple Grams: on the stack, no TLS lend.
                if self.cfg.n_targets <= SMALL_TARGETS {
                    let p = self.combo_coefficients(0);
                    return Sig2Deflators::Small(self.plain_eps(p));
                }
            } else if let Some(n) = self.uniform_pairwise_n() {
                let p = self.combo_coefficients(0);
                let eps = n.map_or(f64::INFINITY, |n| crate::bound_ratio(p, n));
                return Sig2Deflators::Uniform(eps);
            }
        }
        let mut b = DEFLATOR_BUFS.take().unwrap_or_default();
        self.gate_sizes_into(&mut b);
        let p = self.combo_coefficients(0);
        let DeflatorBufs { eps, sizes, .. } = &mut *b;
        eps.clear();
        eps.extend(
            sizes
                .iter()
                .map(|n| n.map_or(f64::INFINITY, |n| crate::bound_ratio(p, n))),
        );
        Sig2Deflators::Bufs(Some(b))
    }

    /// Target `j`'s deflator at `p` unknowns and Kish's size `n`, of a model
    /// with a hierarchical prior: 1 while it is read under the prior.
    fn eps_of(&self, j: usize, p: f64, n: Option<f64>) -> f64 {
        if self.read_under_prior(j) {
            return 1.0;
        }
        n.map_or(f64::INFINITY, |n| crate::bound_ratio(p, n))
    }

    /// When unwindowed pairwise targets all hold bitwise identical weights
    /// and squared weights, every target shares one `n_kish` (computed once,
    /// with no TLS lend).
    #[inline]
    fn uniform_pairwise_n(&self) -> Option<Option<f64>> {
        let wj = &self.acc.wj;
        let &w0 = wj.first()?;
        let wb = w0.to_bits();
        if wj[1..].iter().all(|w| w.to_bits() == wb) && self.acc.tm.all_q_equal() {
            Some(self.acc.tm.n_kish_of(0, w0))
        } else {
            None
        }
    }

    /// Each of at most [`SMALL_TARGETS`] targets' `eps` at `p` unknowns,
    /// where the gate reads each target's Gram as it stands (no window, no
    /// pairwise sizes): [`Self::gate_sizes_into`]'s last arm, in place.
    #[inline]
    fn plain_eps(&self, p: f64) -> [f64; SMALL_TARGETS] {
        let (of, grams) = (&self.acc.grams.of, &self.acc.grams.grams);
        let mut eps = [f64::INFINITY; SMALL_TARGETS];
        for (j, e) in eps.iter_mut().enumerate().take(self.cfg.n_targets) {
            *e = grams[of[j]]
                .n_kish()
                .map_or(f64::INFINITY, |n| crate::bound_ratio(p, n));
        }
        eps
    }

    /// Per slot, the spread's deflator `eps` as the state stands before the
    /// row, under `Bound`, at the sizes the noise gate reads. Infinite where
    /// the slot's target has no Kish size above `p + 1`. A target read under
    /// a hierarchical prior borrows from its parent from the first row, and
    /// is folded as it is served, at 1; `false` where every target is.
    pub(super) fn spread_eps_into(&self, out: &mut Vec<f64>) -> bool {
        if !self.inflation_form.is_bound() {
            return false;
        }
        let nc = self.cfg.n_combos();
        out.clear();
        if self.cfg.prior_weight.is_some() {
            if (0..self.cfg.n_targets).all(|j| self.read_under_prior(j)) {
                return false;
            }
            crate::scratch::lend(&DEFLATOR_BUFS, |b| {
                self.gate_sizes_into(b);
                for (j, n) in b.sizes.iter().enumerate() {
                    out.extend((0..nc).map(|c| self.eps_of(j, self.combo_coefficients(c), *n)));
                }
            });
            return true;
        }
        if self.win.is_none() {
            if self.cfg.target_gaps != TargetGaps::Pairwise {
                let (of, grams) = (&self.acc.grams.of, &self.acc.grams.grams);
                if grams.len() == 1 {
                    let n = grams[0].n_kish();
                    self.push_uniform_spread_eps(n, nc, out);
                    return true;
                }
                for j in 0..self.cfg.n_targets {
                    let n = grams[of[j]].n_kish();
                    for c in 0..nc {
                        out.push(n.map_or(f64::INFINITY, |n| {
                            crate::bound_ratio(self.combo_coefficients(c), n)
                        }));
                    }
                }
                return true;
            } else if let Some(n) = self.uniform_pairwise_n() {
                self.push_uniform_spread_eps(n, nc, out);
                return true;
            }
        }
        crate::scratch::lend(&DEFLATOR_BUFS, |b| {
            self.gate_sizes_into(b);
            for n in &b.sizes {
                for c in 0..nc {
                    out.push(n.map_or(f64::INFINITY, |n| {
                        crate::bound_ratio(self.combo_coefficients(c), n)
                    }));
                }
            }
        });
        true
    }

    /// Fill `out` with `n_targets` copies of one shared Kish size `n`'s
    /// per-combo bound ratios.
    #[inline]
    fn push_uniform_spread_eps(&self, n: Option<f64>, nc: usize, out: &mut Vec<f64>) {
        if nc == 1 {
            let e = n.map_or(f64::INFINITY, |n| {
                crate::bound_ratio(self.combo_coefficients(0), n)
            });
            out.resize(self.cfg.n_targets, e);
        } else {
            for c in 0..nc {
                out.push(n.map_or(f64::INFINITY, |n| {
                    crate::bound_ratio(self.combo_coefficients(c), n)
                }));
            }
            for _ in 1..self.cfg.n_targets {
                out.extend_from_within(0..nc);
            }
        }
    }
}

thread_local! {
    /// The lists the spread's deflators are read in ([`DeflatorBufs`]), lent
    /// to each row and set back after it.
    static DEFLATOR_BUFS: std::cell::Cell<Option<Box<DeflatorBufs>>> =
        const { std::cell::Cell::new(None) };
}

/// What a row's deflators are read in: each target's size, a window's
/// per-Gram sizes or target weights, and each target's `eps`. Each written
/// in full before it is read.
#[derive(Default)]
pub(super) struct DeflatorBufs {
    eps: Vec<f64>,
    sizes: Vec<Option<f64>>,
    kish: Vec<Option<f64>>,
    wj: Vec<f64>,
}

/// [`EwRidge::sig2_deflators`]: each target's deflator, or none.
pub(super) enum Sig2Deflators {
    /// Every target shares one deflator: `1.0` when deflation is off, or the
    /// single shared Gram's `bound_ratio(p, n)`.
    Uniform(f64),
    /// A few targets' deflators across multiple Grams, held on the stack
    /// ([`EwRidge::plain_eps`]).
    Small([f64; SMALL_TARGETS]),
    /// General path lent from [`DEFLATOR_BUFS`] and returned on drop.
    Bufs(Option<Box<DeflatorBufs>>),
}

/// The most targets whose deflators [`Sig2Deflators`] holds in place.
const SMALL_TARGETS: usize = 4;

impl Sig2Deflators {
    /// Target `j`'s first slot's `eps`: 1 off, infinite where its Kish size
    /// is not above `p + 1`.
    #[inline]
    pub(super) fn at(&self, j: usize) -> f64 {
        match self {
            Self::Uniform(e) => *e,
            Self::Small(eps) => eps.get(j).copied().unwrap_or(f64::INFINITY),
            Self::Bufs(b) => b
                .as_ref()
                .map_or(1.0, |b| b.eps.get(j).copied().unwrap_or(f64::INFINITY)),
        }
    }
}

impl Drop for Sig2Deflators {
    #[inline]
    fn drop(&mut self) {
        if let Self::Bufs(slot) = self
            && let Some(b) = slot.take()
        {
            // After the thread's locals are gone the lists are dropped.
            let _ = DEFLATOR_BUFS.try_with(|c| c.set(Some(b)));
        }
    }
}

#[cfg(test)]
mod mutant_tests;
