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
    /// own under the identification rule or a prior that is not bounded, as
    /// the weight floor had none there. `n` as computed, `W² / Q`, carries a
    /// few roundings: three rows of weight 0.01 read `2.9999999999999996`.
    /// A count is met within [`KISH_ROUNDING`] of it, so the floor falls on
    /// the same row at every scale of the weights.
    pub(super) fn kish_floor_met(&self, n: Option<f64>) -> bool {
        let own_none = self.identify_limit.is_some()
            || (self.cfg.prior_weight.is_some() && self.cfg.constraint.is_none());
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
        if !(weight > 0.0 && weight.is_finite()) {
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
        let below = |j: usize| !self.kish_floor_met(self.target_kish_acc(j));
        // Past the warm-up both tests say no: the cheaper first, the scan
        // of a few coefficients, or Kish's size where they are many. Each is
        // a pure read, so the order moves no answer.
        let scan_first = nc * (self.cfg.n_features + 1) <= SCAN_FIRST;
        (0..self.cfg.n_targets)
            .filter(|&j| {
                y[j].is_some()
                    && if scan_first {
                        !fit(j) && below(j)
                    } else {
                        below(j) && !fit(j)
                    }
            })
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
        self.beta
            .as_ref()
            .is_none_or(|b| b.0.iter().any(|slot| slot.iter().any(|v| v.is_nan())))
    }

    /// The deflators of `sig2`'s fold, the first slot's of each target, as
    /// the state stands before the row is learned, at the sizes the gate
    /// reads: none (every one 1) off the bound or under a hierarchical prior.
    /// In lists lent from the thread ([`DEFLATOR_BUFS`]) and set back when
    /// the value drops.
    pub(super) fn sig2_deflators(&self, bound: bool) -> Sig2Deflators {
        if !bound || self.cfg.prior_weight.is_some() {
            return Sig2Deflators::OFF;
        }
        // A few targets each read from their Gram, as most models are: on
        // the stack, with no list lent (the same values as the lists').
        let m = self.cfg.n_targets;
        if m <= SMALL_TARGETS {
            let p = self.combo_coefficients(0);
            if let Some(eps) = self.plain_eps(p) {
                return Sig2Deflators { bufs: None, small: Some(eps) };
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
        Sig2Deflators {
            bufs: Some(b),
            small: None,
        }
    }

    /// Each of at most [`SMALL_TARGETS`] targets' `eps` at `p` unknowns,
    /// where the gate reads each target's Gram as it stands (no window, no
    /// pairwise sizes): [`Self::gate_sizes_into`]'s last arm, in place.
    #[inline]
    fn plain_eps(&self, p: f64) -> Option<[f64; SMALL_TARGETS]> {
        if self.cfg.target_gaps == TargetGaps::Pairwise || self.win.is_some() {
            return None;
        }
        let (of, grams) = (&self.acc.grams.of, &self.acc.grams.grams);
        let mut eps = [f64::INFINITY; SMALL_TARGETS];
        for (j, e) in eps.iter_mut().enumerate().take(self.cfg.n_targets) {
            *e = grams[of[j]]
                .n_kish()
                .map_or(f64::INFINITY, |n| crate::bound_ratio(p, n));
        }
        Some(eps)
    }

    /// Per slot, the spread's deflator `eps` as the state stands before the
    /// row, under `Bound` and with no hierarchical prior (whose fit borrows
    /// from its parent from the first row, and is folded as it is served),
    /// at the sizes the noise gate reads. Infinite where the slot's target
    /// has no Kish size above `p + 1`.
    pub(super) fn spread_eps_into(&self, out: &mut Vec<f64>) -> bool {
        if !self.inflation_form.is_bound() || self.cfg.prior_weight.is_some() {
            return false;
        }
        let nc = self.cfg.n_combos();
        out.clear();
        if self.cfg.target_gaps != TargetGaps::Pairwise && self.win.is_none() {
            let (of, grams) = (&self.acc.grams.of, &self.acc.grams.grams);
            for j in 0..self.cfg.n_targets {
                let n = grams[of[j]].n_kish();
                for c in 0..nc {
                    out.push(n.map_or(f64::INFINITY, |n| {
                        crate::bound_ratio(self.combo_coefficients(c), n)
                    }));
                }
            }
            return true;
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
pub(super) struct Sig2Deflators {
    bufs: Option<Box<DeflatorBufs>>,
    /// A few targets' deflators, held in place ([`EwRidge::plain_eps`]).
    small: Option<[f64; SMALL_TARGETS]>,
}

/// The most coefficients a target's slots hold for
/// [`EwRidge::first_solve_candidates`] to scan them before it reads Kish's
/// size, a division.
const SCAN_FIRST: usize = 16;

/// The most targets whose deflators [`Sig2Deflators`] holds in place.
const SMALL_TARGETS: usize = 4;

impl Sig2Deflators {
    /// No deflation: every `eps` 1.
    const OFF: Self = Self {
        bufs: None,
        small: None,
    };

    /// Target `j`'s first slot's `eps`: 1 off, infinite where its Kish size
    /// is not above `p + 1`.
    #[inline]
    pub(super) fn at(&self, j: usize) -> f64 {
        if let Some(small) = &self.small {
            return small.get(j).copied().unwrap_or(f64::INFINITY);
        }
        self.bufs
            .as_ref()
            .map_or(1.0, |b| b.eps.get(j).copied().unwrap_or(f64::INFINITY))
    }
}

impl Drop for Sig2Deflators {
    fn drop(&mut self) {
        if let Some(b) = self.bufs.take() {
            // After the thread's locals are gone the lists are dropped.
            let _ = DEFLATOR_BUFS.try_with(|c| c.set(Some(b)));
        }
    }
}
