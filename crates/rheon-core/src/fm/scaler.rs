//! `fm`'s features in their own spread: each one's exponentially weighted
//! mean and variance, how well its scale is known, and the centre its
//! coefficients are held about ([`super`]'s *Standardization*).

use serde::{Deserialize, Serialize};

use crate::{WARMUP_PRECISION, comp};

/// A scale is known from here on: `rows · mad² / var` rows bear on it, so
/// its relative standard error is at most [`WARMUP_PRECISION`].
const KNOWN: f64 = 1.0 / (WARMUP_PRECISION * WARMUP_PRECISION);

/// A scale is known no longer below here, at twice that error, if it has
/// also shrunk since it was last known.
const LOST: f64 = KNOWN / 4.0;

/// The centre moves once the mean is further from it than this share of the
/// feature's spread, squared: a tenth.
const MOVED2: f64 = 0.01;

/// The least variance a scale may be known at, `(1e-100)²`: divided by a
/// smaller one a latent's squared length would overflow. Such a feature is
/// read through its running moments, which divides the value and not the
/// latent.
const LEAST_VARIANCE: f64 = 1e-200;

/// The running moments, one entry a feature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Scaler {
    /// `c`, what the coefficients of a feature of known scale are held
    /// about; empty without an intercept, where nothing is centred.
    pub(super) center: Vec<f64>,
    /// The mean less `c`: small beside the spread, so it keeps a double's
    /// full precision at any level. Empty as `center` is.
    pub(super) offset: Vec<f64>,
    /// The variance about the mean, or the mean square without an intercept.
    pub(super) var: Vec<f64>,
    /// The mean absolute deviation, as `var`.
    pub(super) mad: Vec<f64>,
    /// The variance when the scale was last known, and 0 while it is not.
    pub(super) known: Vec<f64>,
    /// `W`, the rows' decayed weight, never under one row's.
    pub(super) weight: f64,
    /// Those rows counted at 1 each and decayed alike: `W / rows` is one
    /// row's weight.
    pub(super) rows: f64,
    /// `Σω` and `Σω²` of the weights in units of one row's, for Kish's
    /// count.
    pub(super) sum: f64,
    pub(super) sum_sq: f64,
    /// The rows held back so far, by a feature's bound or a target's.
    pub(super) passed: u64,
    /// For each feature the last row was held back by, the square the next
    /// has to pass to be held back too, and 0 for the others; empty, and not
    /// written, where the last row was not held back.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) run: Vec<f64>,
}

/// A row past some feature's bound, as the moments take it.
#[derive(Debug, Default)]
pub(super) struct Held {
    /// The row's values, the first of a run at its bound.
    x: Vec<f64>,
    /// The features whose run this row begins: the variance and the mean
    /// absolute deviation before it.
    first: Vec<(usize, f64, f64)>,
    /// The features whose run it goes on: the offset, variance, mean
    /// absolute deviation and known variance they keep.
    rest: Vec<(usize, [f64; 4])>,
}

/// A row read against the moments, itself in them at one row's weight.
#[derive(Debug, Default)]
pub(super) struct Row {
    /// The value less the mean before the row.
    pub(super) d: Vec<f64>,
    /// The value the score reads: `x − c` where the scale is known, and
    /// `(x − mean)/sd` where it is not.
    pub(super) a: Vec<f64>,
    /// The value about the mean with the row in it, in `a`'s units.
    pub(super) ac: Vec<f64>,
    /// The variance in `a`'s units: 1 where the scale is not known.
    pub(super) u2: Vec<f64>,
    /// `ac / u2`, 0 for a feature of no spread.
    pub(super) r: Vec<f64>,
    /// Whether some value, at one row's weight, would more than double its
    /// feature's variance: no row is past a bound without it.
    pub(super) far: bool,
}

/// What a learned row did to the coordinates the coefficients are held in.
#[derive(Debug, Default)]
pub(super) struct Moves {
    /// Each centre's move, 0 for most.
    pub(super) shift: Vec<f64>,
    /// Whether any is not 0.
    pub(super) shifted: bool,
    /// Features whose coefficients are multiplied by the factor.
    pub(super) rescaled: Vec<(usize, f64)>,
}

impl Row {
    fn resize(&mut self, p: usize) {
        for v in [
            &mut self.d,
            &mut self.a,
            &mut self.ac,
            &mut self.u2,
            &mut self.r,
        ] {
            v.resize(p, 0.0);
        }
    }
}

impl Scaler {
    pub(super) fn new(p: usize, centred: bool) -> Self {
        let c = if centred { p } else { 0 };
        Self {
            center: vec![0.0; c],
            offset: vec![0.0; c],
            var: vec![0.0; p],
            mad: vec![0.0; p],
            known: vec![0.0; p],
            weight: 0.0,
            rows: 0.0,
            sum: 0.0,
            sum_sq: 0.0,
            passed: 0,
            run: Vec::new(),
        }
    }

    fn centred(&self) -> bool {
        !self.center.is_empty()
    }

    pub(super) fn is_known(&self, i: usize) -> bool {
        self.known[i] > 0.0
    }

    /// Feature `i`'s spread, 0 where it has none.
    pub(super) fn sd(&self, i: usize) -> f64 {
        self.var[i].sqrt()
    }

    /// One row's weight of the stream; 1 before any.
    pub(super) fn one(&self) -> f64 {
        if self.rows > 0.0 {
            self.weight / self.rows
        } else {
            1.0
        }
    }

    /// The history's weight into the next row: decayed by `lam`, and at
    /// least one row's, so after any gap a row is read against half of what
    /// came before it and not against itself alone.
    fn held(&self, lam: f64) -> f64 {
        (lam * self.weight).max(self.one().min(self.weight))
    }

    /// `ν`, the share a row of `weight` is judged at ([`super`]'s *A
    /// feature's bound*), `target` the decayed weight of the lightest target it
    /// carries, infinite where it carries none.
    fn share(&self, lam: f64, weight: f64, target: f64) -> f64 {
        let (held, one) = (self.held(lam), self.one());
        (one / (held + one)).min(weight / (held.min(target) + weight))
    }

    /// Kish's count `(Σω)² / Σω²`, or 1 when `Σω²` underflowed to 0 (e.g., a
    /// first row arriving >512 half-lives late with `age < 1.5e-154`).
    #[inline]
    pub(super) fn kish(&self) -> f64 {
        if self.sum_sq > 0.0 {
            self.sum * self.sum / self.sum_sq
        } else {
            1.0
        }
    }

    /// Read `x` after a decay of `lam` into `row`.
    pub(super) fn read(&self, x: &[f64], lam: f64, row: &mut Row) {
        row.resize(x.len());
        let (held, one) = (self.held(lam), self.one());
        let (old, new) = (held / (held + one), one / (held + one));
        let first = self.weight == 0.0;
        row.far = if self.centred() {
            crate::shrink::dispatch_simd(super::kernels::ReadCentred {
                x,
                center: if first { x } else { &self.center },
                offset: &self.offset,
                var: &self.var,
                old,
                new,
                row,
            })
        } else {
            crate::shrink::dispatch_simd(super::kernels::ReadRaw {
                x,
                var: &self.var,
                old,
                new,
                row,
            })
        };
        for (i, &known) in self.known.iter().enumerate() {
            if known > 0.0 {
                continue;
            }
            // `u2` holds the variance with the row in it.
            let v = row.u2[i];
            let z = if v > 0.0 { row.ac[i] / v.sqrt() } else { 0.0 };
            row.a[i] = z;
            row.ac[i] = z;
            row.r[i] = z;
            row.u2[i] = 1.0;
        }
    }

    /// Whether the last row was held back, so that this one may go on its
    /// run or end it.
    pub(super) fn runs(&self) -> bool {
        !self.run.is_empty()
    }

    /// Whether some value is past its feature's bound ([`super`]'s *A
    /// feature's bound*), and in `held` what [`Self::learn`] takes then: the
    /// first value of a run at the bound, a later one not at all. `target` as
    /// [`Self::share`] takes it.
    #[inline(never)]
    pub(super) fn bound(
        &mut self,
        x: &[f64],
        lam: f64,
        weight: f64,
        target: f64,
        row: &mut Row,
        held: &mut Held,
    ) -> bool {
        // The share it is judged at says whether it is far, and its own of
        // the moments where the variance doubles.
        let share = self.share(lam, weight, target);
        let own = weight / (self.held(lam) + weight);
        let rows = self.kish();
        // A gap that leaves its history under one row's weight ends a run.
        let on = f64::from(lam * self.weight >= self.one());
        held.x.clear();
        held.x.extend_from_slice(x);
        held.first.clear();
        held.rest.clear();
        self.run.resize(x.len(), 0.0);
        for (i, d) in row.d.iter_mut().enumerate() {
            let (var, mad) = (self.var[i], self.mad[i]);
            let (square, bar) = (share * *d * *d, on * std::mem::take(&mut self.run[i]));
            if !self.is_known(i) || square <= var {
                continue;
            }
            if bar > 0.0 {
                if square > bar {
                    self.run[i] = 2.0 * bar;
                    let offset = self.offset.get(i).copied().unwrap_or(0.0);
                    held.rest.push((i, [offset, var, mad, self.known[i]]));
                }
            } else if borne(rows * mad * mad, var) {
                self.run[i] = 2.0 * var;
                *d = (var / own).sqrt().min(d.abs()).copysign(*d);
                held.x[i] = if self.centred() {
                    self.center[i] + (self.offset[i] + *d)
                } else {
                    *d
                };
                held.first.push((i, var, mad));
            }
        }
        let any = !(held.first.is_empty() && held.rest.is_empty());
        if !any {
            self.run.clear();
        }
        any
    }

    /// `Σ_i |v_i|² s_i²`, `|v_i|²` the sum of feature `i`'s part of `n`, with
    /// the row [`Self::read`] read in `s_i²` at the share it is judged at,
    /// where [`Row::u2`] has it at one row's, and at that one too for a value
    /// past the feature's bound. `target` as [`Self::share`] takes it.
    #[cold]
    #[inline(never)]
    pub(super) fn span(&self, lam: f64, weight: f64, target: f64, row: &Row, n: &[f64]) -> f64 {
        let (light, whole) = (
            self.share(lam, weight, target),
            self.share(lam, self.one(), target),
        );
        n.chunks_exact(n.len() / row.d.len())
            .zip(&row.d)
            .enumerate()
            .map(|(i, (n, d))| {
                let var = if self.is_known(i) {
                    let var = self.var[i];
                    let new = if light * d * d > var { whole } else { light };
                    let old = 1.0 - new;
                    let own = if self.centred() { old * new } else { new };
                    old * var + own * d * d
                } else {
                    1.0
                };
                var * n.iter().sum::<f64>()
            })
            .sum()
    }

    /// The decay alone: a step of weight 0 across `lam`.
    pub(super) fn age(&mut self, lam: f64) {
        if self.weight > 0.0 && lam != 1.0 {
            let keep = self.held(lam) / self.weight;
            self.weight *= keep;
            self.rows *= keep;
            self.sum *= keep;
            self.sum_sq *= keep * keep;
        }
    }

    /// Learn the row [`Self::read`] read, at its own weight and as `far` has
    /// it where a bound held it back, and say how the coordinates moved.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn learn(
        &mut self,
        x: &[f64],
        row: &Row,
        lam: f64,
        weight: f64,
        late: Option<f64>,
        far: Option<&Held>,
        moves: &mut Moves,
    ) {
        let x = far.map_or(x, |h| h.x.as_slice());
        let held = self.held(lam);
        let keep = if self.weight > 0.0 {
            held / self.weight
        } else {
            0.0
        };
        if self.weight == 0.0 && self.centred() {
            self.center.copy_from_slice(x);
        }
        let (old, new) = (held / (held + weight), weight / (held + weight));
        self.weight = held + weight;
        self.rows = keep * self.rows + crate::own_size::aged(1.0, late);
        let size = weight / self.one();
        let bore = self.kish();
        self.sum = keep * self.sum + size;
        self.sum_sq = keep * keep * self.sum_sq + size * size;
        let rows = self.kish();
        let mut due = crate::shrink::dispatch_simd(super::kernels::Learn {
            x,
            center: &self.center,
            d: &row.d,
            offset: &mut self.offset,
            var: &mut self.var,
            mad: &mut self.mad,
            known: &mut self.known,
            old,
            new,
            rows,
        });
        if let Some(far) = far {
            self.keep(far, bore, rows);
            due = true;
        }
        moves.shifted = false;
        moves.rescaled.clear();
        if due {
            self.settle(rows, moves);
        }
    }

    /// The moments of the features that held a row back, after it: a value
    /// placed at its bound tells nothing of how well the spread is known, so
    /// `rows · mad² / var` stays what it was, `bore` being the rows before
    /// it; a later value of a run is in no moment.
    #[inline(never)]
    fn keep(&mut self, far: &Held, bore: f64, rows: f64) {
        for &(i, var, mad) in &far.first {
            let now = self.var[i];
            // A mean absolute deviation is at most the standard deviation.
            self.mad[i] = (mad * (now / var * (bore / rows)).sqrt()).min(now.sqrt());
            if knows(rows * self.mad[i] * self.mad[i], now) {
                self.known[i] = now;
            }
        }
        for &(i, [offset, var, mad, known]) in &far.rest {
            if let Some(o) = self.offset.get_mut(i) {
                *o = offset;
            }
            (self.var[i], self.mad[i], self.known[i]) = (var, mad, known);
        }
    }

    /// Move the centres and switch the scales that are due.
    #[inline(never)]
    fn settle(&mut self, rows: f64, moves: &mut Moves) {
        moves.shift.clear();
        moves.shift.resize(self.var.len(), 0.0);
        for i in 0..self.var.len() {
            let (var, bears) = (self.var[i], rows * self.mad[i] * self.mad[i]);
            let was = self.is_known(i);
            let mut to_mean = !self.offset.is_empty() && off_centre(self.offset[i], var);
            if was && lost(bears, var, self.known[i]) {
                self.known[i] = 0.0;
                to_mean = true;
                moves
                    .rescaled
                    .push((i, if var > 0.0 { var.sqrt() } else { 1.0 }));
            } else if !was && knows(bears, var) {
                self.known[i] = var;
                to_mean = true;
                moves.rescaled.push((i, 1.0 / var.sqrt()));
            }
            if to_mean && self.centred() {
                let c = self.center[i] + self.offset[i];
                let step = c - self.center[i];
                self.offset[i] -= step;
                self.center[i] = c;
                if was {
                    moves.shift[i] = step;
                    moves.shifted |= step != 0.0;
                }
            }
        }
    }

    pub(super) fn fits(&self, p: usize, centred: bool) -> bool {
        let c = if centred { p } else { 0 };
        self.center.len() == c
            && self.offset.len() == c
            && [&self.var, &self.mad, &self.known]
                .iter()
                .all(|v| v.len() == p)
            && (self.run.is_empty() || self.run.len() == p)
    }

    pub(super) fn is_valid(&self) -> bool {
        let at_least_0 = |v: &f64| v.is_finite() && *v >= 0.0;
        self.center
            .iter()
            .chain(&self.offset)
            .all(|v| v.is_finite())
            && self
                .var
                .iter()
                .chain(&self.mad)
                .chain(&self.known)
                .chain(&self.run)
                .chain([&self.weight, &self.rows, &self.sum, &self.sum_sq])
                .all(at_least_0)
            && (self.weight > 0.0) == (self.rows > 0.0)
    }
}

/// Whether `bears = rows · mad²` rows bear on a variance `var` enough for its
/// root to be known. For two values, a one-hot column among them, `mad²/var`
/// is `4q(1 − q)` and the root's relative standard error is at most
/// `(rows · mad² / var)^−½`; a normal variable's is smaller still.
#[inline(always)]
pub(super) fn borne(bears: f64, var: f64) -> bool {
    bears >= KNOWN * var
}

/// Whether the scale of a feature is known: [`borne`], and a variance the
/// coefficients can be divided by.
#[inline(always)]
pub(super) fn knows(bears: f64, var: f64) -> bool {
    borne(bears, var) && var >= LEAST_VARIANCE
}

/// Whether a scale last known at the variance `at` is known no longer.
#[inline(always)]
pub(super) fn lost(bears: f64, var: f64, at: f64) -> bool {
    bears < LOST * var && var < at || var < LEAST_VARIANCE
}

/// Whether the mean is far enough from the centre to move it.
#[inline(always)]
pub(super) fn off_centre(offset: f64, var: f64) -> bool {
    offset * offset > MOVED2 * var
}

/// The deviation a variance takes ([`comp::resolved`]).
#[inline(always)]
pub(super) fn resolved(d: f64, x: f64, c: f64) -> f64 {
    comp::resolved(d, x, c)
}

#[cfg(test)]
mod mutant_tests;
