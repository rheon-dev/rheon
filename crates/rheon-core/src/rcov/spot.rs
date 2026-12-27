//! `rcov`'s spot covariance: the covariance per unit of clock at each row,
//! read from the returns before it (docs/PLAN.md task 789).
//!
//! A block's estimate comes once, at the block's close. This one is read on
//! every row, from a one-sided exponential kernel over the past returns --
//! Kristensen's (2010) kernel estimator of the spot covariance, on any
//! clock. With `h` the bandwidth in clock units, a learned return `r` that
//! covers `dt` of clock, `p` the return before it and `λ = e^(−d/h)` the
//! decay over the clock `d` since the last learned row:
//!
//! ```text
//! plain:  S ← λS + r r'
//! lag1:   S ← λS + r r' + ½(1 + λ)(r p' + p r')
//! D ← λD + dt            reading: S / D
//! ```
//!
//! `D` is the decayed clock the returns cover, never their weight: `r r'`
//! has mean `c·dt`, so `S/D` has mean `c` whatever the spacing, where a
//! division by the weight would read `c` times the mean step.
//!
//! # Price noise
//!
//! A price that is the efficient one plus an error `ε` of variance `Ω` gives
//! returns that hold `ε_i − ε_{i−1}`, so `plain` reads `c + 2Ω/dt`. `lag1`
//! adds Zhou's (1996) lag-one products. The error `ε_{i−1}` enters `r_i r_i'`
//! at weight 1 and `r_{i−1} r_{i−1}'` at `λ_i`, and each of the two lagged
//! products at −1, so at `½(1 + λ_i)` they take out every `ε ε'` but the ones
//! at the two ends of an unbroken run of returns. The newest is left: a
//! bias of `Ω/D`, about `Ω/h`, against `plain`'s `2Ω/dt`. A weight of 1
//! would have no bias in the mean and a larger variance, by more than the
//! bias squared at every spacing simulated.
//!
//! The cost is variance. `Var(r_a²) = 2c²dt²` and the lagged product adds
//! `(1 + λ)²c²·dt·dt_prev`: three times `plain`'s on a regular clock, twice
//! on a Poisson one. And `S` need not be positive semi-definite, so under
//! `psd` a negative eigenvalue is clipped at the read, as a block's is. The
//! sums are never clipped.
//!
//! # What a reading waits for
//!
//! With `V ← λ²V + 2dt² + (1 + λ)²·dt·dt_prev`, `V/D²` is that relative
//! variance of a variance's reading, from the clock alone. A reading is
//! withheld until it is below 1: before that, a variance's standard error is
//! as large as the variance, as from a single return. It is the same
//! condition on the first rows, after a gap many bandwidths long, and under a
//! bandwidth shorter than the rows are apart, and no count of rows is in it.
//!
//! The ratio itself is kept, `R = V/D²`, by the shares of the new `D` that
//! the old one and the row are:
//!
//! ```text
//! a = dt / D'      b = λD / D'      D' = λD + dt
//! R ← b²R + 2a² + (1 + λ)²·a·dt_prev / D'
//! ```
//!
//! `V` is a square of the clock, and no unit holds one: in the clock's it
//! passes under the doubles for steps below 1e-162, in bandwidths over them
//! for a bandwidth under 1e-154 of a step. `a` and `b` are at most 1 in any.
//!
//! # Math library
//!
//! Uses `libm::exp` for the kernel decay `λ = e^(−d/h)` because `R < 1`
//! (`NotIdentified`) and the PSD check (`psd_clipped`) are discrete threshold
//! decisions that must agree across platforms.
//!
//! # Which clock a return covers
//!
//! The step from the row before it in the stream. A row skipped for a null
//! ends the pair: the next return covers its own step, while the decay takes
//! the whole time. The first return of a stream, and the first after a break
//! ([`crate::OnlineModel::clear_lags`]), covers a time nobody knows, and is
//! in no sum.

use serde::{Deserialize, Serialize};

use crate::{ClockValue, Reason};

/// Which spot estimator; see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RcovSpotKind {
    Plain,
    Lag1,
}

impl RcovSpotKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Lag1 => "lag1",
        }
    }

    /// The kind [`Self::as_str`] names.
    pub fn of(word: &str) -> Option<Self> {
        [Self::Plain, Self::Lag1]
            .into_iter()
            .find(|k| k.as_str() == word)
    }
}

/// The spot reading's settings, off where [`super::RcovCfg::spot`] is `None`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RcovSpotCfg {
    /// The kernel's bandwidth `h` in clock units, finite and above 0: a
    /// return `h` old weighs `1/e` of a new one.
    pub bandwidth: f64,
    pub kind: RcovSpotKind,
    /// Whether the block estimate runs beside the spot one. Without it none
    /// of the block's sums and rings are kept.
    pub block: bool,
}

impl RcovSpotCfg {
    pub(super) fn validate(&self, no: &mut crate::Refusals) {
        if !(self.bandwidth > 0.0 && self.bandwidth.is_finite()) {
            no.refuse(format!(
                "rcov: spot_bandwidth must be finite and above 0, but it is {}. Set \
                 spot_bandwidth to a finite positive number of clock units.",
                self.bandwidth
            ));
        }
    }
}

/// The entries of a packed upper triangle of `k` assets.
pub(super) fn tri(k: usize) -> usize {
    k * (k + 1) / 2
}

/// A buffer the read works in: not state. A copy keeps none of it and any
/// two are equal.
#[derive(Default)]
pub(super) struct Work(Vec<f64>);

impl Clone for Work {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for Work {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for Work {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Work")
    }
}

/// The spot estimator's state; see the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Spot {
    /// `S`, its upper triangle row by row.
    s: Vec<f64>,
    /// `D`, `V/D²` and the returns' decayed weight.
    d: f64,
    rel: f64,
    w: f64,
    /// The last learned return and the clock it covers: what the next pairs
    /// with. Empty under `plain`, and where the next row pairs with nothing.
    prev: Vec<f64>,
    dt_prev: f64,
    /// Whether the row before the next one is known, so that the next
    /// return's clock is.
    joined: bool,
    /// That row's clock, where the caller hands clocks.
    last: Option<ClockValue>,
    /// The clock of the row about to be learned
    /// ([`crate::OnlineModel::clock_next`]).
    #[serde(skip)]
    next: Option<ClockValue>,
    #[serde(skip)]
    work: Work,
}

impl Spot {
    pub(super) fn new(k: usize) -> Self {
        Self {
            s: vec![0.0; tri(k)],
            d: 0.0,
            rel: 0.0,
            w: 0.0,
            prev: Vec::new(),
            dt_prev: 0.0,
            joined: false,
            last: None,
            next: None,
            work: Work::default(),
        }
    }

    /// The decayed weight of the returns in the sums.
    pub(super) fn weight(&self) -> f64 {
        self.w
    }

    /// The numbers of the state in bytes, the paired return at its full
    /// width.
    pub(super) fn bytes(k: usize, cfg: &RcovSpotCfg) -> u64 {
        let prev = if cfg.kind == RcovSpotKind::Lag1 { k } else { 0 };
        (tri(k) as u64)
            .saturating_add(prev as u64 + 6)
            .saturating_mul(8)
    }

    /// Whether a restored state is one of `k` assets under `cfg`.
    pub(super) fn has_shape(&self, k: usize, cfg: &RcovSpotCfg) -> bool {
        let paired = self.prev.len() == k && cfg.kind == RcovSpotKind::Lag1;
        self.s.len() == tri(k)
            && (self.prev.is_empty() || paired)
            && [self.d, self.rel, self.w, self.dt_prev]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0)
            && self.s.iter().all(|x| x.is_finite())
            && self.prev.iter().all(|x| x.is_finite())
    }

    pub(super) fn clock_next(&mut self, clock: ClockValue) {
        self.next = Some(clock);
    }

    /// A row the stream skipped: the next return covers the step from it,
    /// and has no neighbour to pair with.
    pub(super) fn clock_skipped(&mut self, clock: ClockValue) {
        self.prev.clear();
        self.joined = true;
        self.last = Some(clock);
    }

    /// A break: nothing says what the next return covers.
    pub(super) fn clear_lags(&mut self) {
        self.prev.clear();
        self.joined = false;
        self.last = None;
    }

    /// Age the sums by `d_clock`, and take the row's return where the row
    /// has weight.
    pub(super) fn step(&mut self, cfg: &RcovSpotCfg, x: &[f64], d_clock: f64, learned: bool) {
        let clock = self.next.take();
        let lam = libm::exp(-(d_clock / cfg.bandwidth));
        // Alike decay leaves `rel` as it is.
        self.d *= lam;
        self.w *= lam;
        if !learned {
            self.s.iter_mut().for_each(|s| *s *= lam);
            return;
        }
        let covers = match (clock, self.last) {
            _ if !self.joined => None,
            (Some(c), Some(l)) => Some(c.delta(l)).filter(|dt| *dt >= 0.0),
            _ => Some(d_clock),
        };
        self.joined = true;
        self.last = clock;
        let Some(dt) = covers else {
            self.prev.clear();
            self.s.iter_mut().for_each(|s| *s *= lam);
            return;
        };
        let (kept, d) = (self.d, self.d + dt);
        let mut lagged = 0.0;
        let k = x.len();
        let mut rest = self.s.as_mut_slice();
        if self.prev.is_empty() {
            for i in 0..k {
                let (row, tail) = rest.split_at_mut(k - i);
                for (s, &xj) in row.iter_mut().zip(&x[i..]) {
                    *s = lam * *s + x[i] * xj;
                }
                rest = tail;
            }
        } else {
            let c = 0.5 * (1.0 + lam);
            for i in 0..k {
                let (row, tail) = rest.split_at_mut(k - i);
                let (cx, cp) = (c * x[i], c * self.prev[i]);
                for ((s, &xj), &pj) in row.iter_mut().zip(&x[i..]).zip(&self.prev[i..]) {
                    // The lagged pair first, so a diagonal entry is the same
                    // sum in either order of its two products.
                    *s = lam * *s + (x[i] * xj + (cx * pj + cp * xj));
                }
                rest = tail;
            }
            lagged = (1.0 + lam) * (1.0 + lam) * self.dt_prev;
        }
        self.d = d;
        self.rel = if d > 0.0 {
            let (a, b) = (dt / d, kept / d);
            // A step many times shorter than the one before, whose own weight
            // is gone, can pass the doubles: far over 1 is all that is read.
            (b * b * self.rel + 2.0 * a * a + a * lagged / d).min(f64::MAX)
        } else {
            0.0
        };
        self.w += 1.0;
        if cfg.kind == RcovSpotKind::Lag1 {
            self.prev.clear();
            self.prev.extend_from_slice(x);
            self.dt_prev = dt;
        }
    }

    /// The reading into `out`: the upper triangle row by row, then, with
    /// `flag`, whether a negative eigenvalue was clipped (`NaN` where that
    /// is unknown). `NaN` throughout where it is withheld, and why.
    pub(super) fn read(&self, k: usize, flag: bool, work: &mut Work, out: &mut Vec<f64>) -> Reason {
        out.clear();
        // A `d` of 0 is of no clock, and one under the normal doubles has lost
        // its last digits to its decay.
        if self.rel >= 1.0 || !self.d.is_normal() {
            out.resize(tri(k) + usize::from(flag), f64::NAN);
            return Reason::NotIdentified;
        }
        // A local, which the loop does not read again at each entry.
        let d = self.d;
        out.extend(self.s.iter().map(|s| s / d));
        if flag {
            let clipped = if positive_definite(out, k, &mut work.0) {
                Some(false)
            } else {
                clip(out, k)
            };
            out.push(clipped.map_or(f64::NAN, |c| f64::from(u8::from(c))));
        }
        Reason::None
    }

    /// [`Self::read`] in the state's own buffer.
    pub(super) fn read_kept(&mut self, k: usize, flag: bool, out: &mut Vec<f64>) -> Reason {
        let mut work = std::mem::take(&mut self.work);
        let reason = self.read(k, flag, &mut work, out);
        self.work = work;
        reason
    }
}

/// Whether the packed upper triangle `a` has a Cholesky factor, every pivot
/// above 0: then it has no negative eigenvalue and the eigendecomposition,
/// some twenty times the work, is not run.
fn positive_definite(a: &[f64], k: usize, u: &mut Vec<f64>) -> bool {
    u.clear();
    u.extend_from_slice(a);
    let mut rest = u.as_mut_slice();
    for i in 0..k {
        // The row `i` of the factor, unscaled, then its product out of each
        // row below.
        let (row, mut below) = rest.split_at_mut(k - i);
        let pivot = row[0];
        // `NaN` is no pivot either.
        if pivot.is_nan() || pivot <= 0.0 {
            return false;
        }
        for j in 1..k - i {
            let f = row[j] / pivot;
            let (next, tail) = below.split_at_mut(k - i - j);
            for (b, &r) in next.iter_mut().zip(&row[j..]) {
                *b -= f * r;
            }
            below = tail;
        }
        rest = &mut rest[k - i..];
    }
    true
}

/// `a` with its negative eigenvalues clipped at 0, and whether any was;
/// `None`, and `a` as it stands, where the decomposition failed.
fn clip(a: &mut [f64], k: usize) -> Option<bool> {
    let mut full = vec![0.0; k * k];
    let mut at = 0;
    for i in 0..k {
        for j in i..k {
            full[i * k + j] = a[at];
            full[j * k + i] = a[at];
            at += 1;
        }
    }
    let (fixed, clipped) = super::clip_psd(&full, k)?;
    if clipped {
        let mut at = 0;
        for i in 0..k {
            a[at..at + k - i].copy_from_slice(&fixed[i * k + i..(i + 1) * k]);
            at += k - i;
        }
    }
    Some(clipped)
}

#[cfg(test)]
#[path = "spot_tests.rs"]
mod tests;
