//! `TDigestModel`: one merging t-digest ([`crate::TDigest`]) per target
//! column, read at a list of quantile levels before each row is added. The
//! bank's `tdigest` kind.
//!
//! For target `t` with digest `D_t`, level `p` and the row's value `y`:
//!
//! ```text
//! q_p,t  = D_t.quantile(p)        read before the row (out of sample)
//! es_p,t = D_t.tail_mean(p)       the same digest's centroids past the
//!                                 level, the boundary one split: the lower
//!                                 tail below 0.5, the upper at and above
//!                                 it (the median's, by that convention)
//! D_t   <- D_t + (y, w)           a row of weight w > 0 with y present
//! W_t   <- W_t + w,   S_t <- S_t + w^2
//! ```
//!
//! **When a level is withheld.** `n_t = W_t^2 / S_t` is Kish's effective
//! size of the rows the digest holds: the number of rows of equal weight
//! that carry the same information, `W_t` itself for rows of weight 1, and
//! the same whatever scale every weight is given. The sample's `i`-th
//! smallest of `n` rows sits at expected level `i / (n + 1)` of the
//! distribution it is drawn from (the plotting position of Weibull's
//! definition, Hyndman and Fan's sixth); a level below `1 / (n + 1)` or
//! above `n / (n + 1)` lies past the smallest or largest row in
//! expectation, so the rows do not identify it: no rows bracket it, and the
//! digest's read there is the minimum or the maximum, not the level. The
//! level is reported where
//!
//! ```text
//! p (n_t + 1) >= 1   and   p (n_t + 1) <= n_t
//! ```
//!
//! and withheld otherwise, as NaN, with its tail mean (a tail whose level
//! is not identified holds no row in expectation), for the stream to name
//! ([`TDigestModel::beyond_sample`]). The rule is the condition itself, at
//! every sample size; no count of rows is fixed. Levels of 0.25 and 0.75 are
//! identified by 3 rows of equal weight, so reported from the fourth row,
//! which reads them; 0.05 and 0.95 by 19, from the twentieth; 0.01 and 0.99
//! by 99, from the hundredth.
//!
//! **A decay** (`half_life` or `lam`, on rows or on the clock; none by
//! default) weighs a row learned `a` clock units ago at
//! `w f(a) = w 0.5^(a / half_life)` (or `w lam^a`), the age summed over the
//! learned rows' steps as every model's is. With `f_r` the factor of row
//! `r`'s step (`decay.factor(d_clock)`), after the row is read:
//!
//! ```text
//! W_t <- f_r W_t + w,   S_t <- f_r^2 S_t + w^2,   n_eff <- f_r n_eff + w
//! g   <- g / f_r                     the forward scale, 1 at the start
//! D_t <- D_t + (y, w g)              the row at its forward weight
//! ```
//!
//! so a centroid holds `sum_i w_i g_i`, and its share of the digest's
//! weight, `w_i g_i / sum_j w_j g_j = w_i f(a_i) / sum_j w_j f(a_j)`, is
//! the row's decayed share: every merge and every read takes only such
//! ratios, so the digest is the one built from the decay-weighted rows
//! (forward decay: Cormode, Shkapenyuk, Srivastava and Xu, "Forward decay:
//! a practical time decay model for streaming systems", ICDE 2009). The
//! row's own step costs `O(n_targets)`, not a pass over the centroids.
//! Where `g` reaches `2^64` every held weight and `g` are scaled by the
//! same power of two ([`crate::TDigest::halve_weights`]), which is exact,
//! so no read moves; a weight that falls out of the normal range, `2^-1022`
//! of the newest row's, rounds, and one that reaches 0 leaves the digest. A
//! factor of exactly 0 (a step past about 1075 half-lives) forgets every
//! row. The factor is the `libm` crate's `exp2` and `pow`
//! ([`crate::Decay::portable_factor`]), not the platform's: a weight decides
//! which centroids merge, a discrete outcome, so the digests are the same
//! bits on every OS.
//!
//! A decayed read keeps its end pieces flat and runs a line between two
//! centroids only within the lighter one's half-weight of their boundary
//! ([`crate::TDigest::each_quantile_and_tail_flat_ends`]): the smallest and
//! largest rows seen do not decay, nor does a centroid's mean, and a line to
//! a centroid whose weight has gone reads mass no row carries. Kish's `n_t` is the decayed sums'
//! (`W_t^2 / S_t`), so the rule above withholds a level the decayed rows do
//! not identify: under a row half-life `h`, `n_t` tends to
//! `(1 + lam) / (1 - lam)`, about `2.885 h`.
//!
//! **The weight.** `n_eff` is every learned row's weight before the row
//! and before its own decay (hard rule 8), decayed under a decay: the
//! shared weight; each target's own `W_t` is its rows' alone. A row of
//! weight 0 learns nothing and is no row of the clock (hard rule 9; handed
//! to the model directly, it decays the state as its step says, and the
//! bank hands it none); a target that is absent or not usable is not added.
//!
//! **State**, bounded by the settings alone: `n_targets` digests of at most
//! [`crate::TDigest::max_bytes`] bytes each, plus two numbers a target, and
//! under a decay the decay and `g` (each written only when set). Checked
//! against `max_state_bytes` when the model is built.

use serde::{Deserialize, Serialize};

use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::{Decay, TDigest};

/// The settings of a [`TDigestModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TDigestModelCfg {
    /// One digest per target column.
    pub n_targets: usize,
    /// The digest's `delta` ([`crate::TDigest`]): 100 by default.
    pub compression: f64,
    /// The levels read, each in (0, 1), no two alike; per target, one
    /// quantile a level, then one tail mean a level, in this order.
    pub levels: Vec<f64>,
    /// The bytes a group's state may hold; `None` is 256 KB.
    pub max_state_bytes: Option<u64>,
    /// The decay on the model's clock: `Halflife(inf)`, none, by default,
    /// written only when another.
    #[serde(default = "no_decay", skip_serializing_if = "is_no_decay")]
    pub decay: Decay,
}

/// No decay: a `half_life` of `inf`, the default.
fn no_decay() -> Decay {
    Decay::Halflife(f64::INFINITY)
}

fn is_no_decay(d: &Decay) -> bool {
    matches!(d, Decay::Halflife(h) if *h == f64::INFINITY)
}

/// The forward scale at which every held weight is scaled back down by a
/// power of two: `2^64`, so a row's forward weight, at most `1e100` times
/// it, stays far within a double's range.
pub(crate) const FORWARD_CEILING: f64 = 18_446_744_073_709_551_616.0;

#[cfg(test)]
thread_local! {
    /// A test's ceiling in place of [`FORWARD_CEILING`], to run a stream
    /// with no rescaling beside the same stream rescaled.
    static TEST_CEILING: std::cell::Cell<f64> = const { std::cell::Cell::new(FORWARD_CEILING) };
}

/// The forward scale's ceiling: [`FORWARD_CEILING`], or a test's own.
fn ceiling() -> f64 {
    #[cfg(test)]
    {
        TEST_CEILING.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        FORWARD_CEILING
    }
}

fn is_one(g: &f64) -> bool {
    *g == 1.0
}

fn one() -> f64 {
    1.0
}

/// The compression a `tdigest` spec takes when it gives none.
pub const TDIGEST_COMPRESSION: f64 = 100.0;

impl TDigestModelCfg {
    fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// The most bytes the state can hold: each target's fullest digest and
    /// its two sums, and the header.
    pub fn max_bytes(&self) -> u64 {
        (std::mem::size_of::<TDigestModel>() as u64)
            .saturating_add(
                (self.n_targets as u64)
                    .saturating_mul(TDigest::max_bytes(self.compression).saturating_add(16)),
            )
            .saturating_add((self.levels.len() as u64).saturating_mul(8))
    }

    pub fn validate(&self) -> Result<(), String> {
        self.decay.check().map_err(|e| format!("tdigest: {e}"))?;
        if self.n_targets == 0 {
            return Err(
                "tdigest: it needs at least one target, a column whose quantiles it \
                 reads. Name the column in targets."
                    .into(),
            );
        }
        TDigest::new(self.compression).map_err(|e| e.replace("TDigest:", "tdigest:"))?;
        if self.levels.is_empty() {
            return Err(
                "tdigest: quantiles must list at least one level, but it is empty. \
                 Give the levels to read, such as [0.05, 0.25, 0.95]."
                    .into(),
            );
        }
        if let Some(p) = self.levels.iter().find(|p| !(**p > 0.0 && **p < 1.0)) {
            return Err(format!(
                "tdigest: each of quantiles must be above 0 and below 1, but one is {p}. A \
                 level of 0 or 1 is the smallest or largest row, which no sample identifies \
                 as a quantile. Give levels strictly between 0 and 1."
            ));
        }
        for (i, p) in self.levels.iter().enumerate() {
            if self.levels[..i].iter().any(|q| q.to_bits() == p.to_bits()) {
                return Err(format!(
                    "tdigest: quantiles lists {p} twice, and each level names an output. \
                     List each level once."
                ));
            }
        }
        // A level the compression cannot resolve once the stream is long:
        // its rank in the outer half of the end centroid, read as a line to
        // the smallest or largest row (review 584, M21-3). What the
        // settings alone decide is checked at the call.
        let edge = TDigest::resolved_from(self.compression);
        if let Some(&p) = self.levels.iter().find(|&&p| p.min(1.0 - p) < edge) {
            let side = p.min(1.0 - p);
            // Exact smallest whole compression whose `resolved_from` reaches
            // `side`: `resolved_from` is monotonically non-increasing and
            // reaches 0.0 well below `u32::MAX` (PLAN 1011).
            let mut lo = self.compression as u64;
            let mut hi = u64::from(u32::MAX);
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if TDigest::resolved_from(mid as f64) > side {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let need = hi;
            return Err(format!(
                "tdigest: at compression {} the outer centroid may hold {:.2e} of the rows, so \
                 the level {p} falls in its outer half once the stream is long, where the read \
                 is a straight line to the smallest or largest row seen, not the level. Raise \
                 compression to at least {need}, or read a level nearer the middle.",
                self.compression,
                2.0 * edge
            ));
        }
        check_max_state_bytes("tdigest", self.max_state_bytes)?;
        let (most, cap) = (self.max_bytes(), self.cap());
        if most > cap {
            return Err(format!(
                "tdigest: at compression {} a group's {} digests may hold {most} bytes, past \
                 {cap_w0}. Lower the compression, read fewer targets in this spec, \
                 or raise max_state_bytes.",
                self.compression,
                self.n_targets,
                cap_w0 = crate::cap_words::cap_bare(cap)
            ));
        }
        Ok(())
    }
}

/// A t-digest a target, read at the configured levels (the module's
/// equations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TDigestModel {
    pub(crate) cfg: TDigestModelCfg,
    digests: Vec<TDigest>,
    /// Every learned row's weight: the shared `n_eff`.
    w_sum: f64,
    /// Per target, the weight `W_t` and the squared weights `S_t` of the
    /// rows its digest holds.
    target_w: Vec<f64>,
    target_w2: Vec<f64>,
    /// Under a decay, the forward scale `g`: the weight a row of weight 1
    /// enters the digests with, `1 / prod f` over the steps since the
    /// digests' weights were last scaled; 1 without one.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    forward: f64,
}

/// `x = m 2^e` with `m` in [1, 2), for a positive finite `x` (a
/// subnormal one too).
pub(crate) fn split(x: f64) -> (f64, i32) {
    let (x, shift) = if x < f64::MIN_POSITIVE {
        (x * FORWARD_CEILING, 64)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let m = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1023_u64 << 52));
    (m, e - shift)
}

/// Whether level `p` is identified by `n` rows of equal weight: within the
/// plotting positions of the smallest and largest, `1/(n+1)` and
/// `n/(n+1)` (the module's rule). The upper edge is tested as
/// `p (n + 1) <= n`, never forming `1 - p`, whose rounding read a level one
/// row later than its mirror (`1 - 0.9` is `0.09999999999999998`: 0.1 from
/// the 9th row and 0.9 from the 10th; review 584, M21-9).
pub fn level_identified(p: f64, n: f64) -> bool {
    let at = p * (n + 1.0);
    at >= 1.0 && at <= n
}

/// The fewest rows of equal weight that identify level `p`
/// ([`level_identified`]): what a row window must hold, since Kish's size
/// of its rows is at most their count (Cauchy-Schwarz).
pub fn rows_to_identify(p: f64) -> usize {
    let side = p.min(1.0 - p);
    let mut n = (1.0 / side).ceil().max(2.0) as usize - 1;
    while !level_identified(p, n as f64) {
        n += 1;
    }
    while n > 1 && level_identified(p, (n - 1) as f64) {
        n -= 1;
    }
    n
}

impl TDigestModel {
    pub fn new(cfg: TDigestModelCfg) -> Result<Self, String> {
        cfg.validate()?;
        let digest = TDigest::new(cfg.compression)?;
        let n = cfg.n_targets;
        Ok(Self {
            digests: vec![digest; n],
            w_sum: 0.0,
            target_w: vec![0.0; n],
            target_w2: vec![0.0; n],
            forward: 1.0,
            cfg,
        })
    }

    /// The step's decay by `f`, before the row is added (the module's
    /// recursion): the sums decay, and the forward scale grows by `1 / f`,
    /// every held weight and the scale brought back down by the same power
    /// of two where it would pass [`FORWARD_CEILING`].
    fn decay_by(&mut self, f: f64) {
        if f == 1.0 {
            return;
        }
        self.w_sum *= f;
        for (w, w2) in self.target_w.iter_mut().zip(&mut self.target_w2) {
            *w *= f;
            *w2 *= f * f;
        }
        if f == 0.0 {
            // Every row's weight is gone: the digests start again.
            for d in &mut self.digests {
                d.reset();
            }
            self.forward = 1.0;
            return;
        }
        let g = self.forward / f;
        if g < ceiling() {
            self.forward = g;
            return;
        }
        // `g = (m_g / m_f) 2^(e_g - e_f)` with each mantissa in [1, 2): the
        // weights and the scale times `2^-(e_g - e_f)`, the scale's
        // mantissa what remains, the same bits `g`'s own would be had the
        // exponent no ceiling.
        let (m_g, e_g) = split(self.forward);
        let (m_f, e_f) = split(f);
        let k = e_g - e_f;
        debug_assert!(k > 0);
        for d in &mut self.digests {
            d.halve_weights(k as u32);
        }
        self.forward = m_g / m_f;
    }

    /// The decay on the model's clock.
    pub fn decay(&self) -> Decay {
        self.cfg.decay
    }

    pub fn cfg(&self) -> &TDigestModelCfg {
        &self.cfg
    }

    /// Every learned row's weight, decayed under a decay: the shared
    /// `n_eff`.
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Target `j`'s digest.
    pub fn digest(&self, j: usize) -> &TDigest {
        &self.digests[j]
    }

    /// Kish's effective size of target `j`'s rows, `W^2 / S`; 0 before any.
    pub fn effective_rows(&self, j: usize) -> f64 {
        let (w, s) = (self.target_w[j], self.target_w2[j]);
        if s > 0.0 { w / s * w } else { 0.0 }
    }

    /// Whether the next row reads some level of some target as not
    /// identified by its rows (the module's rule), so withheld.
    pub fn beyond_sample(&self) -> bool {
        (0..self.cfg.n_targets).any(|j| {
            let n = self.effective_rows(j);
            self.cfg.levels.iter().any(|&p| !level_identified(p, n))
        })
    }

    /// The bytes the state holds now.
    pub fn bytes(&self) -> u64 {
        std::mem::size_of::<Self>() as u64
            + self.digests.iter().map(|d| d.bytes() as u64).sum::<u64>()
            + 16 * self.cfg.n_targets as u64
            + 8 * self.cfg.levels.len() as u64
    }

    /// The levels and their tail means read before the next row, target by
    /// target (the quantiles at `2 nl j + l`, the tail means at
    /// `2 nl j + nl + l`), NaN where a level is withheld.
    fn read_into(&self, out: &mut Step) {
        let nl = self.cfg.levels.len();
        out.pred.clear();
        out.pred.resize(self.cfg.n_targets * 2 * nl, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;
        let flat = self.cfg.decay.decays();
        for (j, d) in self.digests.iter().enumerate() {
            let n = self.effective_rows(j);
            if !self.cfg.levels.iter().any(|&p| level_identified(p, n)) {
                continue;
            }
            let put = |li: usize, r: Option<(f64, f64)>| {
                if let Some((q, es)) = r.filter(|_| level_identified(self.cfg.levels[li], n)) {
                    out.pred[2 * nl * j + li] = q;
                    out.pred[2 * nl * j + nl + li] = es;
                }
            };
            if flat {
                d.each_quantile_and_tail_flat_ends(&self.cfg.levels, put);
            } else {
                d.each_quantile_and_tail(&self.cfg.levels, put);
            }
        }
    }

    /// Whether a restored state has the shape [`Self::new`] gives it.
    fn has_shape(&self) -> bool {
        let n = self.cfg.n_targets;
        self.digests.len() == n
            && self.target_w.len() == n
            && self.target_w2.len() == n
            && self.digests.iter().all(|d| {
                d.compression().to_bits() == self.cfg.compression.to_bits() && d.has_shape()
            })
            && self
                .target_w
                .iter()
                .chain(&self.target_w2)
                .chain(std::iter::once(&self.w_sum))
                .all(|w| w.is_finite() && *w >= 0.0)
            && if self.cfg.decay.decays() {
                // At most the ceiling, and at least the `1/2` a scaling
                // leaves.
                self.forward >= 0.5 && self.forward < FORWARD_CEILING
            } else {
                self.forward == 1.0
            }
    }
}

impl OnlineModel for TDigestModel {
    /// The digests at the most their compression holds: a figure of the
    /// settings, so a state reloaded with its vectors allocated anew counts
    /// the same.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.cfg.max_bytes())
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): a level past the plotting position of the smallest or largest row.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.beyond_sample() {
            crate::Reason::LevelBeyondSample
        } else {
            crate::Reason::None
        }
    }

    fn step_row_into(
        &mut self,
        _x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // A value or a weight that is not usable, by the rule every model
        // keeps (`OnlineModel`): such a value is absent, and such a weight
        // learns nothing. The model reads no features.
        if let Some(refused) = crate::model::refused_step(self, &[], y, d_clock, weight) {
            *out = refused;
            return;
        }
        self.read_into(out);
        // The row's own decay, after its read (hard rule 8: `n_eff` before
        // it). Handed to the model directly, a row of weight 0 decays the
        // state as its step says and learns nothing; the bank hands it
        // none, so it moves no clock there (hard rule 9).
        if self.cfg.decay.decays() {
            self.decay_by(self.cfg.decay.portable_factor(d_clock));
        }
        if weight <= 0.0 {
            return;
        }
        self.w_sum += weight;
        let entered = weight * self.forward;
        for (j, d) in self.digests.iter_mut().enumerate() {
            if let Some(v) = y.get(j).copied().flatten() {
                d.update(v, entered);
                self.target_w[j] += weight;
                self.target_w2[j] += weight * weight;
            }
        }
    }

    fn predict(&self, _x: &[f64], _d_clock: f64) -> Step {
        let mut out = Step::default();
        self.read_into(&mut out);
        out
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.target_w);
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::TDigest(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::TDigest(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("tdigest", m.cfg.validate())?;
                m.digests.iter_mut().for_each(TDigest::cut_loaded);
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "tdigest",
                        "its digests have the wrong shape",
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "tdigest",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    /// The digests are the targets'; the model reads no features.
    fn n_features(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_targets * 2 * self.cfg.levels.len()
    }
}

#[cfg(test)]
#[path = "tdigest/model_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tdigest/decay_tests.rs"]
mod decay_tests;
#[cfg(test)]
#[path = "tdigest/model_mutant_tests.rs"]
mod mutant_tests;
