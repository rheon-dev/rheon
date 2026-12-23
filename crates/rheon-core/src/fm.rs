//! Factorization machines (Rendle 2010), and field-aware factorization
//! machines (Juan, Zhuang, Chin and Lin 2016), fitted by one stochastic
//! gradient step a row: `sgd`'s step on a model with every pairwise
//! interaction of the features, each interaction's weight the inner product
//! of two low-rank latent vectors.
//!
//! With `p` features, `k` factors, a latent vector `v_i` of `k` numbers per
//! feature, and `x` the row's features, the raw score is
//!
//! ```text
//! r = w_0 + Σ_i w_i x_i + Σ_{i<j} ⟨v_i, v_j⟩ x_i x_j
//!   = w_0 + Σ_i w_i x_i + ½ Σ_q [ (Σ_i v_iq x_i)² − Σ_i v_iq² x_i² ]      O(pk)
//! ```
//!
//! and under `fields` (feature `i` in field `f_i`, `F` fields) each feature
//! keeps a latent vector per field, `v_{i,g}`, and pairs `i, j` by the
//! vector each keeps for the other's field:
//!
//! ```text
//! r = w_0 + Σ_i w_i x_i + Σ_{i<j} ⟨v_{i,f_j}, v_{j,f_i}⟩ x_i x_j            O(p²k)
//! ```
//!
//! The prediction is `p = r` under the squared loss, `p = σ(r) = 1/(1 + e^−r)`
//! under the logistic loss, and `d = p − y` is the loss's derivative in `r`
//! for both (`½(p − y)²`; the Bernoulli log loss, the label clamped into
//! `[0, 1]` as `sgd` clamps it). The row's gradient, from the parameters as
//! they stood before the row, each coordinate clipped at `±clip_gradient` as
//! `sgd` clips its slopes, `ω = w/u` the row's weight in the stream's own unit
//! (`sgd`'s *Row weights*, [`crate::own_size`]):
//!
//! ```text
//! g_0     = d·ω                                         the intercept, not penalised
//! g_i     = d·ω·x_i + l2·w_i
//! g_{v,iq} = d·ω·(x_i s_q − v_iq x_i²) + l2_latent·v_iq,   s_q = Σ_j v_jq x_j        (FM)
//! g_{v,igq} = d·ω·Σ_{j≠i, f_j=g} v_{j,f_i,q} x_i x_j + l2_latent·v_{i,g,q}         (FFM)
//! ```
//!
//! then `θ ← θ − η·g` for every parameter at once, the rate `η` the
//! `learning_rate` under `constant`, `lr / (1 + λ·n_eff/u)^power` under
//! `inv_scaling`, and AdaGrad's per-coordinate `lr / (√G + 1e-8)` under
//! `adagrad`, `G ← λG + g²` with the row's own decay `λ`, as `sgd`'s. A
//! field-aware latent `v_{i,g}` that no other feature's field `g` reads
//! enters no score and takes no step, its penalty included.
//!
//! **Initial latents** are drawn once, when the model is built: `v ~
//! N(0, init_std²)` from the counter-based Philox stream (lane
//! [`crate::LANE_FM_LATENT`], one stream a target, keyed by the seed, the
//! group's hash and the spec's name), so a fit is the same in one chunk or
//! many and on every platform. The weights and the intercept start at 0.
//! At latents of exactly 0 the latents' gradient is 0 for ever (a saddle),
//! so `init_std` must be above 0.
//!
//! **Approximate.** This is SGD on a loss that is not convex in the latents:
//! no batch answer exists for it to equal, and the fit depends on the seed
//! and on the rows' order. What it gives up is any guarantee of a global
//! optimum; what it keeps is one pass in a state of `8(1 + p + pk)` bytes a
//! target (`8(1 + p + pFk)` field-aware), twice that under AdaGrad, where
//! the `p(p − 1)/2` interactions as columns of an exact fit would need a
//! Gram of their square.
//!
//! **Decay.** Only the weight decays: `n_eff` (hard rule 8), which the
//! `min_weight` gate and `inv_scaling` read, and AdaGrad's sums, so an
//! adapted rate re-opens after a gap. The weights and latents do not decay,
//! as `sgd`'s and `pa`'s coefficients do not: an online gradient method
//! forgets by stepping, not by shrinking. A row whose step is not finite in
//! every parameter teaches nothing, so a NaN never enters the state.

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::philox::{DrawStream, LANE_FM_LATENT};
use crate::{Decay, LearningRate};

#[cfg(test)]
mod tests;

/// AdaGrad's `eps`, `sgd`'s: `lr / (√G + eps)`.
const ADA_EPS: f64 = 1e-8;

/// The loss, and with it the link (the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FmLoss {
    /// `½(r − y)²`: a regression, the prediction the raw score.
    Squared,
    /// The Bernoulli log loss: a binary classifier, the prediction
    /// `σ(r)`, a label outside `[0, 1]` clamped into it.
    Logistic,
}

/// The settings of an [`Fm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FmCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    /// The decay `n_eff` and AdaGrad's sums take (the module docs); the
    /// weights and latents take none.
    pub decay: Decay,
    pub loss: FmLoss,
    /// `k`, the latent vectors' length.
    pub n_factors: usize,
    pub learning_rate: f64,
    /// `constant`, `inv_scaling` or `adagrad`, as `sgd`'s; `optimal` is
    /// refused, its schedule being Bottou's for a convex loss.
    pub schedule: LearningRate,
    /// Ridge on the weights `w_i`; the intercept is never penalised.
    pub l2: f64,
    /// Ridge on the latents.
    pub l2_latent: f64,
    /// Cap on each coordinate's gradient (`inf` disables it).
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    pub clip_gradient: f64,
    /// The initial latents' standard deviation.
    pub init_std: f64,
    /// The Philox stream's coordinates (the module docs).
    pub seed: u64,
    pub group_hash: u64,
    pub slot: u64,
    /// Field-aware: the field of each feature, `0..F`, every field used.
    /// `None` is the plain FM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Vec<u32>>,
    pub min_weight: f64,
    /// The bytes a group's state may hold; `None` is
    /// [`crate::DEFAULT_STATE_BYTES`]. The state's size is fixed by the
    /// settings, so it is checked once, when the model is built.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

impl Default for FmCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            loss: FmLoss::Squared,
            n_factors: 10,
            learning_rate: 0.01,
            schedule: LearningRate::Constant,
            l2: 0.0,
            l2_latent: 0.0,
            clip_gradient: 1e3,
            init_std: 0.1,
            seed: 0,
            group_hash: 0,
            slot: 0,
            fields: None,
            min_weight: 0.0,
            max_state_bytes: None,
        }
    }
}

impl FmCfg {
    /// The intercept and the weights: `[w_0, w_1 … w_p]`, or `[w_1 … w_p]`.
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// `F`: 1 for the plain FM.
    pub fn n_fields(&self) -> usize {
        self.fields
            .as_ref()
            .map_or(1, |f| f.iter().map(|&g| g as usize + 1).max().unwrap_or(1))
    }

    /// A target's latent numbers, `p·F·k`.
    pub fn latent_len(&self) -> usize {
        self.n_features * self.n_fields() * self.n_factors
    }

    /// The state's bytes a group: `8·m·(k_total + pFk)`, twice that under
    /// AdaGrad, plus the weights' 8 a target and 8 shared; `None` past
    /// 64 bits.
    pub fn state_bytes(&self) -> Option<u64> {
        let fields = self.fields.as_ref().map_or(Some(1u64), |f| {
            Some(f.iter().map(|&g| u64::from(g) + 1).max().unwrap_or(1))
        })?;
        let latent = (self.n_features as u64)
            .checked_mul(fields)?
            .checked_mul(self.n_factors as u64)?;
        let per = (self.k_total() as u64).checked_add(latent)?;
        let per = if matches!(self.schedule, LearningRate::AdaGrad) {
            per.checked_mul(2)?
        } else {
            per
        };
        (self.n_targets as u64)
            .checked_mul(per.checked_add(1)?)?
            .checked_add(1)?
            .checked_mul(8)
    }

    /// The cap on the state's bytes.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("fm: {e}")));
        if self.n_targets == 0 {
            no.refuse("fm: the model needs at least one target, but it has none. Name a column in targets.");
        }
        if self.n_features == 0 {
            no.refuse(
                "fm: the model needs at least one feature, whose pairs it learns, but it has \
                 none. Name the feature columns in features.",
            );
        }
        if self.n_factors == 0 {
            no.refuse(
                "fm: n_factors must be at least 1, but it is 0, which leaves no latent vector \
                 to pair the features by. Set n_factors to the latent vectors' length, such as 10.",
            );
        }
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.0) {
            no.refuse(format!(
                "fm: learning_rate must be finite and above 0, but it is {}. Set learning_rate \
                 to the step's size, such as 0.01.",
                self.learning_rate
            ));
        }
        match self.schedule {
            LearningRate::Optimal => no.refuse(
                "fm: schedule \"optimal\" is Bottou's rate for a convex loss, and a \
                 factorization machine's loss is not convex in its latents. Use \"constant\", \
                 \"inv_scaling\" or \"adagrad\".",
            ),
            LearningRate::InvScaling { power } if !(power.is_finite() && power >= 0.0) => {
                no.refuse(format!(
                    "fm: power must be finite and at least 0, but it is {power}. Set power to \
                     the inverse scaling's exponent, such as 0.5."
                ));
            }
            _ => {}
        }
        for (name, v) in [("l2", self.l2), ("l2_latent", self.l2_latent)] {
            if !(v.is_finite() && v >= 0.0) {
                no.refuse(format!(
                    "fm: {name} must be finite and at least 0, but it is {v}. Set {name} to 0 \
                     for no penalty, or to a finite positive value."
                ));
            }
        }
        if !(self.clip_gradient.is_finite() && self.clip_gradient > 0.0) {
            no.refuse(format!(
                "fm: clip_gradient must be finite and above 0, but it is {}. Set \
                 clip_gradient to a positive cap, such as the default 1e3.",
                self.clip_gradient
            ));
        }
        if !(self.init_std.is_finite() && self.init_std > 0.0) {
            no.refuse(format!(
                "fm: init_std must be finite and above 0, but it is {}: latents that start at \
                 exactly 0 have a gradient of 0 for ever and learn no interaction. Set init_std \
                 to the initial latents' spread, such as 0.1.",
                self.init_std
            ));
        }
        if self.min_weight.is_nan() || self.min_weight < 0.0 {
            no.refuse(format!(
                "fm: min_weight must be at least 0, but it is {}. Set min_weight to 0 or more.",
                self.min_weight
            ));
        }
        if let Some(f) = &self.fields {
            if f.len() != self.n_features {
                no.refuse(format!(
                    "fm: fields must name one field per feature, but it has {} for {} features. \
                     Give each feature's field, in the features' order.",
                    f.len(),
                    self.n_features
                ));
            } else {
                let n = self.n_fields();
                let mut seen = vec![false; n];
                for &g in f {
                    seen[g as usize] = true;
                }
                if let Some(g) = seen.iter().position(|s| !s) {
                    no.refuse(format!(
                        "fm: fields must number the fields 0 to {} with every one used, but \
                         field {g} has no feature. Give each field a feature, or renumber the fields without a gap.",
                        n - 1
                    ));
                }
            }
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "fm",
            self.max_state_bytes,
        ));
        if self.n_factors > 0 && self.n_features > 0 && self.n_targets > 0 {
            let cap = self.cap();
            match self.state_bytes() {
                Some(b) if b <= cap => {}
                need => {
                    let need = need.map_or_else(|| "more than 2^64".to_string(), |b| b.to_string());
                    let raise = self
                        .state_bytes()
                        .map(|b| format!(", or {}", crate::cap_words::raise_at_least_clause(b)))
                        .unwrap_or_default();
                    no.refuse(format!(
                        "fm: the state takes {need} bytes a group ({} targets, {} features, \
                         {} fields, n_factors {}{}), above {}. Lower n_factors or the fields' \
                         count{raise}.",
                        self.n_targets,
                        self.n_features,
                        self.n_fields(),
                        self.n_factors,
                        if matches!(self.schedule, LearningRate::AdaGrad) {
                            ", with AdaGrad's sums"
                        } else {
                            ""
                        },
                        crate::cap_words::cap_of(cap)
                    ));
                }
            }
        }
        no.finish()
    }
}

/// A factorization machine, one per target (the module docs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fm {
    cfg: FmCfg,
    /// Per target, `[w_0, w_1 … w_p]` (`w_0` under `fit_intercept`).
    beta: Vec<Vec<f64>>,
    /// Per target, the latents feature by feature, field by field:
    /// `v_{i,g,q}` at `(i·F + g)·k + q`.
    latent: Vec<Vec<f64>>,
    /// Per target, AdaGrad's decayed sums of squared gradients, `beta`'s
    /// then `latent`'s; empty under any other schedule.
    g2: Vec<Vec<f64>>,
    /// The weight before the row, decayed: `n_eff`.
    w_sum: f64,
    /// Per target, the weight of the rows that carried it: what its
    /// `min_weight` is checked against.
    w_target: Vec<f64>,
    /// Per target, `Σw²` of those rows, while the default floor reads
    /// Kish's size; empty, and not written, otherwise.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// Per target, the weights' own size `u` ([`crate::own_size`]); empty,
    /// and not written, while every one is 1.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// The FM's per-factor sums `s_q`, then `Σ_i v_iq² x_i²`.
    #[serde(skip)]
    sbuf: Vec<f64>,
    /// The row's step for every parameter, then AdaGrad's new sums.
    #[serde(skip)]
    gbuf: Vec<f64>,
    #[serde(skip)]
    hbuf: Vec<f64>,
    /// Field-aware: whether latent `v_{i,g}` is read by some pair, by
    /// `i * F + g` (its feature is not the field's only one); empty for
    /// the plain FM. Of the settings alone.
    #[serde(skip)]
    read: Vec<bool>,
}

/// Equal states: the scratch a row leaves behind is no part of one.
impl PartialEq for Fm {
    fn eq(&self, o: &Self) -> bool {
        self.cfg == o.cfg
            && self.beta == o.beta
            && self.latent == o.latent
            && self.g2 == o.g2
            && self.w_sum == o.w_sum
            && self.w_target == o.w_target
            && self.kish == o.kish
            && self.own_size == o.own_size
    }
}

/// The logistic link, `sgd`'s form: no `exp` of a large positive number.
#[inline]
fn sigmoid(r: f64) -> f64 {
    if r >= 0.0 {
        1.0 / (1.0 + (-r).exp())
    } else {
        let e = r.exp();
        e / (1.0 + e)
    }
}

/// The raw score `r` of one target (the module docs), `s` the FM's
/// scratch of `2k` (unread under `fields`). `predict` and the step call it
/// alike, so the two agree to the bit.
fn raw_score(cfg: &FmCfg, beta: &[f64], v: &[f64], x: &[f64], s: &mut [f64]) -> f64 {
    let off = usize::from(cfg.fit_intercept);
    let mut r = if off == 1 { beta[0] } else { 0.0 };
    for (b, xi) in beta[off..].iter().zip(x) {
        r += b * xi;
    }
    let k = cfg.n_factors;
    let pair = match &cfg.fields {
        None => {
            let (sum, sq) = s[..2 * k].split_at_mut(k);
            sum.fill(0.0);
            sq.fill(0.0);
            for (vi, &xi) in v.chunks_exact(k).zip(x) {
                for ((a, b), &vq) in sum.iter_mut().zip(sq.iter_mut()).zip(vi) {
                    let t = vq * xi;
                    *a += t;
                    *b += t * t;
                }
            }
            let mut acc = 0.0;
            for (a, b) in sum.iter().zip(sq.iter()) {
                acc += a * a - b;
            }
            0.5 * acc
        }
        Some(f) => {
            let nf = cfg.n_fields();
            let mut acc = 0.0;
            for (i, (&xi, &fi)) in x.iter().zip(f).enumerate() {
                for (j, (&xj, &fj)) in x.iter().zip(f).enumerate().skip(i + 1) {
                    let a = &v[(i * nf + fj as usize) * k..][..k];
                    let b = &v[(j * nf + fi as usize) * k..][..k];
                    let mut dot = 0.0;
                    for (p, q) in a.iter().zip(b) {
                        dot += p * q;
                    }
                    acc += dot * (xi * xj);
                }
            }
            acc
        }
    };
    r + pair
}

impl Fm {
    pub fn new(cfg: FmCfg) -> Result<Self, String> {
        cfg.validate()?;
        let m = cfg.n_targets;
        let stream = DrawStream::new(cfg.seed, cfg.group_hash, cfg.slot);
        let latent = (0..m)
            .map(|t| {
                let mut r = stream.reader(LANE_FM_LATENT, t as u64, 0);
                (0..cfg.latent_len())
                    .map(|_| cfg.init_std * r.next_normal())
                    .collect()
            })
            .collect();
        let g2 = if matches!(cfg.schedule, LearningRate::AdaGrad) {
            vec![vec![0.0; cfg.k_total() + cfg.latent_len()]; m]
        } else {
            Vec::new()
        };
        let mut fm = Self {
            beta: vec![vec![0.0; cfg.k_total()]; m],
            latent,
            g2,
            w_sum: 0.0,
            w_target: vec![0.0; m],
            kish: Default::default(),
            own_size: Vec::new(),
            row_age: Default::default(),
            sbuf: Vec::new(),
            gbuf: Vec::new(),
            hbuf: Vec::new(),
            read: Vec::new(),
            cfg,
        };
        fm.ensure_buffers();
        Ok(fm)
    }

    fn ensure_buffers(&mut self) {
        let n = self.cfg.k_total() + self.cfg.latent_len();
        self.sbuf.resize(2 * self.cfg.n_factors, 0.0);
        self.gbuf.resize(n, 0.0);
        self.hbuf.resize(n, 0.0);
        if let Some(f) = &self.cfg.fields
            && self.read.is_empty()
        {
            let nf = self.cfg.n_fields();
            let mut count = vec![0usize; nf];
            for &g in f {
                count[g as usize] += 1;
            }
            self.read = f
                .iter()
                .flat_map(|&fi| (0..nf).map(move |g| (fi, g)))
                .map(|(fi, g)| count[g] > usize::from(fi as usize == g))
                .collect();
        }
    }

    pub fn cfg(&self) -> &FmCfg {
        &self.cfg
    }

    /// Per target, `[w_0, w_1 … w_p]`: the intercept and the weights.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        self.beta.clone()
    }

    /// Row `j` of [`Self::coefficients`] written into `dst`, with nothing
    /// allocated: `false`, and `dst` untouched, where there is no row `j`
    /// or it is not `dst`'s length.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        match self.beta.get(j) {
            Some(row) if row.len() == dst.len() => {
                dst.copy_from_slice(row);
                true
            }
            _ => false,
        }
    }

    /// Per target, the latents: `v_{i,g,q}` at `(i·F + g)·k + q`.
    pub fn latents(&self) -> &[Vec<f64>] {
        &self.latent
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Per target, the weight of the rows that carried it.
    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    /// Target `j`'s weights' own size `u` ([`crate::own_size`]).
    pub fn own_size(&self, j: usize) -> f64 {
        crate::own_size::of(&self.own_size, j)
    }

    fn link(&self, r: f64) -> f64 {
        match self.cfg.loss {
            FmLoss::Squared => r,
            FmLoss::Logistic => sigmoid(r),
        }
    }

    /// Target `j`'s gradient into `gbuf`, from the parameters as they
    /// stand, the loss's derivative `dw` already times the row's weight in
    /// its unit (the module docs); `false` where a coordinate is not
    /// finite. `sbuf` holds the row's `s_q` from [`raw_score`].
    fn gradient(&mut self, j: usize, x: &[f64], dw: f64) -> bool {
        let cfg = &self.cfg;
        let (clip, l2, l2v) = (cfg.clip_gradient, cfg.l2, cfg.l2_latent);
        let off = usize::from(cfg.fit_intercept);
        let k = cfg.n_factors;
        let beta = &self.beta[j];
        let v = &self.latent[j];
        let (gb, gv) = self.gbuf.split_at_mut(cfg.k_total());
        if off == 1 {
            gb[0] = dw.clamp(-clip, clip);
        }
        for ((g, b), xi) in gb[off..].iter_mut().zip(&beta[off..]).zip(x) {
            *g = (dw * xi + l2 * b).clamp(-clip, clip);
        }
        match &cfg.fields {
            None => {
                let s = &self.sbuf[..k];
                for ((gi, vi), &xi) in gv.chunks_exact_mut(k).zip(v.chunks_exact(k)).zip(x) {
                    let xx = xi * xi;
                    for ((g, &vq), &sq) in gi.iter_mut().zip(vi).zip(s) {
                        *g = (dw * (xi * sq - vq * xx) + l2v * vq).clamp(-clip, clip);
                    }
                }
            }
            Some(f) => {
                let nf = cfg.n_fields();
                gv.fill(0.0);
                for (i, (&xi, &fi)) in x.iter().zip(f).enumerate() {
                    for (jj, (&xj, &fj)) in x.iter().zip(f).enumerate().skip(i + 1) {
                        let xij = xi * xj;
                        let ai = (i * nf + fj as usize) * k;
                        let bj = (jj * nf + fi as usize) * k;
                        // `ai < bj`: feature `i`'s block comes before `jj`'s.
                        let (lo, hi) = gv.split_at_mut(bj);
                        let (ga, gb) = (&mut lo[ai..ai + k], &mut hi[..k]);
                        let (va, vb) = (&v[ai..ai + k], &v[bj..bj + k]);
                        for (((a, b), &p), &q) in ga.iter_mut().zip(gb).zip(va).zip(vb) {
                            *a += xij * q;
                            *b += xij * p;
                        }
                    }
                }
                // A latent `v_{i,g}` is read where another feature is in
                // field `g`; one no score reads takes no step.
                for ((gi, vi), &read) in gv
                    .chunks_exact_mut(k)
                    .zip(v.chunks_exact(k))
                    .zip(&self.read)
                {
                    if read {
                        for (g, &vq) in gi.iter_mut().zip(vi) {
                            *g = (dw * *g + l2v * vq).clamp(-clip, clip);
                        }
                    } else {
                        gi.fill(0.0);
                    }
                }
            }
        }
        self.gbuf.iter().all(|g| g.is_finite())
    }

    /// Take target `j`'s step from the gradient in `gbuf` at the rate
    /// `lr` (`None` under AdaGrad): every parameter or, where one would not
    /// be finite, none.
    fn apply(&mut self, j: usize, lr: Option<f64>) -> bool {
        let kt = self.cfg.k_total();
        let lr0 = self.cfg.learning_rate;
        match lr {
            Some(lr) => {
                for g in self.gbuf.iter_mut() {
                    *g *= lr;
                }
            }
            None => {
                let g2 = &self.g2[j];
                for ((g, h), &s) in self.gbuf.iter_mut().zip(self.hbuf.iter_mut()).zip(g2) {
                    *h = s + *g * *g;
                    let den = h.sqrt() + ADA_EPS;
                    *g = if den > 0.0 { lr0 / den * *g } else { 0.0 };
                }
                if !self.hbuf.iter().all(|h| h.is_finite()) {
                    return false;
                }
            }
        }
        let (db, dv) = self.gbuf.split_at(kt);
        let ok = self.beta[j]
            .iter()
            .zip(db)
            .all(|(b, d)| (b - d).is_finite())
            && self.latent[j]
                .iter()
                .zip(dv)
                .all(|(v, d)| (v - d).is_finite());
        if !ok {
            return false;
        }
        for (b, d) in self.beta[j].iter_mut().zip(db) {
            *b -= d;
        }
        for (v, d) in self.latent[j].iter_mut().zip(dv) {
            *v -= d;
        }
        if lr.is_none() {
            self.g2[j].copy_from_slice(&self.hbuf);
        }
        true
    }

    fn check_restored(&self) -> Result<(), StateError> {
        let cfg = &self.cfg;
        let (m, kt, nl) = (cfg.n_targets, cfg.k_total(), cfg.latent_len());
        let adagrad = matches!(cfg.schedule, LearningRate::AdaGrad);
        if self.beta.len() != m
            || self.beta.iter().any(|b| b.len() != kt)
            || self.latent.len() != m
            || self.latent.iter().any(|v| v.len() != nl)
            || self.g2.len() != if adagrad { m } else { 0 }
            || self.g2.iter().any(|g| g.len() != kt + nl)
            || self.w_target.len() != m
            || !self.kish.fits(m)
            || !crate::own_size::fits(&self.own_size, m)
        {
            return Err(crate::model::damaged(
                "fm",
                "its running sums have the wrong shape",
            ));
        }
        let non_negative = |v: &f64| v.is_finite() && *v >= 0.0;
        if !self.beta.iter().flatten().all(|v| v.is_finite())
            || !self.latent.iter().flatten().all(|v| v.is_finite())
            || !self.g2.iter().flatten().all(non_negative)
            || !non_negative(&self.w_sum)
            || !self.w_target.iter().all(non_negative)
        {
            return Err(crate::model::damaged(
                "fm",
                "its running sums hold a value no stream writes",
            ));
        }
        Ok(())
    }
}

impl OnlineModel for Fm {
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.w_target);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &self.w_target);
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&self.w_target, out)
    }

    fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        self.ensure_buffers();
        let m = self.cfg.n_targets;
        let lam = self.cfg.decay.factor(d_clock);
        // Decay first, as `sgd`'s, so a long gap re-opens an adapted rate.
        if lam != 1.0 {
            for v in self.g2.iter_mut().flatten() {
                *v *= lam;
            }
        }
        let n_eff = self.w_sum;
        out.pred.clear();
        out.pred.resize(m, f64::NAN);
        for (j, &yj) in y.iter().enumerate().take(m) {
            let r = raw_score(&self.cfg, &self.beta[j], &self.latent[j], x, &mut self.sbuf);
            let p = self.link(r);
            if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                out.pred[j] = p;
            }
            let Some(yj) = yj.filter(|v| v.is_finite()) else {
                continue;
            };
            if weight <= 0.0 {
                continue;
            }
            // The weights' own size with the row in (`sgd`'s *Row weights*).
            let unit = crate::own_size::learn(
                &mut self.own_size,
                m,
                j,
                lam * self.w_target[j],
                weight,
                late,
            );
            if !r.is_finite() {
                continue;
            }
            let yj = match self.cfg.loss {
                FmLoss::Squared => yj,
                FmLoss::Logistic => yj.clamp(0.0, 1.0),
            };
            let lr = match self.cfg.schedule {
                LearningRate::Constant => Some(self.cfg.learning_rate),
                LearningRate::InvScaling { power } => {
                    Some(self.cfg.learning_rate / (1.0 + lam * self.w_sum / unit).powf(power))
                }
                _ => None,
            };
            if self.gradient(j, x, (p - yj) * (weight / unit)) {
                self.apply(j, lr);
            }
        }
        self.w_sum = lam * self.w_sum + weight;
        let carried = |j: usize| y[j].is_some_and(f64::is_finite);
        crate::model::age_target_weights(&mut self.w_target, carried, lam, weight);
        if self.kish.is_on() {
            self.kish.age(carried, lam, weight);
        }
        out.n_eff = n_eff;
        out.extra = None;
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor;
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut s = vec![0.0; 2 * self.cfg.n_factors];
        let pred = (0..self.cfg.n_targets)
            .map(|j| {
                if self.kish.meets(j, self.w_target[j], self.cfg.min_weight) {
                    self.link(raw_score(
                        &self.cfg,
                        &self.beta[j],
                        &self.latent[j],
                        x,
                        &mut s,
                    ))
                } else {
                    f64::NAN
                }
            })
            .collect();
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.w_sum,
            extra: None,
        }
    }

    fn state(&self) -> State {
        State::new(ModelState::Fm(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Fm(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("fm", m.cfg.validate())?;
                m.check_restored()?;
                m.ensure_buffers();
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "fm",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }
}
