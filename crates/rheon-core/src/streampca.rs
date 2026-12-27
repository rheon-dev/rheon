//! `StreamPca`: principal components of a vector stream in `O(q·k)` state,
//! by one of three recursions, with the components and the row's scores
//! emitted on every row.
//!
//! Every method keeps the decayed, weighted mean and the trace of the
//! decayed, weighted covariance exactly, in the mean form every moment
//! model here uses ([`crate::EwDiag`]), and `q = min(n_components + 1, k)`
//! directions with the variance along each:
//!
//! ```text
//! W'  = lam W + w,      a = lam W / W',      b = w / W'     (a + b = 1)
//! d   = x - m           (the row's deviation from the mean before it)
//! m'  = m + b d
//! C'  = a C + a b d d'  (the covariance the components are those of)
//! tr' = a tr + a b |d|^2
//! ```
//!
//! `C` is never formed. The three methods estimate its top eigenvectors
//! from the rows:
//!
//! **`svd`, the incremental SVD** (Brand 2002; Ross et al. 2008, the update
//! scikit-learn's `IncrementalPCA` runs, here one row at a time and in the
//! mean form). Keep `C ~ V' diag(s^2) V`, `V` the `q` directions as unit
//! rows. Stack
//!
//! ```text
//! S = [ sqrt(a) diag(s) V ]     q rows
//!     [ sqrt(a b) d'      ]     1 row
//! ```
//!
//! so that `S'S` is exactly the `C'` above with `C` replaced by
//! `V' diag(s^2) V`. A one-sided Jacobi rotation of `S`'s rows until they
//! are orthogonal gives `S`'s right singular vectors and values: each row
//! is `s'_i v'_i`. The `q` longest are kept, longest first. It is exact
//! while the data's rank is at most `q` -- `n_components = k`, or a stream
//! of lower rank -- and otherwise drops, on every row, the variance outside
//! the `q` kept directions, and never gets it back.
//!
//! **`ccipca`, candid covariance-free incremental PCA** (Weng, Zhang and
//! Hwang 2003), in the mean form, its forgetting the model's decay. Each
//! direction is kept as `v_i = l_i e_i`, its variance times its unit vector:
//!
//! ```text
//! u_0  = d
//! v_i' = a v_i + a b (u_i . e_i) u_i                      (e_i = v_i / |v_i|)
//! u_{i+1} = u_i - (u_i . e_i') e_i'                       (deflation)
//! ```
//!
//! A direction not yet started takes the first deviation left over by the
//! ones before it, as the update would leave it were it already along it:
//! `v_i' = a b |u_i| u_i`.
//!
//! **`oja`, Oja's rule** for the top `q` directions (the stochastic
//! orthogonal iteration of Oja 1982 and Oja and Karhunen 1985), its rate
//! the row's share of the weight over the total variance, times a gain:
//!
//! ```text
//! eta  = learning_rate * b / tr'
//! V'   = GramSchmidt(V + eta (V d) d')          (rows in order)
//! l_i' = a l_i + a b (e_i . d)^2                (the variance along e_i)
//! ```
//!
//! A direction not yet started takes the deviation's residual against the
//! started ones, as `ccipca`'s does.
//!
//! A row whose deviation is so far out that the history's spread is under
//! its rounding starts `ccipca`'s and `oja`'s directions again, as the first
//! rows do: a turned direction would keep part of its old place, and read
//! the row's variance short by the turn.
//!
//! **What is emitted, and when.** The variance along component `j`, and its
//! share of the trace, once `N`, Kish's effective number of rows `W^2 / sum
//! w^2` under the weights and the decay, exceeds `j + 1`: `N` rows span at
//! most `N - 1` dimensions, so before that the variance is 0 by the count of
//! the rows and no estimate. A tie does not withhold it: the `j`-th largest
//! eigenvalue is a continuous function of the covariance, tie or none. (At a
//! tie the two sample values are pushed apart, each by about one standard
//! error.)
//!
//! The direction, and the row's score on it, while the data also tells the
//! component apart from its neighbors, the one above it and the one below:
//! two components whose eigenvalues are equal are not identified, any
//! rotation of the two being as good. For the pair `l >= m` it asks two
//! things, each at `c = 9.2103`, the 99th percentile of the chi-squared
//! distribution with 2 degrees of freedom:
//!
//! ```text
//! (N - 1) ln( ((l + m) / 2)^2 / (l m) )  >  c         (the eigenvalues differ)
//! N g^2  >  c V,   g = l - m                          (the gap is past its own error)
//! V = F_l + F_m - (2/3) sqrt(F_l F_m) - g^2
//! ```
//!
//! The first is the likelihood ratio for the equality of two eigenvalues of
//! a normal covariance (Anderson 1963). It assumes normal rows, and heavy
//! tails or one far row pass it. The second assumes no law: `F_j` is the
//! mean of `(e_j . d)^4` under the recursion the variance along `e_j` takes,
//! and `V` estimates the variance of `(e_l . d)^2 - (e_m . d)^2`, whose mean
//! `g` is: its mean square less `g^2`, the cross moment `E[p_l^2 p_m^2]`
//! taken as an elliptical law has it, `sqrt(F_l F_m) / 3`. So the second is
//! `g`'s `t` statistic squared.
//!
//! One row cannot pass it. Where a single row of size `s` along its own
//! direction holds nearly all the variance, `l = s^2/N` and `F_l = s^4/N`,
//! so `N g^2 / V` is `N / (N - 1)`, about 1 whatever `s` is, against 9.21:
//! some nine rows have to agree on a direction before it is written.
//!
//! A neighbor of no variance (at or below the trace's rounding) has no
//! ratio. In place of the first condition `N` must exceed the rows that
//! could leave it at none, `N > i + 1` for the neighbor at index `i`; the
//! second stays as it is, since a row far enough out leaves every other
//! direction under the trace's rounding. On normal rows, `F = 3 l^2`, the
//! second is then `N > 2 c`, 18.4 rows. Under a decay `N` stops near `(1 +
//! lam)/(1 - lam)`, so at a half-life of about 6 rows or less no direction
//! is written on normal rows. `V` is not above 0 where `F_l` is near `l^2`
//! (rows all of one size along `e_l`) with `F_m` far above `m^2`, or where
//! the fourth powers are under the smallest double (deviations below about
//! `1e-77`): the first condition then decides alone.
//!
//! `j` itself needs a variance above the trace's rounding. One direction
//! more than `n_components` is kept so the last emitted component has a
//! neighbor to be told apart from. No count of rows enters: the first rows
//! are withheld because `N` is small, and under a decay `N` stops growing, so
//! what it withholds there more rows do not cure. A tie is withheld while
//! both its variances are eigenvalue estimates. Under `svd` truncated below
//! the data's rank the last kept direction's is an underestimate without
//! decay, so a tie with it can read as a gap: variances 6, 3, 3 over 47 unit
//! columns, two components, wrote the tied direction on 9% of normal rows
//! and 29% of t(5) rows, and at a half-life of 250 on 0.6% and 1.7%.
//!
//! **The fourth moments** are stepped after the directions, `F' = a F + a b
//! p^4`, so a direction a row has just made holds that row's own fourth
//! power. `p` is `e_j' . d`, the row on the direction as it now stands, for
//! `svd` and `ccipca`, and for `oja` the projection its variance took.
//! `svd` turns its directions among one another and sorts them, so a moment
//! left at its place would be read along another direction: a far row's own
//! direction, sinking below the stream's as it is forgotten, would find a
//! moment that never saw the row. Its moments are carried first,
//!
//! ```text
//! sqrt(F_j) <- sum_i (e_j' . e_i)^2 sqrt(F_i)
//! ```
//!
//! exact for a change of order. For a turn it is the value an elliptical
//! law's moments take, and it adds the squares of the turn's coefficients
//! where the rows' own fourth powers add the coefficients: two steps give
//! `c1² c2² + s1² s2²` where one rotation gives `(c1 c2 - s1 s2)²`. A turn
//! made over many small steps therefore leaves each slot its moment while
//! the directions change places: where a far row's own variance falls slowly
//! past a component's, as it does without decay and can under a long
//! half-life, the far row's direction can be written meanwhile, and the
//! component that took its slot holds the far row's moment, and can stay
//! withheld long after the row has gone. A row 100 times the others at row
//! 1,000, factors of variance 8 and 4, had its direction written in 11 of 12
//! seeds without decay, on 850 to 2,350 of the next 5,000 rows, and in 7 of
//! 12 at a half-life of 250, on 66 to 543.
//!
//! A fourth power passes the largest double from a deviation of about `1e77`
//! along a direction, inside the inputs' range, so the moments are kept as
//! those of `(e_j . d) 2^-s`, beside the exponent `s`: 0, the plain
//! arithmetic, while they stay inside the doubles, and moved by an exact
//! power of two past that and back once they fit again. The test takes
//! every term by one power of two, so the same rows in any unit read the
//! same.
//!
//! **`oja` is emitted only where its rate finds the direction.** The test
//! is of two eigenvalue estimates. `svd`'s and `ccipca`'s variances are
//! such estimates; `oja`'s are running means of `(e_j . d)^2` along
//! directions that move, and a rate `c/t` -- here `c = learning_rate / tr`
//! per unit of variance, the row's share `b` being `1/t` at unit weights --
//! turns a direction toward the eigenvector only as `t^(-c · gap)`, slower
//! than its sampling error's `t^(-1/2)` where `c · gap ≤ 1/2` (the
//! condition of the stochastic approximation's `1/√t` rate). There the
//! variances differ by the directions' convergence error as well as by
//! sampling error, and the test read that difference as a gap: at k = 20,
//! variances (4, 4, 1, ...), one component and the default gain (`c · gap =
//! 4 · 3/26 = 0.46`), the second direction never reached the tied plane on
//! 3 of 8 seeds, and the first, which the tie leaves unidentified, was
//! written on every row of the second half of 20,000. So `oja`'s component
//! `j` also needs `learning_rate · (l_i − l_j) / tr > 1/2` against each
//! neighbor `i`, on the variances as they stand. A condition, not a count:
//! a gap the rate finds passes on its first rows, and a wide stream whose
//! gaps are small against its trace is withheld at the default gain for as
//! long as they are (raise `learning_rate`). Under a decay the share `b`
//! floors at `1 − λ` and the rate is constant; the direction then turns at
//! `c · gap · (1 − λ)` a row over a memory of `1/(1 − λ)` rows, the same
//! product.
//!
//! **Order and sign.** `svd` emits its components by variance, largest
//! first; `ccipca` and `oja` in their deflation order, which is that order
//! once they have converged. A component's sign is arbitrary, so each is
//! signed for continuity with the same component on the row before (`e' . e
//! >= 0`), and a direction with no predecessor makes its largest-magnitude
//! entry positive, the first on a tie: the rule `ew_cov`'s components keep.
//!
//! **Out of sample.** A row's scores, `e_j . (x - m)`, read the directions
//! and the mean before the row, as every prediction here does.
//!
//! **No window.** None of the three can remove a row it has folded in. The
//! exact windowed components are `ew_cov`'s `pca` over a `window`.

use serde::{Deserialize, Serialize};

use crate::{EwDiag, ModelState, OnlineModel, State, StateError, Step};

/// `max_state_bytes` where a spec sets none: 256 KB a group.
pub const PCA_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;

/// The sweeps of the Jacobi rotation a row may take. The rows it rotates
/// are orthogonal but for the new one, so a row takes two to four; the cap
/// is never met on a finite row, and a row that met it would keep the
/// rotations it made.
const MAX_SWEEPS: usize = 64;

/// The recursion the components are estimated by (the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PcaMethod {
    /// The incremental SVD: exact while the data's rank is at most the kept
    /// directions.
    #[default]
    Svd,
    /// Candid covariance-free incremental PCA.
    Ccipca,
    /// Oja's rule, with a gain on its rate.
    Oja,
}

impl PcaMethod {
    pub fn name(self) -> &'static str {
        match self {
            PcaMethod::Svd => "svd",
            PcaMethod::Ccipca => "ccipca",
            PcaMethod::Oja => "oja",
        }
    }
}

/// `oja`'s gain where a spec sets none.
pub const OJA_DEFAULT_LEARNING_RATE: f64 = 4.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamPcaCfg {
    pub n_features: usize,
    /// Components emitted, `1..=n_features`; one more direction is kept
    /// where there is room, as the last one's neighbor (the module docs).
    pub n_components: usize,
    #[serde(default)]
    pub method: PcaMethod,
    pub decay: crate::Decay,
    /// The weight below which nothing is emitted. The components' own gate
    /// is the eigengap rule of the module docs; this floor is on top of it.
    #[serde(default)]
    pub min_weight: f64,
    /// `oja`'s gain on its rate, `eta = learning_rate * b / tr'`: above 0
    /// and finite. Refused under the other methods, which take no rate.
    #[serde(default)]
    pub learning_rate: Option<f64>,
    /// The most bytes a group's state may hold; the state's size is fixed
    /// by `n_features` and `n_components`, so it is checked as the model is
    /// built. `None` is [`PCA_MAX_STATE_BYTES`].
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
}

impl StreamPcaCfg {
    /// The directions kept: one more than emitted, where there is room.
    pub fn kept(&self) -> usize {
        (self.n_components + 1).min(self.n_features)
    }

    /// Slots a row emits: per component its variance, its share of the
    /// total variance, its `k` loadings and the row's score.
    pub fn n_outputs(&self) -> usize {
        self.n_components * (self.n_features + 3)
    }

    /// The state's bytes as numbers: the weight, its sum of squares, the
    /// mean and its low parts, the variances, the directions and their
    /// variances and fourth moments: `8 (2 + 3k + q k + 2q)`.
    pub fn state_bytes(&self) -> u64 {
        let k = self.n_features as u64;
        let q = self.kept() as u64;
        8 * (2 + 3 * k + q * k + 2 * q)
    }

    fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(PCA_MAX_STATE_BYTES)
    }

    pub fn learning_rate(&self) -> f64 {
        self.learning_rate.unwrap_or(OJA_DEFAULT_LEARNING_RATE)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("pca: {e}")));
        if self.n_features == 0 {
            no.refuse(
                "pca: the model needs at least one feature, but it has none. Name at least one \
                 column in features.",
            );
        }
        if self.n_components == 0 {
            no.refuse(
                "pca: n_components must be at least 1, but it is 0. Set n_components to the \
                 number of components to emit.",
            );
        } else if self.n_features > 0 && self.n_components > self.n_features {
            no.refuse(format!(
                "pca: n_components must be at most the number of features ({}), but it is {}. \
                 Set n_components to {} or fewer.",
                self.n_features, self.n_components, self.n_features
            ));
        }
        if self.min_weight.is_nan() || self.min_weight < 0.0 {
            no.refuse(format!(
                "pca: min_weight must be at least 0, but it is {}. Set min_weight to 0, or to a \
                 positive weight.",
                self.min_weight
            ));
        }
        match (self.method, self.learning_rate) {
            (PcaMethod::Oja, Some(r)) if !(r.is_finite() && r > 0.0) => no.refuse(format!(
                "pca: learning_rate must be above 0 and finite, but it is {r}. Set it to a \
                 positive gain, or leave it out for {OJA_DEFAULT_LEARNING_RATE}."
            )),
            (PcaMethod::Oja, _) | (_, None) => {}
            (m, Some(_)) => no.refuse(format!(
                "pca: learning_rate is the rate of method \"oja\", but the method is \"{}\", \
                 which takes no rate. Leave out learning_rate, or set method to \"oja\".",
                m.name()
            )),
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "pca",
            self.max_state_bytes,
        ));
        no.stop_here()?;
        let (bytes, cap) = (self.state_bytes(), self.cap());
        if bytes > cap {
            no.refuse(format!(
                "pca: the state of {} features and {} components holds {bytes} bytes a group, \
                 past {cap_w0}. Lower n_components, or raise max_state_bytes.",
                self.n_features,
                self.n_components,
                cap_w0 = crate::cap_words::cap_of(cap)
            ));
        }
        no.finish()
    }
}

/// Working space kept between rows so a row allocates nothing: the row's
/// deviation, what is left of it, the directions before the row, the stack
/// the rotation turns, and its rows' lengths and order. Not state, and
/// equal whatever it holds.
#[derive(Debug, Clone, Default)]
struct Scratch {
    d: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    p: Vec<f64>,
    old: Vec<f64>,
    stack: Vec<f64>,
    norms: Vec<f64>,
    order: Vec<usize>,
}

impl PartialEq for Scratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Streaming principal components (the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamPca {
    cfg: StreamPcaCfg,
    /// The weight, the mean (as its pairs) and the variances, whose sum is
    /// the total variance the shares are of.
    moments: EwDiag,
    /// `sum w^2` under the decay: `lam^2 Q + w^2`. Kish's `N` is `W^2 / Q`.
    q_sum: f64,
    /// The `q` directions, row-major `q * k`, each a unit vector or all
    /// zeros for a direction not yet started.
    rows: Vec<f64>,
    /// The variance along each direction, in the mean form.
    vals: Vec<f64>,
    /// The fourth moment along each direction, `(e_j . d)^4` under the
    /// recursion its variance takes: what the gap test reads the gap's own
    /// error from (the module docs). Kept as the moments of `(e_j . d) 2^-s`,
    /// so the fourth moments are `fourth · 16^s`, `s` [`Self::fourth_scale`].
    fourth: Vec<f64>,
    /// The power of two `fourth` is kept at: 0, and not written, while the
    /// fourth powers stay inside the doubles; a fourth power passes the
    /// largest double from deviations of about `1e77` along a direction,
    /// which the inputs may reach.
    #[serde(default, skip_serializing_if = "crate::sqsum::is_zero")]
    fourth_scale: i32,
    #[serde(skip)]
    scratch: Scratch,
}

impl StreamPca {
    pub fn new(cfg: StreamPcaCfg) -> Result<Self, String> {
        cfg.validate()?;
        let (k, q) = (cfg.n_features, cfg.kept());
        Ok(Self {
            moments: EwDiag::new(k),
            q_sum: 0.0,
            rows: vec![0.0; q * k],
            vals: vec![0.0; q],
            fourth: vec![0.0; q],
            fourth_scale: 0,
            scratch: Scratch::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &StreamPcaCfg {
        &self.cfg
    }

    pub fn n_eff(&self) -> f64 {
        self.moments.n_eff()
    }

    /// Kish's effective number of rows, `W^2 / sum w^2`; 0 before a row of
    /// weight.
    pub fn n_kish(&self) -> f64 {
        let w = self.moments.n_eff();
        if self.q_sum > 0.0 {
            w * w / self.q_sum
        } else {
            0.0
        }
    }

    /// The total variance, the sum of the variances (mean form).
    pub fn trace(&self) -> f64 {
        (0..self.cfg.n_features)
            .map(|i| self.moments.var(i))
            .sum::<f64>()
    }

    /// The kept directions, row-major `q * k`, and the variance along each
    /// (mean form): the state as it stands.
    pub fn directions(&self) -> (&[f64], &[f64]) {
        (&self.rows, &self.vals)
    }

    /// Whether component `j` is told apart from its neighbors (the module
    /// docs' rule), from the state as it stands.
    pub fn separated(&self, j: usize) -> bool {
        let tr = self.trace();
        let gaps = self.gaps(self.n_kish(), tr);
        gaps.separated(j) && self.rate_finds(j, tr)
    }

    /// What the gap test reads, at Kish's `n` and the trace `tr`.
    fn gaps(&self, n: f64, tr: f64) -> Gaps<'_> {
        Gaps {
            vals: &self.vals,
            fourth: &self.fourth,
            scale: self.fourth_scale,
            n,
            floor: tr * f64::EPSILON * self.cfg.n_features as f64,
        }
    }

    /// Whether the method's own rate has found component `j` against its
    /// neighbors: always for `svd` and `ccipca`, and for `oja` where
    /// [`rate_finds`] holds at its gain.
    fn rate_finds(&self, j: usize, tr: f64) -> bool {
        match self.cfg.method {
            PcaMethod::Oja => rate_finds(&self.vals, j, tr, self.cfg.learning_rate()),
            PcaMethod::Svd | PcaMethod::Ccipca => true,
        }
    }

    /// The row's slots into `out` (the module docs), from the state before
    /// the row.
    fn read_into(&self, x: &[f64], out: &mut Vec<f64>) {
        let k = self.cfg.n_features;
        let r = self.cfg.n_components;
        out.clear();
        out.resize(self.cfg.n_outputs(), f64::NAN);
        let w = self.moments.n_eff();
        if w < self.cfg.min_weight {
            return;
        }
        let tr = self.trace();
        let n = self.n_kish();
        let gaps = self.gaps(n, tr);
        // The unbiased factor under unequal weights, `W^2 / (W^2 - sum w^2)`
        // (scikit-learn's `n - 1` at unit weights).
        let w2 = w * w;
        let unbias = w2 / (w2 - self.q_sum);
        for j in 0..r {
            // The rows span at most `N - 1` dimensions, so fewer hold no
            // `j`-th variance; `oja`'s are eigenvalues only where its rate
            // finds the direction.
            if !(n > (j + 1) as f64 && self.rate_finds(j, tr)) {
                continue;
            }
            let slot = &mut out[j * (k + 3)..(j + 1) * (k + 3)];
            slot[0] = unbias * self.vals[j];
            slot[1] = self.vals[j] / tr;
            if !gaps.separated(j) {
                continue;
            }
            let e = &self.rows[j * k..(j + 1) * k];
            slot[2..2 + k].copy_from_slice(e);
            let mut score = 0.0;
            for (i, ei) in e.iter().enumerate() {
                score += ei * self.moments.deviation(i, x[i]);
            }
            slot[2 + k] = score;
        }
    }

    /// The directions after one row of deviation `scratch.d`, weight share
    /// `b` and carry `a` (the module docs).
    fn learn(&mut self, a: f64, b: f64, tr_new: f64) {
        let ab = a * b;
        if a <= 0.0 {
            // The whole history forgotten (the first row, or a decay that
            // underflowed): no direction survives it, and one row of no
            // spread starts none.
            self.rows.fill(0.0);
            self.vals.fill(0.0);
            self.fourth.fill(0.0);
            self.fourth_scale = 0;
            return;
        }
        if ab <= 0.0 {
            // Nothing added: a carry of exactly 1 leaves every direction.
            return;
        }
        let k = self.cfg.n_features;
        self.scratch.p.clear();
        self.scratch.p.resize(self.vals.len(), 0.0);
        let mut old = std::mem::take(&mut self.scratch.old);
        old.clear();
        old.extend_from_slice(&self.rows);
        // `ccipca` and `oja` turn a direction by a step, so one held from a
        // history under the rounding of the row's own spread would keep part
        // of its place, and read the row's variance short by the turn: they
        // start from the row, as after a history forgotten whole. `svd`'s
        // rotation leaves nothing of it.
        if self.cfg.method != PcaMethod::Svd {
            let d2 = dot_lanes(&self.scratch.d, &self.scratch.d);
            if a * self.vals.iter().sum::<f64>() <= started_floor(ab * d2, k) {
                self.rows.fill(0.0);
                self.vals.fill(0.0);
                self.fourth.fill(0.0);
            }
        }
        match self.cfg.method {
            PcaMethod::Svd => {
                self.learn_svd(a, ab);
                self.carry_fourth(&old);
            }
            PcaMethod::Ccipca => self.learn_ccipca(a, ab),
            PcaMethod::Oja => self.learn_oja(a, ab, b, tr_new),
        }
        self.learn_fourth(a, ab);
        sign_for_continuity(&mut self.rows, &old, k);
        self.scratch.old = old;
    }

    /// The fourth moments of the directions before the row, `old`, carried
    /// to those after it, and the row's projection on each. `svd` turns its
    /// directions among one another and sorts them, so a moment left at its
    /// place would be read along another direction (the module docs).
    fn carry_fourth(&mut self, old: &[f64]) {
        let k = self.cfg.n_features;
        let sc = &mut self.scratch;
        sc.v.clear();
        sc.v.extend(self.fourth.iter().map(|f| f.sqrt()));
        for (j, e) in self.rows.chunks_exact(k).enumerate() {
            let mut root = 0.0;
            for (o, r) in old.chunks_exact(k).zip(&sc.v) {
                let c = dot_lanes(e, o);
                root += c * c * r;
            }
            self.fourth[j] = root * root;
            sc.p[j] = dot_lanes(e, &sc.d);
        }
    }

    /// The fourth moments' step, `a f + a b p^4`, `p` the row's projection on
    /// each direction (`scratch.p`): the plain one while the scale is 0 and each
    /// result stays inside the doubles, and from the first one that does
    /// not, the step at a power of two.
    fn learn_fourth(&mut self, a: f64, ab: f64) {
        let mut from = if self.fourth_scale == 0 {
            None
        } else {
            Some(0)
        };
        if from.is_none() {
            for (j, (f, p)) in self.fourth.iter_mut().zip(&self.scratch.p).enumerate() {
                let p2 = p * p;
                let next = a * *f + ab * (p2 * p2);
                if !next.is_finite() {
                    from = Some(j);
                    break;
                }
                *f = next;
            }
        }
        if let Some(from) = from {
            self.learn_fourth_scaled(from, a, ab);
        }
    }

    /// The fourth moments' step at a power of two, for the directions from
    /// `from` on (those before it took the plain step): the scale moved
    /// first, by an exact power of two, to where each projection `p` of the
    /// row is at most `2^200` and each moment held at most `2^900`, so no
    /// term of the step passes `2^901`; then `a f + a b (p 2^-s)^4`. A
    /// product of exact powers of two rounds as the plain one does, so the
    /// moments are the plain ones times `16^-s` to the bit wherever those
    /// stay inside the doubles, and the scale comes back to 0, and the
    /// plain step, once they fit there. A moment far below the largest
    /// (`2^-1000` of it and less) may round to a subnormal or 0, which moves
    /// the gap's error by no more than its rounding.
    #[cold]
    #[inline(never)]
    fn learn_fourth_scaled(&mut self, from: usize, a: f64, ab: f64) {
        let held = i64::from(self.fourth_scale);
        let top_p = self.scratch.p[from..]
            .iter()
            .fold(0.0_f64, |m, p| m.max(p.abs()));
        let top_f = self.fourth.iter().fold(0.0_f64, |m, f| m.max(*f));
        let to = [
            crate::shrink::steps_past(top_p, 200, 1),
            held + crate::shrink::steps_past(top_f, 900, 4),
        ]
        .into_iter()
        .fold(0, i64::max);
        if to != held {
            for f in &mut self.fourth {
                *f = crate::sqsum::ldexp(*f, -4 * (to - held));
            }
            self.fourth_scale = to as i32;
        }
        let sd = crate::sqsum::ldexp(1.0, -to);
        for j in from..self.fourth.len() {
            let p = self.scratch.p[j] * sd;
            let p2 = p * p;
            self.fourth[j] = a * self.fourth[j] + ab * (p2 * p2);
        }
    }

    /// The fourth moments of a state 2.2.0 or before saved, each one its
    /// direction cannot have started again.
    ///
    /// Those versions stepped a slot's moment along the direction the slot
    /// held before each row, and left it at its slot when the directions
    /// changed order. A direction one far row had just made then holds the
    /// moment of the one it displaced, which never saw the row. The state
    /// shows it: the moment is below its variance squared, and a mean of
    /// squares is at least the square of the mean. (Exactly so for the
    /// variances of `svd` and `oja`, means of `p^2`; `ccipca`'s is an
    /// estimate of one.) So does a direction in its first rows, for which
    /// they left out the row that made it.
    ///
    /// Such a moment starts at `N l^2`, what one row among `N` of equal weight
    /// leaves when it holds the whole variance. Against a neighbor of less
    /// variance `V >= (8/9) N l^2 - g^2` whatever the neighbor's moment, and
    /// `g <= l`, so the gap's `t` squared is at most `1/(8/9 - 1/N)`, about
    /// 1.1. It stays there: rows of like weight that add nothing along the
    /// direction take `l^2` down at least as fast as `F/N`. So the direction
    /// is withheld until rows give it a moment of its own.
    fn restart_impossible_moments(&mut self) {
        let n = self.n_kish().clamp(1.0, f64::MAX);
        for j in 0..self.vals.len() {
            let l = self.vals[j];
            if l <= 0.0 {
                continue;
            }
            // The variance to `[1/2, 1)` and the moment by the same power of
            // two squared, so every unit reads the same.
            let e = crate::held_median::frexp(l).1;
            let held = i64::from(self.fourth_scale);
            let l = crate::sqsum::ldexp(l, -e);
            let l2 = l * l;
            // Below the normal doubles the moment has rounded, to 0 at the
            // last, and tells nothing.
            if crate::sqsum::ldexp(l2, 2 * e - 4 * held) < f64::MIN_POSITIVE
                || crate::sqsum::ldexp(self.fourth[j], 4 * held - 2 * e)
                    >= l2 * (1.0 - PCA_MOMENT_ROUNDING)
            {
                continue;
            }
            // Below `2^900` at the scale held, as `learn_fourth_scaled` keeps
            // them: past it every moment moves down by a power of 16.
            let one_row = n * l2;
            let top = crate::held_median::frexp(one_row).1 + 2 * e;
            let to = held.max(-(900 - top).div_euclid(4));
            if to != held {
                for f in &mut self.fourth {
                    *f = crate::sqsum::ldexp(*f, -4 * (to - held));
                }
                self.fourth_scale = to as i32;
            }
            self.fourth[j] = crate::sqsum::ldexp(one_row, 2 * e - 4 * to);
        }
    }

    fn learn_svd(&mut self, a: f64, ab: f64) {
        let k = self.cfg.n_features;
        let q = self.vals.len();
        let sc = &mut self.scratch;
        let s = &mut sc.stack;
        s.clear();
        for j in 0..q {
            let av = a * self.vals[j];
            #[cfg(test)]
            note_subnormal_mul(a, self.vals[j], av);
            let f = av.sqrt();
            s.extend(self.rows[j * k..(j + 1) * k].iter().map(|v| {
                let p = f * v;
                #[cfg(test)]
                note_subnormal_mul(f, *v, p);
                p
            }));
        }
        let f = ab.sqrt();
        s.extend(sc.d.iter().map(|v| f * v));
        sc.norms.resize(2 * (q + 1), 0.0);
        orthogonalize_rows_with_norms(s, &mut sc.norms, q + 1, k);
        // Longest first, the earlier row on a tie, so the order is the
        // arithmetic's alone.
        sc.order.clear();
        sc.order.extend(0..=q);
        let norms = &sc.norms;
        sc.order
            .sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then(i.cmp(&j)));
        for (slot, &i) in sc.order.iter().take(q).enumerate() {
            let n2 = norms[i];
            let dst = &mut self.rows[slot * k..(slot + 1) * k];
            if n2 > 0.0 && n2.is_finite() {
                let n = n2.sqrt();
                for (o, v) in dst.iter_mut().zip(row(s, i, k)) {
                    *o = v / n;
                }
                self.vals[slot] = n2;
            } else {
                dst.fill(0.0);
                self.vals[slot] = 0.0;
            }
        }
    }

    fn learn_ccipca(&mut self, a: f64, ab: f64) {
        let k = self.cfg.n_features;
        let q = self.vals.len();
        let sc = &mut self.scratch;
        sc.u.clear();
        sc.u.extend_from_slice(&sc.d);
        let d2 = dot(&sc.d, &sc.d);
        for j in 0..q {
            let e = &mut self.rows[j * k..(j + 1) * k];
            let l = self.vals[j];
            let u = &mut sc.u;
            let v = &mut sc.v;
            v.clear();
            if l > 0.0 {
                let p = dot(u, e);
                v.extend(
                    e.iter()
                        .zip(u.iter())
                        .map(|(ei, ui)| a * l * ei + ab * p * ui),
                );
            } else {
                // Not started: the residual left by the directions before,
                // where it is more than their rounding.
                let u2 = dot(u, u);
                if u2 <= started_floor(d2, k) {
                    continue;
                }
                let nu = u2.sqrt();
                v.extend(u.iter().map(|ui| ab * nu * ui));
            }
            // `v` is a variance times a unit vector, so `|v|²` passes the
            // largest double from variances of about `1e154` (deviations of
            // `1e77`), and is 0 below about `1e-162`: there, and only there,
            // the norm is taken at `v`'s largest entry, `m √(Σ (v_i / m)²)`.
            // Below the normal doubles `|v|²`, and `|v|` after it, keep only
            // some of their digits, and `v` over `|v|` was no unit row: there
            // `v` is divided by `m` first.
            let n2 = dot(v, v);
            let m = if n2 < f64::MIN_POSITIVE {
                v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
            } else {
                1.0
            };
            let r = if m > 0.0 && n2 < f64::MIN_POSITIVE {
                v.iter().map(|x| (x / m) * (x / m)).sum::<f64>().sqrt()
            } else if n2.is_finite() {
                n2.sqrt()
            } else {
                scaled_norm(v)
            };
            let n = m * r;
            if !(n > 0.0 && n.is_finite()) {
                e.fill(0.0);
                self.vals[j] = 0.0;
                continue;
            }
            for (ei, vi) in e.iter_mut().zip(v.iter()) {
                *ei = vi / m / r;
            }
            self.vals[j] = n;
            sc.p[j] = dot_lanes(e, &sc.d);
            let p = dot(u, e);
            for (ui, ei) in u.iter_mut().zip(e.iter()) {
                *ui -= p * ei;
            }
        }
    }

    fn learn_oja(&mut self, a: f64, ab: f64, b: f64, tr_new: f64) {
        let k = self.cfg.n_features;
        let q = self.vals.len();
        let eta = self.cfg.learning_rate() * b / tr_new;
        if !(eta.is_finite() && tr_new > 0.0) {
            // No spread yet to learn a direction from: the variances age.
            for l in &mut self.vals {
                *l *= a;
            }
            return;
        }
        let sc = &mut self.scratch;
        let d = &sc.d;
        let d2 = dot(d, d);
        for j in 0..q {
            let e = &mut self.rows[j * k..(j + 1) * k];
            if e.iter().all(|v| *v == 0.0) {
                continue;
            }
            let p = dot(e, d);
            for (ei, di) in e.iter_mut().zip(d) {
                *ei += eta * p * di;
            }
            self.vals[j] = a * self.vals[j] + ab * p * p;
            sc.p[j] = p;
        }
        // The started directions, orthonormal in order (modified
        // Gram-Schmidt); then at most one direction started from what is
        // left of the row.
        let mut started = 0;
        for j in 0..q {
            let (done, rest) = self.rows.split_at_mut(j * k);
            let e = &mut rest[..k];
            if e.iter().all(|v| *v == 0.0) {
                continue;
            }
            for i in 0..j {
                let prev = &done[i * k..(i + 1) * k];
                if prev.iter().all(|v| *v == 0.0) {
                    continue;
                }
                let p = dot(e, prev);
                for (ei, pi) in e.iter_mut().zip(prev) {
                    *ei -= p * pi;
                }
            }
            let n2 = dot(e, e);
            if n2 > 0.0 && n2.is_finite() {
                let n = n2.sqrt();
                for ei in e.iter_mut() {
                    *ei /= n;
                }
                started = j + 1;
            } else {
                e.fill(0.0);
                self.vals[j] = 0.0;
            }
        }
        if started < q
            && self.rows[started * k..(started + 1) * k]
                .iter()
                .all(|v| *v == 0.0)
        {
            let u = &mut sc.u;
            u.clear();
            u.extend_from_slice(d);
            for i in 0..started {
                let e = &self.rows[i * k..(i + 1) * k];
                let p = dot(u, e);
                for (ui, ei) in u.iter_mut().zip(e) {
                    *ui -= p * ei;
                }
            }
            let u2 = dot(u, u);
            if u2 > started_floor(d2, k) {
                let n = u2.sqrt();
                let e = &mut self.rows[started * k..(started + 1) * k];
                for (ei, ui) in e.iter_mut().zip(u.iter()) {
                    *ei = ui / n;
                }
                self.vals[started] = ab * u2;
                sc.p[started] = n;
            }
        }
    }
}

/// The 99th percentile of the chi-squared distribution with 2 degrees of
/// freedom, `-2 ln 0.01`: the critical value of the test that two
/// eigenvalues are equal, at the 1% level.
pub const PCA_GAP_CRITICAL: f64 = 9.210_340_371_976_184;

/// How far below its variance squared rounding may leave a direction's fourth
/// moment, relatively: a stream's rows with one value of `p^2` make the two
/// equal, and each is a running mean of its own.
const PCA_MOMENT_ROUNDING: f64 = 1e-9;

/// What the gap test reads (the module docs' rule): the kept variances,
/// their fourth moments `fourth · 16^scale`, Kish's `n`, and the variance at
/// the trace's rounding, at or below which a direction has none.
struct Gaps<'a> {
    vals: &'a [f64],
    fourth: &'a [f64],
    scale: i32,
    n: f64,
    floor: f64,
}

impl Gaps<'_> {
    /// Whether component `j` has a variance and is told apart from the ones
    /// kept above and below it.
    fn separated(&self, j: usize) -> bool {
        let lj = self.vals[j];
        if !(self.n > 1.0 && lj.is_finite() && lj > self.floor) {
            return false;
        }
        (j == 0 || self.apart(j, j - 1)) && (j + 1 >= self.vals.len() || self.apart(j, j + 1))
    }

    /// Whether component `j`, of some variance, is told apart from its
    /// neighbor `i`: their variances differ, by the likelihood ratio of two
    /// equal eigenvalues, or, beside a neighbor of none, once the rows could
    /// have given it some, past the dimensions the rows so far span; and the
    /// gap is past its own error, its `t` statistic squared past the same
    /// critical value. `libm`'s `log`, so the decision is the same on every
    /// platform for the same state.
    fn apart(&self, j: usize, i: usize) -> bool {
        let (hi, lo) = if self.vals[j] >= self.vals[i] {
            (j, i)
        } else {
            (i, j)
        };
        let (l, m) = (self.vals[hi], self.vals[lo]);
        let differ = if m <= self.floor {
            self.n > (i + 1) as f64
        } else {
            let am = 0.5 * (l + m);
            (self.n - 1.0) * libm::log(am / l * (am / m)) > PCA_GAP_CRITICAL
        };
        // Every term taken by one power of two, `2^-e`, the larger variance
        // to `[1/2, 1)`, so the squares stay inside the doubles and the same
        // rows in any unit read the same; and by `2^1000` where the variance
        // is so small that `2^-e` is past them. A moment takes `16^scale
        // 4^-e` as two factors of its root.
        let e = crate::held_median::frexp(l).1.max(-1000);
        let unit = crate::sqsum::ldexp(1.0, -e);
        let root = crate::sqsum::ldexp(1.0, 2 * i64::from(self.scale) - e);
        let g = l * unit - m * unit;
        let f = |i: usize| self.fourth[i] * root * root;
        let (fl, fm) = (f(hi), f(lo));
        let v = fl + fm - 2.0 / 3.0 * (fl.sqrt() * fm.sqrt()) - g * g;
        differ && self.n * g * g > PCA_GAP_CRITICAL * v
    }
}

/// Whether Oja's rate `c/t`, `c = learning_rate / tr` per unit of variance,
/// finds direction `j` against each neighbor: `c · gap > 1/2` for the gap
/// to the component above it and to the one below (the module docs). Below
/// that the direction's error shrinks as `t^(−c · gap)`, slower than its
/// sampling error's `t^(−1/2)`, so the variances along it are not
/// eigenvalue estimates and the eigengap test would read the convergence
/// error as a gap.
fn rate_finds(vals: &[f64], j: usize, tr: f64, rate: f64) -> bool {
    let finds = |hi: f64, lo: f64| rate * (hi - lo).abs() / tr > 0.5;
    let above = j == 0 || finds(vals[j - 1], vals[j]);
    let below = j + 1 >= vals.len() || finds(vals[j], vals[j + 1]);
    above && below
}

/// Each direction of `rows` signed for continuity with the same one in
/// `old`; one with no predecessor, or exactly orthogonal to it, makes its
/// largest-magnitude entry positive, the first on a tie.
fn sign_for_continuity(rows: &mut [f64], old: &[f64], k: usize) {
    for (e, o) in rows.chunks_exact_mut(k).zip(old.chunks_exact(k)) {
        let along = dot(e, o);
        let flip = if along != 0.0 {
            along < 0.0
        } else {
            let mut lead = 0;
            for (i, v) in e.iter().enumerate() {
                if v.abs() > e[lead].abs() {
                    lead = i;
                }
            }
            e[lead] < 0.0
        };
        if flip {
            for v in e.iter_mut() {
                *v = -*v;
            }
        }
    }
}

/// The residual below which a deviation starts no direction: the rounding
/// of the deflation that left it, `k` roundings of `|d|`.
fn started_floor(d2: f64, k: usize) -> f64 {
    let r = f64::EPSILON * k as f64;
    d2 * r * r
}

fn row(s: &[f64], i: usize, k: usize) -> &[f64] {
    &s[i * k..(i + 1) * k]
}

/// `a . b`, summed in order.
/// `|v|` at `v`'s largest entry `m`, `m √(Σ (v_i / m)²)`: finite and above
/// 0 wherever `v` is finite and not 0, where `√(v · v)` passes the doubles
/// or falls below them. 0 for `v` of zeros, and not finite where `v` is not.
fn scaled_norm(v: &[f64]) -> f64 {
    let m = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if !(m > 0.0 && m.is_finite()) {
        return if v.iter().all(|x| x.is_finite()) {
            0.0
        } else {
            f64::NAN
        };
    }
    m * v.iter().map(|x| (x / m) * (x / m)).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// `a . b` in eight interleaved partial sums, folded pairwise: one running
/// sum is a chain of dependent additions, where eight run at the adder's
/// throughput. The order is the code's, so every platform sums the same
/// bits. What the gap test alone reads is formed by it; the directions and
/// the variances keep [`dot`]'s order.
#[inline(always)]
fn dot_lanes(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (xs, ys) in ac.iter().zip(bc) {
        for ((s, x), y) in acc.iter_mut().zip(xs).zip(ys) {
            *s += x * y;
        }
    }
    for ((s, x), y) in acc.iter_mut().zip(ar).zip(br) {
        *s += x * y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// The `n` rows of `s` (each `k` long) rotated in pairs until every pair is
/// orthogonal to within `k` roundings of their lengths (Hestenes' one-sided
/// Jacobi): the rows are then `S`'s singular values times its right
/// singular vectors, and `norms[..n]` holds each row's squared length
/// (`dot(row_i, row_i)`; `norms` is `2n` long, its second half scratch). A
/// row the rotations leave within `k` roundings of its own length at the
/// start (`|r'|² ≤ (k ε)² |r|²`) was cancelled to its rounding: it lay in the span of the rows it was turned against, and is
/// retired to exact zero. Whenever `n > rank(S)` (every
/// `n_components + 1 >= k`, and every rank-deficient stream) one row is
/// such a residual, which no rotation can make orthogonal to a spanning
/// basis and which would otherwise spin through subnormals until
/// `MAX_SWEEPS`. The test is each row's own, not `S`'s scale: a row small
/// beside a far one but not in its span keeps its digits through the
/// rotation (one-sided Jacobi's relative accuracy), and is kept. A row whose
/// squared length is below the least normal double is retired too, so no
/// rotation reads a subnormal. Only `+`, `*`, `/` and `sqrt`, each correctly
/// rounded, in a fixed order, so the bits are the same on every platform.
fn orthogonalize_rows_with_norms(s: &mut [f64], norms: &mut [f64], n: usize, k: usize) {
    let tol = f64::EPSILON * k as f64;
    let tol2 = tol * tol;
    // `norms[..n]` the rows' squared lengths now, `norms[n..2n]` each one's
    // at the start, `(k ε)²` times over: what a row cancelled to its
    // rounding has fallen to.
    let (norms, start) = norms.split_at_mut(n);
    for (i, (slot, floor)) in norms.iter_mut().zip(start.iter_mut()).enumerate() {
        let a = dot(row(s, i, k), row(s, i, k));
        if a < f64::MIN_POSITIVE || a.is_nan() {
            s[i * k..(i + 1) * k].fill(0.0);
            *slot = 0.0;
        } else {
            *slot = a;
        }
        *floor = (tol2 * *slot).max(f64::MIN_POSITIVE);
    }
    #[cfg(test)]
    let mut sweeps = 0usize;
    for _ in 0..MAX_SWEEPS {
        #[cfg(test)]
        {
            sweeps += 1;
        }
        let mut rotated = false;
        for p in 0..n.saturating_sub(1) {
            let mut alpha = norms[p];
            if alpha == 0.0 {
                continue;
            }
            let mut alpha_root = alpha.sqrt();
            for r in (p + 1)..n {
                let beta = norms[r];
                if beta == 0.0 {
                    continue;
                }
                let (head, tail) = s.split_at_mut(r * k);
                let rp = &mut head[p * k..(p + 1) * k];
                let rr = &mut tail[..k];
                let gamma = dot(rp, rr);
                #[cfg(test)]
                {
                    note_subnormal_val(alpha);
                    note_subnormal_val(beta);
                    note_subnormal_val(gamma);
                }
                if gamma == 0.0 || gamma.abs() <= tol * (alpha_root * beta.sqrt()) {
                    continue;
                }
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta.abs() > 1e150 {
                    0.5 / zeta
                } else {
                    let sgn = if zeta >= 0.0 { 1.0 } else { -1.0 };
                    sgn / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = c * t;
                #[cfg(test)]
                {
                    note_subnormal_val(zeta);
                    note_subnormal_val(t);
                    note_subnormal_val(sn);
                }
                let mut alpha_new = 0.0;
                let mut beta_new = 0.0;
                for (x, y) in rp.iter_mut().zip(rr.iter_mut()) {
                    let (xp, yr) = (*x, *y);
                    let nx = c * xp - sn * yr;
                    let ny = sn * xp + c * yr;
                    *x = nx;
                    *y = ny;
                    alpha_new += nx * nx;
                    beta_new += ny * ny;
                    #[cfg(test)]
                    {
                        note_subnormal_val(nx);
                        note_subnormal_val(ny);
                    }
                }
                rotated = true;
                if beta_new > start[r] {
                    norms[r] = beta_new;
                } else {
                    rr.fill(0.0);
                    norms[r] = 0.0;
                }
                if alpha_new > start[p] {
                    norms[p] = alpha_new;
                    alpha = alpha_new;
                    alpha_root = alpha_new.sqrt();
                } else {
                    rp.fill(0.0);
                    norms[p] = 0.0;
                    break;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    #[cfg(test)]
    {
        SVD_SWEEPS.with(|c| c.set(c.get() + sweeps));
        SVD_MAX_SWEEPS.with(|c| c.set(c.get().max(sweeps)));
    }
}

#[cfg(test)]
fn orthogonalize_rows(s: &mut [f64], n: usize, k: usize) {
    let mut norms = vec![0.0; 2 * n];
    orthogonalize_rows_with_norms(s, &mut norms, n, k);
}

impl OnlineModel for StreamPca {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): a component the rows have not told apart from a neighbour, the only null it writes past its floor.
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        out.withhold_nan(crate::Reason::NotSeparated);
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
            *out = refused;
            return;
        }
        self.read_into(x, &mut out.pred);
        out.n_eff = self.moments.n_eff();
        out.extra = None;
        // Subnormal weights (`0 < w < f64::MIN_POSITIVE ≈ 2.2e-308`, far below
        // `WEIGHT_FLOOR = 1e-100`) lose precision, overflow `1.0 / w` to `+inf`,
        // and underflow `w * w` to `0.0` in `q_sum`. Treat them as weight 0:
        // the row advances the clock and learns nothing (hard rule 9).
        let weight = if weight < f64::MIN_POSITIVE {
            0.0
        } else {
            weight
        };
        let lam = self.cfg.decay.factor(d_clock);
        let k = self.cfg.n_features;
        let w = self.moments.n_eff();
        let w_new = lam * w + weight;
        let mut d = std::mem::take(&mut self.scratch.d);
        d.clear();
        d.extend((0..k).map(|i| self.moments.deviation(i, x[i])));
        self.scratch.d = d;
        self.moments.update(x, lam, weight);
        self.q_sum = lam * lam * self.q_sum + weight * weight;
        if w_new <= 0.0 {
            // Nothing carried and nothing added: no share to take, and
            // nothing moves but the weight, which the update decayed.
            return;
        }
        let (a, b) = (lam * w / w_new, weight / w_new);
        let tr_new = self.trace();
        self.learn(a, b, tr_new);
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_into(x, &mut out.pred);
        out.n_eff = self.moments.n_eff();
        out
    }

    fn state(&self) -> State {
        State::new(ModelState::StreamPca(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        Self::restore_owned(s.clone())
    }

    fn restore_owned(s: State) -> Result<Self, StateError> {
        crate::check_schema(&s)?;
        match s.model {
            ModelState::StreamPca(m) => {
                let mut m = *m;
                crate::model::check_cfg("pca", m.cfg.validate())?;
                let (k, q) = (m.cfg.n_features, m.cfg.kept());
                if m.moments.k() != k
                    || m.rows.len() != q * k
                    || m.vals.len() != q
                    || m.fourth.len() != q
                    || !crate::sqsum::scale_fits(m.fourth_scale)
                    || m.fourth_scale < 0
                {
                    return Err(crate::model::damaged(
                        "pca",
                        "its running sums have the wrong shape",
                    ));
                }
                // At a variance whose square is below the normal doubles,
                // 2.2.0 and earlier left a direction off a unit row: made one
                // here, and left alone where it is one.
                if s.schema_version < 76 {
                    for (e, l) in m.rows.chunks_exact_mut(k).zip(&m.vals) {
                        let n = scaled_norm(e);
                        if *l < f64::MIN_POSITIVE.sqrt() && n > 0.0 && (n * n - 1.0).abs() >= 1e-9 {
                            e.iter_mut().for_each(|v| *v /= n);
                        }
                    }
                }
                // Sums a stream writes (review 584 M19-9): a NaN or negative
                // `q_sum` read Kish's count as 0 or NaN and withheld every
                // component for good, and an infinite variance spread a NaN
                // through the rotation to every direction. Each direction a
                // unit row or none yet.
                let w = m.moments.n_eff();
                let unit_or_zero = m.rows.chunks_exact(k).all(|e| {
                    let n2: f64 = e.iter().map(|v| v * v).sum();
                    e.iter().all(|v| v.is_finite()) && (n2 == 0.0 || (n2 - 1.0).abs() < 1e-9)
                });
                if !(m.q_sum.is_finite() && m.q_sum >= 0.0)
                    || !(w.is_finite() && w >= 0.0)
                    || !m.vals.iter().all(|v| v.is_finite() && *v >= 0.0)
                    || !m.fourth.iter().all(|v| v.is_finite() && *v >= 0.0)
                    || !m.moments.means().iter().all(|v| v.is_finite())
                    || !unit_or_zero
                {
                    return Err(crate::model::damaged(
                        "pca",
                        "its running sums are not numbers a stream writes",
                    ));
                }
                if s.schema_version < 76 {
                    m.restart_impossible_moments();
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "pca",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        0
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_outputs()
    }
}

#[cfg(test)]
fn note_subnormal_val(v: f64) {
    if v.is_subnormal() {
        SVD_SUBNORMALS.with(|c| c.set(c.get() + 1));
    }
}

#[cfg(test)]
fn note_subnormal_mul(a: f64, b: f64, result: f64) {
    if a.is_subnormal()
        || b.is_subnormal()
        || result.is_subnormal()
        || (result == 0.0 && a != 0.0 && b != 0.0 && a.is_finite() && b.is_finite())
    {
        SVD_SUBNORMALS.with(|c| c.set(c.get() + 1));
    }
}

#[cfg(test)]
thread_local! {
    /// Total Jacobi sweeps run by [`orthogonalize_rows`] on this thread.
    static SVD_SWEEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Largest Jacobi sweep count taken by a single [`orthogonalize_rows`] call on this thread.
    static SVD_MAX_SWEEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Subnormal values or nonzero-to-zero underflows seen inside [`StreamPca::learn_svd`]
    /// and [`orthogonalize_rows`] on this thread.
    static SVD_SUBNORMALS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod gate_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod rescale_tests;
#[cfg(test)]
mod restart_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod tiny_tests;
