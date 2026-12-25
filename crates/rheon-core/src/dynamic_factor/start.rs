//! The start of [`super::DynamicFactor`] at estimated parameters: its first
//! learned rows buffered and fitted by batch EM, a fit that converged put on
//! trial over the rows after it, and the start accepted once its predictions
//! of those rows have beaten each series' own mean and variance
//! ([`super::trial`]).
//!
//! Its logarithms are the pure-Rust `libm` crate's, as the filter's
//! density's are (`filter.rs`): EM's stopping rule is a comparison at the
//! rounding that decides a discrete outcome, how many iterations a fit
//! takes.
//!
//! **Why a start.** Online EM from a start with no factors in it does not
//! find them: zero loadings are a fixed point of EM, a start of small ones
//! leaves its first rows' expectations, taken at those loadings, in the
//! statistics for as long as no decay forgets them, and a factor whose
//! loadings an early M-step read from too few rows collapses and stays
//! collapsed. Measured on a numpy port at 10 and 20 series, 2 and 3
//! factors, 20,000 rows and no decay: from small deterministic loadings the
//! common component's error stayed at 0.6 and 2.9 of its own size (0.16
//! and 0.20 at the true parameters), with one factor's loadings at 0; from a
//! start fitted by batch EM on the first 300 rows, at 0.24 and 0.25.
//!
//! **The fit.** Each try starts from principal components (the leading `r`
//! eigenvectors of the buffer's weighted correlation, by subspace
//! iteration), a VAR(p) on their scores by least squares, and the scores
//! rescaled to identity innovations, as statsmodels' `DynamicFactor` starts
//! its likelihood; then EM, each E-step the Kalman filter and the
//! Rauch-Tung-Striebel smoother over the buffer, each M-step
//! [`super::em`]'s on the smoothed moments, until the weighted
//! log-likelihood of the standardized series changes by less than `10⁻⁶` of
//! itself (`DynamicFactorMQ.fit`'s tolerance and rule, on the series it
//! standardizes too), within [`MAX_EM_ITERATIONS`] (its `maxiter`). In the
//! series' own units the likelihood carries `−Σ ω_t ln sd_i`, and the
//! iteration EM stops at would move with them.
//!
//! **The trial.** A fit that passes the conditions below runs on the rows
//! after it as a started model does, unreported, each row scored against
//! independent series before it is learned. On the row whose score brings the
//! evidence to its level ([`super::trial::Trial::shown`]) the buffer, that
//! row in it, is fitted again, and that fit starts the model: the trial says
//! that factors predict the series, and the fit on every row says what they
//! are. Starting on the
//! fit that was on trial instead, its later rows learned one at a time, cost
//! a weak persistent factor (coefficient 0.98, variance 1, 8 series, 600
//! streams) a median 1.0057 of the true filter's squared error past row
//! 1,000 against 1.0037, and two factors at worst 1.34 against 1.17. Where the
//! fit on every row fails a condition, the one on trial, which passed them
//! all, starts the model.
//!
//! **Each series' variance is estimated.** A fit passes only where
//! every series' variance is left more than [`MIN_RESIDUAL_DOF`] residual
//! degrees of freedom, `(V_i − H_i) Σω/Σω²` ([`super::em`]). At 4 or fewer
//! the precision `1 / σ²_i` the filter weighs the series by has no finite
//! variance (an inverse chi-square's exists only past 4), and at 2 or fewer
//! no finite mean, and in practice a factor has been spent on fitting that one series: with more
//! than one factor, a factor that one series alone loads on is a maximum of
//! the likelihood no later row moves it from. Of the starts simulated, those
//! that ended badly had a least count of 0 to 0.75. One that passed with
//! between 2 and 4 on one series of ten ended, 2,000 rows on, 1.7% above the
//! filter's squared error at the true parameters, and 0.2% above it started
//! at the next try.
//!
//! Such a try is held `series_fitted_exactly`. Early the next may pass with more
//! rows; where a series is a total beside its parts, or a copy of another,
//! the factors go on fitting it exactly and the start waits for good.
//!
//! **The span.** A try is held `not_identified` before its fit while the
//! buffer's standardized rows do not span every series (their weighted
//! Gram not definite by the pivot rule): on fewer dimensions than series a
//! factor model's likelihood grows without bound as a variance falls to 0
//! (a Heywood case), and EM stops near 0 on a fit that is no estimate. With
//! as many rows as could span the series it is held `series_fitted_exactly`:
//! one series is then a line of the others.
//! Measured on 10 series and 2 factors, starts accepted that way at 5 rows
//! left the one-step error 0.26 above the filter's at the true parameters
//! at the 95th percentile of 50 seeds after 2,000 rows, and one seed's
//! factors overflowed.
//!
//! **The bound.** A converged fit whose VAR is not stable is held
//! `on_bound`: the filter has no stationary start under it, the
//! factors would grow without bound, and the online steps keep only stable
//! ones.
//!
//! **When.** The first try comes once Kish's count of the rows buffered
//! passes the parameters one series' equation or the VAR fits (`max(q + 1,
//! r p + 1)`), each later one once as many rows have come as had come by the
//! last, each from its own principal components, and takes the place of the
//! one on trial where it passes. The buffer holds what `max_state_bytes` leaves
//! past the model's fixed part, the oldest row leaving as each new one comes.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::em::{self, Stats, VARIANCE_FLOOR};
use super::filter::{self, Params, Shape, Work};
use super::lin;
use super::trial::Trial;
use crate::Reason;

/// The EM iterations a try may take: statsmodels' `DynamicFactorMQ.fit`
/// default `maxiter`.
pub const MAX_EM_ITERATIONS: usize = 500;

/// The relative change of the log-likelihood at which EM has converged:
/// `DynamicFactorMQ.fit`'s default `tolerance`.
pub const EM_TOLERANCE: f64 = 1e-6;

/// The residual degrees of freedom, in Kish's rows, that every series'
/// variance must be left more than: the filter weighs the series by the
/// precision, an inverse chi-square, whose variance exists only past 4.
pub const MIN_RESIDUAL_DOF: f64 = 4.0;

/// Numbers a buffered row takes besides its series: its weight, its clock
/// step's decay and whether a break comes before it.
pub const ROW_HEAD: usize = 3;

/// The start's buffer and its schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Start {
    /// The rows, `[w, decay, break, y_0 … y_{n−1}]` each, oldest first; a
    /// series not observed is NaN.
    pub rows: VecDeque<f64>,
    /// A break comes before the next row buffered.
    pub brk: bool,
    /// Rows buffered, those the buffer has let go included.
    pub seen: u64,
    /// The row count of the next try; 0 until Kish's count first passes.
    pub next_try: u64,
    /// Decayed `Σw`, `Σw²` of every row buffered: the first try's timing and
    /// the power a row is scored at.
    pub sw: f64,
    pub sw2: f64,
    /// Why the start waits: [`Reason::WarmRows`] before the first try, then
    /// the last one's reason, and [`Held::NotIdentified`] once a fit is on
    /// trial.
    pub held: Held,
    /// The test of the fits.
    pub trial: Trial,
}

/// Why the start withholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Held {
    #[default]
    Buffering,
    NotIdentified,
    NotConverged,
    OnBound,
    FittedExactly,
}

impl Held {
    pub fn reason(self) -> Reason {
        match self {
            Held::Buffering => Reason::WarmRows,
            Held::NotIdentified => Reason::NotIdentified,
            Held::NotConverged => Reason::NotConverged,
            Held::OnBound => Reason::OnBound,
            Held::FittedExactly => Reason::SeriesFittedExactly,
        }
    }
}

/// A fit of the buffer that passes the start's conditions: its parameters,
/// the statistics of its last E-step, and the filter's pair after the
/// buffer's last row.
pub struct Fitted {
    pub params: Params,
    pub stats: Stats,
    pub a: Vec<f64>,
    pub p: Vec<f64>,
}

impl Start {
    pub fn new(s: &Shape) -> Self {
        Self {
            rows: VecDeque::new(),
            brk: false,
            seen: 0,
            next_try: 0,
            sw: 0.0,
            sw2: 0.0,
            held: Held::Buffering,
            trial: Trial::new(s),
        }
    }

    /// The rows the buffer holds.
    pub fn len(&self, s: &Shape) -> usize {
        self.rows.len() / (s.n + ROW_HEAD)
    }

    /// Buffer a learned row of weight `w > 0`, the clock's decay since the
    /// last one `f`, the buffer at most `cap` rows; whether a try is due.
    pub fn push(&mut self, s: &Shape, y: &[f64], w: f64, f: f64, cap: usize) -> bool {
        while self.len(s) >= cap.max(1) {
            self.rows.drain(..s.n + ROW_HEAD);
        }
        self.rows.push_back(w);
        self.rows.push_back(f);
        self.rows.push_back(if std::mem::take(&mut self.brk) {
            1.0
        } else {
            0.0
        });
        self.rows.extend(y.iter().copied());
        self.seen += 1;
        self.sw = f * self.sw + w;
        self.sw2 = f * f * self.sw2 + w * w;
        if self.next_try == 0 {
            self.sw2 > 0.0 && self.sw * self.sw / self.sw2 > min_kish(s)
        } else {
            self.seen >= self.next_try
        }
    }

    /// The power a row of weight `w` is scored at, the clock's decay since
    /// the last one `f`: `min(1, w Σω / Σω²)`, over the weights of the rows
    /// before it alone, decayed to it. In (0, 1]: it is asked for once a fit
    /// is on trial, so a row has been learned and `Σω` is above 0, and a
    /// decay that takes those rows to nothing leaves the row its whole say.
    pub fn power(&self, w: f64, f: f64) -> f64 {
        w / (f * (self.sw2 / self.sw)).max(w)
    }

    /// Fit the buffer: the fit, put on trial, or `None`, which leaves the one
    /// already on trial there, or without one says why the start waits.
    pub fn attempt(&mut self, s: &Shape) -> Option<Fitted> {
        self.next_try = self.seen.saturating_mul(2);
        let rows: Vec<f64> = self.rows.iter().copied().collect();
        match fit(s, &rows, MIN_RESIDUAL_DOF) {
            Ok(fitted) => {
                self.trial.begin();
                self.held = Held::NotIdentified;
                Some(fitted)
            }
            Err(held) => {
                if !self.trial.running() {
                    self.held = held;
                }
                None
            }
        }
    }
}

/// Kish's count past which the first try comes: the parameters of one
/// series' equation (its loadings, intercept and variance) or of the VAR's
/// equation, whichever is more.
pub fn min_kish(s: &Shape) -> f64 {
    (s.q + 1).max(s.rp() + 1) as f64
}

/// The fewest rows the buffer must hold for its first try.
pub fn min_rows(s: &Shape) -> usize {
    min_kish(s) as usize + 1
}

/// One try: PCA, EM to convergence, a stable VAR and every series' variance
/// left more than `min_dof` degrees of freedom.
pub(super) fn fit(s: &Shape, rows: &[f64], min_dof: f64) -> Result<Fitted, Held> {
    let width = s.n + ROW_HEAD;
    let b = rows.len() / width;
    // Each row's weight decayed to the last row: ω_t = w_t Π_{s>t} f_s.
    let mut omega = vec![0.0; b];
    let mut carry = 1.0;
    for t in (0..b).rev() {
        omega[t] = rows[t * width] * carry;
        carry *= rows[t * width + 1];
    }
    let ksum: f64 = omega.iter().sum();
    let ksq: f64 = omega.iter().map(|w| w * w).sum();
    if !(ksum > 0.0 && ksq > 0.0) {
        return Err(Held::Buffering);
    }
    let kish_scale = ksum / ksq;
    let Some((means, sds)) = moments(s, rows, &omega) else {
        return Err(Held::NotIdentified);
    };
    if !spans(s, rows, &omega, &means, &sds) {
        // Rows enough to span the series, and they do not: one series is a
        // line of the others. On fewer rows any panel fails.
        let held = omega.iter().filter(|w| **w > 0.0).count();
        return Err(if held >= s.n + usize::from(s.intercept) {
            Held::FittedExactly
        } else {
            Held::NotIdentified
        });
    }
    let Some(mut prm) = pca_start(s, rows, &omega, &means, &sds) else {
        return Err(Held::NotIdentified);
    };
    let units = units(s, rows, &omega, &sds);
    let mut prev = f64::NEG_INFINITY;
    let mut work = em::Work::default();
    for _ in 0..MAX_EM_ITERATIONS {
        let Some((ll, stats, a, p)) = estep(s, &prm, rows, &omega) else {
            return Err(Held::NotIdentified);
        };
        let ll = ll + units;
        let converged = (ll - prev).abs() <= EM_TOLERANCE * ll.abs().max(f64::MIN_POSITIVE);
        if converged {
            // A VAR that is not stable: the filter has no stationary start
            // under it, and the factors would grow without bound.
            if !filter::stable(s, &prm.tr, &mut Vec::new(), &mut Vec::new()) {
                return Err(Held::OnBound);
            }
            if !lin::gt(stats.least_dof() * kish_scale, min_dof) {
                return Err(Held::FittedExactly);
            }
            return Ok(Fitted {
                params: prm,
                stats,
                a,
                p,
            });
        }
        prev = ll;
        // The next E-step runs the filter from its start at the new
        // parameters, so there is no state to move with the origin.
        if !stats.transition(s, &mut work) {
            return Err(Held::NotIdentified);
        }
        stats.series(s, &prm, &mut work);
        std::mem::swap(&mut prm, &mut work.next);
    }
    Err(Held::NotConverged)
}

/// Each series' weighted mean (0 without an intercept) and standard
/// deviation about it over the rows that observe it; `None` where a series
/// has no such row or no spread. The mean is taken about the series' first
/// value and the spread, in a second pass, about the mean, so a series'
/// level is in no square.
fn moments(s: &Shape, rows: &[f64], omega: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let width = s.n + ROW_HEAD;
    let mut means = vec![0.0; s.n];
    let mut sds = vec![0.0; s.n];
    for i in 0..s.n {
        // The series' rows of weight: its value and `ω_t`.
        let seen = || {
            omega
                .iter()
                .enumerate()
                .map(|(t, &om)| (rows[t * width + ROW_HEAD + i], om))
                .filter(|(y, _)| !y.is_nan())
        };
        let w: f64 = seen().map(|(_, om)| om).sum();
        if !lin::gt(w, 0.0) {
            return None;
        }
        if s.intercept {
            let (first, _) = seen().next()?;
            means[i] = first + seen().map(|(y, om)| om * (y - first)).sum::<f64>() / w;
        }
        let mean = means[i];
        let var = seen()
            .map(|(y, om)| om * (y - mean) * (y - mean))
            .sum::<f64>()
            / w;
        if !lin::gt(var, 0.0) {
            return None;
        }
        sds[i] = var.sqrt();
    }
    Some((means, sds))
}

/// What the log-likelihood of the series gains once each is divided by its
/// standard deviation: `Σ ω_t ln sd_i` over the values observed.
fn units(s: &Shape, rows: &[f64], omega: &[f64], sds: &[f64]) -> f64 {
    let ln_sd: Vec<f64> = sds.iter().map(|sd| libm::log(*sd)).collect();
    let mut sum = 0.0;
    for (row, om) in rows.chunks_exact(s.n + ROW_HEAD).zip(omega) {
        for (y, l) in row[ROW_HEAD..].iter().zip(&ln_sd) {
            if !y.is_nan() {
                sum += om * l;
            }
        }
    }
    sum
}

/// The E-step at `prm` over the buffer: the weighted log-likelihood, the
/// statistics of the smoothed moments, and the filter's pair after the last
/// row. `None` where an update or a smoothing gain cannot be formed.
#[allow(clippy::type_complexity)]
pub fn estep(
    s: &Shape,
    prm: &Params,
    rows: &[f64],
    omega: &[f64],
) -> Option<(f64, Stats, Vec<f64>, Vec<f64>)> {
    let (m, width) = (s.m, s.n + ROW_HEAD);
    let b = omega.len();
    let p0 = filter::start_cov(s, &prm.tr);
    let mut fa = vec![0.0; b * m];
    let mut fp = vec![0.0; b * m * m];
    let mut w = Work::default();
    let (mut a, mut p) = (Vec::new(), Vec::new());
    let mut ll = 0.0;
    for t in 0..b {
        let row = &rows[t * width..(t + 1) * width];
        if t == 0 || row[2] != 0.0 {
            w.a_pred.clear();
            w.a_pred.resize(m, 0.0);
            w.p_pred.clone_from(&p0);
        } else {
            filter::predict(
                s,
                prm,
                &fa[(t - 1) * m..t * m],
                &fp[(t - 1) * m * m..t * m * m],
                &mut w,
            );
        }
        let l = filter::update(s, prm, &row[ROW_HEAD..], &mut w, &mut a, &mut p, true)?;
        if !l.is_finite() {
            return None;
        }
        ll += omega[t] * l;
        fa[t * m..(t + 1) * m].copy_from_slice(&a);
        fp[t * m * m..(t + 1) * m * m].copy_from_slice(&p);
    }
    let mut stats = Stats::new(s);
    let mut sa = fa[(b - 1) * m..].to_vec();
    let mut sp = fp[(b - 1) * m * m..].to_vec();
    stats.add(
        s,
        omega[b - 1],
        &rows[(b - 1) * width + ROW_HEAD..],
        &sa,
        &sp,
        prm,
    );
    let (mut gw, mut gain) = (Gain::default(), Vec::new());
    for t in (0..b.saturating_sub(1)).rev() {
        let at = &fa[t * m..(t + 1) * m];
        let pt = &fp[t * m * m..(t + 1) * m * m];
        let linked = rows[(t + 1) * width + 2] == 0.0;
        if linked && smoother_gain(s, prm, at, pt, &mut w, &mut gw, &mut gain) {
            // m_t = a_t + J (m_{t+1} − a⁻),  V_t = P_t + J (V_{t+1} − P⁻) Jᵀ
            let d: Vec<f64> = sa.iter().zip(&w.a_pred).map(|(x, y)| x - y).collect();
            let mut nsa = at.to_vec();
            for i in 0..m {
                nsa[i] += (0..m).map(|k| gain[i * m + k] * d[k]).sum::<f64>();
            }
            let dp: Vec<f64> = sp.iter().zip(&w.p_pred).map(|(x, y)| x - y).collect();
            let mut jd = Vec::new();
            lin::mul(&gain, &dp, m, m, m, &mut jd);
            let mut jdj = Vec::new();
            lin::mul_t(&jd, &gain, m, m, m, &mut jdj);
            let mut nsp: Vec<f64> = pt.iter().zip(&jdj).map(|(x, y)| x + y).collect();
            lin::symmetrize(&mut nsp, m);
            sa = nsa;
            sp = nsp;
        } else {
            sa = at.to_vec();
            sp = pt.to_vec();
        }
        stats.add(
            s,
            omega[t],
            &rows[t * width + ROW_HEAD..(t + 1) * width],
            &sa,
            &sp,
            prm,
        );
    }
    Some((
        ll,
        stats,
        fa[(b - 1) * m..].to_vec(),
        fp[(b - 1) * m * m..].to_vec(),
    ))
}

/// [`smoother_gain`]'s working space.
#[derive(Debug, Clone, Default)]
pub struct Gain {
    l: Vec<f64>,
    tp: Vec<f64>,
}

/// The Rauch-Tung-Striebel gain `J = P_t Tᵀ (P⁻_{t+1})⁻¹` from the filtered
/// pair `a`, `p` into `gain` (`m x m`), the prediction left in `w`; `false`
/// where `P⁻_{t+1}` has no Cholesky factor by the pivot rule.
pub fn smoother_gain(
    s: &Shape,
    prm: &Params,
    a: &[f64],
    p: &[f64],
    w: &mut Work,
    g: &mut Gain,
    gain: &mut Vec<f64>,
) -> bool {
    let m = s.m;
    filter::predict(s, prm, a, p, w);
    if !lin::chol(&w.p_pred, m, &mut g.l) {
        return false;
    }
    // Row i of J solves P⁻ x = row i of P Tᵀ, the transit of row i of P.
    gain.clear();
    for row in p.chunks_exact(m) {
        filter::transit_mean(s, &prm.tr, row, &mut g.tp);
        lin::chol_solve(&g.l, m, &mut g.tp);
        gain.extend_from_slice(&g.tp);
    }
    true
}

/// Whether the buffer's standardized rows span every series: their
/// weighted Gram, `Σ ω_t z_t z_tᵀ` with a series not observed at 0, is
/// definite by the pivot rule. A factor model's likelihood has a maximum
/// only then: on rows that span fewer dimensions than there are series it
/// grows without bound as a variance falls to 0 (a Heywood case).
fn spans(s: &Shape, rows: &[f64], omega: &[f64], means: &[f64], sds: &[f64]) -> bool {
    let (n, width) = (s.n, s.n + ROW_HEAD);
    let mut g = vec![0.0; n * n];
    let mut z = vec![0.0; n];
    for (t, &w) in omega.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let y = &rows[t * width + ROW_HEAD..(t + 1) * width];
        for i in 0..n {
            z[i] = if y[i].is_nan() {
                0.0
            } else {
                (y[i] - means[i]) / sds[i]
            };
        }
        for i in 0..n {
            if z[i] == 0.0 {
                continue;
            }
            for j in 0..=i {
                g[i * n + j] += w * z[i] * z[j];
            }
        }
    }
    let mut l = Vec::new();
    lin::chol(&g, n, &mut l)
}

/// The start's first parameters: the principal components of the
/// buffer's weighted correlation, a VAR on their scores, rescaled to
/// identity innovations. `None` where the scores' VAR has no definite
/// innovation covariance.
fn pca_start(s: &Shape, rows: &[f64], omega: &[f64], means: &[f64], sds: &[f64]) -> Option<Params> {
    let (n, r, width) = (s.n, s.r, s.n + ROW_HEAD);
    let b = omega.len();
    // Standardized rows, 0 where not observed.
    let mut z = vec![0.0; b * n];
    for t in 0..b {
        let y = &rows[t * width + ROW_HEAD..(t + 1) * width];
        for i in 0..n {
            if !y[i].is_nan() {
                z[t * n + i] = (y[i] - means[i]) / sds[i];
            }
        }
    }
    // Subspace iteration from a cosine basis, which no series' order makes
    // orthogonal to the leading components but by measure zero.
    let mut v = vec![0.0; n * r];
    for i in 0..n {
        for j in 0..r {
            v[i * r + j] = (std::f64::consts::PI * (i as f64 + 0.5) * (j as f64 + 1.0) / n as f64)
                .cos()
                + if i == j { 1.0 } else { 0.0 };
        }
    }
    if !orthonormalize(&mut v, n, r) {
        return None;
    }
    let mut zv = Vec::new();
    for _ in 0..1000 {
        #[cfg(test)]
        SUBSPACE_ROUNDS.with(|c| c.set(c.get() + 1));
        lin::mul(&z, &v, b, n, r, &mut zv);
        let mut nv = vec![0.0; n * r];
        for t in 0..b {
            for i in 0..n {
                let zi = omega[t] * z[t * n + i];
                if zi == 0.0 {
                    continue;
                }
                for j in 0..r {
                    nv[i * r + j] += zi * zv[t * r + j];
                }
            }
        }
        if !orthonormalize(&mut nv, n, r) {
            return None;
        }
        // The subspaces' distance: r − ‖Vᵀ V'‖².
        let mut overlap = 0.0;
        for a in 0..r {
            for c in 0..r {
                let d: f64 = (0..n).map(|i| v[i * r + a] * nv[i * r + c]).sum();
                overlap += d * d;
            }
        }
        v = nv;
        if r as f64 - overlap <= 1e-14 {
            break;
        }
    }
    lin::mul(&z, &v, b, n, r, &mut zv);
    // The scores' VAR(p) by weighted least squares over the rows whose `p`
    // lags are in the same run of rows (no break between).
    let rp = s.rp();
    let (mut sfx, mut sxx, mut sff) = (vec![0.0; r * rp], vec![0.0; rp * rp], vec![0.0; r * r]);
    let mut wsum = 0.0;
    let mut run = 0usize;
    let mut x = vec![0.0; rp];
    for t in 0..b {
        run = if t == 0 || rows[t * width + 2] != 0.0 {
            0
        } else {
            run + 1
        };
        if run < s.p {
            continue;
        }
        for l in 0..s.p {
            x[l * r..(l + 1) * r].copy_from_slice(&zv[(t - 1 - l) * r..(t - l) * r]);
        }
        let f = &zv[t * r..(t + 1) * r];
        let om = omega[t];
        wsum += om;
        for i in 0..r {
            for j in 0..rp {
                sfx[i * rp + j] += om * f[i] * x[j];
            }
            for j in 0..r {
                sff[i * r + j] += om * f[i] * f[j];
            }
        }
        for i in 0..rp {
            for j in 0..rp {
                sxx[i * rp + j] += om * x[i] * x[j];
            }
        }
    }
    let mut af = vec![0.0; r * rp];
    let mut lx = Vec::new();
    let mut sigma = vec![0.0; r * r];
    if wsum > 0.0 && lin::chol(&sxx, rp, &mut lx) {
        for i in 0..r {
            let row = &mut af[i * rp..(i + 1) * rp];
            row.copy_from_slice(&sfx[i * rp..(i + 1) * rp]);
            lin::chol_solve(&lx, rp, row);
        }
        for i in 0..r {
            for j in 0..r {
                let fit: f64 = (0..rp).map(|k| af[i * rp + k] * sfx[j * rp + k]).sum();
                sigma[i * r + j] = (sff[i * r + j] - fit) / wsum;
            }
        }
    } else {
        // No VAR to read: the scores' own covariance, the factors white.
        let tot: f64 = omega.iter().sum();
        for t in 0..b {
            for i in 0..r {
                for j in 0..r {
                    sigma[i * r + j] += omega[t] * zv[t * r + i] * zv[t * r + j] / tot;
                }
            }
        }
    }
    lin::symmetrize(&mut sigma, r);
    let mut c = Vec::new();
    if !lin::chol(&sigma, r, &mut c) {
        return None;
    }
    // f = C⁻¹ F: Λ = diag(sd) V C, A_l = C⁻¹ A_F,l C.
    let mut vc = Vec::new();
    lin::mul(&v, &c, n, r, r, &mut vc);
    let mut lam = vec![0.0; n * r];
    for i in 0..n {
        for j in 0..r {
            lam[i * r + j] = sds[i] * vc[i * r + j];
        }
    }
    let mut tr = vec![0.0; r * rp];
    let mut blk = vec![0.0; r * r];
    let mut tmp = Vec::new();
    for l in 0..s.p {
        for i in 0..r {
            for j in 0..r {
                blk[i * r + j] = af[i * rp + l * r + j];
            }
        }
        lin::mul(&blk, &c, r, r, r, &mut tmp);
        // C⁻¹ (A C): solve the lower-triangular C column by column.
        for j in 0..r {
            for i in 0..r {
                let mut val = tmp[i * r + j];
                for k in 0..i {
                    val -= c[i * r + k] * tmp[k * r + j];
                }
                tmp[i * r + j] = val / c[i * r + i];
            }
        }
        for i in 0..r {
            for j in 0..r {
                tr[i * rp + l * r + j] = tmp[i * r + j];
            }
        }
    }
    // Each series' residual variance about its components.
    let mut s2 = vec![0.0; n];
    let mut ws = vec![0.0; n];
    for t in 0..b {
        for i in 0..n {
            let yi = rows[t * width + ROW_HEAD + i];
            if yi.is_nan() {
                continue;
            }
            let fit: f64 = (0..r).map(|j| v[i * r + j] * zv[t * r + j]).sum();
            let e = z[t * n + i] - fit;
            s2[i] += omega[t] * e * e;
            ws[i] += omega[t];
        }
    }
    for i in 0..n {
        let rel = (s2[i] / ws[i]).max(VARIANCE_FLOOR);
        s2[i] = rel * sds[i] * sds[i];
    }
    Some(Params {
        lam,
        mu: means.to_vec(),
        s2,
        tr,
    })
}

#[cfg(test)]
thread_local! {
    /// The rounds of subspace iteration this thread has run.
    static SUBSPACE_ROUNDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Modified Gram-Schmidt on the columns of `v` (`n x k`); `false` where a
/// column has no length left.
fn orthonormalize(v: &mut [f64], n: usize, k: usize) -> bool {
    for j in 0..k {
        for c in 0..j {
            let d: f64 = (0..n).map(|i| v[i * k + c] * v[i * k + j]).sum();
            for i in 0..n {
                v[i * k + j] -= d * v[i * k + c];
            }
        }
        let norm = (0..n)
            .map(|i| v[i * k + j] * v[i * k + j])
            .sum::<f64>()
            .sqrt();
        if !lin::gt(norm, 0.0) || !norm.is_finite() {
            return false;
        }
        for i in 0..n {
            v[i * k + j] /= norm;
        }
    }
    true
}

#[cfg(test)]
mod mutant_tests;
