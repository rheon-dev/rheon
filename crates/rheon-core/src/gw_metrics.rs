//! Streaming Giacomini-White (2006) conditional predictive ability kernel.
//!
//! Accumulates the exponentially weighted (or unweighted when `lam == 1.0`)
//! instrument score sum `S = Σ ω_t z_t` and Newey-West Bartlett HAC cross-moment
//! matrices `Γ_l = Σ ω_t ω_{t-l} z_t z_{t-l}' / λ^l`, and evaluates the Wald
//! quadratic form `S' V⁻¹ S = ((Σ ω)² / Σ ω²) · z̄' Ω⁻¹ z̄` via lower Cholesky
//! factorization.
//!
//! Over a whole sample ([`GwRunner::summary`]) with `lags > 0` the products are
//! taken about the scores' mean. About zero, `V` holds `n (L + 1) z̄ z̄'` of the
//! mean itself, so the statistic stops near `n / (L + 1)` however far from equal
//! the two forecasts are, below the test's critical value on a short sample
//! (PLAN 908, INF-01). At `lags == 0` they stay about zero, and are taken about
//! the mean only to withhold the statistic where nothing is left of them.
//!
//! Pure `f64`, zero `unsafe`, zero `libm::` calls (`f64::sqrt` and `f64::powi`
//! only), and zero per-row heap allocations once a group's state is initialized.

/// Per-group byte cap for Giacomini-White HAC state where the caller writes
/// none (256 KiB): the default's bound, which a written `max_state_bytes`
/// replaces (PLAN 700). The test runs over a frame, with no run total, so
/// the caller's cap is bounded only by their own number.
pub const GW_CAP_BYTES: usize = 256 * 1024;

/// Checked estimated state footprint in bytes for one group and target at
/// `(q, lags, instrument_lags, horizon)`, returning `None` on overflow.
pub fn gw_checked_state_bytes(
    q: usize,
    lags: usize,
    instrument_lags: usize,
    horizon: usize,
) -> Option<u64> {
    let q = q as u64;
    let lags = lags as u64;
    let ring = if instrument_lags > 0 {
        (instrument_lags as u64).checked_add((horizon as u64).saturating_sub(1))?
    } else {
        0
    };
    let qq = q.checked_mul(q)?;
    let words = lags
        .checked_add(1)?
        .checked_mul(qq)?
        .checked_add(q.checked_mul(lags)?)?
        .checked_add(if lags > 0 { q.checked_mul(2)? } else { q })?
        .checked_add(ring)?
        .checked_add(3)?;
    8u64.checked_mul(words)
}

/// Estimated state footprint in bytes for one group and target at
/// `(q, lags, instrument_lags, horizon)`.
pub fn gw_state_bytes(q: usize, lags: usize, instrument_lags: usize, horizon: usize) -> usize {
    gw_checked_state_bytes(q, lags, instrument_lags, horizon)
        .and_then(|b| usize::try_from(b).ok())
        .unwrap_or(usize::MAX)
}

/// Evaluate `b' mat⁻¹ b` via lower Cholesky factorization using caller-supplied
/// scratch slices `chol` (length `>= n * n`) and `y` (length `>= n`), reading
/// only the lower triangle `mat[i * n + j]` (`j <= i`).
///
/// Returns `None` if `mat` is not strictly symmetric positive definite (any
/// non-finite or non-positive pivot).
pub fn cholesky_quad_form_in(
    mat: &[f64],
    b: &[f64],
    chol: &mut [f64],
    y: &mut [f64],
) -> Option<f64> {
    quad_form_over(mat, b, chol, y, |_| 0.0)
}

/// [`cholesky_quad_form_in`] with every pivot `i` to be above `floor(i)`, what
/// rounding alone can leave there.
fn quad_form_over(
    mat: &[f64],
    b: &[f64],
    chol: &mut [f64],
    y: &mut [f64],
    floor: impl Fn(usize) -> f64,
) -> Option<f64> {
    let n = b.len();
    debug_assert!(mat.len() >= n * n);
    debug_assert!(chol.len() >= n * n);
    debug_assert!(y.len() >= n);

    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut s = mat[row_i + j];
            for k in 0..j {
                s -= chol[row_i + k] * chol[row_j + k];
            }
            if i == j {
                if !(s.is_finite() && s > floor(i)) {
                    return None;
                }
                chol[row_i + j] = s.sqrt();
            } else {
                chol[row_i + j] = s / chol[row_j + j];
            }
        }
    }

    let mut sum_sq = 0.0;
    for i in 0..n {
        let row_i = i * n;
        let mut s = b[i];
        for j in 0..i {
            s -= chol[row_i + j] * y[j];
        }
        let yi = s / chol[row_i + i];
        y[i] = yi;
        sum_sq += yi * yi;
    }
    Some(sum_sq)
}

/// Evaluate `b' mat⁻¹ b` via lower Cholesky factorization on a row-major `n x n`
/// symmetric matrix `mat` (lower triangle read) and vector `b` of length `n`.
///
/// Returns `None` if `mat.len() != b.len() * b.len()` or `mat` is not SPD.
pub fn cholesky_quad_form(mat: &[f64], b: &[f64]) -> Option<f64> {
    let n = b.len();
    if mat.len() != n.saturating_mul(n) {
        return None;
    }
    let mut chol = vec![0.0; n * n];
    let mut y = vec![0.0; n];
    cholesky_quad_form_in(mat, b, &mut chol, &mut y)
}

/// Reusable scratch buffers and precomputed Bartlett/decay factors shared across
/// all groups inside a [`GwRunner`].
#[derive(Debug, Clone)]
pub struct GwWork {
    z: Vec<f64>,
    zbar: Vec<f64>,
    om: Vec<f64>,
    chol: Vec<f64>,
    y: Vec<f64>,
    /// The scores at both ends of the sample, by the Bartlett weight of the lags
    /// whose products leave them out ([`GwState::centre`]).
    ends: Vec<f64>,
    /// The rounding a pivot of the centred `Ω` can carry.
    floor: Vec<f64>,
    bartlett: Vec<f64>,
    lam_pows: Vec<f64>,
}

impl GwWork {
    /// Allocate scratch buffers for dimension `q`, truncation order `lags`, and decay `lam`.
    pub fn new(q: usize, lags: usize, lam: f64) -> Self {
        Self::try_new(q, lags, lam).expect("valid Giacomini-White workspace dimensions")
    }

    /// Fallibly allocate scratch buffers for dimension `q`, truncation order
    /// `lags`, and decay `lam`.
    pub fn try_new(q: usize, lags: usize, lam: f64) -> Result<Self, String> {
        let qq = q.checked_mul(q).ok_or_else(|| {
            "giacomini_white: instrument matrix size overflows addressable memory. Use fewer \
             instruments or instrument_lags."
                .to_string()
        })?;
        let n_lags = lags.checked_add(1).ok_or_else(|| {
            "giacomini_white: lags overflows addressable memory. Lower lags.".to_string()
        })?;
        let denom = lags as f64 + 1.0;
        let mut bartlett =
            crate::cap_words::try_vec_with_capacity::<f64>("giacomini_white", n_lags)?;
        let mut lam_pows =
            crate::cap_words::try_vec_with_capacity::<f64>("giacomini_white", n_lags)?;
        let z = crate::cap_words::try_vec_zeroed("giacomini_white", q, 0.0)?;
        let zbar = crate::cap_words::try_vec_zeroed("giacomini_white", q, 0.0)?;
        let om = crate::cap_words::try_vec_zeroed("giacomini_white", qq, 0.0)?;
        let chol = crate::cap_words::try_vec_zeroed("giacomini_white", qq, 0.0)?;
        let y = crate::cap_words::try_vec_zeroed("giacomini_white", q, 0.0)?;
        let ends = crate::cap_words::try_vec_zeroed("giacomini_white", q, 0.0)?;
        let floor = crate::cap_words::try_vec_zeroed("giacomini_white", q, 0.0)?;
        for lag in 0..=lags {
            bartlett.push(1.0 - lag as f64 / denom);
            lam_pows.push(lam.powi(lag as i32));
        }
        Ok(Self {
            z,
            zbar,
            om,
            chol,
            y,
            ends,
            floor,
            bartlett,
            lam_pows,
        })
    }

    /// `z̄' Ω⁻¹ z̄` of the mean score and `Ω` held here, `None` where a pivot is
    /// not above its floor.
    fn quad_form(&mut self) -> Option<f64> {
        let floor = &self.floor;
        quad_form_over(&self.om, &self.zbar, &mut self.chol, &mut self.y, |i| {
            floor[i]
        })
    }
}

/// Per-group streaming Giacomini-White HAC state.
#[derive(Debug, Clone)]
pub struct GwState {
    q: usize,
    lags: usize,
    instrument_lags: usize,
    lam: f64,
    count: u64,
    w: f64,
    q_sum: f64,
    q4_sum: f64,
    zs: Vec<f64>,
    /// Flat `(lags + 1) * q * q` row-major lag cross-moment matrices.
    gam: Vec<f64>,
    /// Circular buffer holding the most recent `instrument_lags + horizon - 1` differentials.
    ring_d: Vec<f64>,
    ring_d_head: usize,
    ring_d_len: usize,
    /// Circular buffer holding up to `lags` most recent `z` vectors (flat `lags * q`).
    zring: Vec<f64>,
    zring_head: usize,
    zring_len: usize,
    /// The first `lags` scores, each by [`end_weight`]; empty at `lags == 0`.
    heads: Vec<f64>,
}

/// `Σ_{l=s}^{L} k_l`, the Bartlett weight of the lags whose products leave out
/// the `s`-th score from an end of the sample.
fn end_weight(s: usize, lags: usize) -> f64 {
    let m = (lags + 1 - s) as f64;
    m * (m + 1.0) / (2.0 * (lags as f64 + 1.0))
}

impl GwState {
    /// Construct a fresh group state, validating parameters and the 256 KiB cap.
    pub fn new(
        q: usize,
        lags: usize,
        instrument_lags: usize,
        horizon: usize,
        lam: f64,
    ) -> Result<Self, String> {
        validate_gw_params(q, lags, instrument_lags, horizon, lam, None)?;
        Self::try_new_unchecked(q, lags, instrument_lags, horizon, lam)
    }

    fn try_new_unchecked(
        q: usize,
        lags: usize,
        instrument_lags: usize,
        horizon: usize,
        lam: f64,
    ) -> Result<Self, String> {
        let ring_cap = if instrument_lags > 0 {
            instrument_lags
                .checked_add(horizon.saturating_sub(1))
                .ok_or_else(|| {
                    "giacomini_white: differential ring size overflows addressable memory. Lower \
                     instrument_lags or horizon."
                        .to_string()
                })?
        } else {
            0
        };
        let gam_len = lags
            .checked_add(1)
            .and_then(|n| n.checked_mul(q))
            .and_then(|n| n.checked_mul(q))
            .ok_or_else(|| {
                "giacomini_white: HAC cross-moment size overflows addressable memory. Lower lags \
                 or the number of instruments."
                    .to_string()
            })?;
        let zring_len = lags.checked_mul(q).ok_or_else(|| {
            "giacomini_white: lag ring size overflows addressable memory. Lower lags or the \
             number of instruments."
                .to_string()
        })?;
        Ok(Self {
            q,
            lags,
            instrument_lags,
            lam,
            count: 0,
            w: 0.0,
            q_sum: 0.0,
            q4_sum: 0.0,
            zs: crate::cap_words::try_vec_zeroed("giacomini_white", q, 0.0)?,
            gam: crate::cap_words::try_vec_zeroed("giacomini_white", gam_len, 0.0)?,
            ring_d: crate::cap_words::try_vec_zeroed("giacomini_white", ring_cap, 0.0)?,
            ring_d_head: 0,
            ring_d_len: 0,
            zring: crate::cap_words::try_vec_zeroed("giacomini_white", zring_len, 0.0)?,
            zring_head: 0,
            zring_len: 0,
            heads: crate::cap_words::try_vec_zeroed(
                "giacomini_white",
                if lags > 0 { q } else { 0 },
                0.0,
            )?,
        })
    }

    fn new_unchecked(
        q: usize,
        lags: usize,
        instrument_lags: usize,
        horizon: usize,
        lam: f64,
    ) -> Self {
        Self::try_new_unchecked(q, lags, instrument_lags, horizon, lam)
            .expect("valid Giacomini-White state dimensions")
    }

    /// Number of complete `z_t` observations folded (after the differential lag ring fills).
    #[inline]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Fold one valid finite observation `(d, exog)` into the state using shared scratch `work`.
    pub fn step_with(&mut self, d: f64, exog: &[f64], work: &mut GwWork) {
        let q = self.q;
        let lam = self.lam;
        if lam != 1.0 {
            let lam2 = lam * lam;
            self.w *= lam;
            self.q_sum *= lam2;
            self.q4_sum *= lam2 * lam2;
            for v in &mut self.zs {
                *v *= lam;
            }
            for v in &mut self.gam {
                *v *= lam2;
            }
        }
        let ring_cap = self.ring_d.len();
        if self.ring_d_len < ring_cap {
            self.ring_d[self.ring_d_len] = d;
            self.ring_d_len += 1;
            return;
        }
        let z = &mut work.z[..q];
        z[0] = d;
        let mut idx = 1usize;
        if self.instrument_lags > 0 {
            // d_{t-h}, ..., d_{t-h-L+1}: the oldest `instrument_lags` entries of `ring_d`,
            // newest first; the `horizon - 1` newest entries are not yet known at row `t`.
            for k in (0..self.instrument_lags).rev() {
                let pos = (self.ring_d_head + k) % ring_cap;
                z[idx] = self.ring_d[pos] * d;
                idx += 1;
            }
        }
        for &v in exog {
            z[idx] = v * d;
            idx += 1;
        }
        debug_assert_eq!(idx, q);

        self.count += 1;
        self.w += 1.0;
        self.q_sum += 1.0;
        self.q4_sum += 1.0;

        let qq = q * q;
        let g0 = &mut self.gam[..qq];
        for i in 0..q {
            let zi = z[i];
            self.zs[i] += zi;
            let row = &mut g0[i * q..(i + 1) * q];
            for j in 0..=i {
                row[j] += zi * z[j];
            }
        }

        if self.lags > 0 {
            if self.zring_len < self.lags {
                let by = end_weight(self.zring_len + 1, self.lags);
                for (h, v) in self.heads.iter_mut().zip(z.iter()) {
                    *h += by * v;
                }
            }
            for lag in 1..=self.zring_len {
                let slot = (self.zring_head + self.zring_len - lag) % self.lags;
                let past = &self.zring[slot * q..(slot + 1) * q];
                let gl = &mut self.gam[lag * qq..(lag + 1) * qq];
                for i in 0..q {
                    let zi = z[i];
                    let row = &mut gl[i * q..(i + 1) * q];
                    for j in 0..q {
                        row[j] += zi * past[j];
                    }
                }
            }
            let dst_slot = if self.zring_len < self.lags {
                let s = self.zring_len;
                self.zring_len += 1;
                s
            } else {
                let s = self.zring_head;
                self.zring_head = (self.zring_head + 1) % self.lags;
                s
            };
            self.zring[dst_slot * q..(dst_slot + 1) * q].copy_from_slice(z);
        }

        if self.instrument_lags > 0 {
            self.ring_d[self.ring_d_head] = d;
            self.ring_d_head = (self.ring_d_head + 1) % ring_cap;
        }
    }

    /// Take `Ω` in `work.om` from products about zero to products about the mean
    /// score `z̄`, exactly: with `H` and `T` the first and last `L` scores summed
    /// by [`end_weight`],
    ///
    /// ```text
    /// Σ_l k_l Σ_t ((z_t - z̄)(z_{t-l} - z̄)' + ...') =
    ///     V - (n (L + 1) + L (L + 2) / 3) z̄ z̄' + (H + T) z̄' + z̄ (H + T)'
    /// ```
    ///
    /// for the unweighted sums, once `n >= L`.
    fn centre(&self, work: &mut GwWork) {
        let q = self.q;
        let (n, l) = (self.count as f64, self.lags as f64);
        if self.lags == 0 {
            work.ends[..q].fill(0.0);
        } else {
            work.ends[..q].copy_from_slice(&self.heads);
        }
        for age in 1..=self.zring_len {
            let slot = (self.zring_head + self.zring_len - age) % self.lags;
            let by = end_weight(age, self.lags);
            for (e, v) in work.ends.iter_mut().zip(&self.zring[slot * q..]) {
                *e += by * v;
            }
        }
        let own = (l + 1.0) + l * (l + 2.0) / (3.0 * n);
        for i in 0..q {
            work.floor[i] = n * f64::EPSILON * work.om[i * q + i];
            for j in 0..=i {
                let (zi, zj) = (work.zbar[i], work.zbar[j]);
                work.om[i * q + j] += (work.ends[i] * zj + zi * work.ends[j]) / n - own * zi * zj;
            }
        }
    }

    /// Evaluate the Giacomini-White Wald statistic `S' V⁻¹ S` using shared scratch `work`,
    /// returning `None` if any sample-size/df gate is not yet met or `Ω` is not SPD.
    pub fn stat_with(&self, min_samples: usize, work: &mut GwWork) -> Option<f64> {
        self.wald(min_samples, work, false)
    }

    /// [`Self::stat_with`] over a whole unweighted sample: at `lags > 0` its
    /// variance is taken about the mean score, and at `lags == 0`, where it is
    /// taken about zero, `None` is returned where the one about the mean is 0
    /// to rounding. A differential that never moves has no variance to judge
    /// its mean by, and read about zero it gave `n`, whatever its size.
    pub fn sample_stat_with(&self, min_samples: usize, work: &mut GwWork) -> Option<f64> {
        self.wald(min_samples, work, self.lam == 1.0)
    }

    fn wald(&self, min_samples: usize, work: &mut GwWork, sample: bool) -> Option<f64> {
        if self.w <= 0.0 || self.q_sum <= 0.0 || self.q4_sum <= 0.0 {
            return None;
        }
        let q = self.q;
        let inv_w = 1.0 / self.w;
        let inv_q = 1.0 / self.q_sum;
        let n_kish = (self.w * self.w) / self.q_sum;
        let n_var = (self.q_sum * self.q_sum) / self.q4_sum;
        let df_nw = n_var / (self.lags as f64 + 1.0);
        let min_df = (q + 1).max(4) as f64;
        if n_var < min_samples as f64 || n_var < q as f64 || df_nw < min_df {
            return None;
        }

        for i in 0..q {
            work.zbar[i] = self.zs[i] * inv_w;
        }

        let qq = q * q;
        let g0 = &self.gam[..qq];
        for i in 0..q {
            let row_i = i * q;
            for j in 0..=i {
                work.om[row_i + j] = g0[row_i + j] * inv_q;
            }
        }
        for lag in 1..=self.lags {
            let wt = work.bartlett[lag] * inv_q * work.lam_pows[lag];
            let gl = &self.gam[lag * qq..(lag + 1) * qq];
            for i in 0..q {
                let row_i = i * q;
                for j in 0..=i {
                    work.om[row_i + j] += wt * (gl[row_i + j] + gl[j * q + i]);
                }
            }
        }

        if sample && self.lags > 0 {
            self.centre(work);
        } else {
            work.floor.fill(0.0);
        }
        let qf = work.quad_form()?;
        if sample && self.lags == 0 {
            self.centre(work);
            work.quad_form()?;
        }
        let val = n_kish * qf;
        if val.is_finite() && val >= 0.0 {
            Some(val)
        } else {
            None
        }
    }
}

fn validate_gw_params(
    q: usize,
    lags: usize,
    instrument_lags: usize,
    horizon: usize,
    lam: f64,
    cap: Option<u64>,
) -> Result<(), String> {
    if horizon < 1 {
        return Err(format!(
            "giacomini_white: horizon must be at least 1, but it is {horizon}. Set horizon to 1 or more."
        ));
    }
    if q < 1usize.saturating_add(instrument_lags) {
        return Err(format!(
            "giacomini_white: q ({q}) must be at least 1 + instrument_lags ({}). Pass at least one instrument per lag.",
            1usize.saturating_add(instrument_lags)
        ));
    }
    if !(lam.is_finite() && lam > 0.0 && lam <= 1.0) {
        return Err(format!(
            "giacomini_white: decay factor must be finite and in (0, 1], but it is {lam}. Set half_life to a positive finite number or None."
        ));
    }
    let Some(state_bytes) = gw_checked_state_bytes(q, lags, instrument_lags, horizon) else {
        return Err(format!(
            "giacomini_white: state per group and target at q={q} instruments and lags={lags} \
             overflows a 64-bit byte count. Lower lags, instrument_lags, or the number of \
             instruments."
        ));
    };
    let most = cap.unwrap_or(GW_CAP_BYTES as u64);
    if state_bytes > most {
        return Err(format!(
            "giacomini_white: state per group and target at q={q} instruments and lags={lags} \
             would hold {state_bytes} bytes, past max_state_bytes of {most}. Lower lags, \
             instrument_lags, or the number of instruments, or {} max_state_bytes to at least \
             {state_bytes}.",
            if cap.is_none() { "set" } else { "raise" }
        ));
    }
    Ok(())
}

/// Multi-group streaming runner indexed by dense `u32` group IDs, sharing a
/// single scratch workspace across all groups.
#[derive(Debug, Clone)]
pub struct GwRunner {
    q: usize,
    lags: usize,
    instrument_lags: usize,
    horizon: usize,
    lam: f64,
    states: Vec<Option<GwState>>,
    first_seen_order: Vec<u32>,
    work: GwWork,
}

impl GwRunner {
    /// Create a new multi-group Giacomini-White runner.
    pub fn new(
        n_exog: usize,
        lags: usize,
        instrument_lags: usize,
        horizon: usize,
        lam: f64,
    ) -> Result<Self, String> {
        Self::with_cap(n_exog, lags, instrument_lags, horizon, lam, None)
    }

    /// [`Self::new`] under `cap`, the caller's `max_state_bytes` a group,
    /// in place of [`GW_CAP_BYTES`].
    pub fn with_cap(
        n_exog: usize,
        lags: usize,
        instrument_lags: usize,
        horizon: usize,
        lam: f64,
        cap: Option<u64>,
    ) -> Result<Self, String> {
        let q = 1usize
            .checked_add(instrument_lags)
            .and_then(|v| v.checked_add(n_exog))
            .ok_or_else(|| {
                "giacomini_white: instrument dimension overflows addressable memory. Lower \
                 instrument_lags or the number of instruments."
                    .to_string()
            })?;
        validate_gw_params(q, lags, instrument_lags, horizon, lam, cap)?;
        let work = GwWork::try_new(q, lags, lam)?;
        // Also verify one group's state fits in available memory before
        // returning a runner that will allocate it on the first row.
        let _probe = GwState::try_new_unchecked(q, lags, instrument_lags, horizon, lam)?;
        Ok(Self {
            q,
            lags,
            instrument_lags,
            horizon,
            lam,
            states: Vec::new(),
            first_seen_order: Vec::new(),
            work,
        })
    }

    /// Instrument vector dimension `q = 1 + instrument_lags + n_exog`.
    #[inline]
    pub fn q(&self) -> usize {
        self.q
    }

    #[inline]
    fn ensure_state(&mut self, gid: u32) -> usize {
        let idx = gid as usize;
        if idx >= self.states.len() {
            self.states.resize_with(idx + 1, || None);
        }
        if self.states[idx].is_none() {
            self.states[idx] = Some(GwState::new_unchecked(
                self.q,
                self.lags,
                self.instrument_lags,
                self.horizon,
                self.lam,
            ));
            self.first_seen_order.push(gid);
        }
        idx
    }

    /// Advance group `gid` by one finite observation without computing `stat`.
    #[inline]
    pub fn step_group(&mut self, gid: u32, d: f64, exog: &[f64]) {
        let idx = self.ensure_state(gid);
        if let Some(st) = self.states[idx].as_mut() {
            st.step_with(d, exog, &mut self.work);
        }
    }

    /// Advance group `gid` by one finite observation and return its current Wald statistic.
    #[inline]
    pub fn step_and_stat(
        &mut self,
        gid: u32,
        d: f64,
        exog: &[f64],
        min_samples: usize,
    ) -> Option<f64> {
        let idx = self.ensure_state(gid);
        let st = self.states[idx].as_mut()?;
        st.step_with(d, exog, &mut self.work);
        st.stat_with(min_samples, &mut self.work)
    }

    /// Return `(gid, count, stat)` for every group that saw at least one valid row,
    /// in exact first-valid-row order; `stat` is [`GwState::sample_stat_with`].
    pub fn summary(&mut self, min_samples: usize) -> Vec<(u32, u64, Option<f64>)> {
        let mut out = Vec::with_capacity(self.first_seen_order.len());
        for &gid in &self.first_seen_order {
            if let Some(st) = self.states[gid as usize].as_ref() {
                let stat = st.sample_stat_with(min_samples, &mut self.work);
                out.push((gid, st.count(), stat));
            }
        }
        out
    }
}

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Independent brute-force GW definition using `crate::oracle::quad_form` (faer LU,
    /// sharing zero Cholesky arithmetic with `gw_metrics`).
    fn oracle_gw_sequence(
        ds: &[f64],
        exogs: &[Vec<f64>],
        lags: usize,
        instrument_lags: usize,
        horizon: usize,
        lam: f64,
        min_samples: usize,
    ) -> Vec<Option<f64>> {
        let ring = if instrument_lags > 0 {
            instrument_lags + horizon - 1
        } else {
            0
        };
        let n_exog = exogs.len();
        let q = 1 + instrument_lags + n_exog;
        let mut zs: Vec<Vec<f64>> = Vec::new();
        let mut out = Vec::with_capacity(ds.len());
        for t in 0..ds.len() {
            if t < ring {
                out.push(None);
                continue;
            }
            let d = ds[t];
            let mut z = Vec::with_capacity(q);
            z.push(d);
            for l in 0..instrument_lags {
                z.push(ds[t - horizon - l] * d);
            }
            for ex in exogs {
                z.push(ex[t] * d);
            }
            zs.push(z);
            let m = zs.len();
            let ws: Vec<f64> = (0..m).map(|s| lam.powi((m - 1 - s) as i32)).collect();
            let w2: f64 = ws.iter().map(|&w| w * w).sum();
            let w4: f64 = ws.iter().map(|&w| w.powi(4)).sum();
            let n_var = (w2 * w2) / w4;
            let live = n_var >= min_samples as f64
                && n_var >= q as f64
                && n_var / (lags as f64 + 1.0) >= (q + 1).max(4) as f64;
            if !live {
                out.push(None);
                continue;
            }
            let mut s_vec = vec![0.0; q];
            for (k, zk) in zs.iter().enumerate() {
                for i in 0..q {
                    s_vec[i] += ws[k] * zk[i];
                }
            }
            let mut v_mat = vec![0.0; q * q];
            for (k, zk) in zs.iter().enumerate() {
                let ww = ws[k] * ws[k];
                for i in 0..q {
                    for j in 0..q {
                        v_mat[i * q + j] += ww * zk[i] * zk[j];
                    }
                }
            }
            for lag in 1..=lags {
                if m <= lag {
                    break;
                }
                let kl = 1.0 - lag as f64 / (lags as f64 + 1.0);
                for k in lag..m {
                    let ww = ws[k] * ws[k - lag];
                    for i in 0..q {
                        for j in 0..q {
                            let cross = ww * zs[k][i] * zs[k - lag][j];
                            v_mat[i * q + j] += kl * cross;
                            v_mat[j * q + i] += kl * cross;
                        }
                    }
                }
            }
            let val = oracle::quad_form(&v_mat, &s_vec);
            out.push(if val.is_finite() && val >= 0.0 {
                Some(val)
            } else {
                None
            });
        }
        out
    }

    #[test]
    fn cholesky_quad_form_matches_faer_lu_oracle_and_rejects_non_spd() {
        let mut rng = 0x05EE_D664_u64;
        for n in [1usize, 2, 4, 8] {
            // Build random SPD matrix A = R^T R + 0.1 I.
            let mut r = vec![0.0; n * n];
            for v in &mut r {
                *v = lcg(&mut rng);
            }
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let mut s = if i == j { 0.1 } else { 0.0 };
                    for k in 0..n {
                        s += r[k * n + i] * r[k * n + j];
                    }
                    a[i * n + j] = s;
                }
            }
            let b: Vec<f64> = (0..n).map(|_| lcg(&mut rng)).collect();
            let got = cholesky_quad_form(&a, &b).expect("SPD matrix must factorize");
            let want = oracle::quad_form(&a, &b);
            let err_bound = oracle::quad_error(&a, &b, &oracle::cholesky_backward(&a))
                + oracle::quad_form_error(&a, &b);
            assert!(
                (got - want).abs() <= err_bound.max(1e-13 * want.abs()),
                "n={n}: got={got}, want={want}, diff={}, bound={err_bound}",
                (got - want).abs()
            );
        }

        // Singular / indefinite / zero / NaN matrices must return None.
        assert_eq!(cholesky_quad_form(&[0.0], &[1.0]), None);
        assert_eq!(cholesky_quad_form(&[-1.0], &[1.0]), None);
        assert_eq!(cholesky_quad_form(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0]), None);
        assert_eq!(
            cholesky_quad_form(&[1.0, 2.0, 2.0, 1.0], &[1.0, -1.0]),
            None
        );
        assert_eq!(
            cholesky_quad_form(&[f64::NAN, 0.0, 0.0, 1.0], &[1.0, 1.0]),
            None
        );
        // Dimension mismatch returns None.
        assert_eq!(cholesky_quad_form(&[1.0, 0.0, 0.0], &[1.0, 1.0]), None);
    }

    #[test]
    fn gw_runner_matches_oracle_definition_across_lags_horizons_and_decay() {
        let mut rng = 42u64;
        let n = 140;
        let ds: Vec<f64> = (0..n).map(|_| lcg(&mut rng) + 0.15).collect();
        let ex0: Vec<f64> = (0..n).map(|_| lcg(&mut rng)).collect();
        let ex1: Vec<f64> = (0..n).map(|_| lcg(&mut rng)).collect();

        for &(lags, il, horizon, n_exog, lam, min_samples) in &[
            (0, 0, 1, 0, 1.0, 10),
            (3, 1, 1, 0, 1.0, 10),
            (2, 2, 3, 2, 1.0, 12),
            (0, 1, 1, 1, 0.5_f64.powf(1.0 / 35.0), 8),
            (4, 2, 3, 2, 0.5_f64.powf(1.0 / 60.0), 10),
        ] {
            let exogs: Vec<Vec<f64>> = match n_exog {
                0 => vec![],
                1 => vec![ex0.clone()],
                _ => vec![ex0.clone(), ex1.clone()],
            };
            let want = oracle_gw_sequence(&ds, &exogs, lags, il, horizon, lam, min_samples);

            let mut runner = GwRunner::new(n_exog, lags, il, horizon, lam).unwrap();
            let mut ex_row = vec![0.0; n_exog];
            let mut live_count = 0usize;
            for t in 0..n {
                for j in 0..n_exog {
                    ex_row[j] = exogs[j][t];
                }
                let got = runner.step_and_stat(0, ds[t], &ex_row, min_samples);
                assert_eq!(
                    got.is_some(),
                    want[t].is_some(),
                    "presence mismatch at t={t} for lags={lags}, il={il}, h={horizon}, lam={lam}"
                );
                if let (Some(g), Some(w)) = (got, want[t]) {
                    live_count += 1;
                    let rel = (g - w).abs() / w.abs().max(1.0);
                    assert!(
                        rel < 1e-11,
                        "mismatch at t={t}: got={g}, want={w}, rel={rel:e}"
                    );
                }
            }
            assert!(live_count > 50, "expected >50 live rows, got {live_count}");
        }
    }

    #[test]
    fn multi_group_isolation_and_constant_series_singular_fallback() {
        let mut rng = 99u64;
        let lam = 0.5_f64.powf(1.0 / 40.0);
        let mut multi = GwRunner::new(1, 2, 1, 1, lam).unwrap();
        let mut g0 = GwRunner::new(1, 2, 1, 1, lam).unwrap();
        let mut g1 = GwRunner::new(1, 2, 1, 1, lam).unwrap();

        for i in 0..200 {
            let d = lcg(&mut rng);
            let e = lcg(&mut rng);
            let gid = (i % 2) as u32;
            let got = multi.step_and_stat(gid, d, &[e], 10);
            let want = if gid == 0 {
                g0.step_and_stat(0, d, &[e], 10)
            } else {
                g1.step_and_stat(0, d, &[e], 10)
            };
            assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits));
        }

        // Constant zero differential -> singular Ω -> None without panic.
        let mut zero = GwRunner::new(0, 1, 1, 1, 1.0).unwrap();
        for _ in 0..50 {
            assert_eq!(zero.step_and_stat(0, 0.0, &[], 5), None);
        }
        let sum = zero.summary(5);
        assert_eq!(sum, vec![(0, 49, None)]);

        // Cap enforcement (256 KiB): q = 30, lags = 40 exceeds cap; a
        // written cap holding its bytes takes it, one byte under refuses
        // (PLAN 700).
        assert!(GwRunner::new(0, 40, 29, 1, 1.0).is_err());
        let need = gw_state_bytes(30, 40, 29, 1) as u64;
        assert!(need > GW_CAP_BYTES as u64);
        assert!(GwRunner::with_cap(0, 40, 29, 1, 1.0, Some(need)).is_ok());
        let e = GwRunner::with_cap(0, 40, 29, 1, 1.0, Some(need - 1))
            .err()
            .unwrap();
        assert!(
            e.contains(&format!("raise max_state_bytes to at least {need}")),
            "{e}"
        );
        let e = GwRunner::new(0, 40, 29, 1, 1.0).err().unwrap();
        assert!(
            e.contains(&format!("set max_state_bytes to at least {need}")),
            "{e}"
        );
        assert!(GwRunner::new(0, 0, 0, 0, 1.0).is_err());
        assert!(GwRunner::new(0, 0, 0, 1, 0.0).is_err());
        assert!(GwRunner::new(0, 0, 0, 1, 1.5).is_err());

        // CAP-01 / CAP-02 / LIM-06: huge unallocatable lag count under u64::MAX
        // returns Err cleanly instead of aborting, and the refusal names
        // per-group-and-target scope.
        let huge = GwRunner::with_cap(0, 1usize << 40, 0, 1, 1.0, Some(u64::MAX))
            .err()
            .unwrap();
        assert!(
            huge.contains("cannot allocate") || huge.contains("byte range"),
            "{huge}"
        );
        assert!(
            e.contains("group and target"),
            "expected per group and target wording: {e}"
        );
    }

    /// The whole-sample statistic at `lags > 0` is the Wald form about the mean
    /// score, against its definition written out over the demeaned scores and
    /// solved by faer's LU; at `lags == 0`, and on every row, it is the form
    /// about zero.
    #[test]
    fn the_whole_sample_statistic_is_centred_at_positive_lags() {
        let mut rng = 908u64;
        for (n, lags, il, horizon, n_exog, gap) in [
            (60, 1, 0, 1, 0, 0.0),
            (80, 7, 1, 4, 1, 0.3),
            (130, 24, 1, 12, 0, 5.0),
            (200, 3, 2, 2, 1, 40.0),
            (60, 0, 1, 1, 0, 0.3),
        ] {
            let ds: Vec<f64> = (0..n).map(|_| lcg(&mut rng) + gap).collect();
            let ex: Vec<f64> = (0..n).map(|_| lcg(&mut rng)).collect();
            let mut runner = GwRunner::new(n_exog, lags, il, horizon, 1.0).unwrap();
            let mut last = None;
            let mut zs: Vec<Vec<f64>> = Vec::new();
            for t in 0..n {
                last = runner.step_and_stat(0, ds[t], &[ex[t]][..n_exog], 5);
                if il > 0 && t < il + horizon - 1 {
                    continue;
                }
                let mut z = vec![ds[t]];
                z.extend((0..il).map(|l| ds[t - horizon - l] * ds[t]));
                z.extend((0..n_exog).map(|_| ex[t] * ds[t]));
                zs.push(z);
            }
            let (q, m) = (zs[0].len(), zs.len());
            let sum: Vec<f64> = (0..q).map(|i| zs.iter().map(|z| z[i]).sum()).collect();
            let v = |about: &dyn Fn(usize) -> f64| {
                let mut v = vec![0.0; q * q];
                for lag in 0..=lags {
                    let k = if lag == 0 {
                        0.5
                    } else {
                        1.0 - lag as f64 / (lags as f64 + 1.0)
                    };
                    for t in lag..m {
                        for i in 0..q {
                            for j in 0..q {
                                let c = (zs[t][i] - about(i)) * (zs[t - lag][j] - about(j));
                                v[i * q + j] += k * c;
                                v[j * q + i] += k * c;
                            }
                        }
                    }
                }
                v
            };
            let raw = oracle::quad_form(&v(&|_| 0.0), &sum);
            let centred = oracle::quad_form(&v(&|i| sum[i] / m as f64), &sum);
            let got = runner.summary(5)[0].2.unwrap();
            let want = if lags > 0 { centred } else { raw };
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "lags {lags}, gap {gap}: {got} against {want}"
            );
            let row = last.unwrap();
            assert!((row - raw).abs() <= 1e-9 * raw, "the row's: {row}, {raw}");
        }
    }

    /// A differential that never moves has no variance to test against: the
    /// centred sums are rounding alone, and the statistic is withheld rather
    /// than read from them, or, at `lags == 0`, from the sums about zero, which
    /// gave the count of rows. One that moves by a hundred-thousandth of
    /// itself is read, at `lags == 0` as the form about zero; so is one that
    /// never moves on the rows of a decayed stream, which keep that form.
    #[test]
    fn a_constant_differential_has_no_statistic() {
        for (lags, instruments) in [(0, 0), (0, 1), (4, 0), (4, 1)] {
            let run = |move_: f64| {
                let mut rng = 5u64;
                let mut runner = GwRunner::new(0, lags, instruments, 2, 1.0).unwrap();
                let mut row = None;
                for _ in 0..400 {
                    let d = 0.1 + move_ * lcg(&mut rng);
                    row = runner.step_and_stat(0, d, &[], 5);
                }
                (runner.summary(5)[0].2, row)
            };
            let what = format!("lags {lags}, instruments {instruments}");
            assert_eq!(run(0.0).0, None, "{what}");
            let (sample, row) = run(1e-6);
            if lags == 0 {
                assert_eq!(sample.map(f64::to_bits), row.map(f64::to_bits), "{what}");
                assert!((sample.unwrap() - 399.0).abs() < 2.0, "{what}: {sample:?}");
            } else {
                assert!(sample.unwrap() > 1e6, "{what}: {sample:?}");
            }
        }
        let mut row = GwRunner::new(0, 0, 0, 1, 1.0).unwrap();
        let last = (0..50).map(|_| row.step_and_stat(0, 0.1, &[], 5)).last();
        assert!((last.unwrap().unwrap() - 50.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod behaviour_tests;

#[cfg(test)]
mod edge_tests;
