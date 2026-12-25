//! Eigen-direction capped multiplicative discounting for `kalman`'s
//! `coef_half_life` form (review 2026-12-11-UPDATE-2, KAL-01) and legacy
//! pre-74 pending-`elapsed` state ageing (KAL-02 / PIN-03).
//!
//! Under `coef_half_life = h`, every direction in the sized finite-`h`
//! subspace of current-coordinate covariance `P_cur = Mᵀ P M` should forget at
//! half-life `h` while no direction exceeds the prior variance `cap`:
//!
//! ```text
//! P_FF = Q Λ Qᵀ,   λ_m' = λ_m  if λ_m ≥ cap,  else min(λ_m · f_m², cap)
//! ```
//!
//! with `f_m = 2^(d / (2 h))` for uniform `h` (or directional Rayleigh rate
//! `2^(d · Σ_p Q_{pm}² / (2 h_p))` when per-slot finite half-lives differ).
//! Pinned slots (`h_i = inf`) keep their transition factors `phi_i` via the
//! block congruence `T = block_diag(diag(phi_I), Q diag(s_m) Qᵀ)`, which is
//! positive semi-definite, exact over split gaps, and returns `P_FF` to
//! `cap · I` with zero stale correlations after long silences.
//!
//! Whenever the O(k) trace bound or O(k²) Gershgorin / Frobenius bound shows
//! no eigenvalue can pass `cap`, discounting reduces to uniform/diagonal
//! scaling with zero eigendecomposition cost. In `SquareRoot` form
//! (`FACTOR = true`), the binding branch acts directly on the factor
//! `C_cur = Mᵀ C` via thin SVD (`Par::Seq`) and Givens re-triangularization
//! (`forms::factor_add`), never squaring `p0`. Discounting factors use
//! `libm::exp2` because covariance scaling accumulates recursively across rows
//! in `P <- S P Sᵀ`.

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::{evd, svd};
use faer::{Mat, Par};

use super::{Kalman, forms, nonlinear};

thread_local! {
    /// Reusable scratch for binding eigen/SVD discount steps so repeated
    /// binding rows do not allocate.
    static KAL_DISC_WORK: std::cell::Cell<Option<Box<DiscWork>>> =
        const { std::cell::Cell::new(None) };
}

struct DiscWork {
    active: Vec<usize>,
    finite_pos: Vec<usize>,
    pinned_pos: Vec<usize>,
    p_act: Vec<f64>,
    p_cur: Vec<f64>,
    p_cur_new: Vec<f64>,
    p_ff_new: Vec<f64>,
    sf: Vec<f64>,
    u_row: Vec<f64>,
    w_mat: Vec<f64>,
    alpha: Vec<f64>,
    inv_a: Vec<f64>,
    f_vec: Vec<f64>,
    h_vec: Vec<f64>,
    evals: Vec<f64>,
    lam_new: Vec<f64>,
    s_m: Vec<f64>,
    evd_a: Mat<f64>,
    evd_u: Mat<f64>,
    c_cur: Vec<f64>,
    c_cur_new: Vec<f64>,
    col_buf: Vec<f64>,
    svd_a: Mat<f64>,
    svd_u: Mat<f64>,
    mem: Option<(MemBuffer, StackReq)>,
}

impl Default for DiscWork {
    fn default() -> Self {
        Self {
            active: Vec::new(),
            finite_pos: Vec::new(),
            pinned_pos: Vec::new(),
            p_act: Vec::new(),
            p_cur: Vec::new(),
            p_cur_new: Vec::new(),
            p_ff_new: Vec::new(),
            sf: Vec::new(),
            u_row: Vec::new(),
            w_mat: Vec::new(),
            alpha: Vec::new(),
            inv_a: Vec::new(),
            f_vec: Vec::new(),
            h_vec: Vec::new(),
            evals: Vec::new(),
            lam_new: Vec::new(),
            s_m: Vec::new(),
            evd_a: Mat::new(),
            evd_u: Mat::new(),
            c_cur: Vec::new(),
            c_cur_new: Vec::new(),
            col_buf: Vec::new(),
            svd_a: Mat::new(),
            svd_u: Mat::new(),
            mem: None,
        }
    }
}

fn ensure_stack(slot: &mut Option<(MemBuffer, StackReq)>, req: StackReq) -> &mut MemStack {
    if slot.as_ref().is_none_or(|(_, held)| held.or(req) != *held) {
        *slot = Some((MemBuffer::new(req), req));
    }
    let (buf, _) = slot.as_mut().expect("allocated above");
    MemStack::new(buf)
}

/// Scale-safe Frobenius norm of `vals` (no overflow above 1e154 or underflow
/// below 1e-154).
fn frob_norm(vals: &[f64]) -> f64 {
    let mut big = 0.0f64;
    for &v in vals {
        let a = v.abs();
        if !a.is_finite() {
            return a;
        }
        if a > big {
            big = a;
        }
    }
    if big == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for &v in vals {
        let r = v / big;
        sum += r * r;
    }
    big * sum.sqrt()
}

/// Compute `(lam_new, s_m)` for one eigenvalue `lam` (variance units) against
/// `cap` and per-side factor `f_m`, handling huge `d_clock` overflows safely.
#[inline]
fn cap_eigenvalue(lam: f64, cap: f64, f_m: f64) -> (f64, f64) {
    if lam <= 0.0 || !lam.is_finite() {
        return (0.0, 0.0);
    }
    if lam >= cap {
        return (lam, 1.0);
    }
    let f2 = f_m * f_m;
    if !f2.is_finite() {
        let ratio = cap / lam;
        let lim = if ratio.is_normal() {
            ratio.sqrt()
        } else {
            cap.sqrt() / lam.sqrt()
        };
        return (cap, lim);
    }
    if lam * f2 <= cap * (1.0 - 1e-12) {
        (lam * f2, f_m)
    } else {
        let ratio = cap / lam;
        let lim = if ratio.is_normal() {
            ratio.sqrt()
        } else {
            cap.sqrt() / lam.sqrt()
        };
        let s = f_m.min(lim);
        ((lam * f2).min(cap), s)
    }
}

/// Compute `(sig_new, s_m)` for one singular value `sig` (sqrt-variance units)
/// against `cap_sqrt = sqrt(cap)` and per-side factor `f_m`, never squaring.
#[inline]
fn cap_singular_value(sig: f64, cap_sqrt: f64, f_m: f64) -> (f64, f64) {
    if sig <= 0.0 || !sig.is_finite() {
        return (0.0, 0.0);
    }
    if sig >= cap_sqrt {
        return (sig, 1.0);
    }
    if !f_m.is_finite() {
        return (cap_sqrt, cap_sqrt / sig);
    }
    if sig * f_m <= cap_sqrt * (1.0 - 1e-12) {
        (sig * f_m, f_m)
    } else {
        let s = f_m.min(cap_sqrt / sig);
        ((sig * f_m).min(cap_sqrt), s)
    }
}

impl Kalman {
    /// Fallback per-slot diagonal cap (used only if an input covariance holds
    /// non-finite entries or EVD/SVD fails to converge).
    #[allow(clippy::too_many_arguments)]
    fn apply_discount_per_slot_fallback<const FACTOR: bool>(
        &self,
        p: &mut [f64],
        d_clock: f64,
        cap: f64,
        a: &[f64],
        c: &[f64],
        phi: &[f64],
        diag: &mut [f64],
        scale: &mut [f64],
        g: &mut [f64],
        v: &mut [f64],
        legacy_revert_rate: f64,
    ) -> bool {
        let k = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        forms::current_diag_of::<FACTOR>(p, a, c, off, self.cfg.standardize, diag);
        let open = self.cfg.fit_intercept && !forms::sized_in::<FACTOR>(p, k, 0);
        if open {
            diag[0] = 0.0;
        }
        let cap_cmp = if FACTOR { cap.sqrt() } else { cap };
        let mut first_sized: Option<f64> = None;
        let mut uniform = true;
        for i in 0..k {
            let d_i = diag[i];
            if d_i <= 0.0 || d_i.is_nan() {
                scale[i] = 1.0;
                continue;
            }
            let h = self.cfg.half_life_of(i);
            let s = if h.is_infinite() {
                phi[i]
            } else if (cap_cmp.is_finite() && d_i >= cap_cmp) || !d_i.is_finite() {
                1.0
            } else {
                let f = libm::exp2(d_clock * (1.0 / (2.0 * h) + legacy_revert_rate));
                if cap_cmp.is_finite() {
                    let limit = if FACTOR {
                        cap_cmp / d_i
                    } else {
                        let ratio = cap / d_i;
                        if ratio.is_normal() {
                            ratio.sqrt()
                        } else {
                            cap.sqrt() / d_i.sqrt()
                        }
                    };
                    f.min(limit)
                } else {
                    f
                }
            };
            scale[i] = s;
            match first_sized {
                None => first_sized = Some(s),
                Some(s0) => uniform &= s == s0,
            }
        }
        let Some(s0) = first_sized else {
            return true;
        };
        if uniform {
            if s0 != 1.0 {
                forms::scale_cov_uniform::<FACTOR>(p, s0);
            }
            return true;
        }
        let coupled = self.discount_coupling(open, diag, c, scale, g);
        forms::transit_cov::<FACTOR>(p, scale, coupled.then_some(&g[..]), v);
        false
    }

    /// Compute the intercept coupling `g[i] = c[i] * (scale[0] - scale[i])`
    /// for sized slots under `standardize` with a closed intercept.
    pub(super) fn discount_coupling(
        &self,
        open: bool,
        diag: &[f64],
        c: &[f64],
        scale: &[f64],
        g: &mut [f64],
    ) -> bool {
        let k = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        if self.cfg.standardize && off == 1 && !open {
            let mut any = false;
            g[0] = 0.0;
            for i in 1..k {
                g[i] = if diag[i] > 0.0 && diag[i].is_finite() {
                    c[i] * (scale[0] - scale[i])
                } else {
                    0.0
                };
                any |= g[i] != 0.0;
            }
            any
        } else {
            false
        }
    }

    /// Apply `scale` across `active` slots (pinned with `phi`, finite with `f`)
    /// when Gershgorin/Frobenius or EVD confirms no eigenvalue reaches `cap`.
    #[allow(clippy::too_many_arguments)]
    fn apply_uncapped_active<const FACTOR: bool>(
        &self,
        p: &mut [f64],
        active: &[usize],
        finite_pos: &[usize],
        pinned_pos: &[usize],
        f_per_finite: &[f64],
        uniform_f: Option<f64>,
        open: bool,
        c: &[f64],
        phi: &[f64],
        diag: &mut [f64],
        scale: &mut [f64],
        g: &mut [f64],
        v: &mut [f64],
    ) -> bool {
        if pinned_pos.is_empty()
            && let Some(f) = uniform_f
        {
            if f != 1.0 {
                forms::scale_cov_uniform::<FACTOR>(p, f);
            }
            return true;
        }
        let k = self.cfg.k_total();
        diag.fill(0.0);
        scale.fill(1.0);
        let mut first_sized: Option<f64> = None;
        let mut uniform = true;
        for (idx, &pos) in finite_pos.iter().enumerate() {
            let slot = active[pos];
            let s = uniform_f.unwrap_or(f_per_finite[idx]);
            diag[slot] = 1.0;
            scale[slot] = s;
            match first_sized {
                None => first_sized = Some(s),
                Some(s0) => uniform &= s == s0,
            }
        }
        for &pos in pinned_pos {
            let slot = active[pos];
            let s = phi[slot];
            diag[slot] = 1.0;
            scale[slot] = s;
            match first_sized {
                None => first_sized = Some(s),
                Some(s0) => uniform &= s == s0,
            }
        }
        let Some(s0) = first_sized else {
            return true;
        };
        if uniform {
            if s0 != 1.0 {
                forms::scale_cov_uniform::<FACTOR>(p, s0);
            }
            return true;
        }
        let coupled = if self.cfg.standardize && self.cfg.fit_intercept && !open {
            let mut any = false;
            g[0] = 0.0;
            for i in 1..k {
                g[i] = if diag[i] > 0.0 {
                    c[i] * (scale[0] - scale[i])
                } else {
                    0.0
                };
                any |= g[i] != 0.0;
            }
            any
        } else {
            false
        };
        forms::transit_cov::<FACTOR>(p, scale, coupled.then_some(&g[..]), v);
        false
    }

    /// Eigen-direction capped discount step on `p` (dense when `FACTOR = false`,
    /// square-root factor `L = Cᵀ` when `FACTOR = true`). Returns `true` if the
    /// applied transition was uniform (`Noop` or scalar `Uniform`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_discount_eigen<const FACTOR: bool>(
        &self,
        p: &mut [f64],
        d_clock: f64,
        cap: f64,
        a: &[f64],
        c: &[f64],
        phi: &[f64],
        diag: &mut [f64],
        scale: &mut [f64],
        g: &mut [f64],
        v: &mut [f64],
        cached_f: Option<f64>,
        legacy_revert_rate: f64,
    ) -> bool {
        let k = self.cfg.k_total();
        let off = usize::from(self.cfg.fit_intercept);
        let open = self.cfg.fit_intercept && !forms::sized_in::<FACTOR>(p, k, 0);
        let mut fallback = false;
        let uniform = crate::scratch::lend(&KAL_DISC_WORK, |w| {
            w.active.clear();
            w.finite_pos.clear();
            w.pinned_pos.clear();
            for i in 0..k {
                if open && i == 0 {
                    continue;
                }
                if forms::sized_in::<FACTOR>(p, k, i) {
                    let pos = w.active.len();
                    w.active.push(i);
                    if self.cfg.half_life_of(i).is_finite() {
                        w.finite_pos.push(pos);
                    } else {
                        w.pinned_pos.push(pos);
                    }
                }
            }
            let r = w.active.len();
            let r_f = w.finite_pos.len();
            if r == 0 || r_f == 0 {
                return self.apply_uncapped_active::<FACTOR>(
                    p,
                    &w.active,
                    &w.finite_pos,
                    &w.pinned_pos,
                    &[],
                    None,
                    open,
                    c,
                    phi,
                    diag,
                    scale,
                    g,
                    v,
                );
            }
            w.h_vec.clear();
            for &pos in &w.finite_pos {
                w.h_vec.push(self.cfg.half_life_of(w.active[pos]));
            }
            let h0 = w.h_vec[0];
            let uniform_h = w.h_vec.iter().all(|&h| h == h0).then_some(h0);
            let uniform_f = uniform_h.map(|h| {
                if legacy_revert_rate == 0.0
                    && let Some(cf) = cached_f
                    && self.cfg.half_life.len() == 1
                {
                    cf
                } else {
                    libm::exp2(d_clock * (1.0 / (2.0 * h) + legacy_revert_rate))
                }
            });
            w.f_vec.clear();
            if let Some(f) = uniform_f {
                w.f_vec.resize(r_f, f);
            } else {
                for &h in &w.h_vec {
                    w.f_vec
                        .push(libm::exp2(d_clock * (1.0 / (2.0 * h) + legacy_revert_rate)));
                }
            }

            let has_coupled_intercept = self.cfg.standardize
                && off == 1
                && !open
                && w.active.first() == Some(&0)
                && w.active[1..].iter().any(|&i| c[i] != 0.0);

            if FACTOR {
                // ---- Square-root factor `L = Cᵀ` (never squares `p0`) ----
                let cap_sqrt = cap.sqrt();
                w.c_cur.clear();
                w.c_cur.resize(r * k, 0.0);
                let l_at = |slot: usize, col: usize| -> f64 {
                    if col >= slot { p[col * k + slot] } else { 0.0 }
                };
                if !self.cfg.standardize {
                    for (pos, &slot) in w.active.iter().enumerate() {
                        for col in slot..k {
                            w.c_cur[pos * k + col] = p[col * k + slot];
                        }
                    }
                } else if !has_coupled_intercept {
                    for (pos, &slot) in w.active.iter().enumerate() {
                        let ai = a[slot];
                        for col in slot..k {
                            w.c_cur[pos * k + col] = ai * p[col * k + slot];
                        }
                    }
                } else {
                    // active[0] == 0, a[0] == 1.0, c[0] == 0.0
                    for col in 0..k {
                        let mut acc = l_at(0, col);
                        for &slot in &w.active[1..r] {
                            acc += c[slot] * l_at(slot, col);
                        }
                        w.c_cur[col] = acc;
                    }
                    for pos in 1..r {
                        let slot = w.active[pos];
                        let ai = a[slot];
                        for col in slot..k {
                            w.c_cur[pos * k + col] = ai * p[col * k + slot];
                        }
                    }
                }
                if !w.c_cur.iter().all(|x| x.is_finite()) {
                    fallback = true;
                    return false;
                }
                // Extract C_cur_F (r_f x k) into svd_a and check Frobenius norm.
                // Extract C_cur_F (uniform h) or F C_cur_F (distinct per-slot h)
                // into svd_a and check Frobenius norm.
                if w.svd_a.nrows() != r_f || w.svd_a.ncols() != k {
                    w.svd_a = Mat::zeros(r_f, k);
                }
                if w.svd_u.nrows() != r_f || w.svd_u.ncols() != r_f {
                    w.svd_u = Mat::zeros(r_f, r_f);
                }
                let all_f_exact = if uniform_f.is_some() {
                    w.col_buf.clear();
                    for (fp, &pos) in w.finite_pos.iter().enumerate() {
                        let row_slice = &w.c_cur[pos * k..(pos + 1) * k];
                        w.col_buf.extend_from_slice(row_slice);
                        for (col, &val) in row_slice.iter().enumerate() {
                            w.svd_a[(fp, col)] = val;
                        }
                    }
                    let frob = frob_norm(&w.col_buf);
                    let f_max = w.f_vec.iter().copied().fold(0.0f64, f64::max);
                    if f_max.is_finite() && frob * f_max <= cap_sqrt * (1.0 - 2e-12) {
                        return self.apply_uncapped_active::<true>(
                            p,
                            &w.active,
                            &w.finite_pos,
                            &w.pinned_pos,
                            &w.f_vec,
                            uniform_f,
                            open,
                            c,
                            phi,
                            diag,
                            scale,
                            g,
                            v,
                        );
                    }
                    f_max.is_finite()
                } else {
                    let mut row_max = 0.0f64;
                    for &pos in &w.finite_pos {
                        for &val in &w.c_cur[pos * k..(pos + 1) * k] {
                            row_max = row_max.max(val.abs());
                        }
                    }
                    let f_lim = if row_max > 0.0 {
                        (1e280 / row_max).min(1e140)
                    } else {
                        1e140
                    };
                    // Reuse `h_vec` to hold overflow-safe per-slot `f_safe`.
                    let mut exact = true;
                    w.h_vec.clear();
                    for &f in &w.f_vec {
                        let fs = if f.is_finite() { f.min(f_lim) } else { f_lim };
                        exact &= f.is_finite() && f == fs;
                        w.h_vec.push(fs);
                    }
                    w.col_buf.clear();
                    for (fp, &pos) in w.finite_pos.iter().enumerate() {
                        let fs = w.h_vec[fp];
                        let row_slice = &w.c_cur[pos * k..(pos + 1) * k];
                        for (col, &val) in row_slice.iter().enumerate() {
                            let scaled = fs * val;
                            w.col_buf.push(scaled);
                            w.svd_a[(fp, col)] = scaled;
                        }
                    }
                    let frob = frob_norm(&w.col_buf);
                    if exact && frob <= cap_sqrt * (1.0 - 2e-12) {
                        return self.apply_uncapped_active::<true>(
                            p,
                            &w.active,
                            &w.finite_pos,
                            &w.pinned_pos,
                            &w.f_vec,
                            None,
                            open,
                            c,
                            phi,
                            diag,
                            scale,
                            g,
                            v,
                        );
                    }
                    exact
                };
                // Thin SVD of C_cur_F or C_prop = F C_cur_F (r_f x k): U is r_f x r_f.
                w.evals.clear();
                w.evals.resize(r_f, 0.0);
                let req = svd::svd_scratch::<f64>(
                    r_f,
                    k,
                    svd::ComputeSvdVectors::Thin,
                    svd::ComputeSvdVectors::No,
                    Par::Seq,
                    Default::default(),
                );
                let svd_ok = {
                    let DiscWork {
                        svd_a,
                        svd_u,
                        evals,
                        mem,
                        ..
                    } = &mut *w;
                    svd::svd(
                        svd_a.as_ref(),
                        DiagMut::from_slice_mut(evals),
                        Some(svd_u.as_mut()),
                        None,
                        Par::Seq,
                        ensure_stack(mem, req),
                        Default::default(),
                    )
                    .is_ok()
                };
                if !svd_ok {
                    fallback = true;
                    return false;
                }
                if let Some(f) = uniform_f {
                    if f.is_finite()
                        && w.evals
                            .iter()
                            .all(|&sg| sg >= 0.0 && sg * f <= cap_sqrt * (1.0 - 1e-12))
                    {
                        return self.apply_uncapped_active::<true>(
                            p,
                            &w.active,
                            &w.finite_pos,
                            &w.pinned_pos,
                            &w.f_vec,
                            uniform_f,
                            open,
                            c,
                            phi,
                            diag,
                            scale,
                            g,
                            v,
                        );
                    }
                    if w.evals.iter().all(|&sg| sg <= 0.0 || sg >= cap_sqrt) {
                        if w.pinned_pos.is_empty() {
                            return true;
                        }
                        return self.apply_uncapped_active::<true>(
                            p,
                            &w.active,
                            &w.finite_pos,
                            &w.pinned_pos,
                            &[],
                            Some(1.0),
                            open,
                            c,
                            phi,
                            diag,
                            scale,
                            g,
                            v,
                        );
                    }
                } else if all_f_exact
                    && w.evals
                        .iter()
                        .all(|&sg| sg >= 0.0 && sg <= cap_sqrt * (1.0 - 1e-12))
                {
                    return self.apply_uncapped_active::<true>(
                        p,
                        &w.active,
                        &w.finite_pos,
                        &w.pinned_pos,
                        &w.f_vec,
                        None,
                        open,
                        c,
                        phi,
                        diag,
                        scale,
                        g,
                        v,
                    );
                }
                w.lam_new.clear();
                w.s_m.clear();
                for m in 0..r_f {
                    let (sn, sm) = if let Some(f) = uniform_f {
                        cap_singular_value(w.evals[m], cap_sqrt, f)
                    } else {
                        let sg = w.evals[m];
                        if sg <= 0.0 || !sg.is_finite() {
                            (0.0, 0.0)
                        } else if sg <= cap_sqrt {
                            (sg, 1.0)
                        } else {
                            w.u_row.clear();
                            w.u_row.resize(k, 0.0);
                            for (fp, &pos) in w.finite_pos.iter().enumerate() {
                                let up = w.svd_u[(fp, m)];
                                let row = &w.c_cur[pos * k..(pos + 1) * k];
                                for (dst, &val) in w.u_row.iter_mut().zip(row) {
                                    *dst += up * val;
                                }
                            }
                            let pre = frob_norm(&w.u_row);
                            let sn = sg.min(cap_sqrt.max(pre));
                            (sn, sn / sg)
                        }
                    };
                    w.lam_new.push(sn);
                    w.s_m.push(sm);
                }
                let n_cols = if w.pinned_pos.is_empty() { r } else { k };
                w.c_cur_new.clear();
                w.c_cur_new.resize(r * n_cols, 0.0);
                if w.pinned_pos.is_empty() {
                    if w.lam_new.iter().all(|&sn| sn == cap_sqrt) {
                        for i in 0..r {
                            w.c_cur_new[i * r + i] = cap_sqrt;
                        }
                    } else {
                        for fp in 0..r {
                            for m in 0..r {
                                w.c_cur_new[fp * r + m] = w.svd_u[(fp, m)] * w.lam_new[m];
                            }
                        }
                    }
                } else {
                    w.sf.clear();
                    w.sf.resize(r_f * r_f, 0.0);
                    for p_i in 0..r_f {
                        for q_i in p_i..r_f {
                            let mut acc = 0.0;
                            for m in 0..r_f {
                                acc += w.svd_u[(p_i, m)] * w.s_m[m] * w.svd_u[(q_i, m)];
                            }
                            w.sf[p_i * r_f + q_i] = acc;
                            w.sf[q_i * r_f + p_i] = acc;
                        }
                    }
                    for &ip in &w.pinned_pos {
                        let ph = phi[w.active[ip]];
                        for col in 0..k {
                            w.c_cur_new[ip * k + col] = ph * w.c_cur[ip * k + col];
                        }
                    }
                    for (p_i, &fp) in w.finite_pos.iter().enumerate() {
                        for col in 0..k {
                            let mut acc = 0.0;
                            for q_i in 0..r_f {
                                acc += w.sf[p_i * r_f + q_i] * w.svd_a[(q_i, col)];
                            }
                            w.c_cur_new[fp * k + col] = acc;
                        }
                    }
                }
                // Map back X = M_active^{-T} C_cur_new column by column and
                // accumulate into lower-triangular L = C^T via Givens rotations.
                p.fill(0.0);
                w.col_buf.resize(k, 0.0);
                for col in 0..n_cols {
                    w.col_buf.fill(0.0);
                    if !self.cfg.standardize {
                        for (pos, &slot) in w.active.iter().enumerate() {
                            w.col_buf[slot] = w.c_cur_new[pos * n_cols + col];
                        }
                    } else if !has_coupled_intercept {
                        for (pos, &slot) in w.active.iter().enumerate() {
                            w.col_buf[slot] = w.c_cur_new[pos * n_cols + col] / a[slot];
                        }
                    } else {
                        let mut x0 = w.c_cur_new[col];
                        for pos in 1..r {
                            let slot = w.active[pos];
                            let v_p = w.c_cur_new[pos * n_cols + col] / a[slot];
                            w.col_buf[slot] = v_p;
                            x0 -= c[slot] * v_p;
                        }
                        w.col_buf[0] = x0;
                    }
                    forms::factor_add(p, &mut w.col_buf);
                }
                return false;
            }

            // ---- Dense covariance `P` (`FACTOR = false`) ----
            w.p_act.clear();
            w.p_act.resize(r * r, 0.0);
            for (pi_r, &si) in w.active.iter().enumerate() {
                let row = &p[si * k..(si + 1) * k];
                for (qi_r, &sj) in w.active.iter().enumerate() {
                    w.p_act[pi_r * r + qi_r] = row[sj];
                }
            }
            // Do not silently repair an already-indefinite covariance before
            // `lost_definiteness` -> `size_again` runs at the end of the step.
            if (0..r).any(|i| !(w.p_act[i * r + i] > 0.0 && w.p_act[i * r + i].is_finite())) {
                fallback = true;
                return false;
            }
            w.p_cur.clear();
            w.p_cur.resize(r * r, 0.0);
            if !self.cfg.standardize {
                w.p_cur.copy_from_slice(&w.p_act);
            } else if !has_coupled_intercept {
                for (pi_r, &si) in w.active.iter().enumerate() {
                    let ai = a[si];
                    for (qi_r, &sj) in w.active.iter().enumerate().skip(pi_r) {
                        let val = (ai * a[sj])
                            * 0.5
                            * (w.p_act[pi_r * r + qi_r] + w.p_act[qi_r * r + pi_r]);
                        w.p_cur[pi_r * r + qi_r] = val;
                        w.p_cur[qi_r * r + pi_r] = val;
                    }
                }
            } else {
                // active[0] == 0, a[0] == 1.0, c[0] == 0.0.
                w.u_row.clear();
                w.u_row.extend_from_slice(&w.p_act[0..r]);
                for l in 1..r {
                    let cl = c[w.active[l]];
                    if cl == 0.0 {
                        continue;
                    }
                    let row = &w.p_act[l * r..(l + 1) * r];
                    for (uq, &plq) in w.u_row.iter_mut().zip(row) {
                        *uq += cl * plq;
                    }
                }
                let mut p00 = w.u_row[0];
                for l in 1..r {
                    p00 += c[w.active[l]] * w.u_row[l];
                }
                w.p_cur[0] = p00;
                for q_i in 1..r {
                    let v0q = w.u_row[q_i] * a[w.active[q_i]];
                    w.p_cur[q_i] = v0q;
                    w.p_cur[q_i * r] = v0q;
                }
                for p_i in 1..r {
                    let ai = a[w.active[p_i]];
                    for q_i in p_i..r {
                        let val = (ai * a[w.active[q_i]])
                            * 0.5
                            * (w.p_act[p_i * r + q_i] + w.p_act[q_i * r + p_i]);
                        w.p_cur[p_i * r + q_i] = val;
                        w.p_cur[q_i * r + p_i] = val;
                    }
                }
            }
            if !w.p_cur.iter().all(|x| x.is_finite()) {
                fallback = true;
                return false;
            }
            // O(k²) Gershgorin / infinity-norm upper bound on λ_max(P_FF).
            if let Some(f) = uniform_f {
                let f2 = f * f;
                if f2.is_finite() && f2 > 0.0 {
                    let mut inf_norm = 0.0f64;
                    for &fp in &w.finite_pos {
                        let mut row_sum = 0.0;
                        for &fq in &w.finite_pos {
                            row_sum += w.p_cur[fp * r + fq].abs();
                        }
                        if row_sum > inf_norm {
                            inf_norm = row_sum;
                        }
                    }
                    if inf_norm * f2 <= cap * (1.0 - 2e-12) {
                        return self.apply_uncapped_active::<false>(
                            p,
                            &w.active,
                            &w.finite_pos,
                            &w.pinned_pos,
                            &w.f_vec,
                            uniform_f,
                            open,
                            c,
                            phi,
                            diag,
                            scale,
                            g,
                            v,
                        );
                    }
                }
            } else if w.f_vec.iter().all(|&f| f.is_finite() && f > 0.0) {
                let mut inf_norm = 0.0f64;
                for (p_i, &fp) in w.finite_pos.iter().enumerate() {
                    let f_p = w.f_vec[p_i];
                    let mut row_sum = 0.0;
                    for (q_i, &fq) in w.finite_pos.iter().enumerate() {
                        row_sum += f_p * w.f_vec[q_i] * w.p_cur[fp * r + fq].abs();
                    }
                    if row_sum > inf_norm {
                        inf_norm = row_sum;
                    }
                }
                if inf_norm <= cap * (1.0 - 2e-12) {
                    return self.apply_uncapped_active::<false>(
                        p,
                        &w.active,
                        &w.finite_pos,
                        &w.pinned_pos,
                        &w.f_vec,
                        None,
                        open,
                        c,
                        phi,
                        diag,
                        scale,
                        g,
                        v,
                    );
                }
            }

            // Symmetric eigendecomposition of P_cur_FF (uniform h) or
            // P_prop = F P_cur_FF F (distinct per-slot h), r_f x r_f, Par::Seq.
            if w.evd_a.nrows() != r_f || w.evd_a.ncols() != r_f {
                w.evd_a = Mat::zeros(r_f, r_f);
                w.evd_u = Mat::zeros(r_f, r_f);
            }
            let all_f_exact = if uniform_f.is_some() {
                for (q_i, &fq) in w.finite_pos.iter().enumerate() {
                    for (p_i, &fp) in w.finite_pos.iter().enumerate().skip(q_i) {
                        let val = 0.5 * (w.p_cur[fp * r + fq] + w.p_cur[fq * r + fp]);
                        w.evd_a[(p_i, q_i)] = val;
                        w.evd_a[(q_i, p_i)] = val;
                    }
                }
                uniform_f.is_some_and(f64::is_finite)
            } else {
                let diag_max = w
                    .finite_pos
                    .iter()
                    .map(|&fp| w.p_cur[fp * r + fp])
                    .fold(0.0f64, f64::max);
                let f_lim = if diag_max > 0.0 {
                    (1e280 / diag_max).sqrt().min(1e70)
                } else {
                    1e70
                };
                // Reuse `h_vec` to hold overflow-safe per-slot `f_safe`.
                let mut exact = true;
                w.h_vec.clear();
                for &f in &w.f_vec {
                    let fs = if f.is_finite() { f.min(f_lim) } else { f_lim };
                    exact &= f.is_finite() && f == fs;
                    w.h_vec.push(fs);
                }
                for (q_i, &fq) in w.finite_pos.iter().enumerate() {
                    let f_q = w.h_vec[q_i];
                    for (p_i, &fp) in w.finite_pos.iter().enumerate().skip(q_i) {
                        let val = (w.h_vec[p_i] * f_q)
                            * 0.5
                            * (w.p_cur[fp * r + fq] + w.p_cur[fq * r + fp]);
                        w.evd_a[(p_i, q_i)] = val;
                        w.evd_a[(q_i, p_i)] = val;
                    }
                }
                exact
            };
            w.evals.clear();
            w.evals.resize(r_f, 0.0);
            let req = evd::self_adjoint_evd_scratch::<f64>(
                r_f,
                evd::ComputeEigenvectors::Yes,
                Par::Seq,
                Default::default(),
            );
            let evd_ok = {
                let DiscWork {
                    evd_a,
                    evd_u,
                    evals,
                    mem,
                    ..
                } = &mut *w;
                evd::self_adjoint_evd(
                    evd_a.as_ref(),
                    DiagMut::from_slice_mut(evals),
                    Some(evd_u.as_mut()),
                    Par::Seq,
                    ensure_stack(mem, req),
                    Default::default(),
                )
                .is_ok()
            };
            if !evd_ok {
                fallback = true;
                return false;
            }
            let max_ev = w.evals.last().copied().unwrap_or(0.0).max(1.0);
            if w.evals.first().is_some_and(|&lam| lam < -1e-9 * max_ev) {
                fallback = true;
                return false;
            }
            if let Some(f) = uniform_f {
                let f2 = f * f;
                if f2.is_finite()
                    && f2 > 0.0
                    && w.evals
                        .iter()
                        .all(|&lam| lam >= 0.0 && lam * f2 <= cap * (1.0 - 1e-12))
                {
                    return self.apply_uncapped_active::<false>(
                        p,
                        &w.active,
                        &w.finite_pos,
                        &w.pinned_pos,
                        &w.f_vec,
                        uniform_f,
                        open,
                        c,
                        phi,
                        diag,
                        scale,
                        g,
                        v,
                    );
                }
                if w.evals.iter().all(|&lam| lam <= 0.0 || lam >= cap) {
                    if w.pinned_pos.is_empty() {
                        return true;
                    }
                    return self.apply_uncapped_active::<false>(
                        p,
                        &w.active,
                        &w.finite_pos,
                        &w.pinned_pos,
                        &[],
                        Some(1.0),
                        open,
                        c,
                        phi,
                        diag,
                        scale,
                        g,
                        v,
                    );
                }
            } else if all_f_exact
                && w.evals
                    .iter()
                    .all(|&lam| lam >= 0.0 && lam <= cap * (1.0 - 1e-12))
            {
                return self.apply_uncapped_active::<false>(
                    p,
                    &w.active,
                    &w.finite_pos,
                    &w.pinned_pos,
                    &w.f_vec,
                    None,
                    open,
                    c,
                    phi,
                    diag,
                    scale,
                    g,
                    v,
                );
            }
            w.lam_new.clear();
            w.s_m.clear();
            for m in 0..r_f {
                let (ln, sm) = if let Some(f) = uniform_f {
                    cap_eigenvalue(w.evals[m], cap, f)
                } else {
                    let lam = w.evals[m];
                    if lam <= 0.0 || !lam.is_finite() {
                        (0.0, 0.0)
                    } else if lam <= cap {
                        (lam, 1.0)
                    } else {
                        let mut pre = 0.0;
                        for (p_i, &fp) in w.finite_pos.iter().enumerate() {
                            let up = w.evd_u[(p_i, m)];
                            let mut row_dot = 0.0;
                            for (q_i, &fq) in w.finite_pos.iter().enumerate() {
                                row_dot += w.p_cur[fp * r + fq] * w.evd_u[(q_i, m)];
                            }
                            pre += up * row_dot;
                        }
                        let ln = lam.min(cap.max(pre));
                        let ratio = ln / lam;
                        let sm = if ratio.is_normal() {
                            ratio.sqrt()
                        } else {
                            ln.sqrt() / lam.sqrt()
                        };
                        (ln, sm)
                    }
                };
                w.lam_new.push(ln);
                w.s_m.push(sm);
            }
            let all_at_cap = w.lam_new.iter().all(|&l| l == cap);
            w.p_ff_new.clear();
            w.p_ff_new.resize(r_f * r_f, 0.0);
            if all_at_cap {
                for i in 0..r_f {
                    w.p_ff_new[i * r_f + i] = cap;
                }
            } else {
                for p_i in 0..r_f {
                    for q_i in p_i..r_f {
                        let mut acc = 0.0;
                        for m in 0..r_f {
                            acc += w.evd_u[(p_i, m)] * w.lam_new[m] * w.evd_u[(q_i, m)];
                        }
                        w.p_ff_new[p_i * r_f + q_i] = acc;
                        w.p_ff_new[q_i * r_f + p_i] = acc;
                    }
                }
            }
            w.p_cur_new.clear();
            w.p_cur_new.resize(r * r, 0.0);
            if w.pinned_pos.is_empty() {
                w.p_cur_new.copy_from_slice(&w.p_ff_new);
            } else {
                w.sf.clear();
                w.sf.resize(r_f * r_f, 0.0);
                for p_i in 0..r_f {
                    for q_i in p_i..r_f {
                        let mut acc = 0.0;
                        for m in 0..r_f {
                            acc += w.evd_u[(p_i, m)] * w.s_m[m] * w.evd_u[(q_i, m)];
                        }
                        w.sf[p_i * r_f + q_i] = acc;
                        w.sf[q_i * r_f + p_i] = acc;
                    }
                }
                for (idx_p, &ip) in w.pinned_pos.iter().enumerate() {
                    let ph_p = phi[w.active[ip]];
                    for &iq in &w.pinned_pos[idx_p..] {
                        let val = (ph_p * phi[w.active[iq]]) * w.p_cur[ip * r + iq];
                        w.p_cur_new[ip * r + iq] = val;
                        w.p_cur_new[iq * r + ip] = val;
                    }
                }
                for (p_i, &fp) in w.finite_pos.iter().enumerate() {
                    for (q_i, &fq) in w.finite_pos.iter().enumerate() {
                        w.p_cur_new[fp * r + fq] = w.p_ff_new[p_i * r_f + q_i];
                    }
                }
                for &ip in &w.pinned_pos {
                    let ph_p = phi[w.active[ip]];
                    for (q_i, &fq) in w.finite_pos.iter().enumerate() {
                        let mut acc = 0.0;
                        for (l_i, &fl) in w.finite_pos.iter().enumerate() {
                            let fl_mult = if uniform_f.is_some() {
                                1.0
                            } else {
                                w.h_vec[l_i]
                            };
                            acc += (w.p_cur[ip * r + fl] * fl_mult) * w.sf[l_i * r_f + q_i];
                        }
                        let val = ph_p * acc;
                        w.p_cur_new[ip * r + fq] = val;
                        w.p_cur_new[fq * r + ip] = val;
                    }
                }
            }

            // Map back to anchor coordinates: P_act_new = M_active^{-T} P_cur_new M_active^{-1}.
            if !self.cfg.standardize {
                w.p_act.copy_from_slice(&w.p_cur_new);
            } else if !has_coupled_intercept {
                // Mirror upper triangle so `P` stays bit-symmetric: any 1-ulp
                // skew-symmetric residual would otherwise grow as 2^(T/h)
                // under repeated multiplicative discounting + symmetric updates.
                for (p_i, &si) in w.active.iter().enumerate() {
                    let inv_ai = 1.0 / a[si];
                    for (q_i, &sj) in w.active.iter().enumerate().skip(p_i) {
                        let val = w.p_cur_new[p_i * r + q_i] * inv_ai / a[sj];
                        w.p_act[p_i * r + q_i] = val;
                        w.p_act[q_i * r + p_i] = val;
                    }
                }
            } else {
                w.alpha.clear();
                w.inv_a.clear();
                w.alpha.push(0.0);
                w.inv_a.push(1.0);
                for &slot in &w.active[1..] {
                    let ia = 1.0 / a[slot];
                    w.inv_a.push(ia);
                    w.alpha.push(c[slot] * ia);
                }
                w.w_mat.clear();
                w.w_mat.resize(r * r, 0.0);
                for q_i in 0..r {
                    let mut w0q = w.p_cur_new[q_i];
                    for l in 1..r {
                        let v_lq = w.p_cur_new[l * r + q_i];
                        w.w_mat[l * r + q_i] = v_lq * w.inv_a[l];
                        w0q -= w.alpha[l] * v_lq;
                    }
                    w.w_mat[q_i] = w0q;
                }
                for p_i in 0..r {
                    let mut ap0 = w.w_mat[p_i * r];
                    for l in 1..r {
                        let w_pl = w.w_mat[p_i * r + l];
                        w.p_act[p_i * r + l] = w_pl * w.inv_a[l];
                        ap0 -= w.alpha[l] * w_pl;
                    }
                    w.p_act[p_i * r] = ap0;
                }
                for p_i in 0..r {
                    for q_i in (p_i + 1)..r {
                        let avg = 0.5 * (w.p_act[p_i * r + q_i] + w.p_act[q_i * r + p_i]);
                        w.p_act[p_i * r + q_i] = avg;
                        w.p_act[q_i * r + p_i] = avg;
                    }
                }
            }
            for (p_i, &si) in w.active.iter().enumerate() {
                for (q_i, &sj) in w.active.iter().enumerate() {
                    p[si * k + sj] = w.p_act[p_i * r + q_i];
                }
            }
            false
        });
        if fallback {
            return self.apply_discount_per_slot_fallback::<FACTOR>(
                p,
                d_clock,
                cap,
                a,
                c,
                phi,
                diag,
                scale,
                g,
                v,
                legacy_revert_rate,
            );
        }
        uniform
    }

    /// Apply any pending pre-74 `elapsed` ageing at state load (KAL-02 /
    /// PIN-03). Older builds already ran `transition(d)` (`b <- Phi b`,
    /// `P <- Phi P Phiᵀ`, `smoother.transit(Phi)`) on each null-target row and
    /// deferred only process noise / variance ageing in `elapsed[pi]`.
    pub(super) fn apply_legacy_elapsed(&mut self, elapsed: &[f64]) {
        if !elapsed.iter().any(|&e| e > 0.0) || self.cfg.validate().is_err() {
            return;
        }
        self.ensure_buffers();
        let factor = self.factor();
        if self.cfg.standardize {
            if factor {
                self.mark_live::<true>();
            } else {
                self.mark_live::<false>();
            }
            self.form_map();
        }
        let k = self.cfg.k_total();
        let is_linear = self.cfg.obs.is_gaussian_identity();
        for (pi, &d) in elapsed.iter().enumerate() {
            if d <= 0.0 || !d.is_finite() || self.is_unsized(pi) {
                continue;
            }
            if self.cfg.q.is_some() {
                if !is_linear {
                    let open = self.level_open(pi);
                    let sized_before: Vec<bool> =
                        (0..k).map(|i| self.sized::<false>(pi, i)).collect();
                    let mut q = std::mem::take(&mut self.qbuf);
                    self.q_held_into(1.0, &mut q);
                    nonlinear::add_noise_to(
                        &self.cfg,
                        &q,
                        d,
                        open,
                        &sized_before,
                        &self.map_a,
                        &self.map_c,
                        &mut self.p[pi],
                    );
                    self.qbuf = q;
                } else {
                    let sigma2 = self.readiness_noise(pi);
                    if !sigma2.is_nan() {
                        if factor {
                            let open = self.open::<true>(pi);
                            let sized_before: Vec<bool> =
                                (0..k).map(|i| self.sized::<true>(pi, i)).collect();
                            self.add_process_noise::<true>(pi, sigma2, d, open, &sized_before);
                        } else {
                            let open = self.open::<false>(pi);
                            let sized_before: Vec<bool> =
                                (0..k).map(|i| self.sized::<false>(pi, i)).collect();
                            self.add_process_noise::<false>(pi, sigma2, d, open, &sized_before);
                        }
                    }
                }
                continue;
            }
            // Discount form (`coef_half_life`): pinned slots (`h_i = inf`)
            // already received `Phi_i(d)` on the older build so pass `phi = 1`.
            // Finite-`h` slots also received `Phi_i(d)` on the older build
            // whenever `revert_of(i)` is finite; undo that factor before
            // applying the discount step so `P` matches the new law.
            let noise = if is_linear {
                self.readiness_noise(pi)
            } else {
                1.0
            };
            let cap = if is_linear {
                self.prior_cap(pi, noise)
            } else {
                self.cfg.p0
            };
            let mut finite_reverts = false;
            let mut first_r: Option<f64> = None;
            let mut same_r = true;
            for i in 0..k {
                if self.cfg.half_life_of(i).is_finite() {
                    let r_i = self.cfg.revert_of(i);
                    if r_i.is_finite() {
                        finite_reverts = true;
                    }
                    match first_r {
                        None => first_r = Some(r_i),
                        Some(r0) => same_r &= r_i == r0,
                    }
                }
            }
            let legacy_revert_rate = if finite_reverts && same_r {
                first_r.filter(|r| r.is_finite()).map_or(0.0, |r| 1.0 / r)
            } else {
                if finite_reverts {
                    // Per-slot distinct finite reversion half-lives on finite-`h`
                    // slots: undo `Phi_i(d)` where invertible before discounting.
                    let mut inv_phi = vec![1.0; k];
                    let mut any_undo = false;
                    for (i, slot) in inv_phi.iter_mut().enumerate() {
                        if self.cfg.half_life_of(i).is_finite() && self.cfg.revert_of(i).is_finite()
                        {
                            let ph = self.cfg.phi(i, d);
                            if ph > 0.0 {
                                let inv = 1.0 / ph;
                                if inv.is_finite() && (inv * inv).is_finite() {
                                    *slot = inv;
                                    any_undo = true;
                                }
                            }
                        }
                    }
                    if any_undo {
                        let mut g = std::mem::take(&mut self.gbuf);
                        let open = if factor {
                            self.open::<true>(pi)
                        } else {
                            self.open::<false>(pi)
                        };
                        let coupled = if self.cfg.standardize && self.cfg.fit_intercept && !open {
                            let mut any = false;
                            g[0] = 0.0;
                            for i in 1..k {
                                g[i] = if self.live[i] {
                                    self.map_c[i] * (inv_phi[0] - inv_phi[i])
                                } else {
                                    0.0
                                };
                                any |= g[i] != 0.0;
                            }
                            any
                        } else {
                            false
                        };
                        let g_opt = coupled.then_some(&g[..]);
                        if factor {
                            forms::transit_cov::<true>(
                                &mut self.p[pi],
                                &inv_phi,
                                g_opt,
                                &mut self.vbuf,
                            );
                        } else {
                            forms::transit_cov::<false>(
                                &mut self.p[pi],
                                &inv_phi,
                                g_opt,
                                &mut self.vbuf,
                            );
                        }
                        self.gbuf = g;
                    }
                }
                0.0
            };
            let phi_ones = vec![1.0; k];
            let mut p_pi = std::mem::take(&mut self.p[pi]);
            let mut diag = std::mem::take(&mut self.diagbuf);
            let mut scale = std::mem::take(&mut self.scalebuf);
            let mut g = std::mem::take(&mut self.gbuf);
            let mut v = std::mem::take(&mut self.vbuf);
            let uniform = if legacy_revert_rate > 0.0 {
                if cap.is_finite() {
                    if factor {
                        self.apply_discount_eigen::<true>(
                            &mut p_pi,
                            d,
                            cap,
                            &self.map_a,
                            &self.map_c,
                            &phi_ones,
                            &mut diag,
                            &mut scale,
                            &mut g,
                            &mut v,
                            None,
                            legacy_revert_rate,
                        )
                    } else {
                        self.apply_discount_eigen::<false>(
                            &mut p_pi,
                            d,
                            cap,
                            &self.map_a,
                            &self.map_c,
                            &phi_ones,
                            &mut diag,
                            &mut scale,
                            &mut g,
                            &mut v,
                            None,
                            legacy_revert_rate,
                        )
                    }
                } else if factor {
                    self.apply_discount_per_slot_fallback::<true>(
                        &mut p_pi,
                        d,
                        cap,
                        &self.map_a,
                        &self.map_c,
                        &phi_ones,
                        &mut diag,
                        &mut scale,
                        &mut g,
                        &mut v,
                        legacy_revert_rate,
                    )
                } else {
                    self.apply_discount_per_slot_fallback::<false>(
                        &mut p_pi,
                        d,
                        cap,
                        &self.map_a,
                        &self.map_c,
                        &phi_ones,
                        &mut diag,
                        &mut scale,
                        &mut g,
                        &mut v,
                        legacy_revert_rate,
                    )
                }
            } else if factor {
                self.apply_discount_in::<true>(
                    &mut p_pi,
                    d,
                    cap,
                    &self.map_a,
                    &self.map_c,
                    &phi_ones,
                    &mut diag,
                    &mut scale,
                    &mut g,
                    &mut v,
                )
            } else {
                self.apply_discount_in::<false>(
                    &mut p_pi,
                    d,
                    cap,
                    &self.map_a,
                    &self.map_c,
                    &phi_ones,
                    &mut diag,
                    &mut scale,
                    &mut g,
                    &mut v,
                )
            };
            self.p[pi] = p_pi;
            self.diagbuf = diag;
            self.scalebuf = scale;
            self.gbuf = g;
            self.vbuf = v;
            if !uniform && let Some(s) = self.smoother.as_deref_mut() {
                s.mark_nonuniform(pi);
            }
        }
    }
}

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod eigen_tests;

#[cfg(test)]
mod legacy_tests;
