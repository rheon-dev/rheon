//! `kalman`'s forecasts at horizons (task 559), spans of the clock `Δ ≥ 0`
//! past the row read. Each is what the filter would make of a row with this
//! row's features at the row's clock plus `Δ`, with no row between:
//!
//! ```text
//! b(Δ) = T(Δ) b,   T(Δ) = Phi(Δ) in the anchor's coordinates          (transit, Phi = diag(2^(−Δ/r_i)))
//! f(Δ) = zᵀ b(Δ)                                                      f(0) = pred
//! F(Δ) = ∫_0^Δ f(u) du = zᵀ T̄(Δ) b,   T̄ the transition with each 2^(−u/r_i) integrated:
//!        r_i/ln 2 · (1 − 2^(−Δ/r_i)),  Δ at r_i = inf
//! V(Δ) = the prediction's variance from P(Δ):
//!        under coef_half_life:  S_a(Δ) P S_a(Δ)ᵀ, S = diag(min(2^(Δ/(2 h_i)), sqrt(cap / P_ii)))
//!                               (with Phi on pinned slots h_i = inf)
//!        under explicit q:      T(Δ) P T(Δ)ᵀ + Q_a(Δ), Q_ii(Δ) = q_i * ou_factor(r_i, Δ)
//! ```
//!
//! with `b` and `P` the row's after its transition and ageing, before its
//! update, carried into the anchor's coordinates and scaled to the prediction's
//! variance as `pred_var` is. The transition is linear in its factors, so
//! its integral is the same map at the integrated factors. Under the
//! default random walk the transition is the identity: the forecast does not
//! move with `Δ`, its integral is `Δ` times it, and only the variance grows.
//! The features are held at the row's: the forecast is the regression's at
//! them. Each target's three slots a horizon follow the predictions.

use super::{Kalman, KalmanCfg, a_number_or_none, forms, shared_noise, transit};

/// The most horizons a `kalman` spec may ask for.
pub const KALMAN_MAX_HORIZONS: usize = 64;

/// The horizons' checks, for [`KalmanCfg::validate`].
pub(super) fn check(cfg: &KalmanCfg, no: &mut crate::Refusals) {
    let hs = &cfg.horizons;
    if hs.len() > KALMAN_MAX_HORIZONS {
        no.refuse(format!(
            "kalman: forecast_spans may hold at most {KALMAN_MAX_HORIZONS} spans, but it holds {}. Each \
             adds three fields a target to every row. Ask for {KALMAN_MAX_HORIZONS} or fewer.",
            hs.len()
        ));
    }
    if let Some(h) = hs.iter().find(|h| !(h.is_finite() && **h >= 0.0)) {
        no.refuse(format!(
            "kalman: each of forecast_spans must be a finite span of the clock of 0 or more, but one \
             is {h}. A horizon is the clock past the row read: 0 is the row's own prediction. \
             Give a span of 0 or more."
        ));
    }
    for (i, h) in hs.iter().enumerate() {
        if hs[..i].contains(h) {
            no.refuse(format!(
                "kalman: forecast_spans holds {h} twice. Each horizon's fields are named by it, so it \
                 may be asked for once. Leave out the second."
            ));
            break;
        }
    }
}

impl Kalman {
    /// A prediction's variance for target `j` from `quad = zᵀ P z`, in the
    /// noise's units or not: `quad + R / w̄` with `obs_var`, `σ²_j (quad + 1 /
    /// w̄)` in units of the noise (`w̄` the stream's weight scale under
    /// `calibrated_noise`, else 1), `σ²_j (quad/σ̄² + 1)` under `share_p` with the
    /// noise in the gain, `quad + σ²_j` otherwise; NaN before there is a
    /// noise.
    pub(super) fn variance_of(&self, j: usize, quad: f64) -> f64 {
        // The noise of a row at the mean row weight, `R / w̄`: 1 but under
        // `calibrated_noise` with a weight column (the module doc).
        let w = self.readout_weight(if self.cfg.share_p { 0 } else { j }, None);
        match self.cfg.obs_var {
            Some(r) => quad + r / w,
            // `P` in units of the noise: the target's own noise scales it,
            // shared or not (the module doc).
            None if self.cfg.noise_units => {
                let own = self.sig2[j];
                if own > 0.0 {
                    own * (quad + 1.0 / w)
                } else {
                    f64::NAN
                }
            }
            None if self.cfg.share_p => {
                let mean = shared_noise(&mut Vec::new(), &self.sig2);
                let own = self.sig2[j];
                if own > 0.0 && mean > 0.0 {
                    own * (quad / mean + 1.0)
                } else {
                    f64::NAN
                }
            }
            None => {
                let own = self.sig2[j];
                if own > 0.0 { quad + own } else { f64::NAN }
            }
        }
    }

    /// The forecasts `step` writes after the predictions `pred` (one a
    /// target): from the state as the prediction reads it, after the row's
    /// transition and ageing, before its update. Empty with no horizons.
    pub(super) fn ahead_of_the_step(&self, pred: &[f64]) -> Vec<f64> {
        let per = 3 * self.cfg.horizons.len();
        if per == 0 {
            return Vec::new();
        }
        let (m, k) = (self.cfg.n_targets, self.cfg.k_total());
        let mut ahead = vec![f64::NAN; m * per];
        let live: Vec<bool> = (0..k).map(|i| self.is_live(i)).collect();
        let (mut a, mut c) = (vec![1.0; k], vec![0.0; k]);
        self.map_into(&live, &mut a, &mut c);
        for j in 0..m {
            if !pred[j].is_finite() {
                continue;
            }
            let pi = if self.cfg.share_p { 0 } else { j };
            let p = self.cov(pi);
            let off = usize::from(self.cfg.fit_intercept);
            let offset = self.prior_offset_now(j, &self.zbuf[off..]);
            self.forecasts_into(
                j,
                &self.zs,
                (&self.beta[j], &p, offset),
                (&live, &a, &c),
                &mut ahead[j * per..(j + 1) * per],
            );
        }
        ahead
    }

    /// The forecasts `predict` reads after its predictions `pred`, the
    /// state carried through the row's transition and ageing (`after`, `phi`,
    /// `g`) as `step` carries it: the numbers `step` writes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ahead_of_the_read(
        &self,
        pred: &[f64],
        x: &[f64],
        zs: &[f64],
        reverts: bool,
        phi: &[f64],
        g: Option<&[f64]>,
        after: Option<&[Vec<f64>]>,
    ) -> Vec<f64> {
        let per = 3 * self.cfg.horizons.len();
        let (m, k) = (self.cfg.n_targets, self.cfg.k_total());
        let live: Vec<bool> = (0..k).map(|i| self.is_live(i)).collect();
        let (mut a, mut c) = (vec![1.0; k], vec![0.0; k]);
        self.map_into(&live, &mut a, &mut c);
        let mut ahead = vec![f64::NAN; m * per];
        for j in 0..m {
            if !pred[j].is_finite() {
                continue;
            }
            let pi = if self.cfg.share_p { 0 } else { j };
            let b = if reverts {
                let mut b = self.beta[j].clone();
                transit(&mut b, phi, g);
                b
            } else {
                self.beta[j].clone()
            };
            let (p, offset) = if let Some(after) = after {
                let src = &after[pi];
                if self.factor() {
                    let offset = self.prior_offset::<true>(j, src, x);
                    (forms::factor_product(src, k), offset)
                } else {
                    let offset = self.prior_offset::<false>(j, src, x);
                    (src.clone(), offset)
                }
            } else {
                let offset = self.prior_offset_now(j, x);
                (self.cov(pi).into_owned(), offset)
            };
            self.forecasts_into(
                j,
                zs,
                (&b, &p, offset),
                (&live, &a, &c),
                &mut ahead[j * per..(j + 1) * per],
            );
        }
        ahead
    }

    /// Target `j`'s forecasts at the horizons into `out`, three slots a
    /// horizon (the module doc): `zs` the row in the anchor's coordinates,
    /// `state` the row's `b` and `P` (dense) after its transition and ageing
    /// and the prior slopes not yet in the coordinates, an offset that neither
    /// reverts nor drifts ([`Self::prior_offset`]), and `map` the live slots
    /// and the map `(a, c)` from the anchor.
    fn forecasts_into(
        &self,
        j: usize,
        zs: &[f64],
        state: (&[f64], &[f64], f64),
        map: (&[bool], &[f64], &[f64]),
        out: &mut [f64],
    ) {
        let (b, p, offset) = state;
        let (live, a, c) = map;
        let k = self.cfg.k_total();
        let pi = if self.cfg.share_p { 0 } else { j };
        let held = self.cfg.coef_prior.is_some() && self.cfg.standardize;
        let dot = |b: &[f64]| zs.iter().zip(b).map(|(z, b)| z * b).sum::<f64>();
        // The offset's mean over a span, and its integral, `Δ` times it.
        let with = |v: f64, times: f64| if held { v + times * offset } else { v };
        let now = dot(b);
        let reverts = self.cfg.reverts();
        let noise = self.readiness_noise(pi);
        let not_sized = forms::unsized_of::<false>(p, k);
        let off = usize::from(self.cfg.fit_intercept);
        let open = self.units() && self.cfg.fit_intercept && !forms::sized_in::<false>(p, k, 0);
        let sized_slots: Vec<bool> = (0..k).map(|i| forms::sized_in::<false>(p, k, i)).collect();
        let mut q = vec![0.0; k];
        if self.cfg.q.is_some() && !noise.is_nan() {
            self.q_scaled_into(noise, pi, &mut q);
        }
        let cap = self.prior_cap(pi, noise);
        let (mut phi, mut bar, mut g) = (vec![1.0; k], vec![0.0; k], vec![0.0; k]);
        let (mut v, mut diag, mut scale) = (vec![0.0; k], vec![0.0; k], vec![1.0; k]);
        for (h, &dt) in self.cfg.horizons.iter().enumerate() {
            let at = 3 * h;
            let mut pt = p.to_vec();
            if reverts {
                for i in 0..k {
                    phi[i] = self.cfg.phi(i, dt);
                    let r = self.cfg.revert_of(i);
                    bar[i] = if r.is_infinite() {
                        dt
                    } else {
                        let rate = std::f64::consts::LN_2 / r;
                        -(-rate * dt).exp_m1() / rate
                    };
                }
                let coupled = self.coupling(&phi, c, live, &mut g);
                let mut bt = b.to_vec();
                transit(&mut bt, &phi, coupled.then_some(&g[..]));
                out[at] = a_number_or_none(with(dot(&bt), 1.0));
                let coupled = self.coupling(&bar, c, live, &mut g);
                let mut bi = b.to_vec();
                transit(&mut bi, &bar, coupled.then_some(&g[..]));
                out[at + 1] = a_number_or_none(with(dot(&bi), dt));
            } else {
                phi.fill(1.0);
                let now = with(now, 1.0);
                out[at] = a_number_or_none(now);
                out[at + 1] = a_number_or_none(dt * now);
            }
            if dt != 0.0 && !not_sized {
                if self.cfg.q.is_some() {
                    if reverts {
                        let coupled = self.coupling(&phi, c, live, &mut g);
                        forms::transit_cov::<false>(
                            &mut pt,
                            &phi,
                            coupled.then_some(&g[..]),
                            &mut v,
                        );
                    }
                    if !noise.is_nan() {
                        for i in 0..k {
                            let qd = q[i] * self.cfg.ou_factor(i, dt);
                            if qd == 0.0 || !sized_slots[i] || (open && i < off) {
                                continue;
                            }
                            if !self.cfg.standardize || i < off {
                                pt[i * k + i] += qd;
                                continue;
                            }
                            if off == 1 && !open {
                                let w = c[i] / a[i];
                                pt[0] += w * w * qd;
                                let o = -w * qd / a[i];
                                pt[i] += o;
                                pt[i * k] += o;
                            }
                            pt[i * k + i] += qd / (a[i] * a[i]);
                        }
                    }
                } else {
                    self.apply_discount_in::<false>(
                        &mut pt, dt, cap, a, c, &phi, &mut diag, &mut scale, &mut g, &mut v,
                    );
                }
            }
            let mut quad = 0.0;
            for i in 0..k {
                let row = i * k;
                let mut acc = 0.0;
                for jj in 0..k {
                    acc += pt[row + jj] * zs[jj];
                }
                quad += zs[i] * acc;
            }
            out[at + 2] = self.variance_of(j, crate::solve::clamp_rounding(quad));
        }
    }
}

#[cfg(test)]
mod mutant_tests;
