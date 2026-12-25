//! `Influence`: each row's move of a least-squares fit, in the fit's own
//! metric -- an online DFFITS (Belsley, Kuh and Welsch 1980) -- from its
//! out-of-sample residual (docs/PLAN.md task 221 (f)).
//!
//! A row of leverage `h = x'A⁻¹x` against the fit before it (`A` the Gram
//! the fit came from; `error_inflation = sqrt(1 + h)`) and out-of-sample
//! residual `e` moves the coefficients by `Δβ = A⁻¹ x e / (1 + h)`, and in
//! the fit's metric `Δβ' A Δβ = e² h / (1 + h)²`. Over the spread of the
//! recursive residuals before it,
//!
//! ```text
//! v = e / sqrt(1 + h)          s² = Σ ω v² / Σ ω     (the rows before)
//! influence = (v / s) · sqrt(h)
//! ```
//!
//! so `influence² = Δβ' A Δβ · (1 + h) / s²`. Run once with no ridge, for
//! the newest row of the rows so far, it is DFFITS exactly: that row's
//! in-sample leverage is `h / (1 + h)`, its externally studentized residual
//! `v / s` -- `s²` the fit without it, `RSS / (n − k)`, which the recursive
//! residuals' mean square is -- and DFFITS `t · sqrt(h_ii / (1 − h_ii))`.
//! `statsmodels`' `OLSInfluence.dffits` at the last row of each prefix is
//! the oracle. It is not the in-sample DFFITS of an earlier row, which reads
//! the fit of every row but that one, rows after it included; nor, beside
//! a fit that forgets, a deletion statistic at all: there it is the row's
//! move of the fit it enters.

use serde::{Deserialize, Serialize};

/// One slot's influence scale. See the module docs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Influence {
    /// `Σ ω` and `Σ ω v²` over the scored rows.
    w: f64,
    q: f64,
}

impl Influence {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_shape(&self) -> bool {
        self.w.is_finite() && self.q.is_finite() && self.w >= 0.0 && self.q >= 0.0
    }

    /// The row's influence: its out-of-sample residual `e` and error
    /// inflation `infl`, against the spread before it. `None` before a
    /// spread, and where either is missing or the inflation is not finite
    /// or below 1.
    pub fn of(&self, e: f64, infl: f64) -> Option<f64> {
        if !(e.is_finite() && infl.is_finite() && infl >= 1.0) || self.w <= 0.0 || self.q <= 0.0 {
            return None;
        }
        let sq = infl * infl;
        let s = (self.q / self.w).sqrt();
        if sq.is_finite() {
            let h = (sq - 1.0).max(0.0);
            let v = e / infl;
            Some(v / s * h.sqrt())
        } else {
            // `v·sqrt(h) = e·sqrt(1 − 1/infl²)`, where `infl²` overflows
            // (past `1.34e154`) and read the influence infinite.
            let r = 1.0 / infl;
            Some(e * (1.0 - r * r).sqrt() / s)
        }
    }

    /// Fold the row's recursive residual into the spread, after the step's
    /// decay `lam`, at weight `w`; one that is not finite, or a weight of 0,
    /// only ages (CLAUDE.md hard rule 9).
    pub fn update(&mut self, e: f64, infl: f64, lam: f64, w: f64) {
        self.w *= lam;
        self.q *= lam;
        if e.is_finite() && infl.is_finite() && infl >= 1.0 && w > 0.0 {
            let v = e / infl;
            // A row whose weighted square the spread cannot hold (a
            // prediction far past its target: no bound holds a prediction)
            // only ages, so a saved state still loads.
            let q = self.q + w * v * v;
            if q.is_finite() {
                self.w += w;
                self.q = q;
            }
        }
    }

    /// Fold the weighted recursive residual `v² = w e² / (1 + w h_unit)` into
    /// the spread used by Cook's distance and DFBETAS, where `h_unit = x' Gd⁻¹ x`
    /// is the unscaled leverage against the decayed Gram `Gd = lam * G`.
    pub fn update_weighted(&mut self, e: f64, h_unit: f64, lam: f64, w: f64) {
        self.w *= lam;
        self.q *= lam;
        if e.is_finite() && h_unit.is_finite() && h_unit >= 0.0 && w > 0.0 {
            let h = w * h_unit;
            let v2 = w * e * e / (1.0 + h);
            let q = self.q + v2;
            if q.is_finite() {
                self.w += w;
                self.q = q;
            }
        }
    }

    /// Cook's distance of this row against the fit before it:
    /// `D = (w e² h / (1 + h)) / (k_total * s²)` where `h = w * h_unit` and
    /// `s² = (lam * Q_c + v²) / (lam * W_c + w)` is the full weighted mean
    /// square including this row. `None` before any prior spread or on missing
    /// / zero-weight inputs.
    pub fn cooks_distance(
        &self,
        e: f64,
        h_unit: f64,
        w: f64,
        lam: f64,
        k_total: usize,
    ) -> Option<f64> {
        if !(e.is_finite() && h_unit.is_finite() && h_unit >= 0.0 && w > 0.0 && lam > 0.0)
            || k_total == 0
            || self.w <= 0.0
            || self.q <= 0.0
        {
            return None;
        }
        let h = w * h_unit;
        let v2 = w * e * e / (1.0 + h);
        let w_full = lam * self.w + w;
        let q_full = lam * self.q + v2;
        if !(w_full > 0.0 && q_full > 0.0 && q_full.is_finite()) {
            return None;
        }
        let s2_full = q_full / w_full;
        Some((v2 * h) / (k_total as f64 * s2_full))
    }

    /// Per-coefficient DFBETAS in original caller units into `out` (length
    /// `k_total`), returning `true` if at least one entry is finite:
    /// `DFBETAS_j = (g_inv_x[j] * w * e / (1 + h)) / (s_(i) * sqrt(diag_g_inv[j] - w * g_inv_x[j]² / (1 + h)))`
    /// where `s_(i)² = Q_c / W_c` is the external spread before this row.
    pub fn dfbetas_into(
        &self,
        e: f64,
        h_unit: f64,
        w: f64,
        g_inv_x: &[f64],
        diag_g_inv: &[f64],
        out: &mut [f64],
    ) -> bool {
        out.fill(f64::NAN);
        if !(e.is_finite() && h_unit.is_finite() && h_unit >= 0.0 && w > 0.0)
            || self.w <= 0.0
            || self.q <= 0.0
            || g_inv_x.len() != out.len()
            || diag_g_inv.len() != out.len()
        {
            return false;
        }
        let h = w * h_unit;
        let s_ext = (self.q / self.w).sqrt();
        if !(s_ext > 0.0 && s_ext.is_finite()) {
            return false;
        }
        let scale = w * e / (1.0 + h);
        let mut any = false;
        for j in 0..out.len() {
            let uj = g_inv_x[j];
            let dj = diag_g_inv[j];
            if !(uj.is_finite() && dj.is_finite()) {
                continue;
            }
            let post_var = dj - w * uj * uj / (1.0 + h);
            if post_var > 0.0 && post_var.is_finite() {
                let val = (uj * scale) / (s_ext * post_var.sqrt());
                if val.is_finite() {
                    out[j] = val;
                    any = true;
                }
            }
        }
        any
    }
}

#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A residual whose weighted square overflows -- a prediction, which no
    /// bound holds, far past its target -- leaves the spread finite, so a
    /// saved state loads, and an inflation past `1.34e154`, whose square
    /// overflows, reads its influence (review 2026-11-23, DIAG-12).
    #[test]
    fn overflowing_squares_leave_the_spread_finite_and_the_influence_read() {
        let mut i = Influence::new();
        i.update(1.0, 1.0, 1.0, 1.0);
        i.update(-1.0, 1.0, 1.0, 1.0);
        i.update(1e160, 1.0, 1.0, 1.0);
        i.update(3e100, 1.0, 1.0, 1e100);
        assert!(i.has_shape(), "{i:?}");
        let mut j = Influence::new();
        j.update(1.0, 1.0, 1.0, 1.0);
        j.update(-1.0, 1.0, 1.0, 1.0);
        // s = 1, v = e / infl, sqrt(h) = sqrt(infl² − 1): e = 3 at any
        // inflation large enough reads e·sqrt(1 − 1/infl²) ≈ 3.
        for infl in [1e100, 1e154, 1e160, 1e300] {
            let got = j.of(3.0, infl).unwrap();
            assert!((got - 3.0).abs() < 1e-12, "{infl}: {got}");
        }
    }

    /// The definition, by hand, and the zero-weight and missing rows.
    #[test]
    fn influence_is_its_definition() {
        let mut i = Influence::new();
        assert!(i.of(1.0, 1.2).is_none(), "no spread yet");
        i.update(1.0, 1.0, 0.9, 0.0);
        i.update(f64::NAN, 1.1, 0.9, 1.0);
        assert_eq!(i, Influence::new());
        i.update(2.0, 2.0f64.sqrt(), 1.0, 1.0); // v = sqrt(2)
        i.update(0.0, 1.0, 1.0, 1.0); // v = 0
        // s² = (2 + 0) / 2 = 1; a row of h = 3, e = 4: v = 2, influence 2·sqrt(3).
        let got = i.of(4.0, 2.0).unwrap();
        assert!((got - 2.0 * 3f64.sqrt()).abs() < 1e-12, "{got}");
        assert!(i.has_shape());
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    /// Row by row against the definition, from every folded row at its
    /// present weight -- `(v / s) · sqrt(h)`, `h = infl² − 1`, `s² = Σ ω v²
    /// / Σ ω` over the rows before -- under a decay, uneven weights with
    /// zeros among them, and inflations away from 2, where `infl²` and
    /// `2 infl` agree.
    #[test]
    fn influence_is_its_definition_row_by_row() {
        let mut inf = Influence::new();
        let mut s = 13u64;
        // (v, weight now) of the folded rows.
        let mut rows: Vec<(f64, f64)> = Vec::new();
        let lam = 0.95;
        for i in 0..200 {
            let e = 3.0 * lcg(&mut s);
            let infl = 1.0 + 1.5 * (lcg(&mut s) + 0.5);
            let (sw, sq) = rows
                .iter()
                .fold((0.0, 0.0), |a, r| (a.0 + r.1, a.1 + r.1 * r.0 * r.0));
            let got = inf.of(e, infl);
            if sw > 0.0 {
                let h = infl * infl - 1.0;
                let want = e / infl / (sq / sw).sqrt() * h.sqrt();
                let got = got.unwrap();
                assert!((got - want).abs() < 1e-12 * want.abs().max(1.0), "row {i}");
            } else {
                assert!(got.is_none(), "row {i}");
            }
            let w = if i % 7 == 2 { 0.0 } else { 1.0 + lcg(&mut s) };
            inf.update(e, infl, lam, w);
            rows.iter_mut().for_each(|r| r.1 *= lam);
            if w > 0.0 {
                rows.push((e / infl, w));
            }
        }
    }

    /// No influence for a residual or an inflation it cannot read -- not a
    /// number, or an inflation below 1, which no `sqrt(1 + h)` is -- nor
    /// against a spread of 0, where every residual before was 0.
    #[test]
    fn no_influence_without_a_residual_or_a_spread() {
        let mut i = Influence::new();
        for _ in 0..5 {
            i.update(0.0, 1.5, 0.9, 1.0);
        }
        assert!(i.of(1.0, 1.5).is_none(), "a spread of 0");
        i.update(1.0, 1.0, 0.9, 1.0);
        assert!(i.of(1.0, 1.5).is_some());
        assert!(i.of(f64::NAN, 1.5).is_none());
        assert!(i.of(1.0, f64::INFINITY).is_none());
        assert!(i.of(1.0, 0.5).is_none(), "an inflation below 1");
    }

    /// A restored scale is refused unless both sums are finite and not
    /// negative.
    #[test]
    fn a_restored_scale_must_be_finite_and_not_negative() {
        let shaped = |w: f64, q: f64| Influence { w, q }.has_shape();
        assert!(shaped(1.0, 2.0) && shaped(0.0, 0.0));
        assert!(!shaped(1.0, f64::NAN));
        assert!(!shaped(f64::INFINITY, 1.0));
        assert!(!shaped(-1.0, 1.0));
        assert!(!shaped(1.0, -1.0));
    }

    /// Review 584 (M10-12): **the weighted, decayed Cook's distance and
    /// DFBETAS are their definitions.** A weighted least-squares stream at
    /// unequal weights of mean 1.6 under a decay of 0.97, its Gram and fit
    /// kept longhand: each row's `RSS' = λ RSS + w e²/(1 + h)` is the spread
    /// the accumulator holds; Cook's distance is `Δβ' G' Δβ / (k s²)`, `Δβ`
    /// the row's move of the fit by the oracle's two solves (before and
    /// after the row) and `s²` the spread with the row; each DFBETAS is
    /// `Δβ_j / (s₍ᵢ₎ √[G'⁻¹]_jj)`, the downdated inverse's diagonal by the
    /// oracle's inverse. A factor of the row's weight or of `1 + h` in
    /// either would miss by its size; the Python test held signs alone.
    #[test]
    fn cooks_distance_and_dfbetas_are_their_definitions_under_weights_and_decay() {
        let k = 3;
        let lam = 0.97;
        let mut s = 11u64;
        let mut u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let mut g = vec![0.0; k * k];
        let mut b = vec![0.0; k];
        let mut xy = vec![0.0; k];
        let mut acc = Influence::default();
        let (mut rss_w, mut rss_q) = (0.0, 0.0);
        let mut checked = 0;
        for i in 0..200 {
            let x = [1.0, u() * 2.0 - 1.0, u() * 3.0];
            let y = 0.5 + x[1] - 0.3 * x[2] + (u() - 0.5);
            let w = 0.6 + 2.0 * u();
            let gd: Vec<f64> = g.iter().map(|v| lam * v).collect();
            let solvable = i >= 6;
            if solvable {
                let e = y - (0..k).map(|j| x[j] * b[j]).sum::<f64>();
                let gdx = crate::oracle::solve(&gd, &x);
                let h_unit: f64 = (0..k).map(|j| x[j] * gdx[j]).sum();
                // The fit with the row, by the oracle on the full sums.
                let mut g_new = gd.clone();
                for a in 0..k {
                    for c in 0..k {
                        g_new[a * k + c] += w * x[a] * x[c];
                    }
                }
                let xy_new: Vec<f64> = (0..k).map(|a| lam * xy[a] + w * x[a] * y).collect();
                let b_new = crate::oracle::solve(&g_new, &xy_new);
                let db: Vec<f64> = (0..k).map(|a| b_new[a] - b[a]).collect();
                let quad: f64 = (0..k)
                    .map(|a| db[a] * (0..k).map(|c| g_new[a * k + c] * db[c]).sum::<f64>())
                    .sum();
                let h = w * h_unit;
                let v2 = w * e * e / (1.0 + h);
                let s2_full = (lam * rss_q + v2) / (lam * rss_w + w);
                let got = acc.cooks_distance(e, h_unit, w, lam, k);
                if rss_w > 0.0 {
                    let want = quad / (k as f64 * s2_full);
                    let d = got.unwrap();
                    assert!(
                        (d - want).abs() <= 1e-9 * want.max(1e-12),
                        "row {i}: {d} vs {want}"
                    );
                    let mut dfb = vec![0.0; k];
                    let diag: Vec<f64> = (0..k)
                        .map(|a| {
                            let mut unit = vec![0.0; k];
                            unit[a] = 1.0;
                            crate::oracle::solve(&gd, &unit)[a]
                        })
                        .collect();
                    assert!(acc.dfbetas_into(e, h_unit, w, &gdx, &diag, &mut dfb));
                    let s_ext = (rss_q / rss_w).sqrt();
                    for a in 0..k {
                        let mut unit = vec![0.0; k];
                        unit[a] = 1.0;
                        let post = crate::oracle::solve(&g_new, &unit)[a];
                        let want = db[a] / (s_ext * post.sqrt());
                        assert!(
                            (dfb[a] - want).abs() <= 1e-8 * want.abs().max(1e-12),
                            "row {i} coef {a}: {} vs {want}",
                            dfb[a]
                        );
                    }
                    checked += 1;
                }
                acc.update_weighted(e, h_unit, lam, w);
                rss_w = lam * rss_w + w;
                rss_q = lam * rss_q + v2;
                assert!(
                    (acc.q - rss_q).abs() <= 1e-12 * rss_q,
                    "row {i}: the spread"
                );
                b = b_new;
                xy = xy_new;
                g = g_new;
            } else {
                for a in 0..k {
                    xy[a] = lam * xy[a] + w * x[a] * y;
                    for c in 0..k {
                        g[a * k + c] = lam * g[a * k + c] + w * x[a] * x[c];
                    }
                }
                if i == 5 {
                    b = crate::oracle::solve(&g, &xy);
                }
            }
        }
        assert!(checked > 150, "{checked}");
    }
}
