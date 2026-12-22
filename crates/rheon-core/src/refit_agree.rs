//! The adaptive refit's second condition for an M-estimate (`huber`,
//! `quantile`, `sgd(loss = "huber")`): the rows of a try agree with
//! themselves, split where the last try stopped (docs/PLAN.md task 751).
//!
//! **Why.** The leverage rule ([`crate::refit_rule`]) asks whether a try's
//! rows are enough rows for its fit, at the fit's own variance per row,
//! `ρ`. It cannot see a share of outliers that sits in the first rows
//! alone: the fit those rows give is as well determined as any, and wrong
//! for the rows that follow. Measured in a model of the stream (`k = 3`,
//! 8,000 rows, no decay, outliers of 500 scales front-loaded, 150 seeds;
//! statsmodels' `RLM` on the stream as the oracle), committing on the
//! leverage rule alone left the final coefficients 0.72 from the oracle at
//! worst, and 2 streams past 0.1; with this gate, 0.021 at worst and none
//! past 0.05 (`huber`; `sgd(loss = "huber")` 0.29 to 0.033; `quantile`
//! 0.008 either way).
//!
//! **What.** At a try of `n` learned rows whose last try was at `m = n/2`,
//! the rows `[0, m)` and `[m, n)` are fit apart, each by the model's own
//! estimate from unit weights (IRLS for Huber's loss, the smoothed check
//! loss's Newton steps for a quantile), each with its own scale `s` and
//! variance per row `ρ`, at the rows' decayed weights `v`:
//!
//! ```text
//! H_A  = Σ_{i < m} v_i z_i z_i'              each half's information
//! κ_A  = Σ_{i < m} v_i² / Σ_{i < m} v_i       1 at unit weights, no decay
//! V    = κ_A ρ_A s_A² H_A⁻¹ + κ_B ρ_B s_B² H_B⁻¹      the difference's variance
//! T    = (β_A − β_B)' V⁻¹ (β_A − β_B)          χ² on k degrees of freedom
//! ```
//!
//! `z_i` with its intercept, `k` the coefficients. `κ` makes `V` the
//! weighted fit's own variance whatever the weights' unit, decay or spread
//! (the sandwich `H⁻¹ Σ v² z z' H⁻¹` with the weights independent of `z`).
//! For independent rows the halves are independent, so under one fit for
//! every row `T` is chi-square on `k`;
//! the try commits only where `T ≤ χ²_{k, 0.95}` ([`AGREE_LEVEL`]), so on
//! a stream of one fit and independent rows about one try in twenty that
//! the leverages settle waits for the next doubling. Rows that depend on
//! each other (an autoregressive feature or noise) make `V` too small, so
//! the gate refuses more often and the refit commits on more rows: at an
//! AR(1) coefficient of 0.9 in features and noise, 39 of 40 five-feature
//! streams waited for the room's last try. That is the safe direction,
//! paid in the tries' cost and the buffer held. On clean streams of 2,000 rows (`y = 1000 +
//! x'β + 0.5ε`, 40 seeds) the mean row a refit commits at moved from 211 to
//! 221 at one feature and stayed at 474 at five (`huber`), and moved from
//! 277 to 318 and from 710 to 715 (`quantile(0.5)`).
//! A half whose fit does not converge, or whose information does
//! not factor, does not agree. The first try has no last try to split at
//! and never commits by this rule; the room's last try commits whatever
//! the rows say, as does a decay that has left the last try's rows under
//! [`crate::refit_rule::DECAY_PLATEAU_KEPT`] of their weight, spread
//! over the rows since ([`crate::refit_rule::plateaued`]). Nothing is
//! kept for the gate: [`AGREEING_TRIES`] above 1 reads each earlier try
//! again from the rows the buffer held then.

use crate::huber_refit::{REFIT_PASSES, REFIT_TOL, Rows, fitted, scale_of, stops, wls};
use crate::robust::HuberScale;

/// The tries in a row, the current one last, whose halves must agree before
/// a try commits. One: the current try's alone.
pub(crate) const AGREEING_TRIES: usize = 1;

/// The level of the agreement test: a try's halves agree while `T` is at
/// most chi-square's upper `AGREE_LEVEL` point on `k` degrees of freedom.
pub(crate) const AGREE_LEVEL: f64 = 0.05;

/// One half's fit: its coefficients (intercept first), residual scale, and
/// variance per row of information in units of that scale.
pub(crate) struct HalfFit {
    pub(crate) b: Vec<f64>,
    pub(crate) s: f64,
    pub(crate) rho: f64,
}

/// Whether the try over `rows` (a doubling of the first try at `first`
/// learned rows) agrees with itself, and the [`AGREEING_TRIES`] − 1 tries
/// before it did: each split at its last try's count and its halves fit by
/// `fit`, which takes the rows and the weights of the half to fit, the
/// fit's and the scale's, 0 outside it.
pub(crate) fn halves_agree<F>(rows: &Rows<'_>, intercept: bool, first: u32, fit: F) -> bool
where
    F: Fn(&Rows<'_>, &[f64], &[f64]) -> Option<HalfFit>,
{
    let mut t = rows.len();
    for _ in 0..AGREEING_TRIES {
        if t <= first as usize {
            return false;
        }
        let m = t / 2;
        if !split_agrees(&rows.prefix(t), m, intercept, &fit) {
            return false;
        }
        t = m;
    }
    true
}

fn split_agrees<F>(rows: &Rows<'_>, m: usize, intercept: bool, fit: &F) -> bool
where
    F: Fn(&Rows<'_>, &[f64], &[f64]) -> Option<HalfFit>,
{
    let n = rows.len();
    let v = rows.decayed_weights();
    let vs = rows.scale_weights();
    // Each half is fit on its own rows, at the weights decayed over the
    // whole try. Every sum a half's fit takes skips a row of weight 0 or
    // adds an exact 0 for it (0 times its terms, finite where its residual
    // is), so this is the fit over all the try's rows with the other
    // half's weights set to 0, to the bit, at half the reads
    // (`the_halves_on_their_rows_are_the_masked_fits`).
    let (ra, rb) = (rows.range(0, m), rows.range(m, n));
    let Some(a) = fit(&ra, &v[..m], &vs[..m]) else {
        return false;
    };
    let Some(b) = fit(&rb, &v[m..], &vs[m..]) else {
        return false;
    };
    let k = a.b.len();
    if k == 0 || b.b.len() != k {
        return false;
    }
    // `T` is the same in any coordinates `z ↦ M z`: read it with the
    // features centred at the try's mean, where a level in a feature leaves
    // `H` as well conditioned as at 0.
    let c = centre(rows, &v, intercept);
    let (Some(ca), Some(cb)) = (
        covariance(&ra, &v[..m], intercept, &c, k, a.rho * a.s * a.s),
        covariance(&rb, &v[m..], intercept, &c, k, b.rho * b.s * b.s),
    ) else {
        return false;
    };
    let sum: Vec<f64> = ca.iter().zip(&cb).map(|(p, q)| p + q).collect();
    let mut d: Vec<f64> = a.b.iter().zip(&b.b).map(|(p, q)| p - q).collect();
    if intercept {
        d[0] += c.iter().zip(&d[1..]).map(|(m, s)| m * s).sum::<f64>();
    }
    let (mut l, mut x) = (Vec::new(), Vec::new());
    if !crate::expectile::chol_solve_floor::<true>(&sum, &d, k, &mut l, &mut x) {
        return false;
    }
    let t: f64 = d.iter().zip(&x).map(|(p, q)| p * q).sum();
    t.is_finite() && t <= crate::special::chi2_isf(AGREE_LEVEL, k as f64)
}

/// The features' mean at the weights `v` where the fit has an intercept
/// (0 for each without one, or without weight): the point the solves
/// centre at.
fn centre(rows: &Rows<'_>, v: &[f64], intercept: bool) -> Vec<f64> {
    let nf = rows.x(0).len();
    let mut c = vec![0.0; nf];
    let total: f64 = v.iter().sum();
    if !intercept || !(total > 0.0 && total.is_finite()) {
        return c;
    }
    for (i, &w) in v.iter().enumerate().filter(|(_, w)| **w > 0.0) {
        for (m, &x) in c.iter_mut().zip(rows.x(i)) {
            *m += w * x;
        }
    }
    c.iter_mut().for_each(|m| *m /= total);
    c
}

/// `z` = the row's features less `c` after an intercept's 1, the row's
/// features as they are without one.
fn centred(x: &[f64], intercept: bool, c: &[f64], z: &mut [f64]) {
    augmented(x, intercept, z);
    if intercept {
        for (zj, m) in z[1..].iter_mut().zip(c) {
            *zj -= m;
        }
    }
}

/// `scale · (Σv²/Σv) · H⁻¹`, packed lower, `H = Σ v_i z_i z_i'` over the
/// rows (an intercept's 1 first in `z_i`, the features less `c`); `None`
/// where `H` does not factor.
///
/// `Σv²/Σv` makes the variance the weights' unit's alone: `H` grows with
/// the weights' scale and the factor by the same, so multiplying every
/// weight by a constant moves no `T`, and under a decay or uneven weights
/// the rows count as Kish's size of them, not as their weight. It is the
/// sandwich `H⁻¹ (Σ v² z z') H⁻¹` with `Σ v² z z'` read as `(Σv²/Σv) H`,
/// exact where the weights do not vary with `z`, and exactly 1 at unit
/// weights without a decay, so those tries' `T` is the same bits (review
/// 2.2 A, B2: at weights x100, 34 of 40 clean streams never passed; at
/// x0.01 the gate never refused; under a half-life of 128 rows the null
/// rejection rate was 0.000 where 0.05 is meant, and 0.057 with the factor,
/// numpy, 4,000 draws).
fn covariance(
    rows: &Rows<'_>,
    v: &[f64],
    intercept: bool,
    c: &[f64],
    k: usize,
    scale: f64,
) -> Option<Vec<f64>> {
    if !(scale > 0.0 && scale.is_finite()) {
        return None;
    }
    let mut h = vec![0.0; k * (k + 1) / 2];
    let mut z = vec![0.0; k];
    let (mut sv, mut sv2) = (0.0, 0.0);
    for (i, &vi) in v.iter().enumerate() {
        if vi == 0.0 {
            continue;
        }
        sv += vi;
        sv2 += vi * vi;
        centred(rows.x(i), intercept, c, &mut z);
        for p in 0..k {
            let vz = vi * z[p];
            for q in 0..=p {
                h[at(p, q)] += vz * z[q];
            }
        }
    }
    let scale = scale * (sv2 / sv);
    if !(scale > 0.0 && scale.is_finite()) {
        return None;
    }
    let (mut l, mut col) = (Vec::new(), Vec::new());
    let mut out = vec![0.0; k * (k + 1) / 2];
    let mut e = vec![0.0; k];
    for c in 0..k {
        e.fill(0.0);
        e[c] = 1.0;
        if !crate::expectile::chol_solve_floor::<true>(&h, &e, k, &mut l, &mut col) {
            return None;
        }
        for (r, &x) in col.iter().enumerate().skip(c) {
            out[at(r, c)] = scale * x;
        }
    }
    Some(out)
}

/// `z` = the row's features after an intercept's 1.
pub(crate) fn augmented(x: &[f64], intercept: bool, z: &mut [f64]) {
    let off = usize::from(intercept);
    if intercept {
        z[0] = 1.0;
    }
    z[off..].copy_from_slice(x);
}

pub(crate) fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// IRLS over the rows of weight above 0 in `v` (the fit's) and `vs` (the
/// scale's), from `start` or from unit weights: each pass the residual
/// scale of `kind` and `weigh`'s weights of the residuals at it, then the
/// weighted solve, `huber_refit::irls`'s loop over a half's rows. The fit
/// and whether it converged within `passes`; `None` where no pass solves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn irls_in(
    rows: &Rows<'_>,
    v: &[f64],
    vs: &[f64],
    intercept: bool,
    kind: HuberScale,
    ridge: &[f64],
    penalty: &[f64],
    start: Option<Vec<f64>>,
    passes: usize,
    weigh: impl Fn(&[f64], Option<f64>, &mut [f64]),
) -> Option<(Vec<f64>, bool)> {
    let n = rows.len();
    let mut beta = match start {
        Some(b) => b,
        None => wls(rows, v, intercept, ridge, penalty)?,
    };
    let mut absr = vec![0.0; n];
    let mut u = vec![1.0; n];
    let mut wt = vec![0.0; n];
    for _ in 0..passes {
        for (i, a) in absr.iter_mut().enumerate() {
            *a = (rows.y(i) - fitted(&beta, rows.x(i), intercept)).abs();
        }
        let scale = scale_of(kind, &absr, vs);
        weigh(&absr, scale, &mut u);
        // A row outside the half takes no weight, whatever its residual's.
        for ((t, &vi), &ui) in wt.iter_mut().zip(v).zip(&u) {
            *t = if vi == 0.0 { 0.0 } else { vi * ui };
        }
        let next = wls(rows, &wt, intercept, ridge, penalty)?;
        let done = stops(
            rows,
            intercept,
            &beta,
            &next,
            REFIT_TOL * scale.unwrap_or(0.0),
            |i| v[i] > 0.0,
        );
        beta = next;
        if done {
            return Some((beta, true));
        }
    }
    Some((beta, false))
}

/// Each slope's ridge for a half's fit, `1e-6` of its feature's spread over
/// the half's rows (`sgd`'s refit's, [`crate::Sgd`]), `1e-6` for a feature
/// constant over them.
pub(crate) fn relative_ridge(rows: &Rows<'_>, v: &[f64], intercept: bool, nf: usize) -> Vec<f64> {
    const RIDGE: f64 = 1e-6;
    let total: f64 = v.iter().sum();
    let mut mean = vec![0.0; nf];
    if intercept && total > 0.0 {
        for (i, &w) in v.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            for (m, &x) in mean.iter_mut().zip(rows.x(i)) {
                *m += w * x;
            }
        }
        mean.iter_mut().for_each(|m| *m /= total);
    }
    let mut var = vec![0.0; nf];
    for (i, &w) in v.iter().enumerate().filter(|(_, w)| **w > 0.0) {
        for ((s, &m), &x) in var.iter_mut().zip(&mean).zip(rows.x(i)) {
            let d = x - m;
            *s += w * d * d;
        }
    }
    var.into_iter()
        .map(|s| {
            let s = s / total;
            if s > 0.0 && s.is_finite() {
                RIDGE * s
            } else {
                RIDGE
            }
        })
        .collect()
}

/// A half's Huber fit at cut `delta` (IRLS from unit weights, every pass's
/// weights Huber's), its scale and its `ρ`, Huber's at the fit
/// ([`crate::huber_refit::m_rho`]); `None` where it does not converge or
/// has no scale. `penalty` per slope, as `irls` takes it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn huber_half(
    rows: &Rows<'_>,
    v: &[f64],
    vs: &[f64],
    intercept: bool,
    delta: f64,
    kind: HuberScale,
    penalty: &[f64],
) -> Option<HalfFit> {
    let nf = rows.x(0).len();
    let ridge = relative_ridge(rows, v, intercept, nf);
    let (b, converged) = irls_in(
        rows,
        v,
        vs,
        intercept,
        kind,
        &ridge,
        penalty,
        None,
        REFIT_PASSES,
        |absr, s, u| crate::huber_refit::huber_weights(absr, s, delta, u),
    )?;
    if !converged {
        return None;
    }
    let r: Vec<f64> = (0..rows.len())
        .map(|i| rows.y(i) - fitted(&b, rows.x(i), intercept))
        .collect();
    let absr: Vec<f64> = r.iter().map(|x| x.abs()).collect();
    let s = scale_of(kind, &absr, vs)?;
    let cut = delta * s;
    let rho = crate::huber_refit::m_rho(&r, v, Some(s), |ri| {
        (ri.clamp(-cut, cut), f64::from(u8::from(ri.abs() < cut)))
    });
    (rho > 0.0 && rho.is_finite()).then_some(HalfFit { b, s, rho })
}

/// `A⁻¹ Σ v_i z_i t_i`, `A = Σ v_i z_i z_i'` over the rows `inside` takes
/// of weight above 0, solved with the features centred at their mean at
/// `v` and the intercept carried back; `None` where `A` does not factor.
fn normal_solve(
    rows: &Rows<'_>,
    v: &[f64],
    intercept: bool,
    k: usize,
    inside: impl Fn(usize) -> bool,
    t: impl Fn(usize) -> f64,
) -> Option<Vec<f64>> {
    let c = centre(rows, v, intercept);
    let mut a = vec![0.0; k * (k + 1) / 2];
    let mut g = vec![0.0; k];
    let mut z = vec![0.0; k];
    for (i, &vi) in v.iter().enumerate() {
        if vi == 0.0 {
            continue;
        }
        centred(rows.x(i), intercept, &c, &mut z);
        let ti = t(i);
        for p in 0..k {
            let vz = vi * z[p];
            g[p] += vz * ti;
            if inside(i) {
                for q in 0..=p {
                    a[at(p, q)] += vz * z[q];
                }
            }
        }
    }
    let (mut l, mut x) = (Vec::new(), Vec::new());
    if !crate::expectile::chol_solve_floor::<true>(&a, &g, k, &mut l, &mut x) {
        return None;
    }
    if intercept {
        x[0] -= c.iter().zip(&x[1..]).map(|(m, s)| m * s).sum::<f64>();
    }
    Some(x)
}

/// A half's quantile fit at `tau`: the smoothed check loss's minimum at the
/// band `h = s · max(eps, (k/n)^(2/5))` the model's refit draws (`s` the
/// residual scale of `kind`, `n` the half's rows counted one each,
/// decayed), from the least-squares fit at the rows' weights, by Newton
/// steps on `F_h(β) = Σ v_i ρ_h(y_i − z_i'β)` halved until `F_h` falls,
/// the band's rows its curvature, or every row's where the band holds
/// fewer than `k` (the majorizer's step), as the refit's passes take them
/// (`robust::quantile_refit`). The band follows the scale for half the
/// passes and is then held, so the last passes minimise one convex loss.
/// The fit where a full step moves no fitted value past the refit's
/// tolerance or no step lowers `F_h`; `None` where neither within
/// [`REFIT_PASSES`], or a system does not factor.
pub(crate) fn quantile_half(
    rows: &Rows<'_>,
    v: &[f64],
    vs: &[f64],
    intercept: bool,
    tau: f64,
    eps: f64,
    kind: HuberScale,
) -> Option<Vec<f64>> {
    let n = rows.len();
    let nf = rows.x(0).len();
    let k = nf + usize::from(intercept);
    let n_kish = crate::huber_refit::kish_of_weights(v);
    if !n_kish.is_finite() || n_kish < crate::robust::WARM_ROWS * k as f64 {
        return None;
    }
    let widen = crate::robust::quantile_width(eps, k, n_kish);
    let mut b = normal_solve(rows, v, intercept, k, |_| true, |i| rows.y(i))?;
    let loss = |b: &[f64], h: f64| -> f64 {
        (0..n)
            .filter(|&i| v[i] > 0.0)
            .map(|i| {
                let r = rows.y(i) - fitted(b, rows.x(i), intercept);
                let rho = if r.abs() < h {
                    r * r / (4.0 * h) + (tau - 0.5) * r + 0.25 * h
                } else if r < 0.0 {
                    (tau - 1.0) * r
                } else {
                    tau * r
                };
                v[i] * rho
            })
            .sum()
    };
    let mut r = vec![0.0; n];
    let mut h = 0.0;
    for pass in 0..REFIT_PASSES {
        for (i, ri) in r.iter_mut().enumerate() {
            *ri = rows.y(i) - fitted(&b, rows.x(i), intercept);
        }
        let s = crate::huber_refit::scale_of_quantile(kind, &r, vs)?;
        if pass < REFIT_PASSES / 2 || h == 0.0 {
            h = s * widen;
        }
        let band = (0..n).filter(|&i| v[i] > 0.0 && r[i].abs() < h).count();
        let step = normal_solve(
            rows,
            v,
            intercept,
            k,
            |i| band < k || r[i].abs() < h,
            |i| {
                let psi = if r[i].abs() < h {
                    r[i] / (2.0 * h) + (tau - 0.5)
                } else if r[i] < 0.0 {
                    tau - 1.0
                } else {
                    tau
                };
                2.0 * h * psi
            },
        )?;
        let full: Vec<f64> = b.iter().zip(&step).map(|(p, d)| p + d).collect();
        if stops(rows, intercept, &b, &full, REFIT_TOL * s, |i| v[i] > 0.0) {
            return Some(full);
        }
        let f0 = loss(&b, h);
        let mut t = 1.0;
        let next = loop {
            let cand: Vec<f64> = b.iter().zip(&step).map(|(p, d)| p + t * d).collect();
            // A step too short to move a coefficient's last bit: none is
            // left to take (one a level makes long, `b₀ + t·d₀` rounding
            // back to `b₀`, would otherwise be taken, and taken again).
            if cand == b {
                break None;
            }
            // Strictly lower: at a level the loss is flat to its rounding
            // near the minimum, and steps that only tie it would wander
            // there until the passes ran out.
            if loss(&cand, h) < f0 {
                break Some(cand);
            }
            t *= 0.5;
            if t < f64::EPSILON {
                break None;
            }
        };
        // No step along a descent direction lowers the loss: its minimum to
        // the loss's rounding.
        let Some(next) = next else {
            return Some(b);
        };
        b = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer of `y = 1 + 2x + e` rows with no decay, the outliers given
    /// added to the rows `[lo, hi)`.
    fn buffer(n: usize, lo: usize, hi: usize, level: f64) -> Vec<f64> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = Vec::new();
        for i in 0..n {
            let x = rnd() * 2.0 - 1.0;
            let e = (rnd() - 0.5) * 2.0;
            let wild = if (lo..hi).contains(&i) && x > 0.0 {
                level
            } else {
                0.0
            };
            out.extend([x, 1.0 + 2.0 * x + e + wild, 1.0, 1.0, 1.0]);
        }
        out
    }

    fn agree(buf: &[f64]) -> bool {
        let rows = Rows::new(buf, &[], 1);
        halves_agree(&rows, true, 16, |r, v, vs| {
            huber_half(r, v, vs, true, 1.345, HuberScale::Mad, &[0.0])
        })
    }

    /// On rows of one fit, independent, the split's test refuses at about
    /// its level whatever the weights: lognormal weights (`σ = 1`, a mean
    /// square `e` times the square of the mean) under a half-life of 100
    /// rows, and the same weights times 100. Without the factor `Σv²/Σv`
    /// the uneven weights made each half's variance too small by about
    /// that, so the halves of one fit were refused on most draws.
    #[test]
    fn halves_of_one_fit_are_refused_at_the_level_under_uneven_weights_and_decay() {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let lam = 0.5f64.powf(1.0 / 100.0);
        let draws = 400;
        for unit in [1.0, 100.0] {
            let mut refused = 0;
            for _ in 0..draws {
                let mut buf = Vec::new();
                for _ in 0..256 {
                    let x = rnd() * 2.0 - 1.0;
                    let g = (0..12).map(|_| rnd()).sum::<f64>() - 6.0;
                    let e = (0..12).map(|_| rnd()).sum::<f64>() - 6.0;
                    let w = unit * g.exp();
                    buf.extend([x, 1.0 + 2.0 * x + e, w, lam, lam]);
                }
                let rows = Rows::new(&buf, &[], 1);
                let fit = |r: &Rows<'_>, v: &[f64], vs: &[f64]| {
                    huber_half(r, v, vs, true, 1.345, HuberScale::Mad, &[0.0])
                };
                refused += usize::from(!split_agrees(&rows, 128, true, &fit));
            }
            let rate = refused as f64 / draws as f64;
            assert!(
                (0.01..=0.12).contains(&rate),
                "weights times {unit}: refused {rate}"
            );
        }
    }

    /// Two halves of one line agree; outliers in the first half alone, on
    /// a third of its rows, set the halves apart; the first try, with no
    /// last to split at, never agrees.
    #[test]
    fn halves_of_one_fit_agree_and_front_loaded_outliers_do_not() {
        assert!(agree(&buffer(256, 0, 0, 0.0)));
        assert!(!agree(&buffer(256, 0, 128, 30.0)));
        assert!(!agree(&buffer(16, 0, 0, 0.0)));
    }

    /// A quantile half's fit at a level in the target is the fit at 0
    /// moved by the level: a level whose last bit swallows the last steps
    /// ends the descent rather than taking a step that moves nothing, pass
    /// after pass, until the passes run out.
    #[test]
    fn a_quantile_halfs_fit_carries_a_level() {
        let fit = |buf: &[f64], lo: usize, hi: usize, tau: f64| {
            let rows = Rows::new(buf, &[], 1);
            let v: Vec<f64> = (0..rows.len())
                .map(|i| if (lo..hi).contains(&i) { 1.0 } else { 0.0 })
                .collect();
            quantile_half(&rows, &v, &v, true, tau, 1e-3, HuberScale::Mad)
        };
        for n in [64, 128, 256] {
            for tau in [0.25, 0.5, 0.75] {
                for (lo, hi) in [(0, n / 2), (n / 2, n)] {
                    let at_zero = buffer(n, 0, 0, 0.0);
                    let want = fit(&at_zero, lo, hi, tau).expect("the fit at 0");
                    for level in [1e3, -1e3, 1e8] {
                        let mut buf = at_zero.clone();
                        buf.chunks_mut(5).for_each(|r| r[1] += level);
                        let got = fit(&buf, lo, hi, tau)
                            .unwrap_or_else(|| panic!("n {n} tau {tau} [{lo}, {hi}) at {level}"));
                        // The stop reads a move against the fitted values'
                        // size, which the level sets: 1e-12 of it.
                        let tol = 1e-6 + 1e-12 * level.abs();
                        let off = [got[0] - level - want[0], got[1] - want[1]];
                        assert!(
                            off.iter().all(|d| d.abs() <= tol),
                            "{n} {tau} {level} {got:?} {want:?}"
                        );
                    }
                }
            }
        }
    }

    /// A half fit on its own rows ([`Rows::range`]) is the fit over every
    /// row of the try with the other half's weights set to 0, to the bit:
    /// Huber's IRLS (with a penalty, under the MAD and the RMS) and the
    /// quantile's Newton steps, at uneven weights under a decay, with
    /// outliers in one half, both halves of each split.
    #[test]
    fn the_halves_on_their_rows_are_the_masked_fits() {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for (n, lo, hi) in [(64, 0, 32), (256, 0, 128), (256, 128, 256), (512, 100, 300)] {
            let mut buf = buffer(n, lo, hi, 30.0);
            for r in buf.chunks_mut(5) {
                r[2] = 0.25 + rnd();
                r[3] = 0.995;
                r[4] = 0.99;
            }
            let rows = Rows::new(&buf, &[], 1);
            let (v, vs) = (rows.decayed_weights(), rows.scale_weights());
            let m = n / 2;
            for (a, b) in [(0, m), (m, n)] {
                let masked = |w: &[f64]| -> Vec<f64> {
                    (0..n)
                        .map(|i| if (a..b).contains(&i) { w[i] } else { 0.0 })
                        .collect()
                };
                let (mv, mvs) = (masked(&v), masked(&vs));
                let part = rows.range(a, b);
                let bits = |x: &[f64]| x.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
                for kind in [HuberScale::Mad, HuberScale::Rms] {
                    for pen in [0.0, 0.3] {
                        let all = huber_half(&rows, &mv, &mvs, true, 1.345, kind, &[pen]);
                        let own = huber_half(&part, &v[a..b], &vs[a..b], true, 1.345, kind, &[pen]);
                        match (all, own) {
                            (Some(p), Some(q)) => {
                                assert_eq!(bits(&p.b), bits(&q.b), "{n} [{a}, {b}) {kind:?} {pen}");
                                assert_eq!(p.s.to_bits(), q.s.to_bits());
                                assert_eq!(p.rho.to_bits(), q.rho.to_bits());
                            }
                            (p, q) => assert_eq!(p.is_some(), q.is_some()),
                        }
                    }
                    for tau in [0.25, 0.5, 0.9] {
                        let all = quantile_half(&rows, &mv, &mvs, true, tau, 1e-3, kind);
                        let own = quantile_half(&part, &v[a..b], &vs[a..b], true, tau, 1e-3, kind);
                        assert_eq!(all.map(|p| bits(&p)), own.map(|q| bits(&q)), "{n} {tau}");
                    }
                }
            }
        }
    }

    /// A half whose rows cannot determine a slope (its feature constant)
    /// does not agree.
    #[test]
    fn a_half_that_does_not_factor_does_not_agree() {
        let mut buf = buffer(64, 0, 0, 0.0);
        for i in 0..32 {
            buf[i * 5] = 0.5;
        }
        assert!(!agree(&buf));
    }
}
