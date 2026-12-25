//! `monitor`'s critical value read from its statistic's own law at the
//! span's rows `T` and bandwidth `γ` (PLAN 584 M15-2, M15-7).
//!
//! The statistic, `max_j |Σ_{t≤j} ξ_t| / (√T·D̂)`, divides by `D̂`, the
//! Bartlett long-run deviation of `ξ` estimated from the same rows under
//! the null. Its law tends to Kolmogorov's `sup|B|` only as `T` grows with
//! `γ/T → 0`; at the rows a span holds it is bounded (`√T/2` at `γ = 1`)
//! and its tail is far thinner, and at a bandwidth that is a large share of
//! the span the estimate is biased toward 0 (Kiefer and Vogelsang's
//! fixed-`b` limit, whose critical value moves with `γ/T`). The table holds
//! the quantiles of the statistic itself, simulated at each `(T, γ)` of a
//! grid ([`data`]); a span between two rows of it reads both and is
//! interpolated linearly in `1/√T`, a level between two of its levels
//! linearly in `√(−ln α)` (the scale on which the limit's tail, `2e^(−2x²)`,
//! is linear), and a bandwidth between two of a row's by its own `γ` where
//! it is at most 8 (the automatic bandwidths, `⌊ln T⌋`, whose law moves with
//! the count of lags) and by `γ/T` above (a configured share of the span,
//! whose law moves with the share). A span past the table's longest is
//! extrapolated from its two longest in `1/√T`, toward the limit.
//!
//! **Math library.** Level-scale interpolation calls `libm::log` and
//! `libm::sqrt` because the interpolated critical value decides a discrete
//! correlation-change alarm.

#[rustfmt::skip]
mod data;

use data::{ALPHAS, ROWS, Row};

/// The bandwidth up to which a row is read at the same `γ`, not the same
/// share of the span: every row holds each of `1..=8` its span allows.
const BY_LAGS: usize = 8;

/// `√(−ln α)`, the scale the levels are interpolated on.
fn level_scale(alpha: f64) -> f64 {
    libm::sqrt(-libm::log(alpha))
}

/// Linear interpolation (or extrapolation past either end) of `ys` over
/// the increasing `xs` at `x`.
fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if n == 1 {
        return ys[0];
    }
    let i = xs.partition_point(|&v| v <= x).clamp(1, n - 1);
    let (x0, x1, y0, y1) = (xs[i - 1], xs[i], ys[i - 1], ys[i]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

/// A row's quantile at level `alpha`, bandwidth `g` (in the row's own lags,
/// clamped to the row's range).
fn row_at(row: &Row, g: f64, alpha: f64) -> f64 {
    let u: Vec<f64> = ALPHAS.iter().map(|&a| level_scale(a)).collect();
    let at = level_scale(alpha);
    let per_g: Vec<f64> = row.crit.iter().map(|c| interp(&u, c, at)).collect();
    let gs: Vec<f64> = row.gammas.iter().map(|&v| f64::from(v)).collect();
    let g = g.clamp(gs[0], gs[gs.len() - 1]);
    interp(&gs, &per_g, g)
}

/// The `1 − alpha` quantile of `monitor`'s statistic over a span of `t`
/// rows at bandwidth `gamma` (at most `t`, which the caller holds: past it
/// there is no verdict). Below the table's shortest span, the limit's
/// value less its grid shift, as before the table: two rows, whose
/// statistic is `1/√2` whatever the data, cannot reach it.
pub(super) fn monitor_crit(t: usize, gamma: usize, alpha: f64) -> f64 {
    let first = ROWS[0].t as usize;
    if t < first || !(alpha > 0.0 && alpha < 1.0) {
        return super::kolmogorov_quantile(alpha) - super::GRID_SHIFT / (t as f64).sqrt();
    }
    let gamma = gamma.clamp(1, t);
    let read = |row: &Row| {
        let g = if gamma <= BY_LAGS {
            gamma as f64
        } else {
            gamma as f64 * f64::from(row.t) / t as f64
        };
        row_at(row, g, alpha)
    };
    let x = 1.0 / (t as f64).sqrt();
    let i = ROWS.partition_point(|r| (r.t as usize) <= t);
    if i > 0 && ROWS[i - 1].t as usize == t {
        return read(&ROWS[i - 1]);
    }
    // The two rows around `t`, or the two longest past the table's end.
    let (lo, hi) = if i >= ROWS.len() {
        (&ROWS[ROWS.len() - 2], &ROWS[ROWS.len() - 1])
    } else {
        (&ROWS[i - 1], &ROWS[i])
    };
    let (xl, xh) = (1.0 / f64::from(lo.t).sqrt(), 1.0 / f64::from(hi.t).sqrt());
    let (yl, yh) = (read(lo), read(hi));
    yl + (yh - yl) * (x - xl) / (xh - xl)
}

#[cfg(test)]
#[path = "crit_table_tests.rs"]
mod tests;
