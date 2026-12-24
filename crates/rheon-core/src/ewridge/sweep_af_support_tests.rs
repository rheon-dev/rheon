//! What the `sweep_af_*` test files share: a config, a seeded stream and the
//! weighted sums they hold the model to.

use super::*;

/// An intercept fit over `k` features and `m` targets that solves every
/// row, with no floor and no solve share.
pub(super) fn cfg(k: usize, m: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: k,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(8.0),
        ridge: vec![0.1],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

/// A uniform draw on `[-1, 1)`.
pub(super) fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

#[derive(Clone)]
pub(super) struct Row {
    pub x: Vec<f64>,
    pub y: Vec<Option<f64>>,
    pub w: f64,
}

/// `n` rows with a level on the first feature, uneven weights, and each
/// target after the first null on some rows.
pub(super) fn rows(n: usize, k: usize, m: usize, seed: u64) -> Vec<Row> {
    let mut s = seed;
    let beta: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..k)
                .map(|j| lcg(&mut s) + if j == 0 { 3.0 } else { 0.0 })
                .collect();
            let fit: f64 = x.iter().zip(&beta).map(|(a, b)| a * b).sum();
            let y = (0..m)
                .map(|t| {
                    let present = t == 0 || (i * (t + 2)) % 7 != 3;
                    present.then_some(fit * (1.0 + t as f64) + 0.4 * lcg(&mut s))
                })
                .collect();
            let w = 1.0 + 0.6 * lcg(&mut s);
            Row { x, y, w }
        })
        .collect()
}

/// Steps the model over the rows, one clock unit each.
pub(super) fn feed(m: &mut EwRidge, rows: &[Row]) -> Vec<Step> {
    rows.iter()
        .enumerate()
        .map(|(i, r)| m.step(&r.x, &r.y, f64::from(u8::from(i > 0)), r.w))
        .collect()
}

/// The decayed weight each row holds after the last: `w_i λ^(n-1-i)`.
pub(super) fn aged_weights(rows: &[Row], half_life: f64) -> Vec<f64> {
    let n = rows.len();
    rows.iter()
        .enumerate()
        .map(|(i, r)| r.w * 0.5f64.powf((n - 1 - i) as f64 / half_life))
        .collect()
}

pub(super) fn assert_close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs().max(1.0),
        "{what}: got {got:e}, want {want:e}"
    );
}
