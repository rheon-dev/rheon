//! The weights' own size: one row's weight of the stream (PLAN 788).
//!
//! A weight says how much a row counts against the others, so weights times
//! a constant are the same rows in other units. What a model states in rows
//! -- a learning rate's step on one row, a projection taken whole on one
//! row -- is read at a row of the stream's own size, so that no factor on
//! every weight moves the fit:
//!
//! ```text
//! u = Σ λ^a w² / Σ λ^a w        (a row's age a, its weight w)
//! ```
//!
//! the rows' mean weight, each counted by its weight as the fit holds it.
//! Kish's count gives each of its `n_kish = (Σλ^a w)²/Σλ^{2a} w²` rows the
//! weight `Σλ^a w / n_kish`; without decay that is `u`, and with it `u`
//! leaves the decay out, so a stream of weights all `c` reads `u = c`
//! whatever the half-life, and weights of 0 and 1 read 1 to the bit.
//!
//! It is kept as the mean itself, by the weighted mean's step,
//!
//! ```text
//! u ← u + (w / (λ W + w)) (w − u)        W the rows' weight before the row
//! ```
//!
//! never as a sum of squares: no `w²` is formed, so weights of `1e-200`
//! read their own size where their squares are 0, and at weights of 0 and
//! 1 every step is `1 + s · 0`, so `u` stays 1 exactly and a state keeps
//! none ([`unit`]). Every weight times a power of two scales each term by
//! that power exactly, and `u` with them, to the bit.

/// `u` after a row of `weight` over a history of decayed weight `held`
/// (`λ W`, the history's weight with the row's decay): `u` itself for a row
/// of weight 0 or one that is not finite (it learns nothing, rule 9), the
/// row's own weight where nothing is held (the first row, or a history
/// decayed to nothing), else the weighted mean's step.
#[inline]
pub(crate) fn after(u: f64, held: f64, weight: f64) -> f64 {
    // A row of the stream's own size leaves it where it is, whatever the
    // history (the mean's step is 0): every row of a stream of weights 0
    // and 1, for a compare.
    if weight == u {
        return u;
    }
    if !(weight > 0.0 && weight.is_finite()) {
        return u;
    }
    if held.is_nan() || held <= 0.0 {
        return weight;
    }
    let next = u + weight / (held + weight) * (weight - u);
    if next.is_finite() && next > 0.0 {
        next
    } else {
        u
    }
}

/// Each target's `u`, empty while every one is 1: a stream of weights 0 and
/// 1 keeps none, and a state writes none (serde's `skip_serializing_if`).
pub(crate) fn unit(v: &[f64]) -> bool {
    v.iter().all(|&u| u == 1.0)
}

/// Target `j`'s `u` in `v` (1 where `v` keeps none).
#[inline]
pub(crate) fn of(v: &[f64], j: usize) -> f64 {
    v.get(j).copied().unwrap_or(1.0)
}

/// Target `j`'s `u` after a row of `weight` over its decayed weight `held`,
/// set in `v` ([`set`]), and returned.
#[inline]
pub(crate) fn learn(v: &mut Vec<f64>, m: usize, j: usize, held: f64, weight: f64) -> f64 {
    let u = after(of(v, j), held, weight);
    set(v, m, j, u);
    u
}

/// Target `j`'s `u` set to `u` in `v`, sized to `m` targets at 1 the first
/// time one leaves 1.
#[inline]
pub(crate) fn set(v: &mut Vec<f64>, m: usize, j: usize, u: f64) {
    if u != 1.0 && v.len() != m {
        v.resize(m, 1.0);
    }
    if let Some(slot) = v.get_mut(j) {
        *slot = u;
    }
}

/// Whether a saved `v` is one a stream writes for `m` targets: none, or
/// one finite size above 0 a target.
pub(crate) fn fits(v: &[f64], m: usize) -> bool {
    (v.is_empty() || v.len() == m) && v.iter().all(|&u| u.is_finite() && u > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_of_zero_and_one_stay_at_one() {
        let mut v = Vec::new();
        let mut w_sum = 0.0;
        for i in 0..500 {
            let w = f64::from(i % 7 != 3);
            let u = learn(&mut v, 2, 1, 0.97 * w_sum, w);
            assert_eq!(u.to_bits(), 1f64.to_bits());
            w_sum = 0.97 * w_sum + w;
        }
        assert!(v.is_empty());
    }

    #[test]
    fn it_is_the_mean_weight_counted_by_weight() {
        let ws = [0.5, 2.0, 0.0, 3.0, 0.25];
        let lam: f64 = 0.9;
        let (mut u, mut w_sum) = (1.0, 0.0);
        for &w in &ws {
            u = after(u, lam * w_sum, w);
            w_sum = lam * w_sum + w;
        }
        let (mut num, mut den) = (0.0, 0.0);
        for &w in &ws {
            num = lam * num + w * w;
            den = lam * den + w;
        }
        assert!((u - num / den).abs() < 1e-15 * u);
    }

    #[test]
    fn a_power_of_two_scales_it_to_the_bit() {
        let ws = [0.3, 1.7, 0.0, 6.1, 0.11, 2.2];
        let run = |c: f64| {
            let (mut u, mut w_sum) = (1.0, 0.0);
            for &w in &ws {
                u = after(u, 0.93 * w_sum, w * c);
                w_sum = 0.93 * w_sum + w * c;
            }
            u
        };
        let one = run(1.0);
        for e in [-1000, -10, 10, 1000] {
            let c = 2f64.powi(e);
            assert_eq!(run(c).to_bits(), (one * c).to_bits(), "2^{e}");
        }
        // A weight of `1e-200` reads its own size, where its square is 0.
        assert_eq!(after(1.0, 0.0, 1e-200), 1e-200);
        assert!((after(1e-200, 1e-200, 3e-200) - 2.5e-200).abs() < 1e-214);
    }
}
