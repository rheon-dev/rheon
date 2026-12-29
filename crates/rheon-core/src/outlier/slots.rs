//! Which prediction judges a target that has several: a grid of penalties or
//! of feature sets fits its slots from one set of sums, so a row has one
//! weight for them all, and one residual decides it.
//!
//! It is the **leading** slot's, the one whose past residuals have the least
//! decayed mean square. With `F` the row's factor, `w'` the weight it is
//! learned at (the weight given times `F`), `λ` the decay the target's scale
//! ages by, and `p_s` slot `s`'s prediction,
//!
//! ```text
//! ℓ   = argmin_s C_s   over the slots with a prediction and V_s > 0, the first
//!                      at a tie; the first with a prediction where none has V_s > 0
//! f   = the target's factor at p_ℓ                    (TargetScale::learn)
//! V_s ← λ V_s,  then for each slot with a prediction, once F is known,
//! C_s ← (V_s C_s + w' (y − p_s)²) / (V_s + w'),   V_s ← V_s + w'
//! ```
//!
//! The leader is chosen by the rows before, never by this row's target, so its
//! residual is one fit's own and `c` keeps its meaning at any number of slots.
//! The nearest slot's would not: its scale is of the least of many residuals,
//! which no slot's noise is, and with fifty slots at `c = 3` it cut 7% of
//! clean rows where 0.3% was asked for. A slot that is penalized too much, or
//! that has diverged, has a large mean and never leads, so adding one to a
//! grid changes nothing.
//!
//! The mean takes the weight a row was *learned* at. At the weight given, one
//! wild target would decide the order of the slots by which of them happened
//! to predict nearer to it. The squares are plain and not cut at a limit: a
//! slot with bursts of error would have them cut out of its own mean, and
//! lead between them.
//!
//! A target with one prediction has no score and is judged by that one.

use serde::{Deserialize, Serialize};

use super::{difference, one_value, square, sum, teaches};

/// The decayed mean square `C_s` of one slot's residuals of one target, and
/// the weight `V_s` it is of. 16 bytes a slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SlotScore {
    mean_sq: f64,
    weight: f64,
}

impl SlotScore {
    /// Whether the two are numbers a score can hold.
    pub fn is_valid(&self) -> bool {
        sum(self.mean_sq) && sum(self.weight)
    }

    /// Take a row learned at the weight `w`, with `lam` the decay since the
    /// row before it. A row without the target, or that the slot has no
    /// prediction of, ages the score and teaches it nothing.
    pub fn learn(&mut self, y: f64, p: f64, w: f64, lam: f64) {
        if !teaches(w) {
            return;
        }
        self.weight *= lam;
        let e = difference(y, p);
        if !e.is_finite() {
            return;
        }
        let e2 = if one_value(e, y, p) { 0.0 } else { square(e) };
        let total = self.weight + w;
        let (kept, taken) = (self.weight / total, w / total);
        self.mean_sq = (kept * self.mean_sq + taken * e2).min(f64::MAX);
        self.weight = total;
    }
}

/// The slot whose prediction judges the next row; `None` where none has one.
pub fn leader(scores: &[SlotScore], preds: &[f64]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (s, (score, p)) in scores.iter().zip(preds).enumerate() {
        if !p.is_finite() {
            continue;
        }
        // A slot that has no residual yet stands behind every one that has.
        let rank = if score.weight > 0.0 {
            score.mean_sq
        } else {
            f64::INFINITY
        };
        if best.is_none_or(|(_, least)| rank < least) {
            best = Some((s, rank));
        }
    }
    best.map(|(s, _)| s)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    fn score(mean_sq: f64, weight: f64) -> SlotScore {
        SlotScore { mean_sq, weight }
    }

    /// Residuals 1, 3 and 2 of weights 1, 2 and 4, a halving before each.
    #[test]
    fn a_mean_by_hand() {
        let mut s = SlotScore::default();
        s.learn(3.0, 2.0, 1.0, 0.5);
        assert_eq!(s, score(1.0, 1.0));
        s.learn(1.0, 4.0, 2.0, 0.5);
        assert_eq!((s.weight, s.mean_sq), (2.5, 0.2 * 1.0 + 0.8 * 9.0));
        s.learn(0.0, 2.0, 4.0, 0.5);
        assert_eq!(s.weight, 5.25);
        let exact = (0.25 * 1.0 + 1.0 * 9.0 + 4.0 * 4.0) / 5.25;
        assert!((s.mean_sq - exact).abs() < 1e-15 * exact);
    }

    /// A row without the target, or that the slot does not predict, ages the
    /// weight alone; a row of no weight does not even do that.
    #[test]
    fn a_row_with_no_residual_teaches_nothing() {
        for (y, p) in [(NAN, 1.0), (1.0, NAN), (NAN, NAN)] {
            let mut s = score(2.0, 8.0);
            s.learn(y, p, 1.0, 0.25);
            assert_eq!(s, score(2.0, 2.0));
        }
        for w in [0.0, -1.0, NAN, f64::INFINITY] {
            let mut s = score(2.0, 8.0);
            s.learn(1.0, 0.0, w, 0.25);
            assert_eq!(s, score(2.0, 8.0));
        }
    }

    /// Predictions that are the target to its rounding tie, whatever their
    /// last bits; one past the rounding does not.
    #[test]
    fn residuals_within_the_rounding_are_none() {
        let step = f64::EPSILON;
        let (mut near, mut far) = (SlotScore::default(), SlotScore::default());
        near.learn(1.0, 1.0 + 8.0 * step, 1.0, 1.0);
        far.learn(1.0, 1.0 + 9.0 * step, 1.0, 1.0);
        assert_eq!(near, score(0.0, 1.0));
        assert!(far.mean_sq > 0.0);
    }

    /// Residuals whose squares pass the largest double, and a memory that
    /// decays to nothing: every number stays one a score can hold.
    #[test]
    fn the_ends_of_the_doubles() {
        let mut s = SlotScore::default();
        for (y, p) in [(1e200, -1e200), (f64::MAX, -f64::MAX), (1e200, 0.0)] {
            s.learn(y, p, 1e100, 1.0);
            assert!(s.is_valid());
            assert!(s.mean_sq > 0.999 * f64::MAX);
        }
        s.learn(3.0, 1.0, 1e-100, 0.0);
        assert_eq!(s, score(4.0, 1e-100));
        assert!(!score(-1.0, 0.0).is_valid() && !score(0.0, -1.0).is_valid());
        assert!(!score(f64::INFINITY, 1.0).is_valid() && !score(1.0, NAN).is_valid());
    }

    #[test]
    fn the_leader_is_the_least_mean_of_the_slots_with_a_prediction() {
        let new = SlotScore::default();
        let p = [1.0, 1.0, 1.0];
        let all = [score(3.0, 1.0), score(2.0, 1.0), score(2.0, 9.0)];
        assert_eq!(leader(&all, &p), Some(1));
        assert_eq!(leader(&all, &[1.0, NAN, 1.0]), Some(2));
        assert_eq!(leader(&all, &[1.0, NAN, f64::INFINITY]), Some(0));
        assert_eq!(leader(&all, &[NAN; 3]), None);
        assert_eq!(leader(&all, &[]), None);
        // A slot with no residual yet leads only where none has one.
        assert_eq!(leader(&[new, score(1e300, 1.0), new], &p), Some(1));
        assert_eq!(leader(&[new, score(f64::MAX, 1.0), new], &p), Some(1));
        assert_eq!(leader(&[new; 3], &p), Some(0));
        assert_eq!(leader(&[new; 3], &[NAN, 1.0, 1.0]), Some(1));
    }
}
