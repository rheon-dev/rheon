//! The weights' own size: one row's weight of the stream (PLAN 788).
//!
//! A weight says how much a row counts against the others, so weights times
//! a constant are the same rows in other units. What a model states in rows
//! -- a learning rate's step on one row, a projection taken whole on one
//! row, a prior or a ridge worth `delta` rows -- is read at a row of the
//! stream's own size, so that no factor on every weight moves the fit. That
//! size is the rows' decayed mean weight,
//!
//! ```text
//! m = Σ λ^a w / Σ λ^a        (a learned row's age a, its weight w > 0)
//! ```
//!
//! the unit `kalman` reads a weight in. It is the size at which a weight
//! read as an inverse variance (weighted least squares' reading, a GLM's
//! prior weights) makes a prior of `delta` rows the Bayes prior; Kish's
//! weight-weighted mean `Σw²/Σw` is larger by the weights' design effect
//! `1 + cv²`, which would make such a prior that much too strong, and a form
//! of it that mixes the decay and the weight to different powers diverges
//! under weights that fall faster than `1/√2` a half-life. Measured both
//! ways, the mean weight costs at most 4% of a ridge fit's error where the
//! weights are importances on rows of equal noise (log-normal weights of
//! spread 1), where Kish's costs 66% where they are inverse variances.
//! The gate's floor stays on Kish's count of rows: it asks how many rows a
//! fit is read from, this how big one row is.
//!
//! The denominator is the count the numerator's sum would be at weights of 1,
//! aged on the same rows by the same factors, so a model that keeps the
//! numerator (its decayed weight `W`) reads the count as `W/m` and keeps
//! only `m`, by the running mean's step,
//!
//! ```text
//! m ← m + (w − m) / (λW/m + 1)        λW the weight held before the row
//! ```
//!
//! with the row's own weight outright on the first row (a step from 1 would
//! round: `1 + (w − 1)` is not `w`). At weights of 0 and 1 every step is
//! `m + 0`, so `m` stays 1 exactly and a state keeps none ([`unit`]); at
//! weights all `c` it is `c` to the bit; every weight times a power of two
//! scales `λW/m` by nothing and `m` by that power, to the bit.
//!
//! A step that takes `m` below its half is read as the quotient it is of,
//!
//! ```text
//! m ← (λW + w) / (λW/m + 1)
//! ```
//!
//! the same mean with no subtraction. The step's rounding is a few last bits
//! of the old `m`; down to `m/2` that is a few of the new one, and past it
//! the subtraction loses a bit more at each halving, until at weights below
//! the rounding of `m` it is 0 (rows of 1, a gap that decays them away, then
//! rows of `1e-20`). Above the half the step is the more exact of the two.
//!
//! A row learned late, behind rows already learned, comes with its own
//! weight `w` times the decay `λ^a` it has already taken, so every sum a
//! model keeps has to be told its power of the decay: `Σ λ^a w` and `Σ λ^2a
//! w²` take the weight handed and its square, a count `Σ λ^a` takes `λ^a`
//! ([`aged`]), `Σ λ^2a w` takes `λ^a` times the weight handed, `Σ λ^a w²` the
//! weight handed times `w` ([`own`]), and `m` the step of [`after_late`].

/// `m` after a row of `weight` over a history of decayed weight `held`
/// (`λ W`, the history's weight with the row's decay): `m` itself for a row
/// of weight 0 or one that is not finite (it learns nothing, rule 9), the
/// row's own weight where nothing is held (the first row, or a history
/// decayed to nothing), else the running mean's step over the history's
/// decayed count `held / m`, taken as a quotient where it more than halves
/// `m` (the module docs).
#[inline]
pub(crate) fn after(m: f64, held: f64, weight: f64) -> f64 {
    // A row of the stream's mean weight leaves it where it is, whatever the
    // history (the mean's step is 0): every row of a stream of weights 0
    // and 1, for a compare.
    if weight == m {
        return m;
    }
    if !(weight > 0.0 && weight.is_finite()) {
        return m;
    }
    if held.is_nan() || held <= 0.0 {
        return weight;
    }
    let count = held / m + 1.0;
    let next = m + (weight - m) / count;
    if next >= 0.5 * m {
        next
    } else {
        (held + weight) / count
    }
}

/// [`after`] for a row learned late, `age` the decay it has already taken
/// (`0 < age < 1`) and `weight` its weight times that, as a caller hands a
/// row older than the newest one learned: the mean takes the row's own
/// weight, `weight / age`, at a count of `age`,
///
/// ```text
/// m ← m + age (w − m) / (λW/m + age)
/// ```
///
/// so at weights of 1 it stays 1, where the row read at its decayed weight
/// would be a light one; past the half, `(λW + λ^a w) / (λW/m + age)`, as
/// [`after`]'s.
///
/// Out of line and cold: inline, the two forms compile to one branchless
/// block, and every row in its place then pays for `w / age` and both
/// forms' tests.
#[cold]
#[inline(never)]
pub(crate) fn after_late(m: f64, held: f64, weight: f64, age: f64) -> f64 {
    let own = weight / age;
    if own == m || !(own > 0.0 && own.is_finite()) {
        return m;
    }
    if held.is_nan() || held <= 0.0 {
        return own;
    }
    let count = held / m + age;
    let next = m + age * (own - m) / count;
    if next >= 0.5 * m {
        next
    } else {
        (held + weight) / count
    }
}

/// The decay the next step's row has already taken, where it is learned
/// late, and its age in clock units
/// ([`crate::OnlineModel::hold_row_age`]). Not state: a copy starts without
/// one, and two models are equal whatever they hold. The step takes it
/// before it does anything else with the row, so it reaches no later one.
#[derive(Debug, Default)]
pub(crate) struct RowAge(Option<(f64, f64)>);

impl RowAge {
    /// Hold `age` and `clock`; an `age` not inside `(0, 1)` is a row in its
    /// place, but for 1 at a `clock` above 0, a late row of a model that
    /// decays nothing.
    pub(crate) fn hold(&mut self, age: f64, clock: f64) {
        let late = age > 0.0 && (age < 1.0 || (age == 1.0 && clock > 0.0));
        self.0 = late.then_some((age, clock));
    }

    /// The decay alone, for sums that decay as the model does or not at all:
    /// `None` where it is 1, whose row is as one in its place to them.
    #[inline]
    pub(crate) fn take(&mut self) -> Option<f64> {
        let (age, _) = self.0.take()?;
        (age < 1.0).then_some(age)
    }

    /// The decay and the clock units, for a decay other than the model's.
    #[inline]
    pub(crate) fn take_both(&mut self) -> Option<(f64, f64)> {
        self.0.take()
    }
}

impl Clone for RowAge {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for RowAge {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Where the next step's row was predicted and where it is learned
/// ([`crate::OnlineModel::hold_places`]): held, taken and compared as
/// [`RowAge`] is.
#[derive(Debug, Default)]
pub(crate) struct RowPlaces(Option<(crate::Stamp, crate::Stamp)>);

impl RowPlaces {
    pub(crate) fn hold(&mut self, at: crate::Stamp, learned: crate::Stamp) {
        self.0 = Some((at, learned));
    }

    #[inline]
    pub(crate) fn take(&mut self) -> Option<(crate::Stamp, crate::Stamp)> {
        self.0.take()
    }
}

impl Clone for RowPlaces {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for RowPlaces {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// `m` after a row: [`after`], or [`after_late`] for one learned `late`.
#[inline]
pub(crate) fn next(m: f64, held: f64, weight: f64, late: Option<f64>) -> f64 {
    match late {
        None => after(m, held, weight),
        Some(age) => after_late(m, held, weight, age),
    }
}

/// A row's own weight, before the decay a `late` one's has taken.
#[inline]
pub(crate) fn own(weight: f64, late: Option<f64>) -> f64 {
    match late {
        None => weight,
        Some(age) => weight / age,
    }
}

/// `x` for a row in its place, `age x` for one learned `late`: the row's
/// term in a sum aged once more than `x` is. A count of rows `Σ λ^a` takes
/// `aged(1)`, and `Σ λ^(2a) w` takes `aged(weight)` (the weight handed
/// holds one `λ^a`).
#[inline]
pub(crate) fn aged(x: f64, late: Option<f64>) -> f64 {
    match late {
        None => x,
        Some(age) => age * x,
    }
}

/// What a row of weight `weight`, as handed, adds to each kind of sum: see
/// [`terms`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Terms {
    /// `λ^a`, its term in a count of rows `Σ λ^a`.
    pub(crate) rows: f64,
    /// `λ^2a w`, its term in the weights at their decay squared.
    pub(crate) decayed: f64,
    /// `w`, its own weight: `λ^a w²` is this times the weight handed.
    pub(crate) own: f64,
}

/// A row's [`Terms`], read once for a row that enters several sums: 1 and
/// the weight handed, twice, for a row in its place.
#[inline]
pub(crate) fn terms(weight: f64, late: Option<f64>) -> Terms {
    match late {
        None => Terms {
            rows: 1.0,
            decayed: weight,
            own: weight,
        },
        Some(age) => terms_late(weight, age),
    }
}

/// [`terms`] of a row learned late. Out of line and cold, so that a row in
/// its place pays one test and no arithmetic of this form.
#[cold]
#[inline(never)]
fn terms_late(weight: f64, age: f64) -> Terms {
    Terms {
        rows: age,
        decayed: aged(weight, Some(age)),
        own: own(weight, Some(age)),
    }
}

/// The share of the prediction's own standard error a prior held in a
/// factor may be off the one due before it is re-sized ([`resize_due`]).
pub(crate) const RESIZE_SHARE: f64 = 1e-3;

/// Whether a prior of `delta` pseudo-rows held in a factor at the mean
/// weight `sized`, faded to `t` of its strength, is to be re-sized to the
/// mean weight `m` of `rows` rows (counted at weight 1, decayed alike):
///
/// ```text
/// √δ · t · |m − sized| / m  >  RESIZE_SHARE · √rows
/// ```
///
/// The left side is the prior's error acting on coefficients of the size
/// the prior itself states (`σ/√δ`), the right that share of the noise in
/// the weighted sums (`σ √(m W)`, the rows' weights read as inverse
/// variances; under equal noise the sums are noisier, so the rule is the
/// stricter): `σ` cancels, so neither the weights' unit nor the target's
/// moves it, and no count of rows enters it. To first order the prediction
/// stays within `RESIZE_SHARE` of its own standard error of the one a prior
/// re-sized on every row gives. A comparison whose outcome is discrete, read
/// from a decay the platform's `exp2` forms: on a tie at the rounding two
/// platforms can re-size a row apart, which moves that row by up to the
/// share, not by ulps (the math library's first case; the models that call
/// it name it).
#[inline]
pub(crate) fn resize_due(delta: f64, t: f64, m: f64, sized: f64, rows: f64) -> bool {
    delta.sqrt() * t * (m - sized).abs() / m > RESIZE_SHARE * rows.sqrt()
}

/// What came of moving the prior a factor holds to another size
/// (`rls`'s and an
/// undecayed `krls`'s).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Resized {
    /// The factor holds the prior at its new size.
    Moved,
    /// The factor is as it was: no number stands for the change.
    Kept,
    /// The old prior left the rows no digit to be kept by: the fit is to
    /// start again. The factor is as it was.
    StartAgain,
}

/// How a prior was taken out of a factor by hyperbolic rotations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum TakenOut {
    /// Whole: what the factor is left with is the rows and the new prior.
    Whole,
    /// A pivot is left with no more than its own rounding ([`unresolved`]):
    /// the factor held no digit of anything but the prior there.
    Unresolved,
    /// A pivot is not a finite number above 0 to begin with.
    Refused,
}

/// Whether `left`, what a pivot's square `was` keeps once a prior is taken
/// out of it, is within the rounding of the `rows` rows folded beside that
/// prior. A rotation rounds a pivot's square by at most `4u` of itself, `u =
/// ε/2` (the two squares and their sum, `u` each at the most, and the root,
/// `2u` in the square), so after `rows` of them
///
/// ```text
/// left  <=  4 u · rows · was
/// ```
///
/// is noise: the rows were added below the last digit of the prior, and
/// their right-hand sides, which had no such prior beside them, were kept.
/// A fit solved from the two is any number at all.
pub(crate) fn unresolved(left: f64, was: f64, rows: f64) -> bool {
    left <= FOLD_ROUNDING * rows * was
}

/// `4u`, what one rotation rounds a pivot's square by at the most.
const FOLD_ROUNDING: f64 = 2.0 * f64::EPSILON;

/// Whether the `rows` rows a factor holds, of weight `held` together, are
/// hidden by the prior they were folded beside, one sized at `sized` and
/// worth `prior` on each pivot of `pivots`:
///
/// - `prior` at the rows' own size, what it is to come down to, is within
///   the rounding the folds left on it at the old one, `held / rows <= 4 u ·
///   rows · sized`. A direction the rows say little of would then be held by
///   that rounding and not by the prior, and its coefficient be any number;
/// - and the rows weigh no more than the prior in any pivot, so the fit they
///   made was still nearer the prior than them: setting it back to the prior
///   takes nothing it had shown.
///
/// The first is read ahead of the mean's fall: at the load the mean counts
/// all the history as one row's, and the prior taken down to it still covers
/// the rounding that the next hundred rows uncover.
pub(crate) fn hidden(
    held: f64,
    rows: f64,
    sized: f64,
    prior: f64,
    mut pivots: impl Iterator<Item = f64>,
) -> bool {
    held / rows <= FOLD_ROUNDING * rows * sized && pivots.all(|r| r * r <= 2.0 * prior)
}

/// The rows that weigh `held` together: `count` of them by the fit's own
/// sums; or, where that is under 1, a count no rows make and a state saved
/// without the sums gives, as many as of the newest one's own weight.
pub(crate) fn rows_of(count: f64, held: f64, own: f64) -> f64 {
    if count >= 1.0 { count } else { held / own }
}

/// Each target's `m`, empty while every one is 1: a stream of weights 0 and
/// 1 keeps none, and a state writes none (serde's `skip_serializing_if`).
pub(crate) fn unit(v: &[f64]) -> bool {
    v.iter().all(|&u| u == 1.0)
}

/// The bytes the sizes of `m` targets add to a state that keeps none yet,
/// as [`crate::encoded_len`] counts them; 0 once they are kept.
pub(crate) fn unwritten_bytes(v: &[f64], m: usize) -> u64 {
    if unit(v) {
        crate::encoded_len::encoded_len_bound(&vec![1.0f64; m])
    } else {
        0
    }
}

/// Target `j`'s `u` in `v` (1 where `v` keeps none).
#[inline]
pub(crate) fn of(v: &[f64], j: usize) -> f64 {
    v.get(j).copied().unwrap_or(1.0)
}

/// Target `j`'s `u` after a row of `weight` over its decayed weight `held`
/// ([`next`]), set in `v` ([`set`]), and returned.
#[inline]
pub(crate) fn learn(
    v: &mut Vec<f64>,
    m: usize,
    j: usize,
    held: f64,
    weight: f64,
    late: Option<f64>,
) -> f64 {
    let u = next(of(v, j), held, weight, late);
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

/// The mean weight of two sets of rows, the first's weight `w1` still to
/// decay by `f`: `m = (W1 + W2) / (W1/m1 + W2/m2)`, each term below a set's
/// decayed count of rows. Two sets of one mean have it, to the bit, so rows
/// of weight 0 and 1 read 1.
pub(crate) fn pooled((m1, w1): (f64, f64), f: f64, (m2, w2): (f64, f64)) -> f64 {
    let w1 = crate::gaps::decay_into(f, w1, w2) * w1;
    if m1 == m2 || w1.is_nan() || w1 <= 0.0 {
        return m2;
    }
    if w2.is_nan() || w2 <= 0.0 {
        return m1;
    }
    (w1 + w2) / (w1 / m1 + w2 / m2)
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
            let u = learn(&mut v, 2, 1, 0.97 * w_sum, w, None);
            assert_eq!(u.to_bits(), 1f64.to_bits());
            w_sum = 0.97 * w_sum + w;
        }
        assert!(v.is_empty());
    }

    #[test]
    fn it_is_the_decayed_mean_weight() {
        let ws = [0.5, 2.0, 0.0, 3.0, 0.25, 7.0, 0.0, 0.125];
        let lam: f64 = 0.9;
        let (mut u, mut w_sum) = (1.0, 0.0);
        for &w in &ws {
            u = after(u, lam * w_sum, w);
            w_sum = lam * w_sum + w;
        }
        // The decayed sum of the weights over the decayed count of the rows
        // that carried one, every row aged alike.
        let (mut num, mut den) = (0.0, 0.0);
        for &w in &ws {
            num = lam * num + w;
            den = lam * den + f64::from(w > 0.0);
        }
        assert!((u - num / den).abs() < 4e-16 * u, "{u} {}", num / den);
        // Weights all `c` read `c` to the bit, decayed or not.
        for c in [0.3, 3.0, 1e-7] {
            let (mut u, mut w_sum) = (1.0, 0.0);
            for i in 0..300 {
                let w = if i % 5 == 2 { 0.0 } else { c };
                u = after(u, lam * w_sum, w);
                w_sum = lam * w_sum + w;
                assert_eq!(u.to_bits(), c.to_bits(), "{c}, row {i}");
            }
        }
    }

    /// A row learned late moves the mean as it does in its place: the rows of
    /// [`it_is_the_decayed_mean_weight`]'s stream with one held back and
    /// learned at the end, its weight aged, end at the same mean; at weights
    /// of 1 the mean stays 1, and a power of two scales it to the bit.
    #[test]
    fn a_late_row_counts_by_its_age() {
        let ws = [0.5, 2.0, 3.0, 0.25, 7.0, 0.125];
        let lam: f64 = 0.9;
        let run = |c: f64, unit: bool| {
            let (mut u, mut w_sum) = (1.0, 0.0);
            for (i, &w) in ws.iter().enumerate() {
                let w = if unit { c } else { c * w };
                if i == 2 {
                    w_sum *= lam;
                    continue;
                }
                u = after(u, lam * w_sum, w);
                w_sum = lam * w_sum + w;
            }
            let age = lam.powi(3);
            let w = age * if unit { c } else { c * ws[2] };
            u = after_late(u, w_sum, w, age);
            (u, w_sum + w)
        };
        let (mut num, mut den) = (0.0, 0.0);
        for &w in &ws {
            num = lam * num + w;
            den = lam * den + 1.0;
        }
        let (u, w_sum) = run(1.0, false);
        assert!((u - num / den).abs() < 1e-15 * 8.0, "{u} {}", num / den);
        assert!((w_sum - num).abs() < 1e-14);
        assert_eq!(run(1.0, true).0, 1.0);
        assert_eq!(run(1024.0, false).0.to_bits(), (1024.0 * u).to_bits());
        // Nothing held: the row's own weight; a row of no weight: nothing.
        assert_eq!(after_late(1.0, 0.0, 1.5, 0.5), 3.0);
        assert_eq!(after_late(2.5, 4.0, 0.0, 0.5), 2.5);
        assert_eq!(after_late(2.5, 4.0, f64::NAN, 0.5), 2.5);
    }

    /// An age is held for one step and no other, and only one inside
    /// `(0, 1)`; a copy of a model holds none.
    #[test]
    fn an_age_is_taken_once() {
        let mut a = RowAge::default();
        assert_eq!(a.take(), None);
        a.hold(0.25, 8.0);
        assert_eq!(a.clone().take(), None);
        assert_eq!((a.take(), a.take()), (Some(0.25), None));
        a.hold(0.25, 8.0);
        assert_eq!((a.take_both(), a.take_both()), (Some((0.25, 8.0)), None));
        for (no, clock) in [
            (0.0, 8.0),
            (1.0, 0.0),
            (1.5, 8.0),
            (-0.5, 8.0),
            (f64::NAN, 8.0),
        ] {
            a.hold(0.25, 8.0);
            a.hold(no, clock);
            assert_eq!(a.take_both(), None, "{no}");
        }
        // A late row of a model that decays nothing has an age all the same,
        // for a sum with a decay of its own, and none for the model's sums.
        a.hold(1.0, 8.0);
        assert_eq!(a.take_both(), Some((1.0, 8.0)));
        a.hold(1.0, 8.0);
        assert_eq!((a.take(), a.take_both()), (None, None));
        // The row's terms, late and in its place: a count, its own weight.
        assert_eq!((aged(1.0, None), own(3.0, None)), (1.0, 3.0));
        assert_eq!((aged(1.0, Some(0.25)), own(0.75, Some(0.25))), (0.25, 3.0));
    }

    /// Under weights that fall geometrically, the mean follows them at the
    /// ratio a falling mean of that rate holds, where Kish's weighted mean
    /// `Σλ^a w²/Σλ^a w` ran away from them once they fell faster than
    /// `1/√2` a half-life.
    #[test]
    fn falling_weights_are_followed() {
        let lam = 0.5f64.powf(1.0 / 50.0);
        let g = 0.65f64.powf(1.0 / 50.0);
        let (mut u, mut w_sum, mut w) = (1.0, 0.0, 1.0);
        for _ in 0..3000 {
            u = after(u, lam * w_sum, w);
            w_sum = lam * w_sum + w;
            w *= g;
        }
        // The limit: `(1 − λ) / (1 − λ/g)` of the newest weight, over the
        // newest weight `w/g`.
        let limit = (1.0 - lam) / (1.0 - lam / g) * (w / g);
        assert!((u / limit - 1.0).abs() < 1e-3, "{u} {limit}");
        // The newest row's step `w/m` holds at 0.38 of a row's.
        assert!((w / g / u - 0.380).abs() < 1e-3, "{}", w / g / u);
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
        // A weight of `1e-200` reads its own size, where its square is 0:
        // one row held at it, and one of `3e-200`, average `2e-200`.
        assert_eq!(after(1.0, 0.0, 1e-200), 1e-200);
        assert!((after(1e-200, 1e-200, 3e-200) - 2e-200).abs() < 1e-214);
    }
}

#[cfg(test)]
mod behaviour_tests;

#[cfg(test)]
mod factor_prior_tests;
