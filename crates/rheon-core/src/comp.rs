//! Running means carried to twice a double's precision (docs/PLAN.md task
//! 101).
//!
//! A weighted running mean steps toward each value it is given,
//!
//! ```text
//! m' = m + b·(x − m)          b = w / (λ·W + w)
//! ```
//!
//! and given one value row after row it converges on it geometrically,
//! until the step `b·(x − m)` is under half a rounding step of `m`. Then
//! `m + b·(x − m)` rounds back to `m`, and the mean stays `1/(2b)` rounding
//! steps short of the value for good. Everything the mean centres is off by
//! that gap from then on: a variance fed `(x − m)²` settles on the gap's
//! square instead of decaying with its history, a co-moment fed
//! `(x − m)·(y − ȳ)` on the gap times the other side's noise, and a model
//! that divides one by the other reads the ratio of two rounding artefacts.
//!
//! Here a mean is a pair, `hi + lo`: `hi` the double nearest it and `lo`
//! what `hi` leaves out. A row's step `s = b·d`, with `d = (x − hi) − lo`
//! the deviation from the pair, goes in by Kahan's compensated step: `y = s
//! + lo` is a plain rounded sum, and `hi + y` is split exactly into its
//! double and the part left out (Fast2Sum) while `|y| ≤ |hi|`. So the pair
//! is not a double-double: it carries each step's own rounding, about
//! `ε·|b·d|` a row, which is `ε·σ/L` of a mean at level `L` over values of
//! spread `σ`, not 2^-106 of it. Measured against the same recursion in
//! 80-digit decimals (`b = 0.034`, 20,000 rows): a value held at 1e8 is
//! approached to 5.7e-26 of the mean (the plain step stalls at 2.1e-15),
//! values of spread 1 moving at 1e8 are followed to 4.7e-25 (plain
//! 6.6e-16), and at level 1, where `|y| ≤ |hi|` often fails, to 5.9e-17,
//! a rounding of the mean (plain 8.4e-16; review 2026-10-23, A-4). What
//! matters is the held value: the deviation, a small number in its own
//! right, keeps its full precision as it shrinks, so a value held row
//! after row is approached as exact arithmetic approaches it, and what is
//! fed its deviation decays with its history. Nothing needs to know that
//! the value is held, how much the row weighs, or whether the mean decays.

/// The deviation of `x` from the mean `hi + lo`: `(x − hi) − lo`. Where `x`
/// is near `hi` the first difference is exact, so the deviation is good to
/// a rounding of itself however small it is.
#[inline]
pub fn dev(x: f64, hi: f64, lo: f64) -> f64 {
    (x - hi) - lo
}

/// The share of a value's magnitude within which a deviation is no spread
/// ([`resolved`]): eight rounding steps, `8 ε`, the audit's `STEP_ROUNDING`.
pub const RESOLUTION: f64 = 8.0 * f64::EPSILON;

/// The deviation `d` of the value `x` from the mean `m`, as a variance
/// takes it: 0 where `|d|` is within [`RESOLUTION`] of the larger of `|x|`
/// and `|m|`, and `d` everywhere else (docs/PLAN.md task 602).
///
/// Two doubles that close are one value written in the few doubles nearest
/// it: `1 ± 1e-15` is 1 read to its last bits. Their difference carries no
/// digit of spread, and fed to a variance it made one of about `1e-31`,
/// which a model that standardizes divided the feature by, reading its
/// first real move of 1 as one of `1e15` standard deviations. Read as none,
/// a feature that only jitters keeps a variance of exactly 0, and the
/// zero-variance rule every reader has takes it from there.
///
/// A feature's own variance alone reads it. A co-moment between two
/// features or with a target, and a mean, take the whole deviation: a
/// feature that moved and then holds one value approaches its mean at the
/// rate its history decays, so each later row's term `b·d·e` of a
/// co-moment keeps the same share of the decayed sum, and dropping those
/// terms from the row the deviation falls below the resolution -- about 9
/// half-lives after the stop at 1e12, 48 at 0.87, never at 0 -- left the
/// slope where it stood then, a different slope at every level. A
/// variance's own terms, `b·d²`, decay twice as fast as the history, so
/// dropping them moves it by under `(8 ε |x|)²` of itself.
///
/// Decided once, as the row is learned, and from the row and the mean
/// alone, so nothing new is kept: a hard window's subtraction removes what
/// the row added, whatever was decided for it then. A threshold that is
/// not a number -- an infinite value -- resolves nothing: the deviation is
/// kept.
///
/// The larger magnitude is a comparison, one instruction on x86
/// (`maxsd`), where `f64::max` also carries IEEE `maxNum`'s handling of a
/// NaN, four more; this runs once a feature a row on every standardizing
/// path. The two
/// agree wherever `x` and `m` are numbers. Where either is NaN, so is the
/// deviation taken between them, which no comparison resolves: kept by
/// either form, whatever the threshold.
#[inline(always)]
pub fn resolved(d: f64, x: f64, m: f64) -> f64 {
    if d.abs() <= threshold(x, m) { 0.0 } else { d }
}

/// [`resolved`]'s edge: [`RESOLUTION`] of the larger of `|x|` and `|m|`,
/// that capped at `f64::MAX` so an infinite value resolves nothing.
#[inline(always)]
pub(crate) fn threshold(x: f64, m: f64) -> f64 {
    let (ax, am) = (x.abs(), m.abs());
    let top = if ax > am { ax } else { am };
    let top = if top > f64::MAX { f64::MAX } else { top };
    RESOLUTION * top
}

/// `hi + lo += s`, Kahan's compensated step: the part of `s` that `hi`
/// cannot take is kept in `lo`. Exact while the step is smaller than the
/// mean -- where a plain step rounds away, a value held row after row
/// among them -- and no worse than the plain step where it is larger.
///
/// Kahan's step does not keep `lo` under half a rounding step of `hi`, so
/// adding zero can round the pair afresh: the same number, with `hi` a step
/// off; `lo` exceeds half a step only after a step larger than the mean
/// itself, where Fast2Sum's `|s + lo| <= |hi|` fails, which is common on a
/// feature centred near zero and rare at a level (review 2026-09-25). A
/// caller therefore does not take the step of a row of weight 0
/// (CLAUDE.md hard rule 9) -- `tests/test_label_delay.py` holds a stream
/// with a zero-weight copy of every row to the one without, to the bit --
/// and that is one test a row, where a test here, a step at a time, stopped
/// the loops that call it from vectorizing (`EwDiag::update` at 64 slots,
/// 23 ns a row without it and 36 with the cheapest form of it).
#[inline]
pub fn add(hi: &mut f64, lo: &mut f64, s: f64) {
    let y = s + *lo;
    let t = *hi + y;
    *lo = y - (t - *hi);
    *hi = t;
}

/// The history's share `a` below which a mean's step is taken from the row
/// back rather than from the mean forward: `x − a·d` in place of `m + b·d`
/// ([`step_toward`]).
pub const FORGOTTEN: f64 = f64::EPSILON;

/// The mean `hi + lo` takes the row `x` at the row's share `b`, the
/// history keeping `a = 1 − b`, `d` the row's deviation from the mean
/// ([`dev`]). In exact arithmetic `m + b·d = x − a·d`, and each form is
/// good where its own step is small beside the result. Kahan's forward step
/// [`add`] carries the rounding of `b·d`, about `2⁻⁵³·|m − x|`: nothing while
/// the history keeps a share, and the whole answer once `a` is below a
/// rounding of 1 and the mean is far from the row. After a gap that forgot
/// the history (`a = 0`) a mean at `1e18` took a row at 1 to 0, where the
/// answer is the row itself (review 2026-11-23, REG-7). Below [`FORGOTTEN`]
/// the step is taken from the row back, `x` and then `−a·d`, good to a
/// rounding of the result; at `a = 0` the pair is `(x, 0)`, the first row's
/// to the bit. Above it this is [`add`], so a row whose history keeps more
/// than `2⁻⁵²` of the weight moves no bit.
#[inline(always)]
pub fn step_toward(hi: &mut f64, lo: &mut f64, x: f64, d: f64, a: f64, b: f64) {
    if a < FORGOTTEN {
        from_row(hi, lo, x, d, a);
    } else {
        add(hi, lo, b * d);
    }
}

/// [`step_toward`] below [`FORGOTTEN`]: the pair `(x, 0)`, then `−a·d`.
#[inline]
pub fn from_row(hi: &mut f64, lo: &mut f64, x: f64, d: f64, a: f64) {
    (*hi, *lo) = (x, 0.0);
    if a > 0.0 {
        add(hi, lo, -(a * d));
    }
}

/// [`from_row`] over slices of means, their low parts, the row's deviations
/// and the row: out of line, so a loop of [`add`] steps beside it keeps the
/// shape it had (a row whose history keeps less than [`FORGOTTEN`] is as
/// rare as a gap of 52 half-lives).
#[cold]
#[inline(never)]
pub fn from_rows(hi: &mut [f64], lo: &mut [f64], d: &[f64], x: &[f64], a: f64) {
    for (((h, l), &di), &xi) in hi.iter_mut().zip(lo.iter_mut()).zip(d).zip(x) {
        from_row(h, l, xi, di, a);
    }
}

// A `lo` vector is sized with its means when they are made, and a restored
// one of another length is refused as every other vector of a state is. The
// repair that sized one at its first use, for a state written before the low
// parts existed, loaded nothing a file this build reads can hold, and mended
// a damaged vector with zeros (docs/PLAN.md task 198; review round 4, CC8).

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// [`resolved`] on both sides of its edge, `8ε` of the larger of the
    /// value and the mean: at it the deviation is none, one double past it
    /// the deviation stands, at any level and either sign; a value of 0
    /// against a mean that is not resolves nothing; a deviation that is not
    /// a number, or one beside an infinite value, is kept.
    #[test]
    fn resolved_reads_a_deviation_at_the_resolution_as_none_and_one_past_it_as_itself() {
        for level in [1.0f64, -3.5, 1e8, 1e12, 1e-200, 1e300] {
            let edge = RESOLUTION * level.abs();
            let past = f64::from_bits(edge.to_bits() + 1);
            for sign in [1.0, -1.0] {
                assert_eq!(
                    resolved(sign * edge, level, level).to_bits(),
                    0f64.to_bits(),
                    "{level}"
                );
                assert_eq!(resolved(sign * past, level, level), sign * past, "{level}");
            }
            // The larger of the two sets the edge.
            assert_eq!(resolved(edge, 0.5 * level, level), 0.0, "{level}");
        }
        assert_eq!(
            resolved(-1e-30, 0.0, 1e-30),
            -1e-30,
            "a value of 0 against a mean"
        );
        assert!(resolved(f64::NAN, 1.0, 1.0).is_nan());
        assert_eq!(resolved(f64::INFINITY, f64::INFINITY, 1.0), f64::INFINITY);
        assert_eq!(resolved(1.0, 1.0, f64::NAN), 1.0);
        // Where either value is NaN, the deviation taken between them is,
        // and is kept, as `f64::max`'s threshold kept it.
        for (x, m) in [(f64::NAN, 1.0), (1.0, f64::NAN), (f64::NAN, f64::NAN)] {
            let d = dev(x, m, 0.0);
            assert!(resolved(d, x, m).is_nan(), "{x} {m}");
        }
    }

    /// The pair is exact where the sum is representable, and keeps what a
    /// double would drop.
    #[test]
    fn add_keeps_what_rounding_drops() {
        let (mut hi, mut lo) = (1e8, 0.0);
        add(&mut hi, &mut lo, 1e-10);
        assert_eq!(hi, 1e8, "1e-10 is under half a rounding step of 1e8");
        assert_eq!(lo, 1e-10);
        for _ in 0..1_000_000 {
            add(&mut hi, &mut lo, 1e-10);
        }
        // 1,000,001 steps of 1e-10: 1.000001e-4, which the plain sum drops
        // entirely.
        let want = 1.000001e-4;
        // Tolerance (task 252 (b)): against exact arithmetic, an oracle
        // computed another way, which the pair follows to about 2^-106 of
        // the mean. The pair this build computes is pinned to the bit as
        // well: IEEE sums and differences only, no libm, the same on every
        // platform.
        assert!(((hi - 1e8) + lo - want).abs() < 1e-18, "{hi} {lo}");
        assert_eq!(
            (hi.to_bits(), lo.to_bits()),
            (4_726_483_295_884_286_519, 13_698_645_039_560_920_696),
            "{hi} {lo:e}"
        );
        let mut plain = 1e8;
        for _ in 0..1_000_001 {
            plain += 1e-10;
        }
        assert_eq!(plain, 1e8, "the plain sum drops every step");
    }

    /// A far mean that the rows reach at a tiny weight -- an `hmm` state the
    /// data is nowhere near, whose posterior weights each row by 1e-100 --
    /// moves by what exact arithmetic moves it, which is nothing a double
    /// holds.
    #[test]
    fn a_tiny_weight_moves_the_pair_as_exact_arithmetic_does() {
        let (mut hi, mut lo) = (1.0, 0.0);
        for _ in 0..10_000 {
            let d = dev(5.0, hi, lo);
            add(&mut hi, &mut lo, 1e-100 * d);
        }
        assert_eq!(hi, 1.0);
        // Tolerance (task 252 (b)): against exact arithmetic's `4e-96`, an
        // oracle computed another way; the low part this build computes is
        // pinned to the bit beside it (no libm in the path).
        assert!((lo - 4e-96).abs() <= 1e-9 * 4e-96, "{lo:e}");
        assert_eq!(lo.to_bits(), 3_179_847_552_505_719_914, "{lo:e}");
    }

    /// A mean given one value row after row: the plain step stops `1/(2b)`
    /// rounding steps short of it; the pair's deviation keeps shrinking as
    /// exact arithmetic's does, `d' = (1 − b)·d`, and the mean reaches the
    /// value.
    #[test]
    fn a_mean_given_one_value_reaches_it_as_exact_arithmetic_does() {
        for (level, b) in [
            (0.5, 0.034),
            (1e3, 0.034),
            (1e8, 0.034),
            (-1e8, 1e-3),
            (1e12, 0.3),
            (-0.37, 0.3),
        ] {
            let x: f64 = level + 0.37;
            let (mut plain, mut hi, mut lo) = (level, level, 0.0);
            let mut exact = x - level;
            for n in 0..40_000 {
                plain += b * (x - plain);
                let d = dev(x, hi, lo);
                // The deviation is exact arithmetic's gap, stepped on its own.
                // Tolerance (task 252 (b)): `exact` is stepped by plain
                // products, so it is itself rounded each row; the two are
                // two computations of one quantity, neither the other's.
                assert!(
                    (d - exact).abs() <= 1e-9 * exact.abs() + 1e-300,
                    "level {level}, row {n}: {d:e} against {exact:e}"
                );
                add(&mut hi, &mut lo, b * d);
                exact -= b * exact;
            }
            assert_ne!(
                plain, x,
                "level {level}: the plain step reaches it; no case"
            );
            if x == 0.0 {
                // Nothing below the smallest subnormal holds a remainder, so
                // at zero the pair stops where the plain step does, and
                // harmlessly: the deviation it leaves squares to zero.
                assert_eq!(dev(x, hi, lo) * dev(x, hi, lo), 0.0);
            } else {
                assert_eq!(hi, x, "level {level}");
            }
        }
    }

    /// A mean far from the row it takes, the history all but forgotten: at
    /// `a = 0` the row itself, a fresh mean's first step to the bit; at `a =
    /// 2^-60` beside a mean of `2^60` and a row at 1, `x + a·(m − x) = 2`
    /// (to a rounding), where the forward step gave 0 for both (review
    /// 2026-11-23, REG-7). At a share of the history above `FORGOTTEN` it is
    /// `add`'s step.
    #[test]
    fn a_step_toward_a_row_that_forgot_the_mean_is_the_row() {
        let big = 2f64.powi(60);
        for (a, want) in [(0.0, 1.0), (2f64.powi(-60), 2.0)] {
            let (mut hi, mut lo) = (big, 0.0);
            let d = dev(1.0, hi, lo);
            let b = 1.0 - a;
            let (mut fh, mut fl) = (big, 0.0);
            add(&mut fh, &mut fl, b * d);
            assert_eq!(fh + fl, 0.0, "the forward step lost the row");
            step_toward(&mut hi, &mut lo, 1.0, d, a, b);
            assert_eq!((hi, lo), (want, 0.0), "a = {a:e}");
        }
        let (mut fresh, mut fresh_lo) = (0.0, 0.0);
        add(&mut fresh, &mut fresh_lo, dev(-3.25, 0.0, 0.0));
        let (mut hi, mut lo) = (1e18, 7.0);
        step_toward(&mut hi, &mut lo, -3.25, dev(-3.25, 1e18, 7.0), 0.0, 1.0);
        assert_eq!(
            (hi.to_bits(), lo.to_bits()),
            (fresh.to_bits(), fresh_lo.to_bits())
        );
        for a in [FORGOTTEN, 0.25, 0.5] {
            let (mut h1, mut l1, mut h2, mut l2) = (3.0, 1e-17, 3.0, 1e-17);
            let d = dev(5.5, 3.0, 1e-17);
            step_toward(&mut h1, &mut l1, 5.5, d, a, 1.0 - a);
            add(&mut h2, &mut l2, (1.0 - a) * d);
            assert_eq!(
                (h1.to_bits(), l1.to_bits()),
                (h2.to_bits(), l2.to_bits()),
                "a = {a}"
            );
        }
    }

    /// The edge is of the larger of the two magnitudes, whichever side it
    /// is on.
    #[test]
    fn the_edge_is_of_the_larger_magnitude() {
        for (x, m) in [(3.0, 1.0), (1.0, 3.0), (-3.0, 1.0), (1.0, -3.0)] {
            assert_eq!(threshold(x, m), 3.0 * RESOLUTION, "{x} {m}");
        }
    }
}
