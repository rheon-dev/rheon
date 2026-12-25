//! `Spectral`: an exponentially weighted discrete Fourier transform of each
//! target at chosen frequencies, read as scipy's periodogram.
//!
//! # The transform
//!
//! For a target `x`, frequencies `f_k` in cycles per clock unit (each the
//! inverse of a period), and each learned row `s` at clock `τ_s` with
//! weight `w_s`, the row's amplitude is `a_s = w_s λ^{age_s}`, its age on
//! the clock. The transform and the sums beside it are
//!
//! ```text
//! X_k = Σ_s a_s x_s e^{2πi f_k (t − τ_s)}      U_k = Σ_s a_s e^{2πi f_k (t − τ_s)}
//! A   = Σ_s a_s      B = Σ_s a_s x_s           Q = Σ_s a_s²
//! ```
//!
//! referred to the current clock `t`, which moves no modulus. Per row, with
//! clock step `Δ`, `λ = decay.factor(Δ)` and the rotation
//! `r_k = e^{2πi f_k Δ}`:
//!
//! ```text
//! X_k ← λ r_k X_k + w x      U_k ← λ r_k U_k + w
//! A   ← λ A + w              B   ← λ B + w x        Q ← λ² Q + w²
//! ```
//!
//! # The read
//!
//! With `detrend`, the weighted mean `m = B / A` is removed, `X_k − m U_k`;
//! that is the transform of `x − m` under the window `a`. The power is
//! scipy's `periodogram` of the rows with `window = a`, one-sided:
//!
//! ```text
//! density:   P_k = c_k |X_k − m U_k|² · spacing / Q
//! spectrum:  P_k = c_k |X_k − m U_k|² / A²
//! ```
//!
//! `c_k` is 2, and 1 at `f = 0` and at the Nyquist frequency
//! `f = 1 / (2 spacing)`; `spacing` is the clock units between rows, `1/fs`
//! in scipy's terms. On an even clock of that spacing, with the frequencies
//! on scipy's grid, the read is `periodogram(x − m, fs, window=a,
//! detrend=False, scaling=…)` there.
//!
//! # Lomb-Scargle
//!
//! Under `LombScargle` the read is the generalised Lomb-Scargle power
//! (Zechmeister and Kürster 2009), which asks no even clock: per frequency,
//! the weighted least squares fit of `x` on `cos θ_s` and `sin θ_s`, `θ_s =
//! 2π f (t − τ_s)`, with a constant under `detrend`, and the share of the
//! weighted variance it explains. Its sums are the transform's and two
//! more, the weights' transform at twice the frequency and `Σ a x²`:
//!
//! ```text
//! V_k ← λ r_k² V_k + w      S ← λ S + w x²
//! C = Re U   Sn = Im U   YC = Re X   YS = Im X
//! CC = (A + Re V)/2   SS = (A − Re V)/2   CS = Im V / 2   YY = S
//! ```
//!
//! With `detrend` each is centred, `CC −= C²/A`, `CS −= C·Sn/A`, `SS −=
//! Sn²/A`, `YC −= B·C/A`, `YS −= B·Sn/A`, `YY −= B²/A`, and the power is
//!
//! ```text
//! P_k = (SS·YC² − 2 CS·YC·YS + CC·YS²) / ((CC·SS − CS²) · YY)
//! ```
//!
//! the fit's explained sum of squares over the total, in `[0, 1]`: scipy's
//! `lombscargle(t, x, 2πf, normalize=True, weights=a,
//! floating_mean=detrend)`. Where the fit's two columns are not spread
//! (`CC·SS − CS²` at or below `1e-10` of `(CC + SS)²/4`: the phases have not
//! covered enough of a cycle) or the target has no spread, the power is
//! withheld. The state is `8 (6F + 4)` bytes a target, and one more
//! number under `detrend`, its anchor (below).
//!
//! # A level
//!
//! Under `detrend` the power does not see a constant added to `x`, but the
//! sums do: `YY = S − B²/A` loses the digits of `S` that the level holds,
//! a rounding of a few `ε·S`, so a series whose level is `L` spreads `σ`
//! from 0 keeps about `ε (L/σ)²` of its spread, and from `L/σ` near `1e5`
//! the guard against a target with no spread withheld every row. So each
//! target's sums are of `x − r`, about an anchor `r` kept in the state
//! (every sum is linear in `x`, so the read is the same with `x − r` for
//! `x`), and `r` is 0 until the sums are at a level: until `S/YY`, the
//! factor by which the subtraction's rounding exceeds `ε` of the spread,
//! passes [`LEVEL`], `2^26 = 1/√ε`, where that rounding would exceed `√ε`
//! of the spread, half a double's digits. A series within about 8,000
//! spreads of 0 never passes it, keeps `r = 0` and the sums it always had,
//! to the bit. Where it is passed:
//!
//! - **On the row that first departs from rows that held one value** (the
//!   guard reads no spread in them: a series' first row, or a run of one
//!   value), with `S/YY` after that row past [`LEVEL`], `r` moves to their
//!   mean `m` and `X`, `B` and `S` are set to 0: the sums of rows that each
//!   held `m`, exactly, whatever digits the raw sums had lost. A series at
//!   a level from its first rows is read from then on as if it had none.
//!   The guard reading no spread is not by itself one value: sums can reach
//!   it at a level with a spread of their own (a window whose rows before a
//!   jump to the level have left it, a series that jumps to a level across
//!   a gap the decay all but forgets, a state saved before the anchor was
//!   kept). What they hold of it is read against the worst case of the
//!   subtraction's rounding, `R = 8 ε c S`, `c` the count of the roundings
//!   the sums have taken (below; Kish's rows `n = A²/Q` under a window): at
//!   or under `R` the rows held one value to the sums' resolution, as above;
//!   with `R` under a tenth of the spread's own standard error at `n` rows,
//!   `0.1 YY √(2/n)`, the sums resolve it and are moved to their mean (next
//!   item), carrying that rounding; between, the sums see a spread they
//!   cannot give, and the target restarts as at a break, its sums zeroed
//!   and `r` at `m`: withheld until the rows from there identify the fit,
//!   and the power of those rows after, as after a break: the target's own
//!   weight, which its `min_weight` reads, is theirs, and the shared weight
//!   keeps the rows before. Under a window the move is made where blocks
//!   leave it as well, so the read at that cut is of the spread.
//! - **The linear sums tell one value from a spread `S` lost.** `S` holds
//!   a spread `σ` at a level `L` only to `L/σ` near `1/√(8 ε n)` (`6e6` at
//!   14 rows); `X_k` and `B`, linear in `x`, hold it to about `1/(16 ε
//!   n^1.5)`. Rows of one value `c` give `X_k = c U_k` and `B = c A`
//!   exactly, whatever their weights, clocks and decay, every sum being the
//!   same recursion applied to `w c` and to `w`; so `max_k |X_k − m U_k|`
//!   past its rounding, [`LINEAR`]` ε c |m| A` (its worst case on rows of
//!   one value measured at 1.1 of those units without a window, 2.5 under
//!   one), certifies a spread, and by Cauchy-Schwarz one of at least
//!   `|X_k − m U_k|²/A`. Where `R` reads one value and the linear sums
//!   certify a spread, the target restarts instead of being set to rows of
//!   one value. The test is one-sided: a spread whose transform vanishes at
//!   every listed frequency is not seen. Its comparison decides a discrete
//!   outcome at the rounding, so its `hypot` is `libm`'s, as the rotation's
//!   `sin` and `cos` are.
//! - **Under a window of a block a row** (the default cadence), each block
//!   holds its one row to an ulp: `b/a` is the row's value within the
//!   rounding of `w x`, and its `Σ a x²` about any anchor is `b²/a`, with no
//!   subtraction of squares. What `S` lost at a level is lost in the total,
//!   never in the blocks. So under the guard the blocks are read directly:
//!   where their values are more than `4ε` of the largest apart, the window
//!   holds a spread and is rebuilt about its mean `m` (as the total written
//!   afresh holds it), each block `X −= m U`, `B −= m A`, `S = B²/A`, the
//!   anchor moved by `m` and the target's total written afresh, at any
//!   level, where blocks leave the window and at a row that departs; where
//!   they are within it the rows are of one value, and a row departs from
//!   them only if it is off the value they hold by more than `4ε` as well.
//!   Kish's rows count the roundings `B/A` has taken only at weights of one
//!   size: after one row of weight far above the rest they stay near 1
//!   while each later row rounds at the large row's size, and the value
//!   again read as a departure, set the window to a mean off the value, and
//!   read a power where the definition has none. A block counts as a row
//!   of a target where its `Σ a²` is its `Σ a` squared exactly; under a
//!   cadence of several rows a block's mean off the window's past the
//!   rounding of the `N` rows the blocks hold, `8 ε N |m|`, or the window's
//!   `X_k − m U_k` summed afresh from the blocks past [`LINEAR`]` ε N |m|
//!   A`, restarts the target instead of setting it to one value.
//! - **Without a window each target counts its sums' roundings.** `B`
//!   and `A` round at about `ε` of their size at each row's decay and at
//!   its addition, and each rounding then decays with the sums: their
//!   count, in units of their size, is `2G/A` with `G = λ G + A` after
//!   each row that adds to the sums or decays them. At weights of one
//!   size it is Kish's rows near enough (`n + 1` against `n` without a
//!   decay, `2/(1 − λ)` against `(1 + λ)/(1 − λ)` under one); after one
//!   row of weight far above the rest Kish's rows stay near 1 while every
//!   later row rounds at that row's size, and `2G/A` counts them. The
//!   departure from rows of one value, `R` and the linear sums' bound read
//!   it in place of `n`, the departure at [`DEPARTURE`] of its units, twice
//!   the worst case the count gives, where Kish's rows, no bound at such
//!   weights, took 8; the spread's own standard error reads Kish's rows,
//!   which are the rows' information. A break and a restart zero it, with
//!   the sums. A series of one value with one row of weight `1e4` to
//!   `1e12` times the rest reads no power (before, 46 of 60 at `1e6` with a
//!   half-life of 20). A state saved before the count was kept loads with
//!   `G = A (n + 1)/2`, `n = A²/Q` Kish's rows, so that `2G/A` is `n + 1`,
//!   the count at weights of one size (with or without a decay), and
//!   counts from there: that is all its `A` and `Q` say of the roundings
//!   its sums took. At weights of very unequal size the true count is
//!   bounded by neither and no start is exact: a series of one value saved
//!   before the count, at such weights, can read a power after the load
//!   that it would not have read before (about 18 in 22,000 such series).
//! - **A target's turn.** Without a window a row that adds nothing to a
//!   target's sums (its target null, or its weight 0) and does not decay
//!   them (no decay) leaves them as they are and owes them its clock step;
//!   the next row that adds to them or decays them turns them once, by the
//!   clock owed and its own step. The power does not depend on the
//!   transform's origin, so a read needs no turn. Turned at every such row,
//!   `X` and `U` took roundings that `A`, `B`, `S` and the count of
//!   roundings did not: after 10,000 null rows the linear sums certified a
//!   spread that rows of one value never had, and the target restarted and
//!   read only the rows since (up to 0.997 off the definition). Under a
//!   decay each such row decays the sums too, is counted, and turns them as
//!   before. A state saved before the clock owed was kept owes nothing,
//!   which is exact: it turned its sums at every row. The turn owed is 8
//!   bytes a target, and a null row costs no `O(F)` turn.
//! - **Where the sums have a spread and pass [`LEVEL`]** (a series that
//!   moves to a level after its first rows, which a decay forgets), they
//!   are moved to their mean: `X −= m U`, `S −= m (2B − mA)`, `B −= m A`,
//!   carrying the rounding they hold, at most a few `√ε` of the spread at
//!   that point, and no more after it. Under a window this is done where
//!   the total is written afresh (below), each block moved, so a window
//!   that trends away from its anchor is moved back to it at least every
//!   two windows.
//!
//! # A window
//!
//! Under `window` the read is of the rows less than `window` clock units
//! old alone, a hard cutoff: with no decay, scipy's periodogram of the
//! window's rows. The rows are kept in blocks, each block's sums referred
//! to its own origin, the clock of its first row: a row adds
//! `w x e^{-2πi f (τ − o)}`, its phase from `libm` on its own clock less
//! its block's origin. A block is closed on the window's cadence (every
//! row by default) and added to a running total of the closed blocks,
//! turned once to a reference origin by `e^{-2πi f (o − R)}`, from `libm`
//! on that difference; it leaves whole, taken out of the total the same
//! way, once its first row is past the window, so the window never keeps
//! an older row. The reference moves to the newest block once it is two
//! windows old and the total is written afresh there, so what the
//! subtractions leave goes with it: no sum is turned row after row, and
//! the clock's size enters only through differences of nearby clocks.
//! Measured against the direct sum over the window's rows, with no decay,
//! from a thousand to ten million rows and with the clock starting near 0
//! and near `2^40`: within `1e-12` of the power. A row costs one `sin` and
//! `cos` a frequency for its phase and `O(F)` for the read; a block closing
//! or leaving another one each, and the reference moving `O(B F)`. The
//! window holds its blocks, `8 (6 + n (4F + 4))` bytes each for `n`
//! targets (`8 (6 + n (6F + 4))` under Lomb-Scargle), at most one a row
//! inside it, and the total, the size of the state's sums; a budget thins
//! them by merging neighbors, the younger turned once to the older's
//! origin, or refuses the run. The blocks are begun on the schedule every
//! windowed model's ring keeps ([`crate::Snapshots`], a block's bytes for
//! each snapshot), so the bank replays it before a chunk as it does every
//! ring and refuses a chunk that would take the blocks past a refusing
//! budget before learning any of it. A break empties every block's sums.
//!
//! **A large value leaving.** Taking a block out of the total leaves a
//! rounding of a few `ε` of the block's sums, which a value far above the
//! rest makes larger than what remains. So where a leaving block's `Σ a`,
//! `Σ a²` or, under Lomb-Scargle, `Σ a x²` is past [`RESIDUE`], `2^25 =
//! 1/(2√ε)`, times the window's (the last against the window's spread
//! about its mean where it has one), the total is written afresh at once:
//! past it the subtraction's bound, `2ε` of the block's sum, exceeds `√ε`
//! of what remains. A window of ordinary values never comes near it, and
//! its total is the running one it always was. The periodogram keeps no
//! `Σ a x²`, so a value (not a weight) far above the rest is not tested
//! there: what it leaves is linear in it, `ε` of its own size in `X` and
//! `B`, where Lomb-Scargle's `Σ a x²` leaves `ε` of its square.
//!
//! The cost is `O(F)` a row for `F` frequencies, one `sin` and one `cos`
//! each (none where the clock's step is the last one's), from the `libm`
//! crate so the state is the same bits on every OS ([`rotation`]), and the state
//! `8 (4F + 3)` bytes a target (and the clock owed to it, below),
//! bounded by the frequencies, never by the stream.
//!
//! **A break empties the transform.** The phase between rows either side of
//! a session change or a capped gap is not known, as a lag across one is
//! not, so [`OnlineModel::clear_lags`] zeroes each target's sums; the
//! shared weight is kept.

use serde::{Deserialize, Serialize};

use crate::Decay;
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};

/// The ratio of a target's raw sum of squares to its spread about its
/// mean, `S / (S − B²/A)`, past which its sums are moved to an anchor
/// nearer their mean (the module docs, "A level"): `2^26 = 1/√ε`. The
/// subtraction rounds at a few `ε·S`, so past it the spread would keep
/// less than `√ε` of its value, half a double's 53 bits.
pub(crate) const LEVEL: f64 = 67_108_864.0;

/// The multiple of what a window keeps past which a block leaving it has
/// the total written afresh (the module docs, "A large value leaving"):
/// `2^25 = 1/(2√ε)`. Subtracting a block of sum `z` from a total leaves at
/// most `ε (total + z)`, about `2ε z` once `z` is the larger, which past it
/// exceeds `√ε` of what remains.
pub(crate) const RESIDUE: f64 = 33_554_432.0;

#[cfg(test)]
thread_local! {
    /// The totals written afresh because a block left a residue: a
    /// test's proof that the path ran.
    pub(crate) static RESIDUE_RETOTALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What a target's history, its sums `a`, `b`, `s`, `q` about its anchor,
/// asks of the anchor before a row of `dev` (its value less the anchor) is
/// learned at decay `lam` and weight `w`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Anchor {
    Keep,
    /// The history held one value, this far from the anchor: move the
    /// anchor to it and set `X`, `B` and `S` to 0.
    Flat(f64),
    /// The history has a spread, at a level this far from the anchor:
    /// move its sums to it.
    Shift(f64),
    /// The history has a spread its sums see but cannot give, at a level
    /// this far from the anchor: zero its sums, as a break does, and move
    /// the anchor to it.
    Restart(f64),
}

/// What sums whose spread `yy` is under the guard (`YY <= SPREAD · S`)
/// hold of it, by the worst case of the rounding `S − B²/A` leaves,
/// `R = 8 ε c S`, `c` the count of the roundings the sums have taken
/// (under a window Kish's rows `A²/Q`; without one `2G/A`, the module
/// docs, "A level"), against the spread's own standard error at `n =
/// A²/Q` Kish's rows.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Held {
    /// `YY <= R`: no spread past the rounding, rows of one value to the
    /// sums' resolution. A comparison that is not a number reads here.
    OneValue,
    /// `R <= 0.1 YY √(2/n)`: the rounding under a tenth of the spread's
    /// own standard error at `n` Kish's rows, `YY √(2/n)`.
    Spread,
    /// Between: a spread the sums see but cannot give to that bound.
    Lost,
}

fn held(yy: f64, s: f64, n: f64, c: f64) -> Held {
    let r = 8.0 * f64::EPSILON * c * s;
    let past = yy > r;
    if !past {
        Held::OneValue
    } else if r <= 0.1 * yy * (2.0 / n).sqrt() {
        Held::Spread
    } else {
        Held::Lost
    }
}

/// Where sums `a`, `b`, `s`, `q` hold a spread and are at a level
/// ([`LEVEL`]), their mean about the anchor: a spread the guard sees, or
/// one under it that the sums resolve ([`Held::Spread`]) at `c` roundings
/// (`None` for Kish's rows).
fn shift_due([a, b, s, q]: [f64; 4], c: Option<f64>) -> Option<f64> {
    if a.is_nan() || a <= 0.0 {
        return None;
    }
    let m = b / a;
    let yy = s - m * b;
    let n = a * a / q;
    let spread = yy > Spectral::SPREAD * s || held(yy, s, n, c.unwrap_or(n)) == Held::Spread;
    (spread && s > LEVEL * yy && m != 0.0).then_some(m)
}

/// Where sums `a`, `b`, `s`, `q` are under the guard and resolve their
/// spread ([`Held::Spread`]), their mean about the anchor: the move a
/// window takes where blocks leave it at a level.
fn resolved_under_guard([a, b, s, q]: [f64; 4]) -> Option<f64> {
    if a.is_nan() || a <= 0.0 {
        return None;
    }
    let m = b / a;
    let yy = s - m * b;
    let seen = yy > Spectral::SPREAD * s;
    let n = a * a / q;
    (!seen && held(yy, s, n, n) == Held::Spread && m != 0.0).then_some(m)
}

/// `count` is the roundings the sums have taken where the model keeps it
/// (without a window, `2G/A`), and `None` for Kish's rows `A²/Q`.
fn anchor_move(
    [a, b, s, q]: [f64; 4],
    count: Option<f64>,
    dev: f64,
    lam: f64,
    w: f64,
    shift: bool,
) -> Anchor {
    if a.is_nan() || a <= 0.0 {
        return Anchor::Keep;
    }
    let m = b / a;
    let yy = s - m * b;
    let has_spread = yy > Spectral::SPREAD * s;
    if !has_spread {
        // The guard reads no spread about `m`. A departure `d` within the
        // rounding of `m` is that value again: `B` and `A` round at a few
        // `ε` a row they hold, Kish's `A²/Q` of them. A real one brings a
        // spread `λA w d² / (λA + w)`, held against the raw sum after it.
        // Kish's `A²/Q` counts the roundings only at weights of one size:
        // after one row far heavier than the rest, each later row rounds
        // at its size, which `2G/A` counts (the module docs), and bounds
        // the rounding by [`DEPARTURE`] of its units.
        let n = a * a / q;
        let c = count.unwrap_or(n);
        let d = dev - m;
        let rounding = count.map_or(8.0, |_| DEPARTURE) * f64::EPSILON * c * m.abs();
        let la = lam * a;
        let brought = la * w / (la + w) * (d * d);
        let raw = lam * s + w * (dev * dev);
        if !(d.abs() > rounding && raw > LEVEL * brought && m != 0.0) {
            return Anchor::Keep;
        }
        // Below the guard is not one value: sums that reach it at a level
        // (a window whose rows before a jump have left, a decay across a
        // gap, a state saved before the anchor was kept) hold a spread the
        // guard cannot see. What they resolve of it decides.
        match held(yy, s, n, c) {
            Held::OneValue => Anchor::Flat(m),
            Held::Spread => Anchor::Shift(m),
            Held::Lost => Anchor::Restart(m),
        }
    } else if shift {
        shift_due([a, b, s, q], count).map_or(Anchor::Keep, Anchor::Shift)
    } else {
        Anchor::Keep
    }
}

/// The bound on the rounding of `m = B/A` on rows of one value `c`, in
/// units of `ε |c| · 2G/A` (the departure test without a window): 2.5,
/// twice the worst case. A row's step rounds `λB`, `w c` and their sum at
/// half an ulp each, `ε A_k |c|` together, and `λA` and its sum at `ε A_k`
/// more; those standing after the decay sum to `2 ε |c| G`, so `|B/A − c|`
/// is at most `ε |c| · 2G/A`, one unit, and the division half an ulp more,
/// a quarter of a unit at the fewest roundings (`2G/A` is 2 after a row).
/// Measured on 6,000 series of one value (levels to `3e14`, fourteen kinds
/// of weights from unit to `1e±100`, lognormal and one heavy row, six
/// half-lives) and on 3,000,000 draws of two rows: under 1 unit (0.84 at
/// most); in Kish's rows, up to 201 units. Under a
/// window, where Kish's rows are read, the bound is 8 of theirs.
pub(crate) const DEPARTURE: f64 = 2.5;

/// The bound on `max_k |X_k − m U_k|` past which a target's linear sums
/// certify a spread, in units of `ε n |m| A` (`n` the rows whose roundings
/// the sums hold; the module docs, "A level"): 16. Rows that each held `m`
/// give `X_k = m U_k` exactly but for the sums' rounding, a row's step
/// rounding `X` and `U` at about `2.2 ε` each, `n/2` of those standing
/// after the decay, and `m` carrying `ε n |m|`: about `3.2` units in the
/// worst case without a window, about 8 under one. Measured on rows of one
/// value over 3,000 rows, four values, four half-lives, even and uneven
/// clocks: at most 1.1 without a window, 2.5 under one.
pub(crate) const LINEAR: f64 = 16.0;

/// Where values held to an ulp each (a block's one row, `b/a`) count as
/// apart, in `ε` of the largest: two values of one row each are within
/// `2ε` of each other at any weights, so 4 is twice the worst case.
pub(crate) const APART: f64 = 4.0;

impl Anchor {
    /// The mean a move other than [`Anchor::Keep`] is to.
    fn mean(self) -> Option<f64> {
        match self {
            Anchor::Keep => None,
            Anchor::Flat(m) | Anchor::Shift(m) | Anchor::Restart(m) => Some(m),
        }
    }
}

/// Whether the linear sums `s` certify a spread about `m` that `n` rows'
/// roundings cannot leave: `max_k |X_k − m U_k|` past [`LINEAR`]` ε n |m| A`.
/// Rows of one value `c` give `X_k = c U_k` and `B = c A` whatever their
/// weights, clocks and decay, every sum being the same recursion applied
/// to `w c` and to `w`, so past the rounding there is a spread: by
/// Cauchy-Schwarz `YY >= |X_k − m U_k|² / A`. One-sided: a spread whose
/// transform vanishes at every listed frequency is not seen.
fn certifies_spread(s: &Sums, m: f64, n: f64, a: f64) -> bool {
    let bound = LINEAR * f64::EPSILON * n * m.abs() * a;
    s.x.iter()
        .zip(&s.u)
        .any(|(x, u)| libm::hypot(x[0] - m * u[0], x[1] - m * u[1]) > bound)
}

/// Whether values each held to an ulp are apart: the largest less the
/// smallest past [`APART`]` ε` of the largest in size. None, or one, are not.
fn values_apart(values: impl Iterator<Item = f64>) -> bool {
    let (mut lo, mut hi, mut size) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
    for v in values {
        lo = lo.min(v);
        hi = hi.max(v);
        size = size.max(v.abs());
    }
    hi - lo > APART * f64::EPSILON * size
}

/// Whether a row of `dev` is the value `v` again, to their ulps: within
/// [`APART`]` ε` of the larger in size.
fn same_value(dev: f64, v: f64) -> bool {
    (dev - v).abs() <= APART * f64::EPSILON * v.abs().max(dev.abs())
}

/// [`anchor_move`] without a window, the sums' roundings counted by `g`
/// (`2G/A`; Kish's rows `A²/Q` where no count is kept, which fails safe):
/// a flat whose linear sums certify a spread ([`certifies_spread`])
/// restarts the target instead, since `S` cannot give that spread (the
/// module docs, "A level").
fn live_move(s: &Sums, g: Option<f64>, dev: f64, lam: f64, w: f64) -> Anchor {
    let count = g.map(|g| rounding_count(g, s.a));
    let c = count.unwrap_or(s.a * s.a / s.q);
    match anchor_move([s.a, s.b, s.s, s.q], count, dev, lam, w, true) {
        Anchor::Flat(m) if certifies_spread(s, m, c, s.a) => Anchor::Restart(m),
        other => other,
    }
}

/// The count of the roundings sums of weight `a` have taken, `2G/A`, from
/// their running `G = λ G + A`: `n + 1` at `n` rows of one weight and no
/// decay, `2/(1 − λ)` at a long run of them under one, near Kish's
/// `(1 + λ)/(1 − λ)`; past it where one row outweighs the rest, every
/// later row rounding at that row's size.
fn owes_nothing(owed: &[f64]) -> bool {
    owed.iter().all(|o| *o == 0.0)
}

fn rounding_count(g: f64, a: f64) -> f64 {
    2.0 * g / a
}

/// Whether taking `left` out of a window leaves past [`RESIDUE`] times
/// `rest`, what it keeps; a `rest` at or below 0, or not a number, is the
/// subtraction's rounding alone, and is past it too.
fn leaves_residue(left: f64, rest: f64) -> bool {
    let within = RESIDUE * rest >= left;
    !within
}

/// Target `j`'s anchor, 0 where none was set.
fn anchor_of(anchors: &[f64], j: usize) -> f64 {
    anchors.get(j).copied().unwrap_or(0.0)
}

fn set_anchor(anchors: &mut Vec<f64>, n: usize, j: usize, r: f64) {
    if anchors.len() != n {
        anchors.resize(n, 0.0);
    }
    anchors[j] = r;
}

/// `[cos θ, sin θ]`, the one place the transform takes its trigonometry
/// from: the `libm` crate's, the same bits on every OS, as `garch` takes
/// its `ln` and `exp`. A platform's library may differ in the last bit, and
/// a rotation applied on every row compounds that bit: one ulp in it moved
/// the power by up to 140,089 ulps over 20,000 rows with no decay (1,260 at
/// a half-life of 300), measured. On x86-64 the crate's `sin` and `cos`
/// cost no more than glibc's within the run's noise: 187 to 257 ns a row at
/// 16 frequencies on an uneven clock against 212 to 230, 651 to 681 at 64
/// against 666 to 747. An even clock takes them once, not once a row.
#[inline]
pub(crate) fn rotation(theta: f64) -> [f64; 2] {
    [libm::cos(theta), libm::sin(theta)]
}

/// How [`Spectral`] computes the power at each frequency: the exponentially
/// weighted discrete Fourier transform, or the generalised Lomb-Scargle
/// periodogram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpectralMethod {
    /// Exponentially weighted discrete Fourier transform (scipy's `periodogram`).
    #[default]
    Dft,
    /// The generalised Lomb-Scargle power (Zechmeister and Kürster 2009):
    /// the share of the target's weighted variance that a sinusoid at the
    /// frequency explains, between 0 and 1, from the weighted least squares
    /// fit of `a cos + b sin` (plus a constant under `detrend`). scipy's
    /// `lombscargle(normalize=True, weights=a, floating_mean=detrend)`.
    /// It needs no even clock, and has no Nyquist limit.
    LombScargle,
}

/// How [`Spectral`] scales the DFT power at each frequency: scipy's
/// `periodogram` `scaling`. Applies under [`SpectralMethod::Dft`] alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpectralScaling {
    /// Power spectral density, `|X|² spacing / Σa²`: scipy's default.
    #[default]
    Density,
    /// Power spectrum, `|X|² / (Σa)²`.
    Spectrum,
}

/// The settings of a [`Spectral`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectralCfg {
    pub n_targets: usize,
    /// The frequencies, in cycles per clock unit, each at least 0 and at
    /// most the Nyquist frequency `1 / (2 spacing)`; under Lomb-Scargle,
    /// each above 0 and no limit above.
    pub frequencies: Vec<f64>,
    /// Clock units between rows (`1/fs`): the scale of the density and the
    /// place of the Nyquist frequency.
    pub spacing: f64,
    pub decay: Decay,
    /// Estimation method: exponentially weighted DFT (`Dft`) or generalised
    /// Lomb-Scargle (`LombScargle`).
    #[serde(default)]
    pub method: SpectralMethod,
    /// DFT output scaling (`Density` or `Spectrum`); unused under `LombScargle`.
    pub scaling: SpectralScaling,
    /// Remove the weighted mean before the transform.
    pub detrend: bool,
    /// A target's power is withheld while its weight is below this.
    pub min_weight: f64,
    /// The bytes a group's state may hold; `None` is
    /// [`crate::DEFAULT_STATE_BYTES`].
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// A hard window of this many clock units: the transform of the rows
    /// inside it alone ([`crate::Snapshots`]); `None` for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<f64>,
    /// Clock units between the window's snapshots; `None` with no row cap
    /// either is a snapshot every row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_every: Option<f64>,
    /// At most this many rows between the window's snapshots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows_between_snapshots: Option<usize>,
}

/// The most frequencies a spectrum keeps.
pub const MAX_FREQUENCIES: usize = 4096;

impl SpectralCfg {
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// Whether the read is the Lomb-Scargle power, which keeps `V` and
    /// `Σ a x²` beside the transform.
    pub fn lomb_scargle(&self) -> bool {
        self.method == SpectralMethod::LombScargle
    }

    /// Whether each target keeps the count of its sums' roundings:
    /// Lomb-Scargle with `detrend` and no window, whose sums are the
    /// target's whole history (under a window its blocks hold each row).
    pub(crate) fn counts_roundings(&self) -> bool {
        self.lomb_scargle() && self.detrend && self.window.is_none()
    }

    /// The window's snapshot cadence.
    pub fn cadence(&self) -> crate::Cadence {
        crate::Cadence::of(self.window_every, self.max_rows_between_snapshots)
    }

    /// The Nyquist frequency, `1 / (2 spacing)`.
    pub fn nyquist(&self) -> f64 {
        0.5 / self.spacing
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("spectral: {e}")));
        if self.n_targets == 0 {
            no.refuse(
                "spectral: the model needs at least one target, the series it transforms, but \
                 it has none. Name at least one column in targets.",
            );
        }
        if !(self.spacing.is_finite() && self.spacing > 0.0) {
            no.refuse(format!(
                "spectral: spacing must be finite and above 0, but it is {}. Set spacing to \
                 the clock units between rows.",
                self.spacing
            ));
        }
        if self.frequencies.is_empty() {
            no.refuse(
                "spectral: periods must list at least one period, but it lists none. Give the \
                 periods to transform at.",
            );
        }
        if self.frequencies.len() > MAX_FREQUENCIES {
            no.refuse(format!(
                "spectral: periods may list at most {MAX_FREQUENCIES}, but it lists {}. List \
                 fewer periods.",
                self.frequencies.len()
            ));
        }
        no.stop_here()?;
        let nyq = self.nyquist();
        if self.method == SpectralMethod::LombScargle {
            if let Some(f) = self
                .frequencies
                .iter()
                .find(|f| !(f.is_finite() && **f > 0.0))
            {
                no.refuse(format!(
                    "spectral: under method \"lomb_scargle\" each period must be finite, \
                     but one is {}: a sinusoid of no frequency is the constant the fit \
                     already holds. Give finite periods.",
                    1.0 / f
                ));
            }
        } else if let Some(f) = self
            .frequencies
            .iter()
            .find(|f| !(f.is_finite() && **f >= 0.0 && **f <= nyq))
        {
            no.refuse(format!(
                "spectral: each period must be at least twice the spacing, the Nyquist \
                 limit, but one is {}. Give periods of at least {}.",
                1.0 / f,
                2.0 * self.spacing
            ));
        }
        no.take(crate::model::check_min_weight("spectral", self.min_weight));
        if let Some(w) = self.window {
            no.take(
                crate::Snapshots::<crate::Bytes>::with_cadence(w, self.cadence())
                    .map(|_| ())
                    .map_err(|e| format!("spectral: {e}")),
            );
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "spectral",
            self.max_state_bytes,
        ));
        no.stop_here()?;
        let bytes = Spectral::state_bytes(self);
        if bytes > self.cap() {
            no.refuse(format!(
                "spectral: the state of {} periods over {} targets would hold {bytes} bytes, \
                 past {}. List fewer periods, or raise max_state_bytes.",
                self.frequencies.len(),
                self.n_targets,
                crate::cap_words::cap_of(self.cap())
            ));
        }
        no.finish()
    }
}

/// One target's sums.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Sums {
    /// `X_k` and `U_k`, `[re, im]` a frequency each.
    x: Vec<[f64; 2]>,
    u: Vec<[f64; 2]>,
    /// Under Lomb-Scargle, `V_k`, the weights' transform at twice each
    /// frequency, `[re, im]`; empty otherwise.
    v: Vec<[f64; 2]>,
    a: f64,
    b: f64,
    q: f64,
    /// Under Lomb-Scargle, `Σ a x²`; 0 otherwise.
    s: f64,
}

impl Sums {
    /// How many numbers it holds: `X`, `U`, `V` as pairs, `A`, `B`, `Q`, `S`.
    fn len(&self) -> usize {
        2 * (self.x.len() + self.u.len() + self.v.len()) + 4
    }

    /// Every sum times `lam`, `Q` times `lam2`: the decay to the next row.
    fn decay(&mut self, lam: f64, lam2: f64) {
        for z in self.x.iter_mut().chain(&mut self.u).chain(&mut self.v) {
            z[0] *= lam;
            z[1] *= lam;
        }
        self.a *= lam;
        self.b *= lam;
        self.s *= lam;
        self.q *= lam2;
    }

    fn zero(&mut self) {
        for z in self.x.iter_mut().chain(&mut self.u).chain(&mut self.v) {
            *z = [0.0; 2];
        }
        self.a = 0.0;
        self.b = 0.0;
        self.q = 0.0;
        self.s = 0.0;
    }

    /// The sums of `x − d` from those of `x`: `X −= d U`, `S −= d (2B −
    /// dA)`, `B −= d A`; `U`, `V`, `A` and `Q` do not hold `x`.
    fn shift(&mut self, d: f64) {
        for (x, u) in self.x.iter_mut().zip(&self.u) {
            x[0] -= d * u[0];
            x[1] -= d * u[1];
        }
        self.s -= d * (2.0 * self.b - d * self.a);
        self.b -= d * self.a;
    }

    /// The sums of a block's one row from about its anchor to about `d`
    /// further: `X −= d U`, `B −= d A`, and `S = B²/A`, the row's own
    /// square with no subtraction of squares, so nothing `S` lost at a level
    /// is carried (the module docs, "A level").
    fn shift_one_row(&mut self, d: f64) {
        for (x, u) in self.x.iter_mut().zip(&self.u) {
            x[0] -= d * u[0];
            x[1] -= d * u[1];
        }
        self.b -= d * self.a;
        self.s = if self.a > 0.0 {
            self.b * self.b / self.a
        } else {
            0.0
        };
    }

    /// The sums of rows that each held the value they are about: `X`,
    /// `B` and `S` are 0.
    fn flatten(&mut self) {
        self.x.fill([0.0; 2]);
        self.b = 0.0;
        self.s = 0.0;
    }

    fn new(f: usize, ls: bool) -> Self {
        Self {
            x: vec![[0.0; 2]; f],
            u: vec![[0.0; 2]; f],
            v: vec![[0.0; 2]; if ls { f } else { 0 }],
            a: 0.0,
            b: 0.0,
            q: 0.0,
            s: 0.0,
        }
    }
}

/// An exponentially weighted DFT per target; see the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spectral {
    pub(crate) cfg: SpectralCfg,
    sums: Vec<Sums>,
    /// The weight of every row before the next (hard rule 8).
    w_sum: f64,
    /// The last clock step's rotations, kept so an even clock takes no
    /// `sin` or `cos` a row: not state (recomputed to the same bits).
    #[serde(skip)]
    rot: Option<(u64, Vec<[f64; 2]>)>,
    /// Under a window, its ring and the sums' clock origin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    win: Option<SpectralWindow>,
    /// The window's view, kept so a row allocates nothing: not state.
    #[serde(skip)]
    view: ViewKept,
    /// Each target's anchor `r` under Lomb-Scargle with `detrend`: its sums
    /// are of `x − r` (the module docs, "A level"). Empty while every
    /// anchor is 0, which a state saved before it had the field holds, so
    /// such a state, and every series that never reaches a level, keeps
    /// its bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    anchors: Vec<f64>,
    /// Each target's count of its sums' roundings, `G = λ G + A` a learned
    /// row, under Lomb-Scargle with `detrend` and no window: `2G/A` is the
    /// count the level's tests read (the module docs, "A level"). Empty in
    /// every other model, which keeps its bytes; a state saved before it
    /// was kept loads with `G = A (n + 1)/2`, `n` Kish's rows (`loaded_count`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    counts: Vec<f64>,
    /// Without a window, each target's clock owed to its sums: rows that
    /// add nothing to them and do not decay them (a null target without a
    /// decay) leave them where they are, and the next row that does turns
    /// them once by the clock owed with its own step (the module docs, "A
    /// target's turn"). Written only while a turn is owed, so a state
    /// without it owes none and keeps its bytes.
    #[serde(default, skip_serializing_if = "owes_nothing")]
    owed: Vec<f64>,
    /// The rotations of the last turn owed and the bits of its clock, kept
    /// so a row allocates nothing and a turn of the same length (a target
    /// null on a regular pattern) takes no `sin` or `cos`: not state
    /// (recomputed to the same bits).
    #[serde(skip)]
    turn: (u64, Vec<[f64; 2]>),
    /// The next step reads the model as it stands
    /// ([`crate::OnlineModel::hold_settle`]): not state.
    #[serde(skip)]
    settle_held: bool,
}

/// A [`Spectral`]'s window: its rows in blocks, each block's sums
/// referred to its own origin on the clock, the clock of its first row
/// (the module docs). A closed block is turned once to the reference
/// origin, `e^{−2πi f (o − R)}` from `libm` on that difference, and added
/// to the total; no sum is turned row after row, so nothing compounds with
/// the stream's length. A block leaves whole once its first row is past the
/// window, so the window never keeps an older row; a block is closed and
/// the next begun on the cadence of `window_every` and
/// `max_rows_between_snapshots`, every row by default, which makes the edge
/// exact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SpectralWindow {
    /// The clock of the last learned row, summed from the steps.
    clock: f64,
    /// The reference origin the blocks are turned to: a block's origin,
    /// moved to the newest block's once it is two windows old, so the
    /// turns' differences stay within two windows.
    reference: f64,
    /// Whether a row exactly one window old is held (`closed = "both"`).
    closed_both: bool,
    /// The closed blocks' sums, turned to the reference and decayed to the
    /// clock, a running total written afresh whenever the reference moves.
    total: Vec<Sums>,
    total_w: f64,
    /// The schedule the blocks are begun on, kept as every windowed
    /// model's ring is ([`crate::Snapshots`]) with a block's bytes for each
    /// snapshot: its cadence, its edge's stamps, a new block once the open
    /// one's first row has left the window, and a refusing budget's
    /// overrun. The bank replays its shadow before a chunk, so a chunk that
    /// would take the blocks past a refusing budget is refused whole,
    /// before any row is learned.
    ring: crate::Snapshots<BlockMark>,
    /// A thinning budget, which the blocks are merged to.
    budget: Option<crate::WindowBudget>,
    /// The blocks, oldest first; the last is open.
    blocks: std::collections::VecDeque<Block>,
}

/// A run of rows of a window: its sums at its own origin, decayed to its
/// last row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Block {
    /// The clock of its first row, its origin, and of its last.
    origin: f64,
    last: f64,
    /// Its first row's stamp, its decayed clock held exactly: what the
    /// window's edge is decided on, as the ring beside it decides its own
    /// ([`crate::WindowClosed::has_left`]). The summed clock is not exact:
    /// a thousand steps of 0.1 s pass 100 s by an ulp, so a row exactly one
    /// window old fell outside the window on some rows and inside on
    /// others. `None` in a block made before it was kept, which goes on
    /// with the summed clock.
    #[serde(default)]
    stamp: Option<crate::Stamp>,
    rows: usize,
    /// The shared weight of its rows, and each target's sums.
    w: f64,
    sums: Vec<Sums>,
}

impl Block {
    fn bytes(&self) -> usize {
        8 * (6 + self.sums.iter().map(Sums::len).sum::<usize>())
    }
}

/// The window's view, kept so a row allocates nothing: not state.
#[derive(Debug, Default)]
struct ViewKept {
    sums: Vec<Sums>,
    w: f64,
    /// Whether `sums` and `w` hold the view; otherwise the live sums are
    /// read (no window).
    on: bool,
}

impl Clone for ViewKept {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for ViewKept {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Spectral {
    pub fn new(cfg: SpectralCfg) -> Result<Self, String> {
        cfg.validate()?;
        let (f, ls) = (cfg.frequencies.len(), cfg.lomb_scargle());
        let win = match cfg.window {
            Some(w) => Some(SpectralWindow {
                clock: 0.0,
                reference: 0.0,
                closed_both: false,
                total: Vec::new(),
                total_w: 0.0,
                ring: crate::Snapshots::with_cadence(w, cfg.cadence())?,
                budget: None,
                blocks: std::collections::VecDeque::new(),
            }),
            None => None,
        };
        Ok(Self {
            sums: (0..cfg.n_targets).map(|_| Sums::new(f, ls)).collect(),
            w_sum: 0.0,
            rot: None,
            win,
            view: ViewKept::default(),
            settle_held: false,
            anchors: Vec::new(),
            owed: vec![
                0.0;
                if cfg.window.is_none() {
                    cfg.n_targets
                } else {
                    0
                }
            ],
            turn: (0, Vec::new()),
            counts: vec![
                0.0;
                if cfg.counts_roundings() {
                    cfg.n_targets
                } else {
                    0
                }
            ],
            cfg,
        })
    }

    pub fn cfg(&self) -> &SpectralCfg {
        &self.cfg
    }

    /// The weight before the next row: inside the window under one.
    pub fn n_eff(&self) -> f64 {
        let mut view = ViewKept::default();
        self.view_into(&mut view);
        self.read_w(&view)
    }

    /// The bytes the state holds: `8 (4F + 3)` a target, `8 (6F + 4)`
    /// under Lomb-Scargle, `8 (6F + 5)` with `detrend` (its anchor) and
    /// `8 (6F + 6)` with it and no window (its count of roundings); 8 more
    /// a target without a window (its clock owed), and 8 shared.
    pub fn state_bytes(cfg: &SpectralCfg) -> u64 {
        let f = cfg.frequencies.len() as u64;
        let each = if cfg.lomb_scargle() {
            8 * (6 * f + 4 + u64::from(cfg.detrend) + u64::from(cfg.counts_roundings()))
        } else {
            8 * (4 * f + 3)
        } + 8 * u64::from(cfg.window.is_none());
        each.saturating_mul(cfg.n_targets as u64) + 8
    }

    /// The smallest determinant, as a share of `(CC + SS)² / 4`, at which
    /// the Lomb-Scargle fit's two columns count as spread: below it the
    /// rows' phases at the frequency have not covered a cycle enough to
    /// tell a cosine from a sine, and the power is withheld. A determinant
    /// that rounding alone leaves is about `1e-16` of it.
    pub const SPREAD: f64 = 1e-10;

    /// The Lomb-Scargle power of target `s` at frequency `k`; `None` where
    /// the fit is not determined (see [`Self::SPREAD`]) or the target has
    /// no spread of its own.
    fn ls_power(&self, s: &Sums, k: usize) -> Option<f64> {
        let a = s.a;
        let [c, sn] = s.u[k];
        let [yc, ys] = s.x[k];
        let [vr, vi] = s.v[k];
        let (mut cc, mut ss, mut cs) = (0.5 * (a + vr), 0.5 * (a - vr), 0.5 * vi);
        let (mut yc, mut ys, mut yy) = (yc, ys, s.s);
        if self.cfg.detrend {
            cc -= c * c / a;
            ss -= sn * sn / a;
            cs -= c * sn / a;
            yc -= s.b * c / a;
            ys -= s.b * sn / a;
            yy -= s.b * s.b / a;
        }
        let det = cc * ss - cs * cs;
        let scale = 0.25 * (cc + ss) * (cc + ss);
        // The target's own spread about its mean, held against the
        // rounding the subtraction `S − B²/A` leaves of its raw sum `S`: a
        // constant that is not a dyadic number leaves a few `ε·S`, positive
        // or not by chance, and a power read from it is noise.
        if !(det > Self::SPREAD * scale && yy > Self::SPREAD * s.s.abs()) {
            return None;
        }
        let explained = (ss * yc * yc - 2.0 * cs * yc * ys + cc * ys * ys) / det;
        let p = explained / yy;
        if p.is_finite() {
            return Some(p);
        }
        Self::ls_power_scaled(cc, ss, cs, yc, ys, yy, a)
    }

    /// Scaled fallback when `yc`/`ys` near `1e200` overflow `yc * yc` before
    /// dividing by `det * yy`, keeping normal-range outputs bit-identical.
    #[cold]
    #[inline(never)]
    fn ls_power_scaled(
        cc: f64,
        ss: f64,
        cs: f64,
        yc: f64,
        ys: f64,
        yy: f64,
        a: f64,
    ) -> Option<f64> {
        let mag = yc.abs().max(ys.abs());
        if !(mag > 0.0 && mag.is_finite() && a > 0.0 && a.is_finite() && yy.is_finite()) {
            return None;
        }
        let (cc_n, ss_n, cs_n) = (cc / a, ss / a, cs / a);
        let det_n = cc_n * ss_n - cs_n * cs_n;
        let scale_n = 0.25 * (cc_n + ss_n) * (cc_n + ss_n);
        if !det_n.is_finite() || det_n <= Self::SPREAD * scale_n {
            return None;
        }
        let (yc_n, ys_n) = (yc / mag, ys / mag);
        let num_n = ss_n * yc_n * yc_n - 2.0 * cs_n * yc_n * ys_n + cc_n * ys_n * ys_n;
        let q = (num_n / det_n) * ((mag / a) * (mag / yy));
        q.is_finite().then_some(q)
    }

    /// The rotation `e^{2πi f Δ}` of each frequency for a clock step `d`,
    /// written into `out` reusing its allocation.
    fn rotations_into(&self, d: f64, out: &mut Vec<[f64; 2]>) {
        out.clear();
        out.extend(
            self.cfg
                .frequencies
                .iter()
                .map(|f| rotation(std::f64::consts::TAU * f * d)),
        );
    }

    /// Target `j`'s sums as they are read: the window's view under one,
    /// the live sums otherwise.
    fn read_sums<'a>(&'a self, view: &'a ViewKept, j: usize) -> &'a Sums {
        if view.on {
            &view.sums[j]
        } else {
            &self.sums[j]
        }
    }

    /// The weight read with them (hard rule 8: inside the window under one).
    fn read_w(&self, view: &ViewKept) -> f64 {
        if view.on { view.w } else { self.w_sum }
    }

    /// The power at every frequency of the sums `s`, written into `out`.
    fn power_into(&self, s: &Sums, out: &mut [f64]) {
        if !(s.q > 0.0 && s.a > 0.0) {
            out.fill(f64::NAN);
            return;
        }
        if self.cfg.lomb_scargle() {
            for (k, slot) in out.iter_mut().enumerate() {
                *slot = self.ls_power(s, k).unwrap_or(f64::NAN);
            }
            return;
        }
        let m = if self.cfg.detrend { s.b / s.a } else { 0.0 };
        let scale = match self.cfg.scaling {
            SpectralScaling::Density => self.cfg.spacing / s.q,
            SpectralScaling::Spectrum => 1.0 / (s.a * s.a),
        };
        if !(s.q <= 1e150 && scale.is_finite() && scale > 0.0) {
            self.power_dft_slow(s, m, scale, out);
            return;
        }
        let nyq = self.cfg.nyquist();
        let mut acc = 0.0;
        for (((&f, xk), uk), slot) in self
            .cfg
            .frequencies
            .iter()
            .zip(&s.x)
            .zip(&s.u)
            .zip(out.iter_mut())
        {
            let re = xk[0] - m * uk[0];
            let im = xk[1] - m * uk[1];
            let c = if f == 0.0 || f == nyq { 1.0 } else { 2.0 };
            let v = c * (re * re + im * im) * scale;
            *slot = v;
            acc += v;
        }
        if !acc.is_finite() {
            self.power_dft_fixup(s, m, scale, out);
        }
    }

    /// Recompute only non-finite DFT bins with rescaling when `re*re + im*im`
    /// overflows (values near `w * y = 1e200`), leaving finite bins bit-identical.
    #[cold]
    #[inline(never)]
    fn power_dft_fixup(&self, s: &Sums, m: f64, _scale: f64, out: &mut [f64]) {
        let nyq = self.cfg.nyquist();
        for (k, &f) in self.cfg.frequencies.iter().enumerate() {
            if out[k].is_finite() {
                continue;
            }
            let re = s.x[k][0] - m * s.u[k][0];
            let im = s.x[k][1] - m * s.u[k][1];
            let c = if f == 0.0 || f == nyq { 1.0 } else { 2.0 };
            out[k] = self.power_dft_rescaled(s, re, im, c);
        }
    }

    /// Rescale `(re, im)` before squaring when `re * re + im * im` overflows
    /// (values near `w * y = 1e200`), keeping normal-range outputs bit-identical.
    #[cold]
    #[inline(never)]
    fn power_dft_rescaled(&self, s: &Sums, re: f64, im: f64, c: f64) -> f64 {
        let mag = re.abs().max(im.abs());
        if !(mag > 0.0 && mag.is_finite()) {
            return f64::NAN;
        }
        let inv = 1.0 / mag;
        let r = re * inv;
        let i = im * inv;
        let norm2 = r * r + i * i;
        let v = match self.cfg.scaling {
            SpectralScaling::Density => c * norm2 * ((mag / s.q) * mag * self.cfg.spacing),
            SpectralScaling::Spectrum => {
                let ratio = mag / s.a;
                c * norm2 * (ratio * ratio)
            }
        };
        if v.is_finite() { v } else { f64::NAN }
    }

    #[cold]
    #[inline(never)]
    fn power_dft_slow(&self, s: &Sums, m: f64, scale: f64, out: &mut [f64]) {
        let nyq = self.cfg.nyquist();
        for (k, &f) in self.cfg.frequencies.iter().enumerate() {
            let re = s.x[k][0] - m * s.u[k][0];
            let im = s.x[k][1] - m * s.u[k][1];
            let c = if f == 0.0 || f == nyq { 1.0 } else { 2.0 };
            let mag = re.abs().max(im.abs());
            let v = if mag > 1e150 {
                self.power_dft_rescaled(s, re, im, c)
            } else {
                let v = c * (re * re + im * im) * scale;
                if v.is_finite() { v } else { f64::NAN }
            };
            out[k] = v;
        }
    }

    fn read(&self, view: &ViewKept, out: &mut Step) {
        let f = self.cfg.frequencies.len();
        let len = self.cfg.n_targets * f;
        if out.pred.len() != len {
            out.pred.resize(len, f64::NAN);
        }
        out.n_eff = self.read_w(view);
        out.extra = None;
        for j in 0..self.cfg.n_targets {
            let s = self.read_sums(view, j);
            let dst = &mut out.pred[j * f..(j + 1) * f];
            if s.a >= self.cfg.min_weight {
                self.power_into(s, dst);
            } else {
                dst.fill(f64::NAN);
            }
        }
    }

    fn read_live(&self, out: &mut Step) {
        let f = self.cfg.frequencies.len();
        let len = self.cfg.n_targets * f;
        if out.pred.len() != len {
            out.pred.resize(len, f64::NAN);
        }
        out.n_eff = self.w_sum;
        out.extra = None;
        for (j, s) in self.sums.iter().enumerate() {
            let dst = &mut out.pred[j * f..(j + 1) * f];
            if s.a >= self.cfg.min_weight {
                self.power_into(s, dst);
            } else {
                dst.fill(f64::NAN);
            }
        }
    }

    /// The window's view written into `kept`: the closed blocks' running
    /// total at the reference origin, and the open block turned once to
    /// it. `kept.on` is false without a window.
    fn view_into(&self, kept: &mut ViewKept) {
        kept.on = false;
        let Some(win) = self.win.as_ref() else {
            return;
        };
        let (nf, ls) = (self.cfg.frequencies.len(), self.cfg.lomb_scargle());
        let ViewKept { sums, w, on } = kept;
        if sums.len() != self.sums.len() {
            *sums = (0..self.sums.len()).map(|_| Sums::new(nf, ls)).collect();
        }
        for s in sums.iter_mut() {
            s.zero();
        }
        for (out, t) in sums.iter_mut().zip(&win.total) {
            out.clone_from(t);
        }
        *w = win.total_w;
        *on = true;
        if win.ring.is_emptied() {
            // A read found no row inside the window (PLAN 688).
            *w = 0.0;
            for s in sums.iter_mut() {
                s.zero();
            }
            return;
        }
        if let Some(open) = win.blocks.back() {
            add_turned(sums, open, &self.cfg, open.origin - win.reference, 1.0, 1.0);
            *w += open.w;
        }
        *on = true;
    }

    /// The closed blocks' total written afresh: each turned once to the
    /// reference and decayed once from its last row to the clock. Under
    /// Lomb-Scargle with `detrend`, a target whose window is at a level
    /// ([`LEVEL`]) has every block moved to its mean first, and its anchor
    /// with them (the module docs, "A level").
    fn retotal(win: &mut SpectralWindow, cfg: &SpectralCfg, anchors: &mut Vec<f64>) {
        if cfg.lomb_scargle() && cfg.detrend {
            for j in 0..cfg.n_targets {
                let mut h = [0.0; 4];
                for blk in &win.blocks {
                    let g = cfg.decay.factor(win.clock - blk.last);
                    let t = &blk.sums[j];
                    h = [
                        h[0] + g * t.a,
                        h[1] + g * t.b,
                        h[2] + g * t.s,
                        h[3] + g * g * t.q,
                    ];
                }
                if let Some(m) = shift_due(h, None) {
                    for blk in &mut win.blocks {
                        blk.sums[j].shift(m);
                    }
                    let r = anchor_of(anchors, j) + m;
                    set_anchor(anchors, cfg.n_targets, j, r);
                }
            }
        }
        for t in &mut win.total {
            t.zero();
        }
        win.total_w = 0.0;
        let n = win.blocks.len().saturating_sub(1);
        for b in win.blocks.iter().take(n) {
            let g = cfg.decay.factor(win.clock - b.last);
            add_turned(&mut win.total, b, cfg, b.origin - win.reference, g, 1.0);
            win.total_w += g * b.w;
        }
    }

    /// One row learned under a window: the closed blocks' total decayed to
    /// it; the open block closed into the total and a new one begun on the
    /// cadence, or the open block decayed to the row; the row's term at its
    /// phase from its block's origin; the blocks past the window taken out.
    fn learn_windowed(&mut self, y: &[Option<f64>], d_clock: f64, lam: f64, weight: f64) {
        let (nf, ls) = (self.cfg.frequencies.len(), self.cfg.lomb_scargle());
        let width = self.cfg.window.expect("a window");
        self.w_sum = lam * self.w_sum + weight;
        let cfg = &self.cfg;
        let win = self.win.as_mut().expect("a window");
        let anchors = &mut self.anchors;
        if ls && cfg.detrend && weight > 0.0 {
            // The window's rows of one value meeting a row at a level: the
            // anchor moves to that value in the total and every block
            // (the module docs, "A level"); a spread under the guard that
            // the sums resolve is moved to its mean there, and one they
            // cannot give restarts the target. A spread the guard sees is
            // moved where the total is written afresh.
            for (j, v) in y.iter().enumerate() {
                let Some(v) = *v else { continue };
                let mut h = [0.0; 4];
                for t in win
                    .total
                    .get(j)
                    .into_iter()
                    .chain(win.blocks.back().map(|o| &o.sums[j]))
                {
                    h = [h[0] + t.a, h[1] + t.b, h[2] + t.s, h[3] + t.q];
                }
                let r = anchor_of(anchors, j);
                let decided = match anchor_move(h, None, v - r, lam, weight, false) {
                    Anchor::Keep => continue,
                    other => other,
                };
                let decided = if one_row_blocks(win, j) {
                    // Blocks of one row each hold it to an ulp: a spread
                    // among them is rebuilt about the window's mean, and
                    // rows of one value meet a row that departs only if it
                    // is off the value they hold (the module docs).
                    if let Some(m) = Self::blocks_apart(win, cfg, j) {
                        Self::rebuild(win, cfg, anchors, j, m);
                        continue;
                    }
                    let held = win
                        .blocks
                        .iter()
                        .rev()
                        .map(|b| &b.sums[j])
                        .find(|t| t.a > 0.0)
                        .map(|t| t.b / t.a);
                    if held.is_some_and(|hv| same_value(v - r, hv)) {
                        continue;
                    }
                    Anchor::Flat(decided.mean().expect("a move"))
                } else {
                    match decided {
                        Anchor::Flat(m) if Self::several_apart(win, cfg, j) => Anchor::Restart(m),
                        other => other,
                    }
                };
                let (m, act): (f64, fn(&mut Sums, f64)) = match decided {
                    Anchor::Keep => continue,
                    Anchor::Flat(m) => (m, |s, _| s.flatten()),
                    Anchor::Shift(m) => (m, Sums::shift),
                    Anchor::Restart(m) => (m, |s, _| s.zero()),
                };
                for t in win.total.iter_mut().skip(j).take(1) {
                    act(t, m);
                }
                for blk in &mut win.blocks {
                    act(&mut blk.sums[j], m);
                }
                set_anchor(anchors, cfg.n_targets, j, r + m);
            }
        }
        let bytes = block_bytes(cfg);
        let begin = win.blocks.is_empty() || win.ring.takes_next(win.clock, d_clock);
        let now = win.ring.next_at(win.clock, d_clock).stamp;
        win.ring.learn(&mut win.clock, d_clock, || BlockMark(bytes));
        let tau = win.clock;
        if win.total.len() != cfg.n_targets {
            win.total = (0..cfg.n_targets).map(|_| Sums::new(nf, ls)).collect();
        }
        for t in &mut win.total {
            t.decay(lam, lam * lam);
        }
        win.total_w *= lam;
        if begin {
            if let Some(closing) = win.blocks.back() {
                // Closed into the total: decayed by the row's factor to the
                // row, as the total was, and turned once to the reference.
                let d = closing.origin - win.reference;
                add_turned(&mut win.total, closing, cfg, d, lam, 1.0);
                win.total_w += lam * closing.w;
            } else {
                win.reference = tau;
            }
            win.blocks.push_back(Block {
                origin: tau,
                last: tau,
                stamp: Some(now),
                rows: 0,
                w: 0.0,
                sums: (0..cfg.n_targets).map(|_| Sums::new(nf, ls)).collect(),
            });
        }
        let open = win.blocks.back_mut().expect("a block");
        if !begin {
            open.w *= lam;
            for s in &mut open.sums {
                s.decay(lam, lam * lam);
            }
        }
        open.last = tau;
        open.rows += 1;
        open.w += weight;
        let since = tau - open.origin;
        for (j, s) in open.sums.iter_mut().enumerate() {
            let Some(x) = y[j].filter(|_| weight > 0.0) else {
                continue;
            };
            let x = x - anchor_of(anchors, j);
            let (wx, w) = (weight * x, weight);
            for (k, f) in cfg.frequencies.iter().enumerate() {
                let [c, sn] = if since == 0.0 {
                    [1.0, 0.0]
                } else {
                    rotation(std::f64::consts::TAU * f * since)
                };
                // The row at `since` past its block's origin: `e^{−2πi f since}`.
                s.x[k][0] += wx * c;
                s.x[k][1] -= wx * sn;
                s.u[k][0] += w * c;
                s.u[k][1] -= w * sn;
                if let Some(v) = s.v.get_mut(k) {
                    let [c2, s2] = if since == 0.0 {
                        [1.0, 0.0]
                    } else {
                        rotation(2.0 * std::f64::consts::TAU * f * since)
                    };
                    v[0] += w * c2;
                    v[1] -= w * s2;
                }
            }
            s.a += w;
            s.b += wx;
            s.q += w * w;
            if !s.v.is_empty() {
                s.s += wx * x;
            }
        }
        // A block leaves whole once its first row has left: taken out of
        // the total, decayed once and turned once as it went in.
        let closed = if win.closed_both {
            crate::WindowClosed::Both
        } else {
            crate::WindowClosed::Right
        };
        let (mut residue, mut gone) = (false, false);
        while win.blocks.len() > 1
            && win.blocks.front().is_some_and(|b| match b.stamp {
                Some(st) => closed.has_left(now, st, width),
                None => left(win.closed_both, tau - b.origin, width),
            })
        {
            let b = win.blocks.pop_front().expect("a block");
            let g = cfg.decay.factor(tau - b.last);
            add_turned(&mut win.total, &b, cfg, b.origin - win.reference, g, -1.0);
            win.total_w -= g * b.w;
            residue = residue || Self::left_a_residue(win, &b, g, cfg);
            gone = true;
        }
        if win.blocks.len() == 1 {
            // No closed block: the total is nothing, exactly.
            for t in &mut win.total {
                t.zero();
            }
            win.total_w = 0.0;
        }
        if gone {
            Self::level_at_cut(win, cfg, anchors);
        }
        // The reference moves to the open block once it is two windows
        // old, and the total is written afresh at it: what the subtractions
        // left in it goes, so nothing grows with the stream.
        if tau - win.reference > 2.0 * width {
            win.reference = win.blocks.back().expect("a block").origin;
            Self::retotal(win, cfg, anchors);
        } else if residue && win.blocks.len() > 1 {
            // A block that left a residue past [`RESIDUE`]: the total
            // afresh now, not when the reference next moves.
            #[cfg(test)]
            RESIDUE_RETOTALS.with(|c| c.set(c.get() + 1));
            Self::retotal(win, cfg, anchors);
        }
        if Self::enforce(win, cfg) {
            Self::retotal(win, cfg, anchors);
        }
    }

    /// After blocks have left the window: a Lomb-Scargle `detrend` target
    /// that the rows kept hold at a level, with a spread under the guard
    /// that their sums resolve ([`Held::Spread`]), is moved to its mean in
    /// the total and every block, and its anchor with it, so the read at
    /// the cut is of that spread (the module docs, "A level"). A window
    /// whose rows before a jump have just left is the case.
    fn level_at_cut(win: &mut SpectralWindow, cfg: &SpectralCfg, anchors: &mut Vec<f64>) {
        if !(cfg.lomb_scargle() && cfg.detrend) {
            return;
        }
        for j in 0..cfg.n_targets {
            let mut h = [0.0; 4];
            for t in win
                .total
                .get(j)
                .into_iter()
                .chain(win.blocks.back().map(|o| &o.sums[j]))
            {
                h = [h[0] + t.a, h[1] + t.b, h[2] + t.s, h[3] + t.q];
            }
            if !under_the_guard(h) {
                continue;
            }
            if one_row_blocks(win, j) {
                // Blocks of one row each that hold rows apart: the window
                // rebuilt about its mean, exactly.
                if let Some(m) = Self::blocks_apart(win, cfg, j) {
                    Self::rebuild(win, cfg, anchors, j, m);
                }
                continue;
            }
            let Some(m) = resolved_under_guard(h) else {
                continue;
            };
            for t in win.total.iter_mut().skip(j).take(1) {
                t.shift(m);
            }
            for blk in &mut win.blocks {
                blk.sums[j].shift(m);
            }
            let r = anchor_of(anchors, j) + m;
            set_anchor(anchors, cfg.n_targets, j, r);
        }
    }

    /// Whether block `b`, decayed by `g`, left the total a residue past
    /// [`RESIDUE`] times what the window keeps, the total and the open
    /// block (the module docs, "A large value leaving"): by any target's
    /// `Σ a`, `Σ a²` or, under Lomb-Scargle, `Σ a x²`, the last against the
    /// window's spread about its mean where it has one. A target with no
    /// row in the block left nothing.
    fn left_a_residue(win: &SpectralWindow, b: &Block, g: f64, cfg: &SpectralCfg) -> bool {
        let open = win.blocks.back().expect("a block");
        (0..cfg.n_targets).any(|j| {
            let gone = &b.sums[j];
            if gone.a.is_nan() || gone.a <= 0.0 {
                return false;
            }
            let (t, o) = (win.total.get(j), &open.sums[j]);
            let kept = |f: fn(&Sums) -> f64| t.map_or(0.0, f) + f(o);
            let (a, q) = (kept(|s| s.a), kept(|s| s.q));
            if leaves_residue(g * gone.a, a) || leaves_residue(g * g * gone.q, q) {
                return true;
            }
            if !cfg.lomb_scargle() {
                return false;
            }
            let (bb, ss) = (kept(|s| s.b), kept(|s| s.s));
            let yy = ss - bb / a * bb;
            let rest = if yy > Self::SPREAD * ss { yy } else { ss };
            leaves_residue(g * gone.s, rest)
        })
    }

    /// Hold the blocks to the budget: past a thinning one, adjacent closed
    /// blocks merge in pairs from the newest back, the younger turned once
    /// to the older's origin, an odd oldest one dropped, and the cadence
    /// doubles; past a refusing one, the overrun
    /// is recorded and the open block takes every row after it. Whether
    /// any merged.
    fn enforce(win: &mut SpectralWindow, cfg: &SpectralCfg) -> bool {
        let Some(budget) = win.budget else {
            return false;
        };
        let limit = budget.mib() * 1024.0 * 1024.0;
        let bytes = |w: &SpectralWindow| w.blocks.iter().map(Block::bytes).sum::<usize>();
        let held = bytes(win);
        if held as f64 <= limit {
            return false;
        }
        let mut merged_any = false;
        match budget {
            // The ring records a refusing budget's overrun.
            crate::WindowBudget::Refuse(_) => {}
            crate::WindowBudget::Thin(_) => {
                while bytes(win) as f64 > limit && win.blocks.len() > 2 {
                    // Paired from the newest closed block back, as the
                    // ring keeps its newest snapshot and every second one
                    // before it: with an odd count the oldest block's start
                    // is the one not kept, so its rows leave (the total is
                    // written afresh after).
                    let open = win.blocks.pop_back().expect("a block");
                    let mut merged = std::collections::VecDeque::new();
                    while let Some(b) = win.blocks.pop_back() {
                        if let Some(mut a) = win.blocks.pop_back() {
                            merge(&mut a, &b, cfg);
                            merged.push_front(a);
                        }
                    }
                    merged.push_back(open);
                    win.blocks = merged;
                    merged_any = true;
                }
            }
        }
        merged_any
    }

    /// One row learned under decay `lam`, its weight `weight`, with each
    /// frequency's rotation `rot` for the row's clock step `d`.
    pub(crate) fn learn(
        &mut self,
        y: &[Option<f64>],
        lam: f64,
        weight: f64,
        d: f64,
        rot: &[[f64; 2]],
    ) {
        self.w_sum = lam * self.w_sum + weight;
        let anchoring = self.cfg.lomb_scargle() && self.cfg.detrend;
        let n = self.sums.len();
        for (j, s) in self.sums.iter_mut().enumerate() {
            let mut xj = y[j].filter(|_| weight > 0.0);
            // A row that adds nothing and does not decay leaves the sums
            // as they are: the turn is owed to the next row that does.
            if xj.is_none()
                && lam == 1.0
                && let Some(o) = self.owed.get_mut(j)
            {
                *o += d;
                continue;
            }
            let rot = match self.owed.get_mut(j) {
                Some(o) if *o != 0.0 => {
                    let total = std::mem::take(o) + d;
                    let (key, turn) = &mut self.turn;
                    if *key != total.to_bits() || turn.len() != self.cfg.frequencies.len() {
                        *key = total.to_bits();
                        turn.clear();
                        turn.extend(
                            self.cfg
                                .frequencies
                                .iter()
                                .map(|f| rotation(std::f64::consts::TAU * f * total)),
                        );
                    }
                    &turn[..]
                }
                _ => rot,
            };
            if anchoring && let Some(v) = xj {
                // The row's value about the target's anchor, moved first
                // where the sums are at a level (the module docs).
                let r = anchor_of(&self.anchors, j);
                let g = self.counts.get(j).copied();
                match live_move(s, g, v - r, lam, weight) {
                    Anchor::Keep => {}
                    Anchor::Flat(m) => {
                        s.flatten();
                        set_anchor(&mut self.anchors, n, j, r + m);
                    }
                    Anchor::Shift(m) => {
                        s.shift(m);
                        set_anchor(&mut self.anchors, n, j, r + m);
                    }
                    Anchor::Restart(m) => {
                        s.zero();
                        if let Some(g) = self.counts.get_mut(j) {
                            *g = 0.0;
                        }
                        set_anchor(&mut self.anchors, n, j, r + m);
                    }
                }
                xj = Some(v - anchor_of(&self.anchors, j));
            }
            let (wx, w) = xj.map_or((0.0, 0.0), |v| (weight * v, weight));
            for ((&[c, si], x), u) in rot.iter().zip(s.x.iter_mut()).zip(s.u.iter_mut()) {
                let [xr, xi] = *x;
                let [ur, ui] = *u;
                *x = [lam * (c * xr - si * xi) + wx, lam * (c * xi + si * xr)];
                *u = [lam * (c * ur - si * ui) + w, lam * (c * ui + si * ur)];
            }
            // Twice the frequency: the rotation squared (Lomb-Scargle only).
            if !s.v.is_empty() {
                for (&[c, si], v) in rot.iter().zip(s.v.iter_mut()) {
                    let (c2, s2) = (c * c - si * si, 2.0 * c * si);
                    let [vr, vi] = *v;
                    *v = [lam * (c2 * vr - s2 * vi) + w, lam * (c2 * vi + s2 * vr)];
                }
                s.s = lam * s.s + wx * xj.unwrap_or(0.0);
            }
            s.a = lam * s.a + w;
            s.b = lam * s.b + wx;
            s.q = lam * lam * s.q + w * w;
            // A row that adds to the sums or decays them rounds them, at
            // their size: one that does neither leaves them as they were.
            if let Some(g) = self.counts.get_mut(j)
                && (w > 0.0 || lam != 1.0)
            {
                *g = lam * *g + s.a;
            }
        }
    }

    /// Each target's power at every frequency after the last row, `F` each.
    pub fn powers(&self) -> Vec<Vec<f64>> {
        let f = self.cfg.frequencies.len();
        let mut view = ViewKept::default();
        self.view_into(&mut view);
        (0..self.cfg.n_targets)
            .map(|j| {
                let mut v = vec![f64::NAN; f];
                self.power_into(self.read_sums(&view, j), &mut v);
                v
            })
            .collect()
    }
}

/// Whether a row `age` clock units old has left a window of `width`: a
/// row exactly `width` old has under `closed = "right"`, and not under
/// `"both"`.
/// A block as its window's schedule holds it: its bytes, which the budget
/// counts. No numbers: the block's sums are kept beside the schedule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlockMark(usize);

impl crate::Footprint for BlockMark {
    fn footprint(&self) -> usize {
        self.0
    }
}

impl crate::Pack for BlockMark {
    fn pack(&self, out: &mut crate::Packer) {
        out.dim(self.0);
    }

    fn unpack(from: &mut crate::Unpacker<'_>) -> Self {
        BlockMark(from.dim())
    }

    /// The same bytes: they are the shape.
    fn refill(&mut self, _: &mut crate::Unpacker<'_>) {}
}

/// A block's bytes: its origin, its last row, its rows and its weight, and
/// each target's sums.
fn block_bytes(cfg: &SpectralCfg) -> usize {
    let f = cfg.frequencies.len();
    let fv = if cfg.lomb_scargle() { f } else { 0 };
    8 * (6 + cfg.n_targets * (4 * f + 2 * fv + 4))
}

fn left(both: bool, age: f64, width: f64) -> bool {
    if both { age > width } else { age >= width }
}

/// `src`'s sums turned by `e^{−iω d}` (`V` by `e^{−2iω d}`), each from
/// `libm` on `d` itself, times `g`, added to `dst` with `sign`.
fn add_turned(dst: &mut [Sums], src: &Block, cfg: &SpectralCfg, d: f64, g: f64, sign: f64) {
    let ls = cfg.lomb_scargle();
    for (k, f) in cfg.frequencies.iter().enumerate() {
        let [c, sn] = rotation(std::f64::consts::TAU * f * d);
        let [c2, s2] = if ls {
            rotation(2.0 * std::f64::consts::TAU * f * d)
        } else {
            [1.0, 0.0]
        };
        let t = |z: [f64; 2], c: f64, sn: f64| {
            let m = sign * g;
            [m * (c * z[0] + sn * z[1]), m * (c * z[1] - sn * z[0])]
        };
        for (out, bs) in dst.iter_mut().zip(&src.sums) {
            let (x, u) = (t(bs.x[k], c, sn), t(bs.u[k], c, sn));
            out.x[k] = [out.x[k][0] + x[0], out.x[k][1] + x[1]];
            out.u[k] = [out.u[k][0] + u[0], out.u[k][1] + u[1]];
            if let (Some(o), Some(&v)) = (out.v.get_mut(k), bs.v.get(k)) {
                let v = t(v, c2, s2);
                *o = [o[0] + v[0], o[1] + v[1]];
            }
        }
    }
    let m = sign * g;
    for (out, bs) in dst.iter_mut().zip(&src.sums) {
        out.a += m * bs.a;
        out.b += m * bs.b;
        out.q += m * g * bs.q;
        out.s += m * bs.s;
    }
}

/// `b`, the younger, merged into `a`: `a` decayed once to `b`'s last row,
/// `b` turned once to `a`'s origin, `e^{−iω(o_b − o_a)}` from `libm` on the
/// difference.
fn merge(a: &mut Block, b: &Block, cfg: &SpectralCfg) {
    let g = cfg.decay.factor(b.last - a.last);
    let d = b.origin - a.origin;
    a.w = g * a.w + b.w;
    for (sa, sb) in a.sums.iter_mut().zip(&b.sums) {
        sa.decay(g, g * g);
        for (k, f) in cfg.frequencies.iter().enumerate() {
            let [c, sn] = rotation(std::f64::consts::TAU * f * d);
            let t = |z: [f64; 2], c: f64, sn: f64| [c * z[0] + sn * z[1], c * z[1] - sn * z[0]];
            let (x, u) = (t(sb.x[k], c, sn), t(sb.u[k], c, sn));
            sa.x[k] = [sa.x[k][0] + x[0], sa.x[k][1] + x[1]];
            sa.u[k] = [sa.u[k][0] + u[0], sa.u[k][1] + u[1]];
            if let (Some(v), Some(&vb)) = (sa.v.get_mut(k), sb.v.get(k)) {
                let [c2, s2] = rotation(2.0 * std::f64::consts::TAU * f * d);
                let z = t(vb, c2, s2);
                *v = [v[0] + z[0], v[1] + z[1]];
            }
        }
        sa.a += sb.a;
        sa.b += sb.b;
        sa.q += sb.q;
        sa.s += sb.s;
    }
    a.last = b.last;
    a.rows += b.rows;
}

impl OnlineModel for Spectral {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): before any row is learned, its warm-up; after, a period the rows do not yet identify.
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        let reason = if out.n_eff > 0.0 {
            crate::Reason::NotIdentified
        } else {
            crate::Reason::WarmRows
        };
        out.withhold_nan(reason);
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        // The window cut at this row's stamp (PLAN 688), unless the stream
        // has brought it there.
        if !std::mem::take(&mut self.settle_held) {
            self.settle_for_step(d_clock);
        }
        // The power before the row (out of sample, hard rule 2).
        if self.win.is_some() {
            let mut view = std::mem::take(&mut self.view);
            self.view_into(&mut view);
            self.read(&view, out);
            self.view = view;
            let lam = self.cfg.decay.factor(d_clock);
            self.learn_windowed(y, d_clock, lam, weight);
            return;
        }
        self.read_live(out);
        let lam = self.cfg.decay.factor(d_clock);
        let key = d_clock.to_bits();
        let (prev_key, mut rot) = match self.rot.take() {
            Some((k, v)) => (k, v),
            None => (key.wrapping_add(1), Vec::new()),
        };
        if prev_key != key || rot.len() != self.cfg.frequencies.len() {
            self.rotations_into(d_clock, &mut rot);
        }
        self.learn(y, lam, weight, d_clock, &rot);
        self.rot = Some((key, rot));
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(copy) = self
            .next_stamp(d_clock)
            .and_then(|now| self.copy_read_at(now))
        {
            return copy.predict_settled(x, d_clock);
        }
        self.predict_settled(x, d_clock)
    }

    fn settle(&mut self, stamp: crate::Stamp) {
        self.settle_at(stamp);
    }

    fn settle_step(&mut self, d_clock: f64) {
        self.settle_for_step(d_clock);
    }

    fn hold_settle(&mut self) {
        self.settle_held = true;
    }

    fn read_copy_at(&self, stamp: crate::Stamp) -> Option<Self> {
        self.copy_read_at(stamp)
    }

    fn window_emptied(&self) -> bool {
        self.emptied()
    }

    fn read_key_at(&self, stamp: crate::Stamp) -> Option<crate::CutKey> {
        self.cut_key(stamp)
    }

    fn read_key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        self.cut_key_holds(stamp, key)
    }

    fn predict_settled_into(&self, x: &[f64], _y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        *out = self.predict_settled(x, d_clock);
    }

    /// A break: the phase across it is unknown, so each target's sums go;
    /// the shared weight stays.
    fn clear_lags(&mut self) {
        for s in &mut self.sums {
            s.zero();
        }
        self.counts.fill(0.0);
        self.owed.fill(0.0);
        // Every block's sums under a window: what is read afterwards is
        // the rows after the break, the shared weight kept.
        if let Some(win) = self.win.as_mut() {
            for b in &mut win.blocks {
                b.sums.iter_mut().for_each(Sums::zero);
            }
            win.total.iter_mut().for_each(Sums::zero);
        }
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        let mut view = ViewKept::default();
        self.view_into(&mut view);
        out.clear();
        out.extend((0..self.sums.len()).map(|j| self.read_sums(&view, j).a));
        true
    }

    fn set_window_budget(&mut self, budget: Option<crate::WindowBudget>) {
        if let Some(win) = self.win.as_mut() {
            win.budget = budget;
            win.ring.set_budget(budget);
            if Self::enforce(win, &self.cfg) {
                Self::retotal(win, &self.cfg, &mut self.anchors);
            }
        }
    }

    fn set_window_closed(&mut self, closed: crate::WindowClosed) {
        if let Some(win) = self.win.as_mut() {
            win.closed_both = closed == crate::WindowClosed::Both;
            win.ring.set_closed(closed);
        }
    }

    fn stamp_next(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.ring.stamp_next(stamp);
        }
        // The row about to be read: the window is cut at its stamp (PLAN
        // 688), so what is read of the model from here is the row's read.
        self.settle_at(stamp);
    }

    fn window_over_budget(&self) -> Option<(usize, crate::Cadence)> {
        self.win.as_ref()?.ring.over_budget()
    }

    fn window_shadow(&self) -> Option<crate::WindowShadow> {
        let win = self.win.as_ref()?;
        let bytes = block_bytes(&self.cfg);
        Some(crate::WindowShadow::new(win.clock, &win.ring, || {
            BlockMark(bytes)
        }))
    }

    fn window_bytes(&self) -> u64 {
        self.win.as_ref().map_or(0, |w| w.ring.bytes() as u64)
    }

    fn window_could_refuse(&self, rows: usize) -> bool {
        let bytes = block_bytes(&self.cfg);
        self.win
            .as_ref()
            .is_some_and(|win| win.ring.could_refuse(rows, || BlockMark(bytes)))
    }

    fn state(&self) -> State {
        State::new(ModelState::Spectral(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Spectral(m) => {
                let m = (**m).clone();
                crate::model::check_cfg("spectral", m.cfg.validate())?;
                let f = m.cfg.frequencies.len();
                let fv = if m.cfg.lomb_scargle() { f } else { 0 };
                let per = 4 * f + 2 * fv + 4;
                let shaped = m.sums.len() == m.cfg.n_targets
                    && m.sums
                        .iter()
                        .all(|s| s.x.len() == f && s.u.len() == f && s.v.len() == fv)
                    && m.win.is_some() == m.cfg.window.is_some()
                    && m.win.as_ref().is_none_or(|w| {
                        // Each of `x`, `u` and `v` by its own length, as the
                        // live sums are: a block's summed length passed with
                        // `x` of `2F` and `u` empty, which a read indexes.
                        let each = |s: &Sums| s.x.len() == f && s.u.len() == f && s.v.len() == fv;
                        (w.total.is_empty() || w.total.len() == m.cfg.n_targets)
                            && w.total.iter().all(|s| s.len() == per && each(s))
                            && w.blocks.iter().all(|b| {
                                b.sums.len() == m.cfg.n_targets
                                    && b.sums.iter().all(|s| s.len() == per && each(s))
                            })
                    });
                if !shaped {
                    return Err(crate::model::damaged(
                        "spectral",
                        "its sums have the wrong shape",
                    ));
                }
                // Anchors only where the read does not see them, one a
                // target, each a number.
                let anchored = m.anchors.is_empty()
                    || (m.cfg.lomb_scargle()
                        && m.cfg.detrend
                        && m.anchors.len() == m.cfg.n_targets
                        && m.anchors.iter().all(|r| r.is_finite()));
                if !anchored {
                    return Err(crate::model::damaged(
                        "spectral",
                        "its anchors are not one finite number a target under lomb_scargle \
                         with detrend",
                    ));
                }
                let mut m = m;
                m.load_counts()?;
                m.load_owed()?;
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "spectral",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_targets * self.cfg.frequencies.len()
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod level_tests;

#[cfg(test)]
mod anchor_tests;

#[cfg(test)]
mod zone_tests;

#[cfg(test)]
mod count_tests;

#[cfg(test)]
mod turn_tests;

#[cfg(test)]
mod power_tests;

#[cfg(test)]
mod window_tests;

#[cfg(test)]
mod model_tests;

mod settle;

mod zones;
use zones::{one_row_blocks, under_the_guard};
