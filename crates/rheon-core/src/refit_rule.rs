//! The adaptive refit's rule: when a refit of a target's first rows, tried at
//! each doubling of its buffer, is determined by its rows and may be handed
//! to the stream. One rule for every model that refits its first rows by
//! default: `glm`, `expectile`, `huber`, `quantile` and `sgd(loss =
//! "huber")` (docs/PLAN.md tasks 587 and 751).
//!
//! **Where it is tried.** A target's buffer is first tried at `max(2k, 16)`
//! learned rows ([`first_check`]), `k` the fit's coefficients, then at each
//! doubling ([`next_check`]), and last at the rows the state's
//! `max_state_bytes` holds (*The room*, below). The
//! first try's place only bounds the cost of the tries: no try commits on
//! fewer rows than the rule below allows, and the doubling moves the try
//! that does by at most a factor of 2. Sixteen is `1 / H_CUT`, the fewest
//! rows whose leverages can all be at the cut.
//!
//! **What it reads.** At the try's converged fit, with `c_i` the weight row
//! `i` carries in it (its decayed weight times the fit's own weight of it)
//! and `X̃` the rows' features about their `c`-weighted means beside an
//! intercept:
//!
//! ```text
//! h_i    = c_i (1/Σc + d_i'(Σ c d d')⁻¹ d_i)    each row's leverage, d_i = x_i − x̄
//! edf    = Σ h_i                                  the fit's degrees of freedom
//! n_kish = (Σ c)² / Σ c²                          the rows' Kish count
//! ```
//!
//! and commits where every leverage is at most [`H_CUT`] (1/16), or at most
//! one row in 20 is above half of it, and `n_kish ≥ edf / H_CUT`. A leverage
//! of 1/16 is a standard error of the row's fitted value a quarter of its
//! noise, and a leave-one-out variance inflation `1/(1 − h)` of at most
//! 16/15: no row decides the fit, and the rows are 16 a degree of freedom.
//! The ridge is read only where the rows cannot determine a slope (a
//! feature constant over them, or features collinear over them): elsewhere
//! it holds each slope as much at every later row as at the try, so a
//! leverage small for its sake says nothing of the rows.
//!
//! **For an M-estimate** (`huber`, `quantile`, `sgd(loss = "huber")`) the
//! weights are the rows' decayed weights alone, and each leverage is read
//! at the estimate's variance per row of information in units of its
//! noise, `ρ`, the Kish count at `1/ρ` of itself ([`leverage`]'s `rho`;
//! [`crate::huber_refit::try_settled`] says what `ρ` is for each loss). A
//! least-squares fit has `ρ = 1`; an M-estimate's is above 1 by its
//! efficiency loss and by its outliers, which it reads as rows of no
//! information: the rule then asks the standard error of the estimate's own
//! fitted value to be a quarter of the noise, as it asks of a likelihood's.
//! The IRLS weights in place of `ρ` (a row's information at its
//! M-weight, the outliers' near 0) give the leverages of the inliers alone,
//! which a share of outliers raises by only its inverse: measured at 20%
//! one-sided outliers, five features, 2,000 rows and 40 seeds, they settled
//! earlier and left 15 streams more than 0.05 in slope from statsmodels'
//! `RLM`, the worst by 0.35, where `ρ` leaves 13, the worst by 0.13. An
//! M-estimate's try passes a second test too, which `glm` and `expectile`
//! do not take: its rows before and since the last try, fit apart, agree
//! ([`crate::refit_agree`]).
//!
//! **Under decay** the rows held fade as new ones come, and the Kish count
//! stops growing: a try commits too where the rows held at the last try
//! keep at most [`DECAY_PLATEAU_KEPT`] of their weight, the fade spread
//! over the rows since that try ([`plateaued`]).
//!
//! **The replay** (docs/PLAN.md task 815), `glm` and `expectile`. The
//! rules above read the rows, not what the one-pass recursion makes of
//! them. The one pass holds each row at a weight read at the fit before it
//! (`glm`'s Fisher weight, the expectile's side), and where the order of
//! the rows tells of their targets -- a piece of survival time that ends
//! in an event is known before the same piece of a survivor, a label comes
//! later for one outcome than another -- the fits those were read at are
//! off by the stream's edge, and the gap lasts (the hazard-model how-to's
//! survival stream ended 3.5 standard errors from statsmodels' fit of the
//! same rows on one coefficient, 0.02 shuffled). So a try commits only
//! where its replay passes: the one pass run from the last try's installed
//! fit, `b_rec` -- what a commit there would have left -- against the try's
//! own batch fit `b`,
//!
//! ```text
//! L² = (b_rec − b)'(I + P)(b_rec − b) / φ
//! glm         I = Σ c x̃x̃'       φ = u (1 under Poisson, binomial, negative binomial; Pearson's otherwise)
//! expectile   I = Σ v a x̃x̃'     φ = Σ v² a² r² / Σ v a           a the side's weight
//! ```
//!
//! at most [`REPLAY_CUT`]: `φ (I + P)⁻¹` is the batch fit's variance, so
//! `L` is the largest gap in any direction in its own standard errors
//! ([`replay`]), and a factor on every weight moves no `L` (`u = Σ v²/Σ v`,
//! the weights' own size). The expectile's equations `Σ v a r x̃ = P b`
//! are an M-estimate's with `ψ = a r` and `ψ' = a`; its sandwich is
//! `A⁻¹ (Σ v² ψ² x̃x̃') A⁻¹`, and with `v ψ²` read apart from `x̃` it is
//! `φ A⁻¹`. The first try has no last try and does not commit. The replay
//! reads the damage a commit would do rather than whether the rows are
//! exchangeable and costs a quadratic form a try; it reads `k`
//! coefficients' gap jointly, so a wide fit waits longer (106
//! coefficients: 2.8, 1.8, 0.90 and 0.29 at 424 to 3,392 rows). It reads
//! the last doubling, not the future: a stream whose order turns only
//! after a commit is not caught.
//!
//! *At the decay's plateau* ([`plateaued`]) the replay holds nothing back.
//! The rows of the last try then keep at most 7.5% of their weight, so the
//! one pass run since has all but forgotten the fit it started from:
//! `b_rec` is the one pass's own lag behind the decayed batch fit, and a
//! commit's start fades as that try's did, leaving the same lag. Where that
//! lag sits past the cut on an exchangeable stream the replay never passed,
//! and the buffer slid for the stream's life at about twice the one pass's
//! cost a row: `expectile(0.9)` of 20 features under a half-life of 160
//! rows read 0.40 to 0.69 at every doubling to 43,008 rows, of 60 features
//! under 800 rows 0.27 to 0.42 to 31,232. A later commit buys nothing
//! there: under 800 rows the 20-feature one pass stood 0.15 to 0.20 of a
//! standard error from the decayed batch fit at 6,000 and 8,000 rows
//! whether it committed at the room (1,474 rows) or a doubling later.
//!
//! **The room.** Where the buffer fills the room `max_state_bytes` gives it
//! with no replay passed, `glm` (under a link defined at 0) and `expectile`
//! slide: the oldest quarter of the room ([`slide_block`]) is frozen at the
//! room's batch fit as the quadratic that stands for those rows' loss
//! there, and freed, the frozen sums kept within the room ([`frozen_rows`]),
//! and the next try at a doubling whose replay passes commits. The target
//! is said once by the bank and counted in `summary()`'s `refit_at_room`.
//!
//! **Not the M-estimates.** `huber` and `quantile` read no replay. The same
//! derivation gives theirs (`I = Σ v z z'`, `φ = u ρ S²` from the sandwich
//! with `ψ²` read apart from `z`), but measured without a slide it bought
//! nothing and cost: on `t(4)` streams whose positive residuals came 10 to
//! 1,000 rows late it left every fit where it was, while on the oracle
//! grids' heavy-tailed streams in no order it reached the room unpassed and
//! moved their worst gaps to the batch fit 5% to 8% the wrong way. A slide
//! for them waits on a form for their scale, a median of the rows held
//! that no sum keeps (docs/PLAN.md task 823).

//! **Portability.** [`plateaued`] calls `libm::pow` for `kept^0.65` (case 1:
//! a comparison at the rounding decides a discrete commit outcome).

/// The leverage cut (`h ≤ 1/16`; equivalently a standard error of the
/// fitted value of a quarter of the row's noise, a leave-one-out variance
/// inflation of at most 16/15, and the Kish count at least 16 a degree of
/// freedom).
pub(crate) const H_CUT: f64 = 0.0625;

/// The fewest learned rows of a first try: `1 / H_CUT`, the fewest whose
/// leverages, summing to the coefficients, can all be at the cut beside
/// one coefficient.
pub(crate) const MIN_INIT: u32 = 16;

/// The share of their weight the rows held at the last try keep, at or
/// under which the buffer has plateaued: more rows add little to what it
/// holds, since the rows already in it fade as fast as new ones come. A
/// doubling of rows of the same weight raises the Kish count by
/// `(1 + D)²/(1 + D²)` where the older half keeps `D` of its weight; the
/// 15% growth this was first written as is `D ≤ 0.075`. It is read from the
/// decay itself, which no weight moves: with no decay it is 1 and the
/// buffer never plateaus, whatever the weights.
pub(crate) const DECAY_PLATEAU_KEPT: f64 = 0.075;

/// The exponent on `kept` in [`plateaued`]: `kept_mid >= kept^0.65`, so the
/// elapsed clock since the midpoint is at most `65%` of the elapsed clock
/// since the last try (`T_2 <= (0.65 / 0.35) T_1 ≈ 1.86 T_1`). Under a
/// regular clock `kept_mid = kept^0.5`; under a stationary irregular clock
/// (exponential or lognormal arrivals), `T_2 / (T_1 + T_2)` has median `0.5`,
/// so `kept^0.5` rejected roughly half of tries, whereas `kept^0.65` passes
/// `>= 98%` while still rejecting a late gap of `>= 2` half-lives on a
/// regular clock or `>= 3` half-lives on an exponential clock.
pub(crate) const DECAY_PLATEAU_EXPONENT: f64 = 0.65;

/// Whether the buffer has plateaued under its decay: the rows held at the
/// last try keep `kept` of their weight, at most [`DECAY_PLATEAU_KEPT`],
/// and the fade is spread over the rows since that try rather than caused
/// by a late gap: the row midway through them keeps `kept_mid`, at least
/// `kept^0.65` ([`DECAY_PLATEAU_EXPONENT`]). A gap of a few half-lives just
/// before a try fades every earlier row at once, and the try would commit
/// on the few rows after it, whatever they were (review 2.2 A, B4: `huber`,
/// a gap of 20 half-lives eight rows before the try at 256, committed in 14
/// streams of 20 on 8 effective rows, the slope 0.217 off at row 2,048
/// against 0.042). There the try reads its other rules.
pub(crate) fn plateaued(kept: f64, kept_mid: f64) -> bool {
    kept <= DECAY_PLATEAU_KEPT && kept_mid >= libm::pow(kept, DECAY_PLATEAU_EXPONENT)
}

/// The learned row, counted from 0, midway through the rows from a try at
/// `tried` learned rows to the next, at `2 tried`: `tried + tried / 2`,
/// [`plateaued`]'s `kept_mid` row. A try at the room between doublings
/// reads no plateau, and the doublings past the room are not held to it, so
/// every try that reads the plateau is at `2 tried`. A model that keeps the
/// share as a running number (`glm`, `expectile`) ages its `kept_mid` once
/// its buffer holds more rows than this.
pub(crate) fn midway(tried: u32) -> u32 {
    tried.saturating_add(tried / 2)
}

/// **A history of less than one row.** Whether the rows that taught a
/// target, aged by the decay of the row about to teach it, weigh less than
/// one of their own: `held < mean_weight`, `held = λ W` (`W` the decayed
/// weight of those rows before the row, `λ` the row's decay) and
/// `mean_weight` their decayed mean weight `m` ([`crate::own_size`]), 1 at
/// weights of 0 and 1. Read on a row that teaches the target, after the
/// row's prediction and before its decay is applied.
///
/// A fit that has kept less than one row of weight is a fit of nothing:
/// every reason the start guards its first rows -- a scale not yet
/// estimated, one row owning the fit, a step that runs away or sticks --
/// holds again, and the start's guards are off. `ordinal` starts again on
/// such a row as a new stream starts, its refit of the first rows armed
/// again, and `glm` holds its features' scales at one row's memory and goes
/// on (its module docs, *A history of less than one row*).
///
/// It counts no rows and no gap: a long gap and a stretch of null targets
/// are the same condition, and a heavy row among unit weights does not
/// trigger it, `m` being the rows' own mean. Every stream's second row has
/// such a history, its first decayed by the step, so a caller that starts
/// again reads it only once its start is over. `false` where `held` is NaN.
#[inline]
pub(crate) fn forgotten(held: f64, mean_weight: f64) -> bool {
    held < mean_weight
}

/// The learned rows of a target's first try, for `k` coefficients and room
/// for `cap_rows` rows: `max(2k, 16)`, held to the room.
pub(crate) fn first_check(k: usize, cap_rows: u32) -> u32 {
    let k = u32::try_from(k.max(1)).unwrap_or(u32::MAX);
    2u32.saturating_mul(k).max(MIN_INIT).min(cap_rows)
}

/// The learned rows of the try after one at `tried`: twice them, held to
/// the room for `cap_rows`.
pub(crate) fn next_check(tried: u32, cap_rows: u32) -> u32 {
    tried.saturating_mul(2).min(cap_rows)
}

/// What a try reads of its fit ([`leverage`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Leverage {
    /// The largest leverage.
    pub h_max: f64,
    /// The leverages' sum, the fit's degrees of freedom.
    pub edf: f64,
    /// The rows of leverage above half the cut.
    pub hi_count: usize,
    /// The Kish count of the weights the fit uses, `(Σ c)²/Σ c²`.
    pub n_kish: f64,
}

impl Leverage {
    /// Every leverage at most the cut, and the rows 16 a degree of freedom.
    pub(crate) fn primary(&self) -> bool {
        self.h_max <= H_CUT && self.n_kish >= (1.0 / H_CUT) * self.edf
    }

    /// At most one row in 20 of `n_rows` above half the cut, and the rows 16
    /// a degree of freedom: a few rows of high leverage may pin a direction
    /// the bulk also determines.
    pub(crate) fn bulk(&self, n_rows: usize) -> bool {
        20 * self.hi_count <= n_rows && self.n_kish >= (1.0 / H_CUT) * self.edf
    }

    /// Whether the fit is determined by its rows: [`Self::primary`] or
    /// [`Self::bulk`].
    pub(crate) fn settled(&self, n_rows: usize) -> bool {
        self.primary() || self.bulk(n_rows)
    }
}

/// The replay's cut: a one-pass fit within `√H_CUT` = 1/4 of a standard
/// error of the batch fit of the same rows, in every direction, the
/// library's line for a determined linear predictor ([`replay`]).
pub(crate) const REPLAY_CUT: f64 = 0.25;

/// The replay statistic of an adaptive try (the module docs, *The
/// replay*): `L = √(Δ'(G + P)Δ / φ)`, `Δ = b_rec − b` the gap between the
/// one-pass fit `b_rec` run since the last try (from that try's fit) and
/// the try's own batch fit `b`, `G` the try's information at `b` (packed
/// lower, `k(k+1)/2` numbers) and `P` its penalty's diagonal, `φ` the
/// fit's variance per unit of information: the largest gap over every
/// direction in the batch fit's own standard errors. Infinite where any
/// part is not a finite number, or `φ` is not above 0: a try that cannot
/// read it does not pass.
pub(crate) fn replay(gram: &[f64], pen: &[f64], b_rec: &[f64], b: &[f64], phi: f64) -> f64 {
    let k = b.len();
    if b_rec.len() != k || gram.len() != k * (k + 1) / 2 || !(phi > 0.0 && phi.is_finite()) {
        return f64::INFINITY;
    }
    let d: Vec<f64> = b_rec.iter().zip(b).map(|(r, f)| r - f).collect();
    let mut q = 0.0;
    for i in 0..k {
        let mut off = 0.0;
        for m in 0..i {
            off += gram[at(i, m)] * d[m];
        }
        q += d[i] * (gram[at(i, i)] * d[i] + 2.0 * off);
        q += pen.get(i).copied().unwrap_or(0.0) * d[i] * d[i];
    }
    // `max` would read a NaN `q` as 0, a pass.
    if !q.is_finite() {
        return f64::INFINITY;
    }
    let l = (q.max(0.0) / phi).sqrt();
    if l.is_finite() { l } else { f64::INFINITY }
}

/// The rows a sliding buffer freezes at a time (the module docs, *The
/// slide*): a quarter of the room's `cap_rows`, at least one.
pub(crate) fn slide_block(cap_rows: u32) -> u32 {
    (cap_rows / 4).max(1)
}

/// The room's rows a sliding buffer's frozen sums take, `numbers` of them
/// against rows of `width` numbers, rounded up: 0 while nothing is frozen.
/// The buffer then slides where its rows held and these fill the room, so
/// rows and sums together stay within `max_state_bytes`.
pub(crate) fn frozen_rows(frozen: u32, numbers: usize, width: usize) -> u32 {
    if frozen == 0 {
        return 0;
    }
    u32::try_from(numbers.div_ceil(width.max(1))).unwrap_or(u32::MAX)
}

/// Index of `(i, j)`, `j ≤ i`, in a lower triangle packed row by row.
#[inline]
fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// The leverages of `n` rows at the weights `c` a fit uses (the module
/// docs), each read at `rho` times itself, and the Kish count at `1/rho`
/// times itself: `rho` is the fit's variance per row of information in
/// units of its noise, 1 for a likelihood's own weights and
/// `E[ψ²]/(s E[ψ'])²` for an M-estimator ([`crate::huber_refit::try_settled`]),
/// so the rule reads the fit's own standard error. From the rows' own
/// information: `h = c (1/S + d'C⁻¹d)` about the
/// `c`-weighted means beside an intercept (`S = Σ c`, `d` the row's `q`
/// slopes' features less their means, `slopes(i)`), `h = c x'G⁻¹x` without
/// one, and `edf = Σ h`. The penalty `pen` (one a slope) is read only where
/// the rows cannot determine the fit and it holds the fit for good: on a
/// slope whose feature no row moves and, where the rows alone have no
/// factor (features collinear over them), on all of them. `None` where the
/// weights sum to no positive finite number, or the system has no factor.
pub(crate) fn leverage<'a>(
    n: usize,
    q: usize,
    icpt: bool,
    slopes: impl Fn(usize) -> &'a [f64],
    c: &[f64],
    pen: &[f64],
    rho: f64,
) -> Option<Leverage> {
    let s: f64 = c.iter().sum();
    let s2: f64 = c.iter().map(|c| c * c).sum();
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let mut m = vec![0.0; q];
    if icpt {
        for (i, &ci) in c.iter().enumerate().take(n) {
            for (mt, zt) in m.iter_mut().zip(slopes(i)) {
                *mt += ci * zt;
            }
        }
        m.iter_mut().for_each(|v| *v /= s);
    }
    let mut a = vec![0.0; q * (q + 1) / 2];
    let mut d = vec![0.0; q];
    for (i, &ci) in c.iter().enumerate().take(n) {
        if ci == 0.0 {
            continue;
        }
        for ((dt, zt), mt) in d.iter_mut().zip(slopes(i)).zip(&m) {
            *dt = zt - mt;
        }
        for t in 0..q {
            let cd = ci * d[t];
            for (u, du) in d.iter().enumerate().take(t + 1) {
                a[at(t, u)] += cd * du;
            }
        }
    }
    // The rows' own information: the penalty is kept only for a slope no
    // row moves (its feature constant over the rows), which it holds
    // whatever rows come; and where the rows alone do not factor (features
    // collinear over them), the penalty holds that direction for good, and
    // the try reads the penalized system.
    let mut l = Vec::new();
    let moved: Vec<bool> = (0..q).map(|t| a[at(t, t)] > 0.0).collect();
    for t in (0..q).filter(|&t| !moved[t]) {
        a[at(t, t)] += pen[t];
    }
    if q > 0 && !crate::expectile::chol_factor_floor::<true>(&a, q, &mut l) {
        for t in (0..q).filter(|&t| moved[t]) {
            a[at(t, t)] += pen[t];
        }
        if !crate::expectile::chol_factor_floor::<true>(&a, q, &mut l) {
            return None;
        }
    }
    let (mut h_max, mut edf, mut hi_count) = (0.0_f64, 0.0_f64, 0usize);
    let mut u = vec![0.0; q];
    let level = if icpt { 1.0 / s } else { 0.0 };
    for (i, &ci) in c.iter().enumerate().take(n) {
        if ci <= 0.0 {
            continue;
        }
        let z = slopes(i);
        for t in 0..q {
            let mut acc = z[t] - m[t];
            for w in 0..t {
                acc -= l[at(t, w)] * u[w];
            }
            u[t] = acc / l[at(t, t)];
        }
        let quad: f64 = u.iter().map(|t| t * t).sum();
        let h = (ci * (level + quad)).min(1.0);
        h_max = h_max.max(rho * h);
        edf += h;
        if rho * h > 0.5 * H_CUT {
            hi_count += 1;
        }
    }
    Some(Leverage {
        h_max,
        edf,
        hi_count,
        n_kish: if s2 > 0.0 { s * s / s2 / rho } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A replay that cannot read its statistic does not pass, whichever part
    /// is not a number or is infinite; a gap it can read is its size.
    #[test]
    fn a_replay_with_a_part_that_is_no_number_does_not_pass() {
        assert_eq!(replay(&[4.0], &[0.0], &[2.0], &[1.0], 1.0), 2.0);
        assert_eq!(replay(&[4.0], &[0.0], &[1.0], &[1.0], 1.0), 0.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for (g, r, b, phi) in [
                (bad, 2.0, 1.0, 1.0),
                (4.0, bad, 1.0, 1.0),
                (4.0, 2.0, bad, 1.0),
                (4.0, 2.0, 1.0, bad),
            ] {
                assert_eq!(replay(&[g], &[0.0], &[r], &[b], phi), f64::INFINITY);
            }
        }
    }

    /// The first try at `max(2k, 16)` held to the room, each next at twice
    /// the last held to it.
    #[test]
    fn tries_double_from_the_first_within_the_room() {
        assert_eq!(first_check(1, 1000), 16);
        assert_eq!(first_check(0, 1000), 16);
        assert_eq!(first_check(8, 1000), 16);
        assert_eq!(first_check(9, 1000), 18);
        assert_eq!(first_check(9, 10), 10);
        assert_eq!(next_check(16, 1000), 32);
        assert_eq!(next_check(600, 1000), 1000);
        assert_eq!(next_check(u32::MAX, u32::MAX), u32::MAX);
    }

    /// Against faer's LU on the weighted design about its means: each
    /// leverage `c_i x̃_i'(X̃'CX̃)⁻¹x̃_i` with the intercept's column, and
    /// the rule's two branches on either side of their lines.
    #[test]
    fn leverages_are_the_weighted_hat_matrix_diagonal() {
        let n = 40;
        let xs: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let t = i as f64;
                [(t * 0.37).sin() * 2.0, (t * 0.11).cos() + 0.1 * t]
            })
            .collect();
        let c: Vec<f64> = (0..n).map(|i| 0.5 + (i % 3) as f64 * 0.25).collect();
        let got = leverage(n, 2, true, |i| &xs[i][..], &c, &[0.0, 0.0], 1.0).unwrap();
        // The full system [1, x1, x2] weighted by c, by an LU solve.
        let mut g = vec![0.0; 9];
        for i in 0..n {
            let z = [1.0, xs[i][0], xs[i][1]];
            for a in 0..3 {
                for b in 0..3 {
                    g[3 * a + b] += c[i] * z[a] * z[b];
                }
            }
        }
        let (mut h_max, mut edf) = (0.0_f64, 0.0);
        for i in 0..n {
            let z = [1.0, xs[i][0], xs[i][1]];
            let sol = crate::oracle::solve(&g, &z);
            let h = c[i] * z.iter().zip(&sol).map(|(a, b)| a * b).sum::<f64>();
            h_max = h_max.max(h);
            edf += h;
        }
        assert!((got.edf - edf).abs() < 1e-12, "{} {edf}", got.edf);
        assert!((got.h_max - h_max).abs() < 1e-12, "{} {h_max}", got.h_max);
        assert!((got.edf - 3.0).abs() < 1e-12);
        let s: f64 = c.iter().sum();
        let s2: f64 = c.iter().map(|v| v * v).sum();
        assert_eq!(got.n_kish, s * s / s2);
        // 40 rows at Kish 36.4 for 3 degrees of freedom: under 48, unsettled.
        assert!(!got.settled(n));
        let lev = |h_max, hi_count, n_kish| Leverage {
            h_max,
            edf: 3.0,
            hi_count,
            n_kish,
        };
        assert!(lev(H_CUT, 5, 48.0).primary());
        assert!(!lev(H_CUT * 1.001, 5, 48.0).primary());
        assert!(!lev(H_CUT, 0, 47.9).primary());
        assert!(lev(0.5, 5, 48.0).bulk(100));
        assert!(!lev(0.5, 6, 48.0).bulk(100));
        assert!(!lev(0.5, 5, 47.9).bulk(100));
    }

    /// A weight sum of 0 or not finite reads nothing; a feature no row
    /// moves takes the penalty and adds no leverage.
    #[test]
    fn degenerate_rows_read_nothing_or_the_penalty() {
        let xs = [[1.0], [1.0], [1.0]];
        assert!(leverage(3, 1, true, |i| &xs[i][..], &[0.0; 3], &[1.0], 1.0).is_none());
        assert!(leverage(3, 1, true, |i| &xs[i][..], &[f64::NAN; 3], &[1.0], 1.0).is_none());
        let got = leverage(3, 1, true, |i| &xs[i][..], &[1.0; 3], &[1.0], 1.0).unwrap();
        assert!((got.edf - 1.0).abs() < 1e-15, "{got:?}");
        assert!(leverage(3, 1, true, |i| &xs[i][..], &[1.0; 3], &[0.0], 1.0).is_none());
    }

    /// Boundary behavior of `plateaued` and irregular-clock pass vs late-gap
    /// rejection (PLAN 829): stationary exponential and lognormal clocks pass
    /// `>= 98%` conditional on `kept <= DECAY_PLATEAU_KEPT`, while regular gaps
    /// `>= 2H` reject 100% and exponential gaps `>= 3H` reject `>= 95%`.
    #[test]
    fn plateaued_passes_irregular_clocks_and_rejects_late_gaps() {
        let k = 0.05_f64;
        let cut = libm::pow(k, DECAY_PLATEAU_EXPONENT);
        assert!(plateaued(k, k.sqrt()));
        assert!(plateaued(k, cut));
        assert!(!plateaued(k, cut * (1.0 - 1e-12)));
        assert!(!plateaued(DECAY_PLATEAU_KEPT + 1e-12, 1.0));
        assert!(!plateaued(f64::NAN, 1.0));
        assert!(!plateaued(k, f64::NAN));
        assert!(!plateaued(-0.01, 0.5));

        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        fn next_u01(s: &mut u64) -> f64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*s >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        }
        fn next_exp(s: &mut u64) -> f64 {
            -next_u01(s).ln()
        }
        fn next_logn1(s: &mut u64) -> f64 {
            let u1 = next_u01(s);
            let u2 = next_u01(s);
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (-0.5 + z).exp()
        }

        // Steady-state exponential clocks: ~98% at tried=32, >99% at tried=64, 128.
        let trials = 4000usize;
        for (tried, h, min_rate) in [
            (32usize, 8.0_f64, 0.975_f64),
            (64, 15.0, 0.99),
            (128, 30.0, 0.995),
        ] {
            let m = tried / 2;
            let (mut eligible, mut passed) = (0usize, 0usize);
            for _ in 0..trials {
                let dts: Vec<f64> = (0..tried).map(|_| next_exp(&mut s)).collect();
                let kept = (-dts.iter().sum::<f64>() / h).exp2();
                if kept <= DECAY_PLATEAU_KEPT {
                    eligible += 1;
                    let kept_mid = (-dts[m + 1..].iter().sum::<f64>() / h).exp2();
                    if plateaued(kept, kept_mid) {
                        passed += 1;
                    }
                }
            }
            let rate = passed as f64 / eligible as f64;
            assert!(
                rate >= min_rate,
                "exp tried={tried} H={h}: pass rate {rate:.4} < {min_rate} ({passed}/{eligible})"
            );
        }

        // Steady-state lognormal(sigma=1) clock: >= 98% conditional pass rate.
        {
            let (tried, h) = (128usize, 30.0_f64);
            let m = tried / 2;
            let (mut eligible, mut passed) = (0usize, 0usize);
            for _ in 0..trials {
                let dts: Vec<f64> = (0..tried).map(|_| next_logn1(&mut s)).collect();
                let kept = (-dts.iter().sum::<f64>() / h).exp2();
                if kept <= DECAY_PLATEAU_KEPT {
                    eligible += 1;
                    let kept_mid = (-dts[m + 1..].iter().sum::<f64>() / h).exp2();
                    if plateaued(kept, kept_mid) {
                        passed += 1;
                    }
                }
            }
            let rate = passed as f64 / eligible as f64;
            assert!(
                rate >= 0.98,
                "logn1 tried={tried} H={h}: pass rate {rate:.4} < 0.98 ({passed}/{eligible})"
            );
        }

        // Regular clocks with a late gap >= 2H reject 100%.
        for (h, gap_h, back) in [
            (30.0_f64, 2.0_f64, 8usize),
            (30.0, 3.0, 8),
            (30.0, 5.0, 8),
            (30.0, 20.0, 8),
            (200.0, 5.0, 8),
            (30.0, 5.0, 48),
        ] {
            let tried = 128usize;
            let m = tried / 2;
            let mut dts = vec![1.0_f64; tried];
            dts[tried - back] += gap_h * h;
            let kept = (-dts.iter().sum::<f64>() / h).exp2();
            let kept_mid = (-dts[m + 1..].iter().sum::<f64>() / h).exp2();
            assert!(kept <= DECAY_PLATEAU_KEPT);
            assert!(
                !plateaued(kept, kept_mid),
                "regular gap={gap_h}H @-{back} H={h} should reject"
            );
        }

        // Exponential clocks with a late gap >= 3H reject >= 95% (5H/20H reject 100%).
        for (gap_h, max_pass) in [(3.0_f64, 0.05_f64), (5.0, 0.001), (20.0, 0.0)] {
            let (tried, h) = (128usize, 30.0_f64);
            let m = tried / 2;
            let mut passed = 0usize;
            for _ in 0..trials {
                let mut dts: Vec<f64> = (0..tried).map(|_| next_exp(&mut s)).collect();
                dts[tried - 8] += gap_h * h;
                let kept = (-dts.iter().sum::<f64>() / h).exp2();
                let kept_mid = (-dts[m + 1..].iter().sum::<f64>() / h).exp2();
                if plateaued(kept, kept_mid) {
                    passed += 1;
                }
            }
            let rate = passed as f64 / trials as f64;
            assert!(
                rate <= max_pass,
                "exp gap={gap_h}H: pass rate {rate:.4} > {max_pass}"
            );
        }
    }
}

#[cfg(test)]
mod behaviour_tests;
