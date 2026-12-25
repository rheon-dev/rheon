//! The calibration of a classification ensemble's pooled forecast
//! ([`PoolCalibrator`], whose docs state the map, the rule and its bound).

use serde::{Deserialize, Serialize};

/// The temperatures `b_j` of the calibration grid: `2^m` or `3 * 2^m`, from
/// 1/4 to 32, alternating ratios 3/2 and 4/3.
pub const CALIBRATION_TEMPERATURES: [f64; 15] = [
    0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0,
];

/// The ceilings `g_i` of the calibration grid.
pub const CALIBRATION_CEILINGS: [f64; 7] = [
    0.0,
    1.0 / 64.0,
    1.0 / 32.0,
    1.0 / 16.0,
    1.0 / 8.0,
    1.0 / 4.0,
    1.0 / 2.0,
];

const NB: usize = CALIBRATION_TEMPERATURES.len();
const NG: usize = CALIBRATION_CEILINGS.len();
const NMAPS: f64 = (NB * NG) as f64;

/// Packed bytes of a classification wrapper's [`PoolCalibrator`]: 105
/// posterior weights and three sums, 108 `f64`, whatever the class count.
pub const ENSEMBLE_POOL_CALIBRATOR_BYTES: u64 = 8 * (NB * NG + 3) as u64;

/// `a^b_j` for every temperature of the grid, from square roots and
/// products alone (each correctly rounded, so the same bits everywhere).
#[inline]
fn powers(a: f64) -> [f64; NB] {
    let r1 = a.sqrt();
    let r2 = r1.sqrt();
    // `a^(3/4)` and `a^(3/2)` as products of roots, not roots of `a^3`,
    // which underflows to 0 for an `a` below about 1e-103.
    let cq = r1 * r2;
    let ce = cq.sqrt();
    let ch = a * r1;
    let a2 = a * a;
    let a4 = a2 * a2;
    let a8 = a4 * a4;
    let a16 = a8 * a8;
    let a32 = a16 * a16;
    let c = a2 * a;
    let c2 = c * c;
    let c4 = c2 * c2;
    let c8 = c4 * c4;
    [r2, ce, r1, cq, a, ch, a2, c, a4, c2, a8, c4, a16, c8, a32]
}

/// The online calibration of a classification ensemble's pooled forecast:
/// a Bayes mixture over a fixed grid of power-and-ceiling maps, with a
/// falling share returned to the uniform prior after each labelled row.
///
/// **Why a pool needs one.** A classification ensemble emits a weighted mean
/// of its members' class probabilities. Three facts make that mean a vote
/// share rather than a forecast. Boosting's sum `F = sum_m a_m h_m` lives on
/// the log-odds scale (`P(y = 1 | x) = 1 / (1 + exp(-2 F))` for AdaBoost's
/// additive model), and dividing it by `sum_m a_m` to land in `[0, 1]`
/// discards the scale of `F`: what is left keeps the order of the classes
/// and loses its slope against the log-odds. A later member of a boosting
/// chain is fitted to rows the earlier ones missed, so its probabilities sit
/// near uniform on the stream that is scored, and each one pulls the pool
/// toward `1 / K`. And a weighted mean of calibrated, distinct forecasts is
/// under-dispersed whatever its weights: only a map that is not linear in
/// the forecasts repairs it. A bag is such a mean too, under-confident by
/// its members' disagreement, which leveraging bagging raises on purpose.
///
/// **The map.** For a pool `p` over `K` classes, a temperature `b > 0` and a
/// ceiling `g` in `[0, 1)`,
///
/// ```text
/// q_k = (1 - g) p_k^b / sum_c p_c^b + g / K
/// ```
///
/// The power is temperature scaling with the pool's log-probabilities as
/// the logits (in two classes `logit(q) = b logit(p)`, a logistic slope with
/// no intercept); `b > 1` sharpens. The ceiling is the map of a lapse: with
/// probability `g` the label is drawn uniformly whatever the pool says, so
/// the forecast stops short of certainty where the labels themselves are
/// noisy, and its loss stays finite where the pool puts an exact 0 on the
/// class that occurs. The map keeps the order of the classes (the emitted
/// class is decided on the pool, before it), treats the classes alike, and
/// holds the identity at `b = 1, g = 0`.
///
/// **The fit: a Bayes mixture over a fixed grid.** No step size and no
/// optimiser. The `15 x 7` maps of the grid
///
/// ```text
/// b_j in { 1/4, 3/8, 1/2, 3/4, 1, 3/2, 2, 3, 4, 6, 8, 12, 16, 24, 32 }
/// g_i in { 0, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2 }
/// ```
///
/// each carry a posterior weight `pi_ji` (uniform at the start), and the
/// emitted forecast is the posterior's mixture of the 105 maps' forecasts:
///
/// ```text
/// r_k  = p_k / max_c p_c          s_jk = r_k^(b_j) / sum_c r_c^(b_j)
/// q_k  = sum_j A_j s_jk + G / K   A_j  = sum_i pi_ji (1 - g_i)    G = sum_ji pi_ji g_i
/// ```
///
/// Every row, a row of weight 0 included, first ages the sums by the base's
/// decay factor `f` for its clock step (`f = 1` where the base decays
/// nothing): `W1, W2, N <- f W1, f W2, f N`. A labelled row of class `y`
/// and weight `w > 0`, after its read:
///
/// ```text
/// W1 += w     W2 += w^2     eta = min(1, w W1 / W2)
/// l_ji  = (1 - g_i) s_jy + g_i / K                  (the map's probability of y)
/// pi_ji <- pi_ji l_ji^eta / Z                       Z = sum_ji pi_ji l_ji^eta
/// N  += eta     alpha = eta / (1 + N)
/// pi_ji <- (1 - alpha) pi_ji + alpha / 105
/// ```
///
/// A row learned late, behind newer ones, comes at `w = f^a w'`, `w'` its own
/// weight and `f^a` the decay over its age: `W2 += w w'` and
/// `eta = f^a min(1, w' W1 / W2)`, at unit weights `f^a` of a row. The one
/// `eta` is its exponent, its count in `N` and its share. In its own place it
/// would have entered whole and faded since by the shares of the rows after
/// it, at the decay's rate. A step still whole at `f^a` in `N` would return
/// `1 / (1 + N)` for each late row, more to the prior in a unit of the clock
/// than the `1 - lam` the decay declares.
///
/// The first step is Bayes' rule on the row's likelihood; the second returns
/// a share `alpha` of the weight to the uniform prior, so the fit follows a
/// pool whose right temperature moves as the members learn (fixed share,
/// Herbster and Warmuth 1998). Where the base decays nothing the share
/// falls as `1 / (t + 1)` at unit weights: the prior that puts the last
/// change of map at a uniformly random past row, with no time scale of its
/// own. Under a decay `lam` a unit step, `N` settles at `1 / (1 - lam)` and
/// the share at about `1 - lam`: the prior that the right map changes at the
/// rate the spec's decay declares for the members. On a 3-class stream over
/// a decaying `ew_class` (8 seeds of 12,000 rows, the last half's log
/// loss), the decayed share gained 0.004 to 0.007 a row, on every seed,
/// where the label noise changed every 0.4 to 2 half-lives, and cost 0.003
/// at a half-life of 200 rows and 0.0006 at 1,000 on a stationary stream:
/// the members' own trade at that horizon. Tempering the posterior as well
/// (`pi <- pi^f`) was no better anywhere and costs a `powf` a map a row.
/// `Z > 0` always: a map with `g_i > 0` gives every class at least
/// `g_i / K`, and every `pi_ji` is positive.
///
/// **What it guarantees.** For log loss a Bayes mixture's loss telescopes:
/// where the base decays nothing, at unit weights, over `T` labelled rows,
/// for every sequence of rows and against every fixed map of the grid,
///
/// ```text
/// loss(emitted) <= loss(map) + ln 105 + ln T
/// ```
///
/// (`ln 105` is the prior's weight on the map, `ln T` what the shares cost a
/// map that never changes: `prod_{t < T} t / (t + 1) = 1 / T`). The identity
/// is on the grid, so this is also the most the calibration can cost a pool
/// that needed none: `(ln 105 + ln T) / T` a row, 0.006 at 2,000 rows. With
/// `eta < 1` the bound holds for the `eta`-weighted losses. Under a decay
/// the share stays near `alpha = 1 - lam`, and fixed share's bound holds
/// instead: against a fixed map, `ln 105` and at most `-ln(1 - alpha)` a
/// row; against a sequence of maps that changes `s` times, the same plus
/// `s (ln 105 + ln(1 / alpha))`.
///
/// **Row weights.** A weight is an importance, not a count of repeats. The
/// exponent `eta` counts a row at the stream's typical weight (`W2 / W1`,
/// the weight-weighted mean weight) as one row, a lighter row as its
/// fraction and a heavier one as one: it is free of the weights' scale, 1 at
/// unit weights and on the first row, and never above 1, where the bound
/// would fail. A resampling count of a member never reaches it: the
/// calibration sees one pooled read and one label a row. A row of weight 0,
/// a row with no class, or a row the pool does not read is read through the
/// posterior as it stands and teaches it nothing.
///
/// **No warm-up.** A mixture has no estimate to identify: its forecast is a
/// proper probability from the first row, where it is the prior's mixture
/// (the pool pulled toward uniform by the prior's mean ceiling), and the
/// bound holds from the first row.
///
/// **State and platforms.** 105 posterior weights and `W1`, `W2`, `N`: 108
/// `f64` (864 bytes) whatever `K`, the members or the stream's length. The
/// decay factor is the base's, read once a row for every sum the wrapper
/// keeps.
/// Every temperature is `2^m` or `3 * 2^m`, so each `r^b` is formed from
/// square roots and products alone, which are correctly rounded on every
/// platform: at unit weights the state and the forecast are the same bits on
/// every OS. Only a row with `eta < 1` raises a likelihood to `eta` with the
/// platform's `powf`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolCalibrator {
    /// The posterior `pi[j][i]` over temperature `j` and ceiling `i`:
    /// positive, summing to 1.
    pi: [[f64; NG]; NB],
    /// `W1`, the labelled rows' summed weight.
    w1: f64,
    /// `W2`, their summed squared weight.
    w2: f64,
    /// `N`, the summed row exponents `eta`.
    n: f64,
}

impl Default for PoolCalibrator {
    /// The uniform prior over the grid, with no rows.
    fn default() -> Self {
        Self {
            pi: [[1.0 / NMAPS; NG]; NB],
            w1: 0.0,
            w2: 0.0,
            n: 0.0,
        }
    }
}

impl PoolCalibrator {
    /// The posterior `pi[j][i]` over the grid's temperature `j`
    /// ([`CALIBRATION_TEMPERATURES`]) and ceiling `i`
    /// ([`CALIBRATION_CEILINGS`]).
    #[inline]
    pub fn posterior(&self) -> &[[f64; NG]; NB] {
        &self.pi
    }

    /// The posterior means of the temperature `b` and the ceiling `g`. A
    /// mean near an edge of the grid says the pool needs a map the grid
    /// does not hold.
    pub fn means(&self) -> (f64, f64) {
        let (mut b, mut g) = (0.0, 0.0);
        for (row, &bj) in self.pi.iter().zip(&CALIBRATION_TEMPERATURES) {
            for (&p, &gi) in row.iter().zip(&CALIBRATION_CEILINGS) {
                b += p * bj;
                g += p * gi;
            }
        }
        (b, g)
    }

    /// Whether the posterior is finite, positive and sums to 1 within
    /// rounding, and the sums finite and at least 0.
    pub(crate) fn sound(&self) -> bool {
        let mut total = 0.0;
        for &p in self.pi.iter().flatten() {
            if !(p.is_finite() && p > 0.0) {
                return false;
            }
            total += p;
        }
        (total - 1.0).abs() <= 1e-9
            && [self.w1, self.w2, self.n]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
    }

    /// The tempered pools of `p` into `s` (`15 K` numbers, `s[j K + k] =
    /// s_jk`). Returns `false`, with `s` cleared, where `p` holds a value
    /// that is not finite or below 0, or no value above 0.
    pub fn tempered_into(p: &[f64], s: &mut Vec<f64>) -> bool {
        let k = p.len();
        s.clear();
        let mut top = 0.0f64;
        for &v in p {
            if !(v.is_finite() && v >= 0.0) {
                return false;
            }
            top = top.max(v);
        }
        if top == 0.0 {
            return false;
        }
        s.resize(NB * k, 0.0);
        let mut sums = [0.0; NB];
        for (c, &pc) in p.iter().enumerate() {
            let pw = powers(pc / top);
            for j in 0..NB {
                s[j * k + c] = pw[j];
                sums[j] += pw[j];
            }
        }
        // The top class's ratio is 1, so each sum is at least 1.
        for (row, &sum) in s.chunks_exact_mut(k).zip(&sums) {
            for v in row {
                *v /= sum;
            }
        }
        true
    }

    /// The calibrated forecast `q` (`len == K`) from the tempered pools `s`
    /// of [`Self::tempered_into`], read from the rows before this one.
    pub fn read_into(&self, s: &[f64], q: &mut [f64]) {
        let k = q.len();
        q.fill(0.0);
        let mut floor = 0.0;
        for (row, sj) in self.pi.iter().zip(s.chunks_exact(k)) {
            let mut a = 0.0;
            for (&p, &g) in row.iter().zip(&CALIBRATION_CEILINGS) {
                a += p * (1.0 - g);
                floor += p * g;
            }
            for (qk, &v) in q.iter_mut().zip(sj) {
                *qk += a * v;
            }
        }
        let floor = floor / k as f64;
        for qk in q.iter_mut() {
            *qk += floor;
        }
    }

    /// Learn a row of class `y` and weight `w > 0` whose tempered pools `s`
    /// (`15 K` numbers, `K` the class count) were read before it. A row
    /// whose weight would carry a sum past `f64`'s range adds nothing.
    /// Age the sums by the base's decay factor `f` for a step of the
    /// stream's clock, before the row is learned: `W1`, `W2` and `N` take
    /// `f`, as every sum the wrapper keeps does, so the typical weight is
    /// the recent rows' and the share returned to the prior settles at the
    /// rate the decay declares (the type's docs). The posterior itself is
    /// not tempered: a tempering measured no better and reads `powf` for
    /// every map on every row (PLAN 618, step 4). `f = 1` (a base that
    /// decays nothing) leaves every bit as it was.
    #[inline]
    pub(crate) fn age(&mut self, f: f64) {
        if f != 1.0 {
            self.w1 *= f;
            self.w2 *= f;
            self.n *= f;
        }
    }

    pub fn learn(&mut self, s: &[f64], n_classes: usize, y: usize, w: f64) {
        self.learn_with(s, n_classes, y, w, None, true);
    }

    /// [`Self::learn`] for a row that may be learned `late`, `w` its weight
    /// with the decay `late` in it.
    pub(crate) fn learn_late(
        &mut self,
        s: &[f64],
        n_classes: usize,
        y: usize,
        w: f64,
        late: Option<f64>,
    ) {
        self.learn_with(s, n_classes, y, w, late, true);
    }

    /// [`Self::learn`] without the share returned to the prior: the plain
    /// Bayes posterior, for the tests that hold it to its closed form.
    #[doc(hidden)]
    pub fn learn_without_share(&mut self, s: &[f64], n_classes: usize, y: usize, w: f64) {
        self.learn_with(s, n_classes, y, w, None, false);
    }

    fn learn_with(
        &mut self,
        s: &[f64],
        k: usize,
        y: usize,
        w: f64,
        late: Option<f64>,
        share: bool,
    ) {
        if !(w > 0.0 && y < k && s.len() == NB * k) {
            return;
        }
        let own = crate::own_size::own(w, late);
        let (w1, w2) = (self.w1 + w, self.w2 + w * own);
        if !(w1.is_finite() && w2.is_finite() && w2 > 0.0) {
            return;
        }
        let eta = crate::own_size::aged((own * w1 / w2).min(1.0), late);
        let n = self.n + eta;
        let kf = k as f64;
        let mut next = self.pi;
        for (j, row) in next.iter_mut().enumerate() {
            let sy = s[j * k + y];
            if eta == 1.0 {
                for (p, &g) in row.iter_mut().zip(&CALIBRATION_CEILINGS) {
                    *p *= (1.0 - g) * sy + g / kf;
                }
            } else {
                // A row lighter than the stream's typical one: its
                // likelihood to the power `eta`, by the platform's `powf`.
                for (p, &g) in row.iter_mut().zip(&CALIBRATION_CEILINGS) {
                    *p *= ((1.0 - g) * sy + g / kf).powf(eta);
                }
            }
        }
        let total: f64 = next.iter().flatten().sum();
        if !(total > 0.0 && total.is_finite()) {
            return;
        }
        let alpha = if share { eta / (1.0 + n) } else { 0.0 };
        let (keep, back) = ((1.0 - alpha) / total, alpha / NMAPS);
        for p in next.iter_mut().flatten() {
            *p = *p * keep + back;
        }
        self.pi = next;
        self.w1 = w1;
        self.w2 = w2;
        self.n = n;
    }
}

#[cfg(test)]
mod mutant_q_tests;
#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_powers_are_the_grid_temperatures() {
        for a in [1e-300, 1e-9, 0.01, 0.3, 0.5, 0.77, 1.0] {
            let pw = powers(a);
            for (j, &b) in CALIBRATION_TEMPERATURES.iter().enumerate() {
                let want = a.powf(b);
                let rel = ((pw[j] - want) / want.max(f64::MIN_POSITIVE)).abs();
                assert!(rel < 1e-13 || (want < 1e-300 && pw[j] < 1e-290), "{a} {b}");
            }
        }
    }

    #[test]
    fn the_prior_reads_the_pool_toward_uniform_and_keeps_its_order() {
        let cal = PoolCalibrator::default();
        assert!(cal.sound());
        assert_eq!(ENSEMBLE_POOL_CALIBRATOR_BYTES, 864);
        let p = [0.1, 0.7, 0.2];
        let mut s = Vec::new();
        assert!(PoolCalibrator::tempered_into(&p, &mut s));
        let mut q = [0.0; 3];
        cal.read_into(&s, &mut q);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(q[1] > q[2] && q[2] > q[0]);
        assert!(!PoolCalibrator::tempered_into(&[0.0, 0.0], &mut s));
        assert!(s.is_empty());
        assert!(!PoolCalibrator::tempered_into(&[f64::NAN, 1.0], &mut s));
        assert!(!PoolCalibrator::tempered_into(&[-0.1, 1.1], &mut s));
    }

    /// A row learned late: `λ^a w` and `λ^a w²` in the sums, and one
    /// `η = λ^a min(1, w W1 / W2)`, read from its own weight, in the count,
    /// the exponent and the share.
    #[test]
    fn a_late_row_steps_and_counts_by_its_age() {
        let mut s = Vec::new();
        assert!(PoolCalibrator::tempered_into(&[0.3, 0.7], &mut s));
        let mut cal = PoolCalibrator::default();
        cal.learn(&s, 2, 1, 1.0);
        cal.age(0.5);
        cal.learn(&s, 2, 0, 1.0);
        // One row a half-life old and one new: each sum is 1.5. The heavy row's
        // `w W1 / W2` is 1.6: it is one row, `λ^a` of it here, and not 1.6.
        for (own, age) in [(1.0, 0.25), (0.5, 0.25), (2.0, 0.25)] {
            let mut late = cal.clone();
            late.learn_late(&s, 2, 1, own * age, Some(age));
            let (w1, w2) = (1.5 + age * own, 1.5 + age * own * own);
            let eta = age * (own * w1 / w2).min(1.0);
            assert_eq!((late.w1, late.w2), (w1, w2));
            assert_eq!(late.n, 1.5 + eta);
            let alpha = eta / (1.0 + late.n);
            let mut want = cal.pi;
            for (j, row) in want.iter_mut().enumerate() {
                for (p, g) in row.iter_mut().zip(&CALIBRATION_CEILINGS) {
                    *p *= ((1.0 - g) * s[2 * j + 1] + g / 2.0).powf(eta);
                }
            }
            let total: f64 = want.iter().flatten().sum();
            for (got, want) in late.pi.iter().flatten().zip(want.iter().flatten()) {
                let want = (1.0 - alpha) * want / total + alpha / NMAPS;
                assert!((got - want).abs() < 1e-15, "{got} against {want}");
            }
        }
        // A row in its place is `learn`'s, to the bit.
        let (mut a, mut b) = (cal.clone(), cal);
        a.learn(&s, 2, 1, 0.7);
        b.learn_late(&s, 2, 1, 0.7, None);
        assert_eq!(a, b);
    }

    #[test]
    fn a_row_that_cannot_count_teaches_nothing() {
        let mut cal = PoolCalibrator::default();
        let mut s = Vec::new();
        assert!(PoolCalibrator::tempered_into(&[0.3, 0.7], &mut s));
        let before = cal.clone();
        cal.learn(&s, 2, 1, 0.0);
        cal.learn(&s, 2, 2, 1.0);
        cal.learn(&s, 3, 1, 1.0);
        cal.learn(&s, 2, 1, f64::NAN);
        // Its square would carry `W2` past `f64`'s range.
        cal.learn(&s, 2, 1, 1e200);
        assert_eq!(cal, before);
        let mut fresh = before.clone();
        fresh.learn(&s, 2, 1, 1.0);
        assert_ne!(fresh, before);
        assert_eq!(fresh.n, 1.0);
        assert!(fresh.sound());
    }
}
