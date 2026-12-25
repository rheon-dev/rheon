//! The start every `dist_fit` family fitted by likelihood shares (Student's
//! t, the skewed t, the generalized error distribution, Johnson's SU and the
//! normal inverse Gaussian): the maximum of the weighted likelihood of the
//! rows in hand, and the Kish ratio the verdicts read.
//!
//! **Why a maximum, not moments.** After its start, each learned row moves
//! a fit by about `I⁻¹ g / W`, a stochastic approximation of gain `1/W`.
//! From a start a long way from the maximum it walks there in a time that
//! grows with the distance, and where the score saturates (a scale far too
//! large: its score tends to −1 a row whatever the distance) or the path
//! runs along a ridge, it does not arrive in any stream's length. A start
//! from moments is such a start on the tails these families are for: the
//! variance and the kurtosis of a heavy tail do not exist, or one wild row
//! owns them, and a fixed shape (the normal's, or a set excess kurtosis) is
//! far from a heavy sample's. The start is therefore the maximum of the
//! weighted likelihood of the rows learned so far, within noise of the
//! whole stream's maximum by construction, which is the only place a `1/W`
//! gain is efficient.
//!
//! **The buffer.** Until the start, each learned row's value and weight is
//! kept, `16` bytes a row, each weight aged by the row's decay as the
//! fit's would be (a decay of 1 moves nothing and is not applied). The
//! oldest rows whose weight falls under `2⁻⁵³` of the buffer's total are
//! let go: under a decay the oldest are the lightest, each below a double's
//! resolution beside the sum, so it changes no sum the fit reads. The
//! buffer holds at most its target's share of the spec's `max_state_bytes`;
//! at that bound the oldest row leaves as each new one comes. It is a ring
//! with its total kept beside it, so a row costs no pass over it: a family
//! that never starts (Johnson's SU on normal data, its buffer at its bound)
//! paid a pass a row, 28 µs, where it now pays 60 ns (review 584 M5b). The
//! start frees it.
//!
//! **The maximum.** Fisher scoring on the buffer's weighted log likelihood,
//!
//! ```text
//! θ ← θ + t (W I(θ))⁻¹ Σ ω_i g(y_i; θ),   t halved until the likelihood rises
//! ```
//!
//! in the family's own stepped coordinates and parameter box, a coordinate
//! at a bound held there while its score pushes out. The first try starts
//! from the weighted median and `1.4826` times the weighted median absolute
//! deviation (the normal's standard deviation for a normal sample, and no
//! row owns either), the shape at the family's normal or its start shape;
//! each later try from the last try's maximum, where it reached one. It
//! stops at its maximum, the step's gain at Kish's count (`W²/Σω²`) under
//! `10⁻⁶` nats, or, with no ascent left short of it, a value not finite or
//! after its safety bound of iterations, waits for the next row, from the
//! guess again (a few rows' likelihood can run off along a coordinate the
//! rows do not yet bound) once as many rows have come as the buffer's Kish
//! size: a try from the guess costs at most a hundred passes over the
//! buffer (and its halvings), so a buffer that keeps failing is tried as
//! `garch`'s start is, each time it has about doubled, and costs a bounded
//! number of passes a row. A
//! try that reached its maximum but not the precisions below waits the same,
//! or until the buffer's Kish ratio falls to the one at which that
//! maximum's precisions would pass (each scales as the ratio), and then goes
//! on from it.
//!
//! **When it is taken.** At a maximum whose own precision answers two
//! questions. Is the scale pinned: the standard error of `ln scale` (and of
//! the skewed t's skew), by the expected information at the maximum over
//! its free coordinates (the skew's own read free even where the maximum
//! holds it at a bound), at the buffer's Kish ratio `κ = Σω²/W²`, at most
//! `1/4`. And can the rows after it be stepped against the quadratic the
//! start's rows make: the start's 95% region, `χ²_p(0.95) κ` per unit
//! weight in the information's metric over its `p` free coordinates, inside
//! the trust radius `0.2` over which the convergence check itself trusts
//! that quadratic. For Johnson's SU and the normal inverse Gaussian, whose
//! normal is a limit and not a point of their parameters, the maximum must
//! also be off the tail's normal edge: one that runs there is that limit,
//! no fit of the family to start from, and the start waits for more rows.
//! So must Johnson's SU's off its other edge, `δ = ¼`, whose excess
//! kurtosis of about `e⁶⁴` no sample bears: one there was a fit ten scales
//! wide that no later row moved (the NIG's `ζ = 0.01` is a tail near
//! Cauchy's, a member of the family that rows can hold). And both off the
//! edges of their skew's box, past which each is its one-sided limit (the
//! inverse Gaussian, the log-normal): a few rows that happened to look
//! skewed once started a fit there that the rows after it did not move.
//! Where a maximum holds a coordinate the start pins on a bound that is a
//! member (the skewed t's skew at `|λ| = 0.99`), the information there is
//! not the likelihood's curvature toward the inside, so both questions are
//! asked of the profile likelihood in that coordinate: its one-sided 95%
//! interval must lie within `z₉₅ · 1/4` of the bound, and within the trust
//! radius along it. (The skewed t's information grows as `1/(1 − |λ|)` to
//! its edge, where it read a skew's standard error a seventh of an interior
//! one's: 30 rows of a skewed t(5) at `λ = 0.3` started there, on the
//! normal's tail, and were not converged 6,000 rows on. Read as a limit
//! edge instead, the skew never started a stream whose skew is past the
//! box: 22 of 60 at `λ = −0.995` in 3,000 rows.) Both are precisions of the
//! estimate in hand, not counts of rows: a heavy tail, a short memory or
//! unequal weights take more. A start inside the first but not the second
//! (35 rows of a skewed t, its skew's region still as wide as its range)
//! carried the error of its quadratic for half-lives: the convergence
//! check, rightly, withheld a normal stream's fit at three times its bound
//! at row 3,000. The trusted
//! sums of the convergence check start empty at the start's fit: the
//! buffered rows are not taken as converged there, which is what the check
//! is to find out. So a fit is first called converged once the rows since
//! its start hold half the weight, about twice the start's rows on an
//! undecayed stream (skewed t of 4 and 5 degrees of freedom, eleven
//! streams: starts at 40 to 192 rows, first converged at 80 to 369, the
//! exact decrement within its bound on 100 of the 111 checks between). Taking
//! the start's rows as trusted instead called fits converged at beyond three
//! times the bound where one buffered row's score was far out (a value of
//! `10⁶` in a t(4) stream), which no quadratic carries; the wait is that
//! guard's price, bounded by the start's own weight.
//!
//! **The Kish ratio.** Each fit keeps `κ = Σω²/W²` rather than `Σω²`: by the
//! weighted Welford factors `a = λW/W'` and `b = w/W'`,
//!
//! ```text
//! κ' = a² κ + b²
//! ```
//!
//! which a decay alone leaves where it was. A weight's square underflows
//! below `10⁻¹⁵⁴`, where every verdict read from `Σω²` would read 0; the
//! ratio is scale-free, so scaling every weight changes nothing.
//!
//! **Math library.** Calls `libm::ceil` alongside [`super`] for the start
//! buffer's discrete cap and optimizer verdicts.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::trusted::{CHI2_95, TRUST_RADIUS2, dot, full, solve, step_in_box};

/// The largest standard error of `ln scale` (and of the skewed t's skew)
/// at which a start is taken.
pub(super) const START_SE: f64 = 0.25;
/// A safety bound on one try's iterations: the maximum or a failed halving
/// stops it first.
const MAX_ITER: usize = 100;
/// The smallest step a halving tries, `2⁻³⁰`.
pub(super) const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;
/// The gain at Kish's count, in nats, under which a try is at its maximum.
const AT_MAXIMUM: f64 = 1e-6;
/// `2⁻⁵³`: a row's weight under this share of the buffer's total is below
/// a double's resolution beside it.
const NEGLIGIBLE: f64 = 1.0 / 9_007_199_254_740_992.0;
/// The normal's standard deviation per unit of its median absolute
/// deviation, `1/Φ⁻¹(¾)`.
pub(super) const SD_PER_MAD: f64 = 1.482_602_218_505_602;
/// The normal's standard deviation per unit of its mean absolute deviation
/// about the centre, `√(π/2)`, used only when `MAD == 0` (at least half the
/// buffer tied at one value, such as on lattice or zero-inflated data).
const SD_PER_MEAN_AD: f64 = 1.253_314_137_315_500_1;
/// The bytes a buffered row holds: its value and its weight.
pub(crate) const ROW_BYTES: u64 = 16;

/// The Kish ratio `Σω²/W²` after a row of weight `w > 0` meets the weight
/// `lw = λW` the rows before it hold at its decay.
pub(super) fn kappa_after(kappa: f64, lw: f64, w: f64) -> f64 {
    let total = lw + w;
    let (a, b) = (lw / total, w / total);
    a * a * kappa + b * b
}

/// A family's likelihood as its start fits it, in its stepped coordinates.
pub(super) trait Likelihood<const N: usize, const P: usize> {
    /// The log density of `y` at `θ` and its scores, per unit weight;
    /// `None` where a term is not finite.
    fn ll_score(&self, y: f64, theta: &[f64; N]) -> Option<(f64, [f64; N])>;
    /// The expected information per unit weight at `θ`, packed; `None`
    /// where it is not finite.
    fn info(&self, theta: &[f64; N]) -> Option<[f64; P]>;
    /// The parameter box of the shape's coordinates, `(lo, hi)`; the
    /// location's and the scale's entries are not read by the default
    /// [`Likelihood::param_box`].
    fn shape_box(&self) -> ([f64; N], [f64; N]);
    /// The full parameter box `(lo, hi)` of all `N` stepped coordinates,
    /// with `floc` fixing coordinate 0 where given. Families without a free
    /// location coordinate (such as two-parameter positive families) override
    /// this directly.
    fn param_box(&self, floc: Option<f64>) -> ([f64; N], [f64; N]) {
        let (mut lo, mut hi) = self.shape_box();
        let (l0, h0) = floc.map_or((f64::NEG_INFINITY, f64::INFINITY), |f| (f, f));
        lo[0] = l0;
        hi[0] = h0;
        lo[1] = f64::NEG_INFINITY;
        hi[1] = f64::INFINITY;
        (lo, hi)
    }
    /// The first guess at a location and a standard deviation.
    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; N]>;
    /// The first guess from the contiguous start buffer of weight `w` and
    /// Kish ratio `kappa`. The default reads the weighted median and median
    /// absolute deviation (with mean-AD fallback when `MAD == 0` and
    /// `kappa < 0.25`) and hands them to [`Likelihood::guess`].
    fn initial_guess(
        &self,
        start: &Start,
        w: f64,
        kappa: f64,
        floc: Option<f64>,
    ) -> Option<[f64; N]> {
        let loc = floc.or_else(|| start.median(None))?;
        let mad = start.median(Some(loc))?;
        // On distinct (continuous) values, `kappa < 0.25` implies every
        // row's weight share is `< 0.5`, so `mad == 0` occurs if and only
        // if the buffer has genuine ties (lattice, zero-inflated, or
        // constant data) with enough effective weight to fit `N` params.
        let sd = if mad > 0.0 {
            SD_PER_MAD * mad
        } else if kappa < 0.25 {
            // Fall back to the weighted mean absolute deviation scaled to
            // the normal SD (`√(π/2) E|y − loc|`), robust to heavy tails
            // and strictly positive iff the buffer is not constant.
            let mean_ad: f64 = start
                .rows
                .iter()
                .map(|r| (r[1] / w) * (r[0] - loc).abs())
                .sum();
            SD_PER_MEAN_AD * mean_ad
        } else {
            0.0
        };
        self.guess(loc, sd)
    }
    /// The gradients, in the stepped coordinates at `θ`, of the quantities
    /// whose standard errors the start holds to [`START_SE`].
    fn pinned(&self, theta: &[f64; N]) -> Vec<[f64; N]>;
    /// Whether a step whose location part is `step_loc` that found no ascent
    /// from `θ` stopped on a cusp of the density of the row `y`: none but
    /// the generalized error distribution's has one.
    fn cusp(&self, _y: f64, _theta: &[f64; N], _step_loc: f64) -> bool {
        false
    }
    /// The shape coordinates with bounds that are limits of the family
    /// rather than members of it, `(k, lower, upper)`: a maximum held at
    /// such a bound is that limit, no fit of the family to start from. None
    /// where every bound is a member (the t's `η = 0` is the normal itself,
    /// its `η = 1` Cauchy's tail).
    fn limit_edges(&self) -> Vec<(usize, bool, bool)> {
        Vec::new()
    }
    /// The weighted log likelihood and score of `rows` (`[y, ω]`) at `θ`;
    /// `None` where a term is not finite. A family whose stepped
    /// coordinates map to its own reads the map once here, not a row at a
    /// time.
    fn total(&self, rows: &[[f64; 2]], theta: &[f64; N]) -> Option<(f64, [f64; N])> {
        let mut ll = 0.0;
        let mut g = [0.0; N];
        for r in rows {
            let (l, s) = self.ll_score(r[0], theta)?;
            ll += r[1] * l;
            for (gk, sk) in g.iter_mut().zip(&s) {
                *gk += r[1] * sk;
            }
        }
        (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
    }
}

/// The rows a start has buffered, and its last try's fit. See the module
/// docs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Start {
    /// `[y, ω]`, oldest first, `ω` the row's weight aged by every decay
    /// since. A ring: at its bound the oldest row leaves in `O(1)`, where
    /// a vector moved every row a row (review 584 M5b: a family that never
    /// starts on normal data, its buffer at its bound, paid 28 µs a row).
    pub(super) rows: VecDeque<[f64; 2]>,
    /// The last try's fit in the stepped coordinates, from which the next
    /// starts; empty before a try.
    pub(super) cand: Vec<f64>,
    /// The rows still to come before the next try, after one that failed:
    /// 0 while none has.
    pub(super) wait: u64,
    /// The Kish ratio at or under which the last try's maximum would have
    /// met both precisions (0 after a try that reached none): a try from it
    /// is made as soon as the buffer's falls to it.
    pub(super) need: f64,
    /// `Σ ω` over the rows, kept as they come, leave and age, so a row's
    /// negligible check reads no pass over the buffer. `None` in a state
    /// saved before it was kept: the sum of the rows, taken once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) total: Option<f64>,
}

impl Start {
    /// Every buffered weight ages by the row's decay; a decay of 1, every
    /// row of an undecayed stream, moves nothing and is not applied.
    pub(super) fn decay(&mut self, lam: f64) {
        if lam == 1.0 {
            return;
        }
        for r in &mut self.rows {
            r[1] *= lam;
        }
        if let Some(t) = self.total.as_mut() {
            *t *= lam;
        }
    }

    /// The buffer's total weight, taken once from the rows where a state
    /// saved before it was kept holds none.
    fn total_weight(&mut self) -> f64 {
        let rows = &self.rows;
        *self
            .total
            .get_or_insert_with(|| rows.iter().map(|r| r[1]).sum())
    }

    /// Buffer the row `y` of weight `w > 0`, at most `bound` rows held. The
    /// oldest rows whose weight is under `2⁻⁵³` of the total leave (under a
    /// decay the oldest are the lightest), and the oldest past the bound.
    pub(super) fn push(&mut self, y: f64, w: f64, bound: usize) {
        self.wait = self.wait.saturating_sub(1);
        let total = self.total_weight() + w;
        self.rows.push_back([y, w]);
        let mut total = total;
        while self.rows.len() > bound
            || self
                .rows
                .front()
                .is_some_and(|r| r[1] < NEGLIGIBLE * total && self.rows.len() > 1)
        {
            let r = self.rows.pop_front().expect("a row");
            total -= r[1];
        }
        self.total = Some(total);
    }

    /// Hold the buffer to `bound` rows, the oldest leaving first, as a row
    /// past the bound would take them: a load under a smaller cap
    /// ([`crate::OnlineModel::set_state_cap`]).
    pub(crate) fn trim(&mut self, bound: usize) {
        while self.rows.len() > bound {
            let r = self.rows.pop_front().expect("a row");
            if let Some(t) = self.total.as_mut() {
                *t -= r[1];
            }
        }
    }

    /// Whether the numbers are of a kind a buffer holds: finite values and
    /// positive finite weights, a fit of `n` coordinates or none.
    pub(super) fn sound(&self, n: usize) -> bool {
        self.rows
            .iter()
            .all(|r| r[0].is_finite() && r[1].is_finite() && r[1] >= 0.0)
            && self.total.is_none_or(|t| t.is_finite() && t >= 0.0)
            && (self.cand.is_empty() || self.cand.len() == n)
            && self.cand.iter().all(|v| v.is_finite())
            && (0.0..=1.0).contains(&self.need)
    }

    /// The weighted median of `|y − c|` over the rows (of `y` itself where
    /// `c` is `None`, signed): the lower weighted median.
    pub(super) fn median(&self, c: Option<f64>) -> Option<f64> {
        let mut v: Vec<[f64; 2]> = self
            .rows
            .iter()
            .map(|r| [c.map_or(r[0], |c| (r[0] - c).abs()), r[1]])
            .collect();
        v.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let total: f64 = v.iter().map(|r| r[1]).sum();
        let mut acc = 0.0;
        for r in &v {
            acc += r[1];
            if acc >= 0.5 * total {
                return Some(r[0]);
            }
        }
        v.last().map(|r| r[0])
    }

    /// The buffered rows as a contiguous slice (`make_contiguous` called in
    /// `fit` before `initial_guess`).
    pub(super) fn rows_slice(&self) -> &[[f64; 2]] {
        self.rows.as_slices().0
    }

    /// The buffer's weighted log likelihood and score at `θ`.
    fn total<const N: usize, const P: usize>(
        &self,
        lik: &impl Likelihood<N, P>,
        theta: &[f64; N],
    ) -> Option<(f64, [f64; N])> {
        lik.total(self.rows.as_slices().0, theta)
    }

    /// Try the start: the maximum of the buffer's likelihood, and the
    /// expected information per unit weight there, once its precision pins
    /// the scale (the module docs); `None` while it waits. The location is
    /// held at `floc` where one is fixed.
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // a statistic that is not a number fails its check
    pub(super) fn fit<const N: usize, const P: usize>(
        &mut self,
        lik: &impl Likelihood<N, P>,
        floc: Option<f64>,
    ) -> Option<([f64; N], [f64; P])> {
        let warm = self.cand.len() == N;
        // Skip O(N) weight scans and ring compaction while backing off after a
        // failed try with no warm candidate to test against `self.need`.
        if self.wait > 0 && !warm {
            return None;
        }
        // One slice for the likelihood's passes; the total afresh from the
        // rows, so a try reads exactly the sums it did.
        self.rows.make_contiguous();
        let w: f64 = self.rows.iter().map(|r| r[1]).sum();
        let w2: f64 = self.rows.iter().map(|r| (r[1] / w) * (r[1] / w)).sum();
        if !(w > 0.0 && w.is_finite()) {
            return None;
        }
        let kappa = w2;
        if self.wait > 0 && !(kappa <= self.need) {
            return None;
        }
        let (mut lo, mut hi) = lik.param_box(floc);
        let clamp = |th: &mut [f64; N], lo: &[f64; N], hi: &[f64; N]| {
            for k in 0..N {
                th[k] = th[k].clamp(lo[k], hi[k]);
            }
        };
        let mut theta: [f64; N] = if warm {
            std::array::from_fn(|k| self.cand[k])
        } else {
            match lik.initial_guess(self, w, kappa, floc) {
                Some(th) => th,
                None => {
                    // Back off on a constant or degenerate buffer with
                    // `kappa < 0.25` instead of sorting the buffer twice on
                    // every subsequent row (`O(N^2 log N)`).
                    if kappa < 0.25 {
                        self.wait = libm::ceil(1.0 / kappa) as u64;
                    }
                    return None;
                }
            }
        };
        clamp(&mut theta, &lo, &hi);
        // A try that ends short of its maximum leaves no fit to go on from:
        // the next starts from the guess again, once as many rows have come
        // as the buffer's Kish size.
        self.cand.clear();
        self.need = 0.0;
        self.wait = libm::ceil(1.0 / kappa) as u64;
        let top = self.ascend(lik, theta, &mut lo, &mut hi, w, kappa)?;
        let (theta, free) = (top.theta, top.free);
        self.cand = theta.to_vec();
        let info = lik.info(&theta)?;
        let p = free.iter().filter(|f| **f).count();
        // Each precision scales as the Kish ratio `κ` at a maximum that holds
        // still, so the ratio at which all would pass is read off this one:
        // until the buffer's falls to it, or a Kish size of rows has come
        // (under a decay it may never), a try would fail again.
        let mut need = TRUST_RADIUS2 / CHI2_95[p - 1];
        let i = full::<N, P>(&info);
        for dir in lik.pinned(&theta) {
            let own = (dir.iter().filter(|v| **v != 0.0).count() == 1)
                .then(|| dir.iter().position(|v| *v != 0.0))
                .flatten();
            if let Some(k) = own
                && !free[k]
                && lo[k] < hi[k]
            {
                // A maximum held on a bound of a coordinate it pins is no
                // stationary point, and the information there is not the
                // likelihood's curvature toward the inside: the skewed t's
                // skew carries `1/(1 − |λ|)` of it at its edge, so its
                // standard error read there was a seventh of an interior
                // one's (30 rows of a skewed t(5) at `λ = 0.3` started on
                // `λ = 0.99` and were not converged 6,000 rows on). Both
                // precisions are read from the likelihood itself instead,
                // its profile in the coordinate: the coordinate's one-sided
                // 95% interval must lie within `z₉₅ · START_SE` of the bound,
                // as a pinned coordinate's would, and within the trust
                // radius along it in the metric the rows after the start are
                // stepped in (`δ² / (I⁻¹)_kk ≤ 0.2`), so that a start on the
                // edge is one the stream's own maximum is near.
                let open: [bool; N] = std::array::from_fn(|j| free[j] || j == k);
                let d: [f64; N] = std::array::from_fn(|j| if open[j] { dir[j] } else { 0.0 });
                let unit = dot(&d, &solve(&i, &d, open)?);
                if !(unit.is_finite() && unit > 0.0) {
                    return None;
                }
                let reach = (CHI2_95[0].sqrt() * START_SE).min((TRUST_RADIUS2 * unit).sqrt());
                if !self.edge_pinned(lik, &top, &lo, &hi, k, reach, w, kappa) {
                    return None;
                }
                continue;
            }
            let d: [f64; N] = std::array::from_fn(|k| if free[k] { dir[k] } else { 0.0 });
            let x = solve(&i, &d, free)?;
            let unit = dot(&d, &x);
            if !(unit.is_finite() && unit > 0.0) {
                return None;
            }
            need = need.min(START_SE * START_SE / unit);
        }
        if !(kappa <= need) {
            self.need = need;
            return None;
        }
        self.wait = 0;
        Some((theta, info))
    }

    /// Fisher scoring from `theta` to the buffer's maximum in the box `lo`,
    /// `hi` (a cusp's location held there by narrowing it): `None` where it
    /// stops short of one, or runs to a limit edge of the family.
    pub(super) fn ascend<const N: usize, const P: usize>(
        &self,
        lik: &impl Likelihood<N, P>,
        mut theta: [f64; N],
        lo: &mut [f64; N],
        hi: &mut [f64; N],
        w: f64,
        kappa: f64,
    ) -> Option<Ascent<N>> {
        let clamp = |th: &mut [f64; N], lo: &[f64; N], hi: &[f64; N]| {
            for k in 0..N {
                th[k] = th[k].clamp(lo[k], hi[k]);
            }
        };
        let (mut ll, mut g) = self.total(lik, &theta)?;
        for _ in 0..MAX_ITER {
            let info = lik.info(&theta)?;
            let free: [bool; N] = std::array::from_fn(|k| {
                lo[k] < hi[k]
                    && !((theta[k] <= lo[k] && g[k] <= 0.0) || (theta[k] >= hi[k] && g[k] >= 0.0))
            });
            let m = full::<N, P>(&info).map(|r| r.map(|v| v * w));
            let (step, free) = step_in_box(&theta, lo, hi, free, |f| solve(&m, &g, f))?;
            if lik.limit_edges().into_iter().any(|(k, at_lo, at_hi)| {
                !free[k] && ((at_lo && theta[k] <= lo[k]) || (at_hi && theta[k] >= hi[k]))
            }) {
                // The rows' maximum runs to an edge of the family's tail that
                // is a limit of the family, not a fit of it: no start.
                return None;
            }
            let dec = dot(&step, &g);
            if !dec.is_finite() {
                return None;
            }
            if 0.5 * dec <= AT_MAXIMUM * kappa * w {
                return Some(Ascent { theta, ll, free });
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c: [f64; N] = std::array::from_fn(|k| theta[k] + t * step[k]);
                clamp(&mut c, lo, hi);
                if let Some((lc, gc)) = self.total(lik, &c)
                    && lc > ll
                {
                    theta = c;
                    (ll, g) = (lc, gc);
                    moved = true;
                    break;
                }
                t *= 0.5;
            }
            if !moved {
                // Stopped on a cusp of a row's density in the location (the
                // generalized error distribution's at a shape of at most 1),
                // where the location's score takes every value: the maximum
                // in the location is at the cusp, so the location is held
                // there and the rest taken to their maximum.
                if lo[0] < hi[0] && self.rows.iter().any(|r| lik.cusp(r[0], &theta, step[0])) {
                    lo[0] = theta[0];
                    hi[0] = theta[0];
                    continue;
                }
                return None;
            }
        }
        None
    }

    /// Whether the maximum `top`, held on a bound of coordinate `k`, has
    /// `k`'s one-sided 95% interval within `reach` of the bound: the profile
    /// maximum with `k` held `reach` inside it is below `top` by the
    /// likelihood-ratio test's `χ²₁(0.95)`, `2 (ℓ − ℓ_k) / (κ W) ≥
    /// χ²₁(0.95)` (the statistic of the rows at their Kish size: at unit
    /// weights `κ W = 1`). A profile that reaches no maximum pins nothing.
    #[allow(clippy::too_many_arguments)]
    fn edge_pinned<const N: usize, const P: usize>(
        &self,
        lik: &impl Likelihood<N, P>,
        top: &Ascent<N>,
        lo: &[f64; N],
        hi: &[f64; N],
        k: usize,
        reach: f64,
        w: f64,
        kappa: f64,
    ) -> bool {
        let at = if top.theta[k] >= hi[k] {
            (hi[k] - reach).max(lo[k])
        } else {
            (lo[k] + reach).min(hi[k])
        };
        let (mut plo, mut phi) = (*lo, *hi);
        plo[k] = at;
        phi[k] = at;
        let mut th = top.theta;
        th[k] = at;
        let Some(prof) = self.ascend(lik, th, &mut plo, &mut phi, w, kappa) else {
            return false;
        };
        let lr = 2.0 * (top.ll - prof.ll) / (kappa * w);
        lr >= CHI2_95[0]
    }
}

/// A try's maximum: the fit, the buffer's log likelihood there, and the
/// coordinates its step left free (a coordinate on a bound its score pushes
/// out of held).
pub(super) struct Ascent<const N: usize> {
    pub(super) theta: [f64; N],
    pub(super) ll: f64,
    pub(super) free: [bool; N],
}

#[cfg(test)]
mod am_tests;
#[cfg(test)]
mod tests;
