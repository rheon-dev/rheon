//! Coefficient constraints for the gradient models (`sgd`, `pa`): a box
//! `lo_i <= c_i <= hi_i` per slope, a sum `sum(c_i) = s`, or both, imposed by
//! Euclidean projection after each update (docs/ENHANCEMENTS.md E40). The
//! intercept is never constrained.
//!
//! The projection of `v` onto `{lo <= b <= hi, sum(a_i b_i) = s}` is
//! `b_i = clamp(v_i - mu a_i, lo_i, hi_i)` for the one `mu` at which the sum
//! holds (the KKT conditions of `min ||b - v||^2`). `g(mu) = sum(a_i
//! clamp(v_i - mu a_i, lo_i, hi_i)) - s` is piecewise linear and
//! non-increasing in `mu`, with a breakpoint where a coordinate leaves its
//! upper bound, `(v_i - hi_i) / a_i`, and one where it reaches its lower bound,
//! `(v_i - lo_i) / a_i`; sorting the `2k` breakpoints and finding the first
//! one with `g <= 0` names the segment that holds the root, on which `g` is
//! linear and `mu` is exact. O(k) for a box alone, O(k log k) with a sum.
//!
//! The weights `a_i` carry a standardization: `sgd` with `standardize`
//! steps in standardized coordinates `b_i = c_i * scale_i`, where the
//! caller's bound on `c_i` is a bound `lo_i * scale_i` on `b_i` and the sum
//! `sum(c_i) = sum(b_i / scale_i)`, i.e. `a_i = 1 / scale_i`. Without
//! standardization every scale is 1.
//!
//! **The same projection on coefficients in the caller's units**
//! ([`Constraint::project_in_units`]; docs/PLAN.md task 206). Once `sgd` or
//! `pa` has warmed up ([`crate::Warmup`]) it holds `c` itself, and projects
//! it in the metric of the row's standardized coordinates: `min sum((beta_i -
//! scale_i v_i)^2)` over `lo_i scale_i <= beta_i <= hi_i scale_i` and
//! `sum(beta_i / scale_i) = s`, with `beta_i = scale_i c_i`. Written in `c`
//! that is `min sum(scale_i^2 (c_i - v_i)^2)` over the caller's own box and
//! sum, so the algorithm above runs with `a_i = 1 / scale_i^2` and the
//! bounds as given: a step of `mu / scale_i` in `beta_i` is one of
//! `mu / scale_i^2` in `c_i`. The point is the same as the one above, and
//! a bound is met exactly, where one mapped to `beta` and back was met to a
//! rounding.

use serde::{Deserialize, Serialize};

/// Bounds on the slopes; `-inf` / `inf` for none. `sum` fixes the slopes'
/// total in the caller's units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Constraint {
    #[serde(with = "crate::humanfloat::vec_f64_or_tag")]
    pub lo: Vec<f64>,
    #[serde(with = "crate::humanfloat::vec_f64_or_tag")]
    pub hi: Vec<f64>,
    #[serde(with = "crate::humanfloat::opt_f64_or_tag")]
    pub sum: Option<f64>,
}

/// Scratch space a caller keeps between rows so a projection allocates
/// nothing: the per-coordinate weights and bounds in the projected space,
/// computed once per projection, and the breakpoints.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scratch {
    a: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    breaks: Vec<f64>,
    /// The point being projected, kept for the projection by scale
    /// groups ([`project_by_groups`]) where the direct one is not sound.
    v: Vec<f64>,
}

impl Scratch {
    /// In b-space the sum reads `sum(a_i b_i) = s` with `a_i = 1 / scale_i`
    /// and the bounds are `lo_i scale_i`, `hi_i scale_i`. Once per
    /// projection: they used to be recomputed, a division each, at every
    /// one of the O(k log k) reads (docs/records/PERFORMANCE-LOG.md §13).
    fn fill(&mut self, c: &Constraint, scales: &[f64]) {
        let k = scales.len();
        self.a.resize(k, 0.0);
        self.lo.resize(k, 0.0);
        self.hi.resize(k, 0.0);
        for (i, &sc) in scales.iter().enumerate() {
            self.a[i] = 1.0 / sc;
            self.lo[i] = c.lo[i] * sc;
            self.hi[i] = c.hi[i] * sc;
        }
    }
}

/// The positions in `v` where `bad` holds.
fn which(v: &[f64], bad: impl Fn(f64) -> bool) -> Vec<usize> {
    v.iter()
        .enumerate()
        .filter(|(_, x)| bad(**x))
        .map(|(i, _)| i)
        .collect()
}

/// `feature 2`, `features 0 and 3`, `features 0, 3 and 5`.
fn features(at: &[usize]) -> String {
    let s: Vec<String> = at.iter().map(usize::to_string).collect();
    match s.split_last() {
        Some((last, rest)) if !rest.is_empty() => {
            format!("features {} and {last}", rest.join(", "))
        }
        _ => format!("feature {}", s.join("")),
    }
}

/// `that bound`, or `those bounds`.
fn that(at: &[usize], noun: &str) -> String {
    if at.len() == 1 {
        format!("that {noun}")
    } else {
        format!("those {noun}s")
    }
}

/// `x` to three significant figures, rounded up (`up`) or down, so a bound
/// a message gives stays on the accepted side.
fn three_figures(x: f64, up: bool) -> String {
    if !x.is_finite() || x == 0.0 {
        return format!("{x}");
    }
    let scale = 10f64.powi(2 - x.abs().log10().floor() as i32);
    // A hair inside first, so a sum that is three figures but for its
    // last bit (0.1 + 0.2) is not rounded a whole step outward.
    let q = x * scale;
    let r = if up {
        (q - q.abs() * 1e-12).ceil()
    } else {
        (q + q.abs() * 1e-12).floor()
    } / scale;
    let s = format!("{r:.3e}");
    // `1.230e0` back to the shortest plain form a reader writes.
    let v: f64 = s.parse().unwrap_or(r);
    if (1e-4..1e6).contains(&v.abs()) {
        let t = format!("{v:.6}");
        t.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{v:e}")
    }
}

impl Constraint {
    /// One bound per feature, no NaN, `lo <= hi`, and a finite `sum` the
    /// box can reach. `who` prefixes the messages (`"sgd"`, `"pa"`).
    pub fn validate(&self, n_features: usize, who: &str) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        for (name, bounds) in [("coef_min", &self.lo), ("coef_max", &self.hi)] {
            if bounds.len() != n_features {
                no.refuse(format!(
                    "{who}: {name} must give one bound for each of the {n_features} features, \
                     but it lists {}. Give one bound for each feature, or one number for all \
                     of them.",
                    bounds.len()
                ));
            }
        }
        for (name, bounds, none) in [
            ("coef_min", &self.lo, "-inf for no lower bound"),
            ("coef_max", &self.hi, "inf for no upper bound"),
        ] {
            let nan = which(bounds, |b| b.is_nan());
            if !nan.is_empty() {
                no.refuse(format!(
                    "{who}: {name} must be a number for each feature, but it is NaN for {}, \
                     counting from 0. Set {} to a number, or to {none}.",
                    features(&nan),
                    that(&nan, "bound"),
                ));
            }
        }
        // An infinite bound is the absence of one, so only -inf makes sense
        // below and only inf above; the other way round pins a slope at
        // infinity.
        let up = which(&self.lo, |l| l == f64::INFINITY);
        if !up.is_empty() {
            no.refuse(format!(
                "{who}: coef_min is inf for {}, counting from 0, a lower bound no coefficient \
                 can reach. Set {} to a number, or to -inf for no lower bound.",
                features(&up),
                that(&up, "bound"),
            ));
        }
        let down = which(&self.hi, |h| h == f64::NEG_INFINITY);
        if !down.is_empty() {
            no.refuse(format!(
                "{who}: coef_max is -inf for {}, counting from 0, an upper bound no \
                 coefficient can reach. Set {} to a number, or to inf for no upper bound.",
                features(&down),
                that(&down, "bound"),
            ));
        }
        let crossed: Vec<usize> = (0..self.lo.len().min(self.hi.len()))
            .filter(|&i| self.lo[i] > self.hi[i])
            .collect();
        if let Some(&i) = crossed.first() {
            let (lo, hi) = (self.lo[i], self.hi[i]);
            let what = if crossed.len() == 1 {
                format!("coef_min is {lo} and coef_max is {hi}")
            } else {
                format!(
                    "coef_min is above coef_max, as at feature {i}, where they are {lo} and {hi}"
                )
            };
            no.refuse(format!(
                "{who}: coef_min must be at most coef_max, but for {}, counting from 0, \
                 {what}. Set each feature's coef_min at or below its coef_max.",
                features(&crossed),
            ));
        }
        if let Some(s) = self.sum {
            if !s.is_finite() {
                no.refuse(format!(
                    "{who}: coef_sum must be finite, but it is {s}. Set coef_sum to a finite \
                     number, or leave it out for no constraint on the sum."
                ));
            } else if no.is_empty() {
                // The range the bounds allow is read only from bounds that
                // are themselves accepted.
                let lo: f64 = self.lo.iter().sum();
                let hi: f64 = self.hi.iter().sum();
                // Rounding slack: `[0.1, 0.2, 0.3]` sums to 0.6000000000000001
                // and must not refuse a `coef_sum` of 0.6. A sum inside the
                // slack projects onto the nearer end of the interval.
                let finite = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
                let slack = 1e-12 * (1.0 + finite(lo).max(finite(hi)).max(s.abs()));
                if s < lo - slack || s > hi + slack {
                    // Three figures, each rounded inward, so a value inside
                    // the range the message gives is accepted.
                    // A range narrower than its third figure would print
                    // crossed ends once rounded inward: print it as it is.
                    let (mut lo_s, mut hi_s) = (three_figures(lo, true), three_figures(hi, false));
                    if lo_s.parse::<f64>().unwrap_or(lo) > hi_s.parse::<f64>().unwrap_or(hi) {
                        (lo_s, hi_s) = (format!("{lo}"), format!("{hi}"));
                    }
                    no.refuse(format!(
                        "{who}: coef_sum must be one the bounds allow, from {lo_s} to {hi_s}, but \
                         it is {s}. Set coef_sum inside that range, or widen coef_min and \
                         coef_max."
                    ));
                }
            }
        }
        no.finish()
    }

    /// No sum and every bound infinite: nothing to project onto.
    pub fn is_trivial(&self) -> bool {
        self.sum.is_none()
            && self.lo.iter().all(|&l| l == f64::NEG_INFINITY)
            && self.hi.iter().all(|&h| h == f64::INFINITY)
    }

    /// Project the slopes `b` in place, `b_i` living in the standardized
    /// coordinate `c_i * scales[i]`; `None` when the model works in the
    /// caller's units. `scratch` is space the caller keeps between rows, so
    /// a projection allocates nothing.
    pub fn project(&self, b: &mut [f64], scales: Option<&[f64]>, scratch: &mut Scratch) {
        let k = b.len();
        debug_assert_eq!(k, self.lo.len());
        debug_assert!(scales.is_none_or(|s| s.len() == k));
        match scales {
            // The caller's units: `a_i = 1` and the bounds as given. Its own
            // instantiation of the algorithm, so the multiplications by one
            // fold away rather than read a prepared `a_i` per coordinate --
            // that read alone cost the unscaled simplex 9% (docs/records/PERFORMANCE-LOG.md
            // §13).
            None => {
                Self::project_with(
                    b,
                    self.sum,
                    |i| (1.0, 1.0, self.lo[i], self.hi[i]),
                    &mut scratch.breaks,
                );
            }
            Some(scales) => {
                if self.sum.is_some() {
                    scratch.v.clear();
                    scratch.v.extend_from_slice(b);
                }
                scratch.fill(self, scales);
                let Scratch {
                    a,
                    lo,
                    hi,
                    breaks,
                    v,
                } = scratch;
                let sound = Self::project_with(b, self.sum, |i| (a[i], a[i], lo[i], hi[i]), breaks)
                    && a.iter().all(|x| x.is_normal());
                if let Some(total) = self.sum
                    && !(sound && on_sum(b.iter().zip(scales).map(|(b, s)| b / s), total))
                {
                    // In the caller's units, by scale groups, and back.
                    for (x, s) in v.iter_mut().zip(scales) {
                        *x /= s;
                    }
                    project_by_groups(v, total, &self.lo, &self.hi, scales);
                    for i in 0..k {
                        b[i] = (v[i] * scales[i]).clamp(lo[i], hi[i]);
                    }
                }
            }
        }
    }

    /// Project the slopes `b`, in the caller's units, in place, in the
    /// metric of the standardized coordinates `scales[i] * b_i`: a step of
    /// `mu / scales[i]²` per slope, the plain sum and the caller's bounds as
    /// given (the module docs). The point [`Constraint::project`] reaches
    /// from `scales[i] * b_i`, with the bounds met exactly.
    ///
    /// Where `1 / scales[i]²` is not a normal double, a breakpoint or the
    /// step is past the doubles, or the point found is off the sum, the
    /// projection is made again by scale groups ([`project_by_groups`]):
    /// at `scales = 1e-155` the steps were infinite and the point NaN, and
    /// at scales `10^156` apart the point was off the sum by a third
    /// (review 2026-11-23, REG-8 and REG-19). Elsewhere it is the direct
    /// one, to the bit.
    pub fn project_in_units(&self, b: &mut [f64], scales: &[f64], scratch: &mut Scratch) {
        debug_assert_eq!(b.len(), self.lo.len());
        debug_assert_eq!(scales.len(), b.len());
        if self.sum.is_some() {
            scratch.v.clear();
            scratch.v.extend_from_slice(b);
        }
        scratch.a.clear();
        scratch.a.extend(scales.iter().map(|sc| 1.0 / (sc * sc)));
        let Scratch { a, breaks, v, .. } = scratch;
        let sound =
            Self::project_with(b, self.sum, |i| (a[i], 1.0, self.lo[i], self.hi[i]), breaks)
                && a.iter().all(|x| x.is_normal());
        if let Some(total) = self.sum
            && !(sound && on_sum(b.iter().copied(), total))
        {
            project_by_groups(v, total, &self.lo, &self.hi, scales);
            b.copy_from_slice(v);
        }
    }

    /// The projection proper, over `bound(i) = (t_i, a_i, lo_i, hi_i)`: the
    /// step a unit of `mu` takes coordinate `i`, its weight in the sum
    /// `sum(a_i b_i) = s`, and its bounds. In the standardized coordinates
    /// the two weights are one, `1 / scale_i`; in the caller's units under
    /// the standardized metric they are `1 / scale_i^2` and 1 (the module
    /// docs). `g(mu)` below is non-increasing either way.
    ///
    /// False where the projection is not sound: a breakpoint of a finite
    /// bound past the doubles (left out of the search, so the segment read
    /// may be the wrong one), or a step `mu` that is not a number.
    fn project_with(
        b: &mut [f64],
        sum: Option<f64>,
        bound: impl Fn(usize) -> (f64, f64, f64, f64),
        breaks: &mut Vec<f64>,
    ) -> bool {
        let Some(s) = sum else {
            for (i, bi) in b.iter_mut().enumerate() {
                let (_, _, lo, hi) = bound(i);
                *bi = bi.clamp(lo, hi);
            }
            return true;
        };
        // Coordinate i sits at hi for mu < t_hi = (b_i - hi_i') / t_i and at
        // lo for mu > t_lo = (b_i - lo_i') / t_i.
        let t_hi = |i: usize, bi: f64| {
            let (t, _, _, hi) = bound(i);
            (bi - hi) / t
        };
        let t_lo = |i: usize, bi: f64| {
            let (t, _, lo, _) = bound(i);
            (bi - lo) / t
        };
        breaks.clear();
        let mut sound = true;
        for (i, &bi) in b.iter().enumerate() {
            let (_, _, lo, hi) = bound(i);
            for (t, edge) in [(t_hi(i, bi), hi), (t_lo(i, bi), lo)] {
                if t.is_finite() {
                    breaks.push(t);
                } else {
                    sound &= !edge.is_finite();
                }
            }
        }
        breaks.sort_unstable_by(f64::total_cmp);
        let g = |mu: f64| -> f64 {
            let mut acc = 0.0;
            for (i, &bi) in b.iter().enumerate() {
                let (t, a, lo, hi) = bound(i);
                acc += a * (bi - mu * t).clamp(lo, hi);
            }
            acc - s
        };
        // The root lies in the segment ending at the first breakpoint with
        // g <= 0 (g is non-increasing), or past the last one. Each
        // coordinate's state on that segment's interior is read off the
        // breakpoint: just below `t`, i is at hi iff t <= t_hi and at lo iff
        // t > t_lo; just above the last one, at lo iff t >= t_lo.
        let j = breaks.partition_point(|&t| g(t) > 0.0);
        let (t, below) = match breaks.get(j) {
            Some(&t) => (t, true),
            None => (breaks.last().copied().unwrap_or(0.0), false),
        };
        let mut num = 0.0;
        let mut den = 0.0;
        for (i, &bi) in b.iter().enumerate() {
            let (ti, a, lo, hi) = bound(i);
            let at_hi = below && t <= t_hi(i, bi);
            let at_lo = if below {
                t > t_lo(i, bi)
            } else {
                t >= t_lo(i, bi)
            };
            if at_hi {
                num += a * hi;
            } else if at_lo {
                num += a * lo;
            } else {
                num += a * bi;
                den += a * ti;
            }
        }
        // sum_free a_i (b_i - mu t_i) + sum_fixed a_i bound_i = s. With no
        // free coordinate the sum does not depend on mu within the segment.
        let mu = if den > 0.0 { (num - s) / den } else { t };
        for (i, bi) in b.iter_mut().enumerate() {
            let (ti, _, lo, hi) = bound(i);
            *bi = (*bi - mu * ti).clamp(lo, hi);
        }
        sound && mu.is_finite()
    }
}

/// Whether the slopes `c`, in the caller's units, sum to `total` within
/// the rounding of their sum: `2^{-40}` of the larger of `|total|` and the
/// sum of their magnitudes. Where the direct projection is sound it is
/// within a few units in the last place.
fn on_sum(c: impl Iterator<Item = f64>, total: f64) -> bool {
    let (mut sum, mut size) = (0.0, total.abs());
    for x in c {
        sum += x;
        size += x.abs();
    }
    (sum - total).abs() <= size * 9.094_947_017_729_282e-13 // 2^-40
}

/// The projection of `v`, in the caller's units, onto the box `lo ≤ c ≤
/// hi` and the sum `Σ c_i = total`, in the metric `Σ s_i² (c_i − v_i)²`,
/// by scale groups: what [`Constraint::project_in_units`] computes, sound
/// at any scales. The KKT conditions give `c_i = clamp(v_i − ν r_i)` for
/// one `ν`, with `r_i = (s_min / s_i)²` in `[0, 1]`, `s_min` the smallest
/// scale: no step is past the doubles. A coordinate whose scale is more
/// than `2^53` times the smallest, `r_i < 2^{-106}`, moves by less than
/// `2^{-106}` of the softest one's move at the same `ν`, below the
/// rounding of the coordinates that take the step, so it is held at
/// `clamp(v_i)` while the others can meet the sum; where they cannot, each
/// of them is pinned at the bound the sum pushes it to, and the held ones
/// are projected onto the rest of the sum as a group of their own, at
/// their own smallest scale. Within a group every `r_i` is at least
/// `2^{-106}`, so a breakpoint of a finite bound is a double while the
/// bound and the point are inside `10^{275}`. The softest free coordinate
/// is then set from the sum itself, so the sum is met to its rounding
/// wherever the steps of the others cancel.
fn project_by_groups(v: &mut [f64], total: f64, lo: &[f64], hi: &[f64], scales: &[f64]) {
    let mut group: Vec<usize> = (0..v.len()).collect();
    let mut want = total;
    while !group.is_empty() {
        let s_min = group
            .iter()
            .map(|&i| scales[i])
            .fold(f64::INFINITY, f64::min);
        let r = |i: usize| {
            let q = s_min / scales[i];
            q * q
        };
        // 2^-106: scales within 2^53 of the group's smallest.
        let (soft, stiff): (Vec<usize>, Vec<usize>) = group
            .iter()
            .partition(|&&i| r(i) >= 1.232_595_164_407_831e-32);
        // Scales that are not positive finite numbers (none a model
        // passes) leave no soft coordinate: each is held.
        if soft.is_empty() {
            for &i in &group {
                v[i] = v[i].clamp(lo[i], hi[i]);
            }
            return;
        }
        let held: f64 = stiff.iter().map(|&i| v[i].clamp(lo[i], hi[i])).sum();
        let rest = want - held;
        let (low, high): (f64, f64) = (
            soft.iter().map(|&i| lo[i]).sum(),
            soft.iter().map(|&i| hi[i]).sum(),
        );
        if stiff.is_empty() || (low..=high).contains(&rest) {
            project_group(v, rest, lo, hi, &soft, r);
            for &i in &stiff {
                v[i] = v[i].clamp(lo[i], hi[i]);
            }
            return;
        }
        let (edge, pinned) = if rest < low { (lo, low) } else { (hi, high) };
        for &i in &soft {
            v[i] = edge[i];
        }
        want -= pinned;
        group = stiff;
    }
}

/// One group of [`project_by_groups`]: `c_i = clamp(v_i − ν r_i)` over
/// `group`, every `r_i` in `(0, 1]`, for the `ν` at which `Σ c_i = want`,
/// by the breakpoint search of [`Constraint::project`], infinities kept;
/// then the sum met from itself, by the softest coordinate that can.
fn project_group(
    v: &mut [f64],
    want: f64,
    lo: &[f64],
    hi: &[f64],
    group: &[usize],
    r: impl Fn(usize) -> f64,
) {
    let t_hi = |i: usize| (v[i] - hi[i]) / r(i);
    let t_lo = |i: usize| (v[i] - lo[i]) / r(i);
    let mut breaks: Vec<f64> = group
        .iter()
        .flat_map(|&i| [t_hi(i), t_lo(i)])
        .filter(|t| !t.is_nan())
        .collect();
    breaks.sort_unstable_by(f64::total_cmp);
    let g = |mu: f64| -> f64 {
        group
            .iter()
            .map(|&i| (v[i] - mu * r(i)).clamp(lo[i], hi[i]))
            .sum::<f64>()
            - want
    };
    let j = breaks.partition_point(|&t| g(t) > 0.0);
    let (t, below) = match breaks.get(j) {
        Some(&t) => (t, true),
        None => (breaks.last().copied().unwrap_or(0.0), false),
    };
    let (mut num, mut den) = (0.0, 0.0);
    let mut softest: Option<usize> = None;
    for &i in group {
        let at_hi = below && t <= t_hi(i);
        let at_lo = if below { t > t_lo(i) } else { t >= t_lo(i) };
        if at_hi {
            num += hi[i];
        } else if at_lo {
            num += lo[i];
        } else {
            num += v[i];
            den += r(i);
            if softest.is_none_or(|p| r(i) > r(p)) {
                softest = Some(i);
            }
        }
    }
    let mu = if den > 0.0 { (num - want) / den } else { t };
    let steps: Vec<f64> = group.iter().map(|&i| r(i)).collect();
    for (&i, ri) in group.iter().zip(steps) {
        v[i] = (v[i] - mu * ri).clamp(lo[i], hi[i]);
    }
    // The sum from itself: the softest free coordinate takes what the
    // others leave, and where the search read a free coordinate as pinned
    // by a rounding (breakpoints near `1e152` beside a sum of 1), each
    // coordinate in turn from the softest, until one takes it inside its
    // box.
    let mut order: Vec<usize> = group.to_vec();
    order.sort_by(|&a, &b| r(b).total_cmp(&r(a)));
    if let Some(p) = softest {
        order.retain(|&i| i != p);
        order.insert(0, p);
    }
    for p in order {
        let others: f64 = group.iter().filter(|&&i| i != p).map(|&i| v[i]).sum();
        let take = want - others;
        v[p] = take.clamp(lo[p], hi[p]);
        if v[p] == take {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn boxed(lo: &[f64], hi: &[f64], sum: Option<f64>) -> Constraint {
        Constraint {
            lo: lo.to_vec(),
            hi: hi.to_vec(),
            sum,
        }
    }

    fn simplex(k: usize) -> Constraint {
        boxed(&vec![0.0; k], &vec![f64::INFINITY; k], Some(1.0))
    }

    /// Duchi, Shalev-Shwartz, Singer & Chandra (2008): sort, then the
    /// largest rho with u_rho - (sum_{r<=rho} u_r - 1) / rho > 0.
    fn simplex_by_sorting(v: &[f64]) -> Vec<f64> {
        let mut u = v.to_vec();
        u.sort_by(|p, q| q.total_cmp(p));
        let mut cum = 0.0;
        let mut theta = 0.0;
        for (r, &ur) in u.iter().enumerate() {
            cum += ur;
            let cand = (cum - 1.0) / (r + 1) as f64;
            if ur - cand > 0.0 {
                theta = cand;
            }
        }
        v.iter().map(|x| (x - theta).max(0.0)).collect()
    }

    fn feasible(c: &Constraint, b: &[f64], scales: &[f64], tol: f64) -> bool {
        let inside = (0..b.len())
            .all(|i| b[i] >= c.lo[i] * scales[i] - tol && b[i] <= c.hi[i] * scales[i] + tol);
        let sum_ok = c
            .sum
            .is_none_or(|s| ((0..b.len()).map(|i| b[i] / scales[i]).sum::<f64>() - s).abs() <= tol);
        inside && sum_ok
    }

    /// KKT for the Euclidean projection: for the direction d = v - b, every
    /// free coordinate has d_i = mu a_i (one mu), a coordinate at its lower
    /// bound has d_i <= mu a_i, at its upper bound d_i >= mu a_i.
    fn kkt(c: &Constraint, v: &[f64], b: &[f64], scales: &[f64]) -> bool {
        let k = v.len();
        let a: Vec<f64> = scales.iter().map(|s| 1.0 / s).collect();
        let d: Vec<f64> = (0..k).map(|i| v[i] - b[i]).collect();
        let mu = if c.sum.is_none() {
            0.0
        } else {
            match (0..k)
                .find(|&i| b[i] > c.lo[i] * scales[i] + 1e-9 && b[i] < c.hi[i] * scales[i] - 1e-9)
            {
                Some(i) => d[i] / a[i],
                None => {
                    // All pinned: any mu between the bounds' multipliers.
                    let lower = (0..k)
                        .filter(|&i| b[i] <= c.lo[i] * scales[i] + 1e-9)
                        .map(|i| d[i] / a[i])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let upper = (0..k)
                        .filter(|&i| b[i] >= c.hi[i] * scales[i] - 1e-9)
                        .map(|i| d[i] / a[i])
                        .fold(f64::INFINITY, f64::min);
                    return lower <= upper + 1e-9;
                }
            }
        };
        (0..k).all(|i| {
            let want = mu * a[i];
            let at_lo = b[i] <= c.lo[i] * scales[i] + 1e-9;
            let at_hi = b[i] >= c.hi[i] * scales[i] - 1e-9;
            (at_lo && d[i] <= want + 1e-9)
                || (at_hi && d[i] >= want - 1e-9)
                || (d[i] - want).abs() <= 1e-9
        })
    }

    #[test]
    fn a_box_clamps_coordinatewise() {
        let c = boxed(&[0.0, -1.0, f64::NEG_INFINITY], &[1.0, 1.0, 0.5], None);
        let mut b = [1.5, -3.0, 2.0];
        c.project(&mut b, None, &mut Scratch::default());
        assert_eq!(b, [1.0, -1.0, 0.5]);
        let mut inside = [0.5, 0.0, -7.0];
        c.project(&mut inside, None, &mut Scratch::default());
        assert_eq!(inside, [0.5, 0.0, -7.0]);
    }

    #[test]
    fn a_box_scales_with_the_standardization() {
        // Bound 0.5 on c_i is bound 0.5 * scale_i on b_i.
        let c = boxed(&[0.0, 0.0], &[0.5, 0.5], None);
        let mut b = [1.0, 1.0];
        c.project(&mut b, Some(&[4.0, 0.25]), &mut Scratch::default());
        assert_eq!(b, [1.0, 0.125]);
    }

    #[test]
    fn the_simplex_matches_the_sorting_algorithm() {
        let mut s = 7u64;
        for k in [1usize, 2, 3, 5, 8, 13] {
            let c = simplex(k);
            for _ in 0..200 {
                let v: Vec<f64> = (0..k).map(|_| 3.0 * lcg(&mut s)).collect();
                let mut b = v.clone();
                c.project(&mut b, None, &mut Scratch::default());
                let want = simplex_by_sorting(&v);
                for i in 0..k {
                    assert!(
                        (b[i] - want[i]).abs() <= 1e-12,
                        "k={k} v={v:?} got {b:?} want {want:?}"
                    );
                }
                assert!((b.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
            }
        }
    }

    #[test]
    fn a_hyperplane_alone_shifts_by_the_mean_deficit() {
        let c = boxed(&[f64::NEG_INFINITY; 3], &[f64::INFINITY; 3], Some(1.0));
        let mut b = [2.0, -1.0, 5.0];
        c.project(&mut b, None, &mut Scratch::default());
        // sum was 6, deficit 5 spread over three coordinates.
        for (got, want) in b
            .iter()
            .zip([2.0 - 5.0 / 3.0, -1.0 - 5.0 / 3.0, 5.0 - 5.0 / 3.0])
        {
            assert!((got - want).abs() <= 1e-12);
        }
        // With scales, the shift per coordinate is mu * a_i, in b-space.
        let mut b = [2.0, -1.0, 5.0];
        let scales = [1.0, 2.0, 4.0];
        c.project(&mut b, Some(&scales), &mut Scratch::default());
        let total: f64 = b.iter().zip(&scales).map(|(bi, s)| bi / s).sum();
        assert!((total - 1.0).abs() <= 1e-12);
        let mu = (2.0 / 1.0 + (-1.0) / 2.0 + 5.0 / 4.0 - 1.0) / (1.0 + 0.25 + 1.0 / 16.0);
        for i in 0..3 {
            assert!((b[i] - ([2.0, -1.0, 5.0][i] - mu / scales[i])).abs() <= 1e-12);
        }
    }

    #[test]
    fn random_boxes_with_a_sum_satisfy_the_kkt_conditions() {
        let mut s = 99u64;
        for trial in 0..500 {
            let k = 1 + trial % 7;
            let mut lo = Vec::new();
            let mut hi = Vec::new();
            for _ in 0..k {
                let l = lcg(&mut s);
                let h = l + lcg(&mut s).abs() * 2.0;
                // A third of the bounds are infinite, some coordinates pinned.
                lo.push(if lcg(&mut s) > 0.4 {
                    f64::NEG_INFINITY
                } else {
                    l
                });
                hi.push(if lcg(&mut s) > 0.4 {
                    f64::INFINITY
                } else if lcg(&mut s) > 0.7 {
                    l
                } else {
                    h
                });
            }
            let scales: Vec<f64> = (0..k).map(|_| 0.25 + 2.0 * lcg(&mut s).abs()).collect();
            // A feasible sum: a random point inside the box, in caller units.
            let inside: Vec<f64> = (0..k)
                .map(|i| {
                    let l = lo[i].max(-3.0);
                    let h = hi[i].min(3.0);
                    l + (h - l) * (0.5 + 0.5 * lcg(&mut s))
                })
                .collect();
            let sum = if lcg(&mut s) > 0.0 {
                Some(inside.iter().sum())
            } else {
                None
            };
            let c = boxed(&lo, &hi, sum);
            c.validate(k, "test").unwrap();
            let v: Vec<f64> = (0..k).map(|_| 4.0 * lcg(&mut s)).collect();
            let mut b = v.clone();
            c.project(&mut b, Some(&scales), &mut Scratch::default());
            assert!(
                feasible(&c, &b, &scales, 1e-9),
                "trial {trial}: {c:?} v={v:?} b={b:?}"
            );
            assert!(
                kkt(&c, &v, &b, &scales),
                "trial {trial}: {c:?} v={v:?} b={b:?}"
            );
            // Projecting a projected point moves nothing beyond rounding.
            let again = {
                let mut t = b.clone();
                c.project(&mut t, Some(&scales), &mut Scratch::default());
                t
            };
            for i in 0..k {
                assert!((again[i] - b[i]).abs() <= 1e-12 * (1.0 + b[i].abs()));
            }
        }
    }

    /// `project_in_units` on coefficients in the caller's units reaches the
    /// point `project` reaches from the same coefficients in standardized
    /// coordinates, `scale_i * c_i`, mapped back -- one projection in two
    /// coordinates (the module docs; docs/PLAN.md task 206) -- and meets the
    /// box exactly, where the standardized one meets it to a rounding.
    #[test]
    fn the_projection_in_the_callers_units_is_the_standardized_one() {
        let mut s = 7u64;
        let mut summed = 0;
        for trial in 0..500 {
            let k = 1 + trial % 7;
            let lo: Vec<f64> = (0..k)
                .map(|_| {
                    let l = lcg(&mut s);
                    if lcg(&mut s) > 0.4 {
                        f64::NEG_INFINITY
                    } else {
                        l
                    }
                })
                .collect();
            let hi: Vec<f64> = lo
                .iter()
                .map(|l| {
                    let h = l.max(-1.0) + 2.0 * lcg(&mut s).abs();
                    if lcg(&mut s) > 0.4 { f64::INFINITY } else { h }
                })
                .collect();
            let scales: Vec<f64> = (0..k).map(|_| 10f64.powf(3.0 * lcg(&mut s))).collect();
            let inside: Vec<f64> = (0..k)
                .map(|i| {
                    let (l, h) = (lo[i].max(-3.0), hi[i].min(3.0));
                    l + (h - l) * (0.5 + 0.5 * lcg(&mut s))
                })
                .collect();
            let sum = (lcg(&mut s) > 0.0).then(|| inside.iter().sum());
            summed += usize::from(sum.is_some());
            let c = boxed(&lo, &hi, sum);
            c.validate(k, "test").unwrap();
            let v: Vec<f64> = (0..k).map(|_| 4.0 * lcg(&mut s)).collect();
            let mut b = v.clone();
            c.project_in_units(&mut b, &scales, &mut Scratch::default());
            let mut beta: Vec<f64> = v.iter().zip(&scales).map(|(v, s)| v * s).collect();
            c.project(&mut beta, Some(&scales), &mut Scratch::default());
            for i in 0..k {
                let want = beta[i] / scales[i];
                assert!(
                    (b[i] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                    "trial {trial}, slot {i}: {b:?} against {want}"
                );
                assert!(b[i] >= lo[i] && b[i] <= hi[i], "trial {trial}: {b:?}");
            }
            if let Some(total) = sum {
                assert!((b.iter().sum::<f64>() - total).abs() <= 1e-12 * (1.0 + total.abs()));
            }
        }
        assert!(summed > 200, "{summed} trials had a sum");
    }

    #[test]
    fn a_feasible_point_is_left_exactly_where_it_is_by_a_box() {
        let c = boxed(&[0.0, 0.0], &[1.0, 1.0], None);
        let mut b = [0.3, 0.7];
        c.project(&mut b, None, &mut Scratch::default());
        assert_eq!(b, [0.3, 0.7]);
    }

    #[test]
    fn everything_pinned_lands_on_the_only_point() {
        let c = boxed(&[0.25, 0.75], &[0.25, 0.75], Some(1.0));
        c.validate(2, "test").unwrap();
        let mut b = [-5.0, 9.0];
        c.project(&mut b, None, &mut Scratch::default());
        assert_eq!(b, [0.25, 0.75]);
        // A sum inside the rounding slack but below what the floors add up
        // to: the projection lands on the floors, from either side.
        let c = boxed(&[0.1, 0.2, 0.3], &[0.1, 0.2, 0.3], Some(0.6));
        for start in [[-5.0, 9.0, 0.0], [0.1, 0.2, 0.3], [1.0, 1.0, 1.0]] {
            let mut b = start;
            c.project(&mut b, None, &mut Scratch::default());
            assert_eq!(b, [0.1, 0.2, 0.3], "from {start:?}");
        }
    }

    #[test]
    fn the_root_can_lie_past_the_last_breakpoint() {
        // One coordinate free below, everything else pinned high: the sum is
        // reached only for mu beyond every breakpoint.
        let c = boxed(
            &[f64::NEG_INFINITY, 0.0],
            &[f64::INFINITY, 1.0],
            Some(-10.0),
        );
        let mut b = [5.0, 5.0];
        c.project(&mut b, None, &mut Scratch::default());
        assert!((b[0] + 10.0).abs() <= 1e-12 && b[1] == 0.0, "{b:?}");
    }

    #[test]
    fn validation_names_the_offence() {
        let k = 2;
        let err = |c: Constraint| c.validate(k, "sgd").unwrap_err();
        assert_eq!(
            err(boxed(&[0.0], &[1.0, 1.0], None)),
            "sgd: coef_min must give one bound for each of the 2 features, but it lists 1. \
             Give one bound for each feature, or one number for all of them."
        );
        assert_eq!(
            err(boxed(&[0.0, 0.0], &[1.0], None)),
            "sgd: coef_max must give one bound for each of the 2 features, but it lists 1. \
             Give one bound for each feature, or one number for all of them."
        );
        assert_eq!(
            err(boxed(&[0.0, f64::NAN], &[1.0, 1.0], None)),
            "sgd: coef_min must be a number for each feature, but it is NaN for feature 1, \
             counting from 0. Set that bound to a number, or to -inf for no lower bound."
        );
        assert_eq!(
            err(boxed(&[f64::INFINITY, 0.0], &[f64::INFINITY, 1.0], None)),
            "sgd: coef_min is inf for feature 0, counting from 0, a lower bound no \
             coefficient can reach. Set that bound to a number, or to -inf for no lower \
             bound."
        );
        assert_eq!(
            err(boxed(
                &[f64::NEG_INFINITY, 0.0],
                &[f64::NEG_INFINITY, 1.0],
                None
            )),
            "sgd: coef_max is -inf for feature 0, counting from 0, an upper bound no \
             coefficient can reach. Set that bound to a number, or to inf for no upper \
             bound."
        );
        assert_eq!(
            err(boxed(&[0.0, 2.0], &[1.0, 1.0], None)),
            "sgd: coef_min must be at most coef_max, but for feature 1, counting from 0, \
             coef_min is 2 and coef_max is 1. Set each feature's coef_min at or below its \
             coef_max."
        );
        assert_eq!(
            err(boxed(&[0.0, 0.0], &[1.0, 1.0], Some(f64::INFINITY))),
            "sgd: coef_sum must be finite, but it is inf. Set coef_sum to a finite number, \
             or leave it out for no constraint on the sum."
        );
        assert_eq!(
            err(boxed(&[0.0, 0.0], &[1.0, 1.0], Some(2.5))),
            "sgd: coef_sum must be one the bounds allow, from 0 to 2, but it is 2.5. Set \
             coef_sum inside that range, or widen coef_min and coef_max."
        );
        assert_eq!(
            err(boxed(
                &[0.0, 0.0],
                &[f64::INFINITY, f64::INFINITY],
                Some(-1.0)
            )),
            "sgd: coef_sum must be one the bounds allow, from 0 to inf, but it is -1. Set \
             coef_sum inside that range, or widen coef_min and coef_max."
        );
        // Every problem at once: a bound list of the wrong length beside a
        // NaN in the other, and a sum that is not finite.
        let all = err(boxed(&[0.0], &[1.0, f64::NAN], Some(f64::NAN)));
        let lines: Vec<&str> = all.lines().collect();
        assert_eq!(lines.len(), 3, "{all}");
        assert!(
            lines[0].starts_with("sgd: coef_min must give one bound"),
            "{all}"
        );
        assert!(
            lines[1].starts_with("sgd: coef_max must be a number"),
            "{all}"
        );
        assert!(
            lines[2].starts_with("sgd: coef_sum must be finite"),
            "{all}"
        );
        // Every bad feature at once, and the range to three figures, each
        // end rounded inward.
        assert_eq!(
            err(boxed(&[f64::NAN; 2], &[1.0, 1.0], None)),
            "sgd: coef_min must be a number for each feature, but it is NaN for features 0 \
             and 1, counting from 0. Set those bounds to a number, or to -inf for no lower \
             bound."
        );
        assert_eq!(
            boxed(&[0.0, 3.0, 4.0], &[1.0, 1.0, 1.0], None)
                .validate(3, "sgd")
                .unwrap_err(),
            "sgd: coef_min must be at most coef_max, but for features 1 and 2, counting from \
             0, coef_min is above coef_max, as at feature 1, where they are 3 and 1. Set each \
             feature's coef_min at or below its coef_max."
        );
        assert_eq!(
            boxed(&[0.11111, 0.0], &[0.22222, 0.0], Some(1.0))
                .validate(k, "sgd")
                .unwrap_err(),
            "sgd: coef_sum must be one the bounds allow, from 0.112 to 0.222, but it is 1. \
             Set coef_sum inside that range, or widen coef_min and coef_max."
        );
        // A sum three figures but for its last bit rounds to those figures,
        // not a step outward: 0.1 + 0.5 is 0.6000000000000001.
        assert_eq!(
            boxed(&[0.1, 0.5], &[0.1, 0.5], Some(1.0))
                .validate(k, "sgd")
                .unwrap_err(),
            "sgd: coef_sum must be one the bounds allow, from 0.6 to 0.6, but it is 1. Set \
             coef_sum inside that range, or widen coef_min and coef_max."
        );
        // A range narrower than its third figure prints as it is, never
        // with crossed ends.
        assert_eq!(
            boxed(&[0.6001, 0.0], &[0.6004, 0.0], Some(1.0))
                .validate(k, "sgd")
                .unwrap_err(),
            "sgd: coef_sum must be one the bounds allow, from 0.6001 to 0.6004, but it is 1. \
             Set coef_sum inside that range, or widen coef_min and coef_max."
        );
        // A range whose ends are three figures exactly prints them as they
        // are, not a step inward (task 358).
        assert_eq!(
            boxed(&[1.0, 0.0], &[2.0, 0.0], Some(5.0))
                .validate(k, "sgd")
                .unwrap_err(),
            "sgd: coef_sum must be one the bounds allow, from 1 to 2, but it is 5. Set \
             coef_sum inside that range, or widen coef_min and coef_max."
        );
        // Ends that round inward to the same figure print as that figure:
        // it lies inside the range.
        assert_eq!(
            boxed(&[0.59951, 0.0], &[0.60049, 0.0], Some(1.0))
                .validate(k, "sgd")
                .unwrap_err(),
            "sgd: coef_sum must be one the bounds allow, from 0.6 to 0.6, but it is 1. Set \
             coef_sum inside that range, or widen coef_min and coef_max."
        );
        // Floors that sum to 0.6000000000000001 accept a sum of 0.6.
        boxed(&[0.1, 0.2, 0.3], &[0.1, 0.2, 0.3], Some(0.6))
            .validate(3, "sgd")
            .unwrap();
        boxed(&[0.0, 0.0], &[1.0, 1.0], Some(2.0))
            .validate(k, "sgd")
            .unwrap();
        boxed(&[f64::NEG_INFINITY; 2], &[f64::INFINITY; 2], Some(-7.0))
            .validate(k, "sgd")
            .unwrap();
        assert!(boxed(&[f64::NEG_INFINITY; 2], &[f64::INFINITY; 2], None).is_trivial());
        assert!(!boxed(&[0.0; 2], &[f64::INFINITY; 2], None).is_trivial());
        assert!(!boxed(&[f64::NEG_INFINITY; 2], &[f64::INFINITY; 2], Some(0.0)).is_trivial());
    }

    /// A `coef_sum` the bounds miss by no more than the rounding slack,
    /// `1e-12·(1 + the largest of |Σ lo|, |Σ hi| and |coef_sum|)`, is
    /// accepted -- at the slack exactly too -- and one past it is refused.
    /// The slack has a floor: near zero it is `1e-12`, not a fraction of
    /// nothing, and at `1e6` it is a millionth.
    #[test]
    fn the_sum_slack_is_relative_with_a_floor() {
        // Each `|Σ| ≤ 1`, so the slack is `1e-12·2` exactly.
        let slack = 1e-12 * 2.0;
        let ok = |lo: f64, hi: f64, s: f64| boxed(&[lo], &[hi], Some(s)).validate(1, "pa");
        ok(0.0, 1.0, -slack).unwrap();
        ok(-1.0, 0.0, slack).unwrap();
        for (lo, hi, s) in [(0.0, 1.0, -3e-12), (-1.0, 0.0, 3e-12)] {
            let e = ok(lo, hi, s).unwrap_err();
            assert!(e.contains("must be one the bounds allow"), "{e}");
        }
        // The floor: bounds and sum all at zero still allow `1e-12`.
        ok(0.0, 0.0, 5e-13).unwrap();
        // Relative: a millionth past a bound of a million is inside it.
        ok(1e6, 2e6, 1e6 - 1e-6).unwrap();
        ok(1e6, 2e6, 1e6 - 3e-6).unwrap_err();
    }

    /// Scales at the ends of the doubles project as the same problem at
    /// ordinary scales does (review 2026-11-23, REG-8 and REG-19): the
    /// argmin of `Σ s_i² (c_i − v_i)²` over the box and the sum does not
    /// move when every `s_i` is multiplied by one number. In the caller's
    /// units the step per unit of `mu` was `1 / s_i²`, infinite at `s_i =
    /// 1e-155` (the projection NaN, and `sgd`'s fit NaN for good) and the
    /// sum of the free ones infinite at `1e-154` (the point left where it
    /// was, off the sum); in the standardized coordinates the bounds
    /// `lo_i s_i` and the weights `1 / s_i` left the range the same way.
    #[test]
    fn scales_at_the_ends_of_the_doubles_project_as_ordinary_ones() {
        let mut s = 17u64;
        let mut checked = 0;
        for trial in 0..400 {
            let k = 1 + trial % 6;
            let lo: Vec<f64> = (0..k)
                .map(|_| {
                    if lcg(&mut s) > 0.3 {
                        f64::NEG_INFINITY
                    } else {
                        lcg(&mut s)
                    }
                })
                .collect();
            let hi: Vec<f64> = lo
                .iter()
                .map(|l| {
                    let h = l.max(-1.0) + 2.0 * lcg(&mut s).abs();
                    if lcg(&mut s) > 0.6 { f64::INFINITY } else { h }
                })
                .collect();
            let scales: Vec<f64> = (0..k).map(|_| 10f64.powf(2.0 * lcg(&mut s))).collect();
            let inside: Vec<f64> = (0..k)
                .map(|i| {
                    let (l, h) = (lo[i].max(-3.0), hi[i].min(3.0));
                    l + (h - l) * (0.5 + 0.5 * lcg(&mut s))
                })
                .collect();
            let total: f64 = inside.iter().sum();
            let c = boxed(&lo, &hi, Some(total));
            c.validate(k, "test").unwrap();
            let v: Vec<f64> = (0..k).map(|_| 4.0 * lcg(&mut s)).collect();
            let mut want = v.clone();
            c.project_in_units(&mut want, &scales, &mut Scratch::default());
            for shift in [
                2f64.powi(-520),
                2f64.powi(-600),
                2f64.powi(520),
                2f64.powi(600),
            ] {
                let far: Vec<f64> = scales.iter().map(|x| x * shift).collect();
                let mut got = v.clone();
                c.project_in_units(&mut got, &far, &mut Scratch::default());
                let mut beta: Vec<f64> = v.iter().zip(&far).map(|(v, s)| v * s).collect();
                c.project(&mut beta, Some(&far), &mut Scratch::default());
                for i in 0..k {
                    let close = |x: f64| (x - want[i]).abs() <= 1e-9 * (1.0 + want[i].abs());
                    assert!(
                        close(got[i]) && got[i] >= lo[i] && got[i] <= hi[i],
                        "trial {trial}, shift {shift:e}, slot {i}: {got:?} against {want:?}"
                    );
                    // The standardized coordinates hold `c_i s_i`, which at
                    // these scales may not be a double: read where it is.
                    let back = beta[i] / far[i];
                    if beta[i].is_normal() && back.is_finite() {
                        assert!(
                            close(back),
                            "trial {trial}, shift {shift:e}, slot {i}: {beta:?} against {want:?}"
                        );
                    }
                }
                assert!((got.iter().sum::<f64>() - total).abs() <= 1e-9 * (1.0 + total.abs()));
                checked += 1;
            }
        }
        assert_eq!(checked, 1600);
    }

    /// Scales far apart, where a step per unit of `mu` is past the doubles
    /// for one coordinate and ordinary for another (review 2026-11-23,
    /// REG-19): the coordinate whose metric is the stiffer stays as near
    /// its value as the box and the sum allow, and the other takes the
    /// rest. `[0.2, 10]` on the box `[0, 2]²` with a sum of 1, the second
    /// the stiffer: `[0, 1]` (it was `[0, 0]`, off the sum). `[0.3, 0.5]`
    /// below 2 with a sum of 1, the second the softer: `[0.3, 0.7]` (it was
    /// `[-1, -3.6e121]`).
    #[test]
    fn scales_far_apart_project_onto_the_sum() {
        type Case<'a> = (&'a [f64], &'a [f64], &'a [f64], [f64; 2], [f64; 2]);
        let cases: [Case; 4] = [
            (
                &[0.0, 0.0],
                &[2.0, 2.0],
                &[1.0, 1e85],
                [0.2, 10.0],
                [0.0, 1.0],
            ),
            (
                &[0.0, 0.0],
                &[2.0, 2.0],
                &[1e-155, 1.0],
                [0.2, 10.0],
                [0.0, 1.0],
            ),
            (
                &[0.0, 0.0],
                &[2.0, 2.0],
                &[1e-200, 1e100],
                [0.2, 10.0],
                [0.0, 1.0],
            ),
            (
                &[f64::NEG_INFINITY, f64::NEG_INFINITY],
                &[2.0, 2.0],
                &[1.0, 1e-85],
                [0.3, 0.5],
                [0.3, 0.7],
            ),
        ];
        for (lo, hi, scales, v, want) in cases {
            let c = boxed(lo, hi, Some(1.0));
            let mut got = v;
            c.project_in_units(&mut got, scales, &mut Scratch::default());
            for i in 0..2 {
                assert!(
                    (got[i] - want[i]).abs() <= 1e-12,
                    "{scales:?}: {got:?} against {want:?}"
                );
            }
            let mut beta = [v[0] * scales[0], v[1] * scales[1]];
            c.project(&mut beta, Some(scales), &mut Scratch::default());
            for i in 0..2 {
                let back = beta[i] / scales[i];
                assert!(
                    (back - want[i]).abs() <= 1e-12,
                    "standardized {scales:?}: {beta:?} against {want:?}"
                );
            }
        }
    }

    /// Two coordinates with a sum, at scale ratios from `10^80` to
    /// `10^300`, against the definition: with `c_1 = S − c_0`, the cost
    /// `s_0² (c_0 − v_0)² + s_1² (S − c_0 − v_1)²` is least at `c_0 = w_0 v_0
    /// + w_1 (S − v_1)`, `w_1 = ρ/(1 + ρ)`, `ρ = (s_1/s_0)²`, then clamped to
    /// the interval the box and the sum leave `c_0`.
    #[test]
    fn two_coordinates_far_apart_meet_the_definition() {
        let mut s = 23u64;
        for trial in 0..2000 {
            let lo = [-1.0 - lcg(&mut s).abs(), -1.0 - lcg(&mut s).abs()];
            let hi = [1.0 + lcg(&mut s).abs(), 1.0 + lcg(&mut s).abs()];
            let total = lcg(&mut s);
            let v = [5.0 * lcg(&mut s), 5.0 * lcg(&mut s)];
            // Two scales inside `10^±300`, `10^80` to `10^300` apart.
            let e = 80.0 + 220.0 * lcg(&mut s).abs();
            let e0 = (300.0 - e) * lcg(&mut s);
            let (a, b) = (e0 - e / 2.0, e0 + e / 2.0);
            let scales = if lcg(&mut s) > 0.0 {
                [10f64.powf(a), 10f64.powf(b)]
            } else {
                [10f64.powf(b), 10f64.powf(a)]
            };
            let log_rho = 2.0 * (scales[1].ln() - scales[0].ln());
            let w1 = 1.0 / (1.0 + (-log_rho).exp());
            let w0 = 1.0 / (1.0 + log_rho.exp());
            let free = w0 * v[0] + w1 * (total - v[1]);
            let c0 = free.clamp(lo[0].max(total - hi[1]), hi[0].min(total - lo[1]));
            let want = [c0, total - c0];
            let c = boxed(&lo, &hi, Some(total));
            let mut got = v;
            c.project_in_units(&mut got, &scales, &mut Scratch::default());
            for i in 0..2 {
                assert!(
                    (got[i] - want[i]).abs() <= 1e-12 * (1.0 + want[i].abs()),
                    "trial {trial}, {scales:?}: {got:?} against {want:?}"
                );
            }
        }
    }
}
