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


/// Bounds on the slopes; `-inf` / `inf` for none. `sum` fixes the slopes'
/// total in the caller's units.
#[derive(Debug, Clone, PartialEq)]
pub struct Constraint {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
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
    /// one of the O(k log k) reads.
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
            // that read alone cost the unscaled simplex 9%.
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

