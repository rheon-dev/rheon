//! Additional specification and calibration diagnostics: Engle's ARCH LM test,
//! White's heteroskedasticity test, and Spiegelhalter's z-test for binary
//! probability calibration.
//!
//! Each accumulator uses exponentially weighted moments/sums with zero
//! allocation on the per-row update path, ages on missing or zero-weight rows
//! (hard rule 9), and fits inside a bounded per-group state budget.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::solve::{KEPT_ORDER, Solves, solve_in};

/// Default per-group byte cap for specification diagnostic state (256 KiB).
pub const SPEC_DIAG_CAP_BYTES: usize = crate::clock_span::DEFAULT_STATE_BYTES as usize;

/// Default lag order for Engle's ARCH LM test.
pub const DEFAULT_ARCH_LM_LAGS: usize = 10;

/// Largest feature count `k` whose full White test (linear + squares +
/// cross-products) fits inside [`SPEC_DIAG_CAP_BYTES`] for a single slot.
pub const MAX_WHITE_FULL_K: usize = 21;

/// Largest feature count `k` whose squares-only White test
/// (`interaction_terms = false`) fits inside [`SPEC_DIAG_CAP_BYTES`] for a
/// single slot.
pub const MAX_WHITE_SQUARES_K: usize = 253;

#[derive(Default)]
struct ReadScratch {
    solves: Solves,
    a: Vec<f64>,
    b: Vec<f64>,
    x: Vec<f64>,
}

thread_local! {
    static READ: std::cell::Cell<Option<Box<ReadScratch>>> = const { std::cell::Cell::new(None) };
}

fn with_scratch<T>(order: usize, f: impl FnOnce(&mut ReadScratch) -> T) -> T {
    let mut sc = READ.take().unwrap_or_default();
    let out = f(&mut sc);
    if order >= KEPT_ORDER {
        *sc = ReadScratch::default();
    }
    READ.set(Some(sc));
    out
}

/// Centred `R²` of column `y` regressed on columns `xs` in `m`.
fn r2_from(m: &crate::EwCov, xs: &[usize], y: usize) -> Option<f64> {
    let var_y = m.var(y);
    if var_y.is_nan() || var_y <= 0.0 {
        return None;
    }
    let p = xs.len();
    if p == 0 {
        return Some(0.0);
    }
    with_scratch(p, |sc| {
        sc.a.clear();
        sc.a.resize(p * p, 0.0);
        for (r, &i) in xs.iter().enumerate() {
            for (c, &j) in xs[..=r].iter().enumerate() {
                sc.a[r * p + c] = m.cov(i, j);
            }
        }
        sc.b.clear();
        sc.b.extend(xs.iter().map(|&i| m.cov(i, y)));
        let attempts = solve_in(&mut sc.solves, &sc.a, &sc.b, p, 1, &mut sc.x)?;
        if attempts != 0 {
            return None;
        }
        let fit: f64 = sc.x.iter().zip(&sc.b).map(|(a, b)| a * b).sum();
        Some((fit / var_y).clamp(0.0, 1.0))
    })
}

/// Engle's (1982) ARCH LM test on out-of-sample squared residuals `e_t²`:
/// auxiliary regression of `e_t²` on `(1, e_{t-1}², ..., e_{t-L}²)`, emitting
/// `LM = n_kish * R² ~ χ²(L)`.
///
/// A row enters the moments once `L` prior scored squared residuals are in the
/// ring (matching `statsmodels.stats.diagnostic.het_arch`). Zero-weight and
/// non-finite rows only age the moments and do not enter the lag ring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchLm {
    lags: usize,
    /// EW centred moments of `(e_t², e_{t-1}², ..., e_{t-L}²)`, width `lags + 1`.
    moments: crate::EwCov,
    /// Last `lags` scored squared residuals, newest first.
    ring: VecDeque<f64>,
    #[serde(skip)]
    row: crate::ewcov::Scratch,
}

impl ArchLm {
    /// Empty ARCH LM accumulator of lag order `lags` (`lags >= 1`).
    pub fn new(lags: usize) -> Self {
        Self {
            lags,
            moments: crate::EwCov::new(lags + 1).without_runs(),
            ring: VecDeque::with_capacity(lags),
            row: Default::default(),
        }
    }

    /// Exact byte footprint of one slot's state at lag order `lags`.
    pub const fn state_bytes(lags: usize) -> usize {
        let d = lags + 1;
        8 * (d * (d + 1) / 2 + d + 2 + lags)
    }

    /// Whether a restored accumulator matches lag order `lags` and holds only
    /// finite entries.
    pub fn has_shape(&self, lags: usize) -> bool {
        self.lags == lags
            && lags >= 1
            && self.ring.len() <= lags
            && self.moments.has_shape(lags + 1)
            && self.moments.q_sum().is_some()
            && self.ring.iter().all(|v| v.is_finite() && *v >= 0.0)
    }

    /// Age the moments by decay factor `lam` without folding a row.
    pub fn age(&mut self, lam: f64) {
        self.moments.decay(lam);
    }

    /// Clear the lag ring across a clock break (capped gap or session change).
    pub fn clear_lags(&mut self) {
        self.ring.clear();
    }

    /// Fold one scored row's out-of-sample residual `e` at decay `lam` and
    /// weight `w`. Non-finite or zero-weight rows only age.
    pub fn update(&mut self, e: f64, lam: f64, w: f64) {
        if !(e.is_finite() && w > 0.0) {
            return self.age(lam);
        }
        let e2 = e * e;
        let guard = w * e2 * e2;
        if !(guard * guard).is_finite() {
            return self.age(lam);
        }
        if self.ring.len() == self.lags {
            self.row.0.clear();
            self.row.0.reserve(self.lags + 1);
            self.row.0.push(e2);
            self.row.0.extend(self.ring.iter().copied());
            self.moments.update(&self.row.0, lam, w);
        } else {
            self.age(lam);
        }
        if self.lags > 0 {
            self.ring.push_front(e2);
            self.ring.truncate(self.lags);
        }
    }

    /// Engle's `LM = n_kish * R²` (`χ²(lags)` under no ARCH), or `None` until
    /// `n_kish > lags + 1` and the lagged moments factorize.
    pub fn lm(&self) -> Option<f64> {
        let n = self.moments.n_kish()?;
        if n <= (self.lags + 1) as f64 {
            return None;
        }
        let xs: Vec<usize> = (1..=self.lags).collect();
        Some(n * r2_from(&self.moments, &xs, 0)?)
    }
}

/// White's (1980) heteroskedasticity test on out-of-sample squared residuals:
/// auxiliary regression of `e²` on a constant and either:
/// - `interaction_terms = true`: `(x_i, x_i x_j for i <= j)` (`q = k + k(k+1)/2`)
/// - `interaction_terms = false`: squares `(x_i²)` alone (`q = k`, matching
///   `statsmodels.stats.diagnostic.het_white(..., interaction_terms=False)`).
///
/// Emits `LM = n_kish * R² ~ χ²(q)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhiteTest {
    k: usize,
    interaction_terms: bool,
    /// EW centred moments of `(e², phi...)`, width `1 + q`.
    moments: crate::EwCov,
    #[serde(skip)]
    row: crate::ewcov::Scratch,
}

impl WhiteTest {
    /// Number of auxiliary regressors `q` for `k` features.
    pub const fn n_terms(k: usize, interaction_terms: bool) -> usize {
        if interaction_terms {
            k + k * (k + 1) / 2
        } else {
            k
        }
    }

    /// Exact byte footprint of one slot's state.
    pub const fn state_bytes(k: usize, interaction_terms: bool) -> usize {
        let d = Self::n_terms(k, interaction_terms) + 1;
        8 * (d * (d + 1) / 2 + d + 2)
    }

    /// Empty White test accumulator for `k` features.
    pub fn new(k: usize, interaction_terms: bool) -> Self {
        let q = Self::n_terms(k, interaction_terms);
        Self {
            k,
            interaction_terms,
            moments: crate::EwCov::new(q + 1).without_runs(),
            row: Default::default(),
        }
    }

    /// Whether a restored accumulator matches `(k, interaction_terms)`.
    pub fn has_shape(&self, k: usize, interaction_terms: bool) -> bool {
        let q = Self::n_terms(k, interaction_terms);
        self.k == k
            && self.interaction_terms == interaction_terms
            && self.moments.has_shape(q + 1)
            && self.moments.q_sum().is_some()
    }

    /// Age the moments by decay factor `lam` without folding a row.
    pub fn age(&mut self, lam: f64) {
        self.moments.decay(lam);
    }

    /// Fold one scored row `(x, e)` at decay `lam` and weight `w`. Non-finite
    /// or zero-weight rows, or rows whose terms would overflow moment sums,
    /// only age.
    pub fn update(&mut self, x: &[f64], e: f64, lam: f64, w: f64) {
        if !(e.is_finite() && w > 0.0 && x.len() == self.k && x.iter().all(|v| v.is_finite())) {
            return self.age(lam);
        }
        let e2 = e * e;
        let held = |t: f64| {
            let s = w * t * t;
            (s * s).is_finite()
        };
        if !held(e2) {
            return self.age(lam);
        }
        let q = Self::n_terms(self.k, self.interaction_terms);
        self.row.0.clear();
        self.row.0.reserve(q + 1);
        self.row.0.push(e2);
        if self.interaction_terms {
            for &xi in x {
                if !held(xi) {
                    return self.age(lam);
                }
                self.row.0.push(xi);
            }
            for i in 0..self.k {
                for j in i..self.k {
                    let prod = x[i] * x[j];
                    if !held(prod) {
                        return self.age(lam);
                    }
                    self.row.0.push(prod);
                }
            }
        } else {
            for &xi in x {
                let sq = xi * xi;
                if !held(sq) {
                    return self.age(lam);
                }
                self.row.0.push(sq);
            }
        }
        self.moments.update(&self.row.0, lam, w);
    }

    /// White's `LM = n_kish * R²` over feature subset `idx` (matching
    /// `Specification::breusch_pagan`). `None` if `idx` is empty, `n_kish` is
    /// not past `q_sub + 1`, or the moments do not factorize.
    pub fn lm(&self, idx: &[usize]) -> Option<f64> {
        let n = self.moments.n_kish()?;
        if idx.is_empty() {
            return None;
        }
        let cols: Vec<usize> = if self.interaction_terms {
            let mut v = Vec::with_capacity(idx.len() + idx.len() * (idx.len() + 1) / 2);
            // Linear terms live at 1..=k.
            for &fi in idx {
                v.push(1 + fi);
            }
            // Upper-triangle products `(a, b)` with `a <= b` live starting at `1 + k`.
            let pair_col = |a: usize, b: usize| -> usize {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                // Offset of row `lo` in an upper triangle of side `k`:
                // sum_{r=0..lo} (k - r) = lo * k - lo * (lo - 1) / 2.
                let row_off = lo * self.k - lo * lo.saturating_sub(1) / 2;
                1 + self.k + row_off + (hi - lo)
            };
            for (pos, &fi) in idx.iter().enumerate() {
                for &fj in &idx[pos..] {
                    v.push(pair_col(fi, fj));
                }
            }
            v
        } else {
            idx.iter().map(|&fi| 1 + fi).collect()
        };
        if n <= (cols.len() + 1) as f64 {
            return None;
        }
        Some(n * r2_from(&self.moments, &cols, 0)?)
    }
}

/// Spiegelhalter's (1986) z-statistic for binary probability calibration:
///
/// ```text
/// z = Σ ω_t (y_t − p_t)(1 − 2 p_t) / sqrt(Σ ω_t² (1 − 2 p_t)² p_t (1 − p_t))
/// ```
///
/// At unit weights with no decay (`lam = 1, w = 1`) this matches MAPIE's
/// `spiegelhalter_statistic`; under decay and weights the squared weights in
/// the denominator keep `Var(z) = 1` under calibrated probabilities.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Spiegelhalter {
    /// `Σ ω (y - p)(1 - 2p)`
    num: f64,
    /// `Σ ω² (1 - 2p)² p (1 - p)`
    den: f64,
    /// `Σ ω`
    w: f64,
}

impl Spiegelhalter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_shape(&self) -> bool {
        self.num.is_finite()
            && self.den.is_finite()
            && self.w.is_finite()
            && self.den >= 0.0
            && self.w >= 0.0
    }

    pub fn age(&mut self, lam: f64) {
        self.num *= lam;
        self.den *= lam * lam;
        self.w *= lam;
    }

    /// Fold one scored binary row `(pred, y)` at decay `lam` and weight `w`.
    /// Non-finite values, probabilities outside `[0, 1]`, or zero weights only
    /// age.
    pub fn update(&mut self, pred: f64, y: f64, lam: f64, w: f64) {
        self.age(lam);
        if !(pred.is_finite() && y.is_finite() && w > 0.0 && (0.0..=1.0).contains(&pred)) {
            return;
        }
        let a = 1.0 - 2.0 * pred;
        let dn = w * (y - pred) * a;
        let dd = (w * w) * (a * a) * pred * (1.0 - pred);
        let nn = self.num + dn;
        let nd = self.den + dd;
        let nw = self.w + w;
        if nn.is_finite() && nd.is_finite() && nw.is_finite() {
            self.num = nn;
            self.den = nd;
            self.w = nw;
        }
    }

    /// Spiegelhalter's z-statistic (`N(0, 1)` under calibrated probabilities),
    /// or `None` when the denominator is not positive.
    pub fn z(&self) -> Option<f64> {
        (self.w > 0.0 && self.den > 0.0).then(|| self.num / self.den.sqrt())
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

    #[test]
    fn arch_lm_cap_and_zero_weight_invariance() {
        assert_eq!(ArchLm::state_bytes(1), 64);
        assert_eq!(ArchLm::state_bytes(4), 208);
        assert_eq!(ArchLm::state_bytes(10), 712);
        assert_eq!(ArchLm::state_bytes(30), 4472);

        let mut st = 5201u64;
        let mut a = ArchLm::new(4);
        let mut b = ArchLm::new(4);
        let lam_step = 0.5_f64.powf(1.0 / 30.0);
        let mut carry = 1.0;
        for i in 0..150 {
            let e = lcg(&mut st) * 2.0;
            let w = if i == 0 || i % 7 == 0 { 0.0 } else { 1.0 };
            let lam = if i == 0 { 1.0 } else { lam_step };
            a.update(e, lam, w);
            if i > 0 {
                carry *= lam_step;
            }
            if w > 0.0 {
                b.update(e, carry, w);
                carry = 1.0;
            }
        }
        let za = a.lm().unwrap();
        let zb = b.lm().unwrap();
        assert!((za - zb).abs() <= 1e-12 * za.abs().max(1.0), "{za} vs {zb}");
        assert!(a.has_shape(4));
    }

    #[test]
    fn white_test_caps_and_subsets() {
        assert_eq!(WhiteTest::state_bytes(21, true), 259_088);
        assert!(WhiteTest::state_bytes(MAX_WHITE_FULL_K, true) <= SPEC_DIAG_CAP_BYTES);
        assert!(WhiteTest::state_bytes(MAX_WHITE_FULL_K + 1, true) > SPEC_DIAG_CAP_BYTES);
        assert!(WhiteTest::state_bytes(MAX_WHITE_SQUARES_K, false) <= SPEC_DIAG_CAP_BYTES);
        assert!(WhiteTest::state_bytes(MAX_WHITE_SQUARES_K + 1, false) > SPEC_DIAG_CAP_BYTES);

        let mut st = 5202u64;
        let mut full = WhiteTest::new(3, true);
        let mut sub = WhiteTest::new(2, true);
        for _ in 0..200 {
            let x = [lcg(&mut st), lcg(&mut st), lcg(&mut st)];
            let e = lcg(&mut st) * (1.0 + x[0] * x[0] + x[2] * x[2]);
            full.update(&x, e, 1.0, 1.0);
            sub.update(&[x[0], x[2]], e, 1.0, 1.0);
        }
        let lm_full_sub = full.lm(&[0, 2]).unwrap();
        let lm_sub = sub.lm(&[0, 1]).unwrap();
        assert!(
            (lm_full_sub - lm_sub).abs() <= 1e-12 * lm_sub.abs().max(1.0),
            "{lm_full_sub} vs {lm_sub}"
        );
    }

    #[test]
    fn spiegelhalter_matches_direct_formula() {
        let mut st = 5203u64;
        let mut sp = Spiegelhalter::new();
        let (mut num, mut den) = (0.0, 0.0);
        for _ in 0..200 {
            let p = 0.1 + 0.8 * ((lcg(&mut st) + 1.0) * 0.5);
            let y = if lcg(&mut st) > 0.0 { 1.0 } else { 0.0 };
            sp.update(p, y, 1.0, 1.0);
            let a = 1.0 - 2.0 * p;
            num += (y - p) * a;
            den += a * a * p * (1.0 - p);
        }
        let want = num / den.sqrt();
        let got = sp.z().unwrap();
        assert!((got - want).abs() <= 1e-13, "{got} vs {want}");
        assert!(sp.has_shape());
    }

    /// The auxiliary regression's `n_kish · R²` by its definition, from
    /// rows `(y, xs)` at weights `ω`: the weighted normal equations of `y`
    /// on `[1, xs]` solved by `crate::oracle`'s LU, which no accumulator
    /// here runs, and the centred weighted `R²` of the fit.
    fn lm_by_definition(rows: &[(f64, Vec<f64>, f64)]) -> f64 {
        let p = rows[0].1.len() + 1;
        let (mut a, mut b) = (vec![0.0; p * p], vec![0.0; p]);
        let (mut sw, mut sw2) = (0.0, 0.0);
        for (y, xs, w) in rows {
            let z: Vec<f64> = std::iter::once(1.0).chain(xs.iter().copied()).collect();
            for i in 0..p {
                b[i] += w * z[i] * y;
                for j in 0..p {
                    a[i * p + j] += w * z[i] * z[j];
                }
            }
            sw += w;
            sw2 += w * w;
        }
        let beta = crate::oracle::solve(&a, &b);
        let ybar = rows.iter().map(|(y, _, w)| w * y).sum::<f64>() / sw;
        let (mut ss_res, mut ss_tot) = (0.0, 0.0);
        for (y, xs, w) in rows {
            let fit = beta[0] + xs.iter().zip(&beta[1..]).map(|(x, c)| x * c).sum::<f64>();
            ss_res += w * (y - fit) * (y - fit);
            ss_tot += w * (y - ybar) * (y - ybar);
        }
        (sw * sw / sw2) * (1.0 - ss_res / ss_tot)
    }

    /// Review 584, P3-18: ARCH LM against its auxiliary regression solved by
    /// the oracle, unweighted and under a decay with weights; `None` up to
    /// `n_kish = L + 1` and a value one row past it; a cleared ring takes
    /// `L` rows to refill before a row is folded again; a row whose fourth
    /// power overflows only ages.
    #[test]
    fn arch_lm_is_its_auxiliary_regression_on_both_sides_of_its_threshold() {
        let lags = 3;
        for (lam, weighted) in [(1.0, false), (0.5f64.powf(1.0 / 40.0), true)] {
            let mut st = 5841u64;
            let mut a = ArchLm::new(lags);
            let mut e2s: Vec<f64> = Vec::new();
            let mut rows: Vec<(f64, Vec<f64>, f64)> = Vec::new();
            for i in 0..120 {
                let e = lcg(&mut st) * (1.0 + 0.5 * (i % 5) as f64);
                let w = if weighted {
                    0.5 + (lcg(&mut st) + 1.0)
                } else {
                    1.0
                };
                a.update(e, lam, w);
                for r in &mut rows {
                    r.2 *= lam;
                }
                if e2s.len() >= lags {
                    let xs: Vec<f64> = e2s[e2s.len() - lags..].iter().rev().copied().collect();
                    rows.push((e * e, xs, w));
                }
                e2s.push(e * e);
                let n_kish = if rows.is_empty() {
                    0.0
                } else {
                    let sw: f64 = rows.iter().map(|r| r.2).sum();
                    let sw2: f64 = rows.iter().map(|r| r.2 * r.2).sum();
                    sw * sw / sw2
                };
                match a.lm() {
                    None => assert!(n_kish <= (lags + 1) as f64 + 1e-9, "row {i}: {n_kish}"),
                    Some(got) => {
                        assert!(n_kish > (lags + 1) as f64 - 1e-9, "row {i}: {n_kish}");
                        let want = lm_by_definition(&rows);
                        assert!(
                            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                            "lam {lam}, row {i}: {got} vs {want}"
                        );
                    }
                }
            }
            assert!(a.lm().is_some());
        }
        // Unweighted, undecayed: rows L..2L+1 fill the regression to n = L + 1
        // (None), the next makes it L + 2 (a value).
        let mut a = ArchLm::new(lags);
        let mut st = 5842u64;
        for _ in 0..(2 * lags + 1) {
            a.update(lcg(&mut st), 1.0, 1.0);
        }
        assert!(a.lm().is_none());
        a.update(lcg(&mut st), 1.0, 1.0);
        assert!(a.lm().is_some());
        // A cleared ring folds no row until it holds L lags again.
        let before = a.clone();
        a.clear_lags();
        for _ in 0..lags {
            a.update(0.3, 1.0, 1.0);
        }
        assert_eq!(a.lm(), before.lm(), "the ring refilling folds nothing");
        // A row whose e^4 overflows only ages.
        let held = a.clone();
        a.update(1e80, 1.0, 1.0);
        assert_eq!(a.lm(), held.lm());
    }

    /// Review 584, P3-18: White's test against its auxiliary regression
    /// solved by the oracle, with and without the cross products, under a
    /// decay with weights; `None` up to `n_kish = q + 1`.
    #[test]
    fn white_is_its_auxiliary_regression_on_both_sides_of_its_threshold() {
        for interaction in [true, false] {
            let k = 2;
            let q = WhiteTest::n_terms(k, interaction);
            let lam = 0.5f64.powf(1.0 / 60.0);
            let mut t = WhiteTest::new(k, interaction);
            let mut rows: Vec<(f64, Vec<f64>, f64)> = Vec::new();
            let mut st = 5843u64;
            for i in 0..150 {
                let x = [lcg(&mut st), lcg(&mut st)];
                let e = lcg(&mut st) * (1.0 + x[0] * x[0]);
                let w = 0.5 + (lcg(&mut st) + 1.0);
                t.update(&x, e, lam, w);
                for r in &mut rows {
                    r.2 *= lam;
                }
                let terms = if interaction {
                    vec![x[0], x[1], x[0] * x[0], x[0] * x[1], x[1] * x[1]]
                } else {
                    vec![x[0] * x[0], x[1] * x[1]]
                };
                rows.push((e * e, terms, w));
                let sw: f64 = rows.iter().map(|r| r.2).sum();
                let sw2: f64 = rows.iter().map(|r| r.2 * r.2).sum();
                let n_kish = sw * sw / sw2;
                match t.lm(&[0, 1]) {
                    None => assert!(n_kish <= (q + 1) as f64 + 1e-9, "row {i}: {n_kish}"),
                    Some(got) => {
                        let want = lm_by_definition(&rows);
                        assert!(
                            (got - want).abs() <= 1e-8 * want.abs().max(1.0),
                            "interaction {interaction}, row {i}: {got} vs {want}"
                        );
                    }
                }
            }
            assert!(t.lm(&[0, 1]).is_some());
        }
    }

    /// Review 584, P3-18: Spiegelhalter's `z` under a decay with weights is
    /// its formula at weights `ω_t = w_t λ^(n − t)`, the denominator's at
    /// `ω²`, which keeps `Var(z) = 1`.
    #[test]
    fn spiegelhalter_under_a_decay_is_its_formula_at_the_decayed_weights() {
        let lam = 0.5f64.powf(1.0 / 25.0);
        let mut st = 5844u64;
        let mut sp = Spiegelhalter::new();
        let mut rows = Vec::new();
        for _ in 0..200 {
            let p = 0.05 + 0.9 * ((lcg(&mut st) + 1.0) * 0.5);
            let y = if lcg(&mut st) > 0.0 { 1.0 } else { 0.0 };
            let w = 0.5 + (lcg(&mut st) + 1.0);
            sp.update(p, y, lam, w);
            rows.push((p, y, w));
        }
        let n = rows.len();
        let (mut num, mut den) = (0.0, 0.0);
        for (t, (p, y, w)) in rows.iter().enumerate() {
            let omega = w * lam.powi((n - 1 - t) as i32);
            let a = 1.0 - 2.0 * p;
            num += omega * (y - p) * a;
            den += omega * omega * a * a * p * (1.0 - p);
        }
        let want = num / den.sqrt();
        let got = sp.z().unwrap();
        assert!(
            (got - want).abs() <= 1e-11 * want.abs().max(1.0),
            "{got} vs {want}"
        );
    }

    /// A restored accumulator fits only as it was built: each condition broken
    /// alone says no, and the bounds themselves say yes.
    #[test]
    fn a_restored_accumulator_of_the_wrong_shape_does_not_fit() {
        let mut st = 5845u64;
        let mut arch = ArchLm::new(3);
        for _ in 0..10 {
            arch.update(lcg(&mut st), 1.0, 1.0);
        }
        assert!(arch.has_shape(3));
        assert!(!arch.has_shape(2) && !arch.has_shape(4));
        let with = |edit: &dyn Fn(&mut ArchLm)| {
            let mut a = arch.clone();
            edit(&mut a);
            a.has_shape(3)
        };
        assert!(!with(&|a| a.lags = 4), "lags");
        assert!(!with(&|a| a.ring.push_front(1.0)), "ring too long");
        assert!(
            with(&|a| {
                a.ring.pop_back();
            }),
            "a ring still filling"
        );
        assert!(with(&|a| a.ring[0] = 0.0), "a residual of 0");
        assert!(!with(&|a| a.ring[1] = -1.0), "a negative square");
        assert!(!with(&|a| a.ring[1] = f64::NAN), "a NaN square");
        assert!(!with(&|a| a.ring[1] = f64::INFINITY), "an infinite square");
        assert!(
            !with(&|a| a.moments = crate::EwCov::new(3)),
            "moments' width"
        );
        assert!(
            !with(&|a| {
                let zeros = vec![0.0; 4];
                a.moments.set_moments(&zeros, &[0.0; 16], 1.0, None);
            }),
            "no weights' squares"
        );
        assert!(!ArchLm::new(0).has_shape(0), "no lags");

        let white = WhiteTest::new(2, true);
        assert!(white.has_shape(2, true));
        assert!(!white.has_shape(3, true) && !white.has_shape(2, false));
        let with = |edit: &dyn Fn(&mut WhiteTest)| {
            let mut w = white.clone();
            edit(&mut w);
            w.has_shape(2, true)
        };
        assert!(!with(&|w| w.k = 3), "k");
        assert!(!with(&|w| w.interaction_terms = false), "terms");
        assert!(
            !with(&|w| w.moments = crate::EwCov::new(3)),
            "moments' width"
        );
        assert!(
            !with(&|w| w.moments.set_moments(&[0.0; 6], &[0.0; 36], 1.0, None)),
            "no weights' squares"
        );

        let z = |num: f64, den: f64, w: f64| Spiegelhalter { num, den, w }.has_shape();
        assert!(z(0.0, 0.0, 0.0) && z(-3.0, 1.0, 2.0));
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(!z(bad, 1.0, 1.0) && !z(0.0, bad, 1.0) && !z(0.0, 1.0, bad));
        }
        assert!(!z(0.0, -1e-300, 1.0) && !z(0.0, 1.0, -1e-300));
    }

    /// A row the ARCH LM cannot take only ages: not finite, of no weight or
    /// less, or whose `w e⁴` squared leaves the doubles; one just inside
    /// is folded.
    #[test]
    fn a_row_the_arch_test_cannot_take_only_ages() {
        let mut st = 5846u64;
        let mut a = ArchLm::new(2);
        for _ in 0..6 {
            a.update(lcg(&mut st), 1.0, 1.0);
        }
        // (e, w): not finite, of no weight or less, or with `w e⁴` of 1e154
        // or more, whose square is past 1.8e308.
        let aged = [
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (1.0, 0.0),
            (1.0, -1.0),
            (1e39, 1.0),
            (1e14, 1e100),
            (1e-10, 1e200),
        ];
        for (e, w) in aged {
            let mut got = a.clone();
            got.update(e, 0.5, w);
            let mut want = a.clone();
            want.age(0.5);
            assert_eq!(got, want, "e {e}, w {w}");
        }
        for (e, w) in [(1e38, 1.0), (1e13, 1e100), (1e-12, 1e200), (0.5, 1e-3)] {
            let mut got = a.clone();
            got.update(e, 0.5, w);
            assert_eq!(got.ring[0], e * e, "e {e}, w {w}");
        }
    }

    /// As for the ARCH test, White's: and each term of the auxiliary row is
    /// held the same way, with the row aged where any one is not.
    #[test]
    fn a_row_whites_test_cannot_take_only_ages() {
        let mut st = 5847u64;
        for interaction in [true, false] {
            let mut t = WhiteTest::new(2, interaction);
            for _ in 0..8 {
                t.update(&[lcg(&mut st), lcg(&mut st)], lcg(&mut st), 1.0, 1.0);
            }
            let ok = [0.3, -0.2];
            // `held(v)`: `(w v²)²` finite. e² with `w e⁴`; a feature or a
            // product at `w v²`.
            let mut aged: Vec<(Vec<f64>, f64, f64)> = vec![
                (vec![0.3, -0.2], f64::NAN, 1.0),
                (vec![0.3, -0.2], 1.0, 0.0),
                (vec![0.3, -0.2], 1.0, -1.0),
                (vec![0.3], 1.0, 1.0),
                (vec![0.3, -0.2, 0.1], 1.0, 1.0),
                (vec![f64::NAN, -0.2], 1.0, 1.0),
                (vec![0.3, f64::INFINITY], 1.0, 1.0),
                (ok.to_vec(), 1e39, 1.0),
                (ok.to_vec(), 1e14, 1e100),
            ];
            let mut kept: Vec<(Vec<f64>, f64, f64)> =
                vec![(ok.to_vec(), 1e38, 1.0), (ok.to_vec(), 1e13, 1e100)];
            if interaction {
                // `[1e77, 0]`: the feature is held and `x0² = 1e154`, its
                // square's term, is not. `[1e39, 1e39]`: the features are
                // held, their squares and product, 1e78, are not.
                aged.push((vec![1e77, 0.0], 1.0, 1.0));
                aged.push((vec![0.0, 1e77], 1.0, 1.0));
                aged.push((vec![1e39, 1e39], 1.0, 1.0));
                aged.push((vec![1e14, 1e14], 1.0, 1e100));
                // The feature's `w x²` alone is past: its `w x⁴` and `w e⁴`
                // are held.
                aged.push((vec![1e-5, 0.0], 1e-5, 1e170));
                kept.push((vec![1e38, 1e38], 1.0, 1.0));
                kept.push((vec![1e13, 1e13], 1.0, 1e100));
            } else {
                // The squares alone: `held(x²)`, x⁴ w² inside.
                aged.push((vec![1e39, 0.0], 1.0, 1.0));
                aged.push((vec![0.0, 1e39], 1.0, 1.0));
                aged.push((vec![1e14, 0.0], 1.0, 1e100));
                kept.push((vec![1e38, -1e38], 1.0, 1.0));
                kept.push((vec![1e13, 0.0], 1.0, 1e100));
            }
            for (x, e, w) in aged {
                let mut got = t.clone();
                got.update(&x, e, 0.5, w);
                let mut want = t.clone();
                want.age(0.5);
                assert_eq!(got, want, "{interaction} x {x:?}, e {e}, w {w}");
            }
            for (x, e, w) in kept {
                let mut got = t.clone();
                got.update(&x, e, 0.5, w);
                let mut want = t.clone();
                want.age(0.5);
                assert_ne!(got, want, "{interaction} x {x:?}, e {e}, w {w}");
            }
        }
    }

    /// White's test over a subset of features, in any order, is its
    /// auxiliary regression on those features' terms, and `None` while the
    /// rows are no more than the terms and one.
    #[test]
    fn white_over_a_subset_is_its_auxiliary_regression_on_it() {
        for interaction in [true, false] {
            let k = 4;
            let mut t = WhiteTest::new(k, interaction);
            let mut rows: Vec<Vec<f64>> = Vec::new();
            let mut es = Vec::new();
            let mut st = 5848u64;
            assert_eq!(t.lm(&[]), None);
            for i in 0..80 {
                let x: Vec<f64> = (0..k).map(|_| lcg(&mut st)).collect();
                let e = lcg(&mut st) * (1.0 + x[2] * x[2]);
                t.update(&x, e, 1.0, 1.0);
                rows.push(x);
                es.push(e * e);
                for idx in [&[1usize, 3][..], &[3, 1], &[0, 1, 2, 3], &[2]] {
                    type Term = Box<dyn Fn(&[f64]) -> f64>;
                    let mut terms: Vec<Term> = Vec::new();
                    for (pos, &fi) in idx.iter().enumerate() {
                        if interaction {
                            terms.push(Box::new(move |x: &[f64]| x[fi]));
                            for &fj in &idx[pos..] {
                                terms.push(Box::new(move |x: &[f64]| x[fi] * x[fj]));
                            }
                        } else {
                            terms.push(Box::new(move |x: &[f64]| x[fi] * x[fi]));
                        }
                    }
                    let q = terms.len();
                    // At unit weights `n_kish` is the rows: a value from
                    // `q + 2` rows, none at `q + 1`.
                    let got = t.lm(idx);
                    if i < q + 1 {
                        assert_eq!(got, None, "{interaction} {idx:?} row {i}");
                        continue;
                    }
                    let got = got.unwrap_or_else(|| panic!("{interaction} {idx:?} row {i}"));
                    if i > q + 20 {
                        let data: Vec<(f64, Vec<f64>, f64)> = rows
                            .iter()
                            .zip(&es)
                            .map(|(x, &y)| (y, terms.iter().map(|f| f(x)).collect(), 1.0))
                            .collect();
                        let want = lm_by_definition(&data);
                        assert!(
                            (got - want).abs() <= 1e-7 * want.abs().max(1.0),
                            "{interaction} {idx:?} row {i}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    /// An ARCH test of no lags has no regressors, so `R²` is 0; and a
    /// residual of one size throughout has no spread to explain.
    #[test]
    fn without_regressors_or_spread() {
        let mut a = ArchLm::new(0);
        let mut st = 5849u64;
        for _ in 0..5 {
            a.update(lcg(&mut st), 1.0, 1.0);
        }
        assert_eq!(a.lm(), Some(0.0));
        let mut none = ArchLm::new(0);
        for i in 0..5 {
            none.update(if i % 2 == 0 { 0.5 } else { -0.5 }, 1.0, 1.0);
        }
        assert_eq!(none.lm(), None, "no spread, no regressors");
        let mut flat = ArchLm::new(1);
        for i in 0..20 {
            flat.update(if i % 2 == 0 { 0.5 } else { -0.5 }, 1.0, 1.0);
        }
        assert_eq!(flat.lm(), None);
    }

    /// Ageing moves a test's state, a Spiegelhalter's weight by `λ` itself,
    /// and a White test of no features takes rows without regressors.
    #[test]
    fn ageing_moves_the_state_and_no_features_is_a_test_without_regressors() {
        let mut st = 5850u64;
        let mut t = WhiteTest::new(2, true);
        for _ in 0..8 {
            t.update(&[lcg(&mut st), lcg(&mut st)], lcg(&mut st), 1.0, 1.0);
        }
        let mut aged = t.clone();
        aged.age(0.5);
        assert_ne!(aged, t);
        // A row of weight 0 with huge finite values only ages too.
        let mut zero = t.clone();
        zero.update(&[1e150, -1e150], 1e150, 0.5, 0.0);
        assert_eq!(zero, aged);

        let mut sp = Spiegelhalter::new();
        sp.update(0.3, 1.0, 1.0, 2.0);
        let before = sp.clone();
        sp.age(0.25);
        assert_eq!(sp.w, 0.25 * before.w);
        assert_eq!(sp.num, 0.25 * before.num);
        assert_eq!(sp.den, 0.0625 * before.den);

        let mut bare = WhiteTest::new(0, false);
        for _ in 0..4 {
            bare.update(&[], lcg(&mut st), 1.0, 1.0);
        }
        assert_eq!(bare.lm(&[]), None);
        assert!(bare.has_shape(0, false));
    }

    /// A thread keeps the solver's space for orders below 64 and lets it go
    /// from there, so a wide test leaves no wide buffers behind.
    #[test]
    fn a_thread_keeps_solver_space_only_below_the_kept_order() {
        let kept = |order: usize| {
            READ.set(None);
            with_scratch(order, |sc| sc.a.resize(128, 0.0));
            let sc = READ.take().expect("the space is put back");
            let cap = sc.a.capacity();
            READ.set(Some(sc));
            cap
        };
        assert!(kept(KEPT_ORDER - 1) >= 128);
        assert_eq!(kept(KEPT_ORDER), 0);
        assert_eq!(kept(KEPT_ORDER + 1), 0);
    }

    /// A row Spiegelhalter cannot take only ages: not finite, a probability
    /// outside `[0, 1]`, a weight not above 0, or one whose sums would leave
    /// the doubles.
    #[test]
    fn a_row_spiegelhalter_cannot_take_only_ages() {
        let mut sp = Spiegelhalter::new();
        sp.update(0.3, 1.0, 1.0, 1.0);
        sp.update(0.8, 0.0, 1.0, 2.0);
        for (pred, y, w) in [
            (f64::NAN, 1.0, 1.0),
            (0.3, f64::NAN, 1.0),
            (0.3, f64::INFINITY, 1.0),
            (-0.1, 1.0, 1.0),
            (1.1, 1.0, 1.0),
            (0.3, 1.0, 0.0),
            (0.3, 1.0, -1.0),
            (0.3, 1e308, 10.0),
            (0.3, 1.0, 1e200),
        ] {
            let mut got = sp.clone();
            got.update(pred, y, 0.5, w);
            let mut want = sp.clone();
            want.age(0.5);
            assert_eq!(got, want, "p {pred}, y {y}, w {w}");
        }
        for pred in [0.0, 1.0] {
            let mut got = sp.clone();
            got.update(pred, 1.0, 1.0, 1.0);
            assert_eq!(got.w, sp.w + 1.0, "p {pred} is a probability");
        }
    }

    /// Without weight, or with every row's variance 0 (`p` at 0, 1/2 or 1),
    /// there is no z.
    #[test]
    fn spiegelhalter_without_weight_or_variance_has_no_z() {
        let z = |num, den, w| Spiegelhalter { num, den, w }.z();
        assert_eq!(z(1.0, 4.0, 1.0), Some(0.5));
        assert_eq!(z(1.0, 0.0, 1.0), None);
        assert_eq!(z(1.0, 4.0, 0.0), None);
        let mut sp = Spiegelhalter::new();
        for p in [0.0, 0.5, 1.0] {
            sp.update(p, 1.0, 1.0, 1.0);
        }
        assert_eq!(sp.z(), None);
    }
}
