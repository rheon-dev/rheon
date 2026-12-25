//! A wide fit's shares, read from the columns of `L⁻¹`
//! (`SpdFactor::inverse_diagonal_columns`, from `WIDE_SHARES` columns;
//! docs/records/PLAN.md task 747): `edf`, `support_coef` and the noise gate's
//! statistic against their exact values from the same factor
//! (`crate::oracle::exact::InverseDiagonal`), beside the full solve's that
//! every narrower fit still reads; both sides of the cut; and a state
//! written with the full solve's shares, which goes on within the bound.

use super::readiness::Pending;
use super::*;
use crate::InflationForm;
use crate::oracle::exact::InverseDiagonal;
use crate::solve::wide_cases::{COLUMNS_TAKEN, DESIGNS, Design, Normal, rows, ulp};

/// The unit roundoff, a share's error being read against 1.
const U: f64 = f64::EPSILON / 2.0;

/// A default fit of `k` features as a spec builds it: the bound statistic,
/// the ridge `1e-6` of each feature's variance, the default schedule, a
/// half-life of `k` rows.
fn wide(k: usize) -> EwRidge {
    let mut m = EwRidge::new(EwRidgeCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(k as f64),
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: k as f64 / 50.0,
        max_rows_between_solves: u32::MAX,
        solve_share: Some(crate::DEFAULT_SOLVE_SHARE),
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    })
    .unwrap();
    m.set_inflation_form(InflationForm::Bound);
    m.set_ridge_relative(true).unwrap();
    m
}

/// A stream of `n` rows of `design` with a target linear in them.
struct Stream {
    k: usize,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Stream {
    fn of(design: Design, n: usize, k: usize, seed: u64) -> Self {
        let x = rows(design, n, k, seed);
        let mut g = Normal(seed ^ 0x9e37);
        let beta: Vec<f64> = (0..k).map(|_| g.next() / (k as f64).sqrt()).collect();
        let y = (0..n)
            .map(|r| {
                let fit: f64 = (0..k).map(|j| x[r * k + j] * beta[j]).sum();
                fit + 0.5 * g.next()
            })
            .collect();
        Self { k, x, y }
    }

    fn step(&self, m: &mut EwRidge, r: usize) -> Step {
        m.step(
            &self.x[r * self.k..(r + 1) * self.k],
            &[Some(self.y[r])],
            1.0,
            1.0,
        )
    }
}

/// Kish's size behind the model's one Gram.
fn kish(m: &EwRidge) -> f64 {
    m.gram_kish().of(m.acc.grams.of[0]).unwrap_or(0.0)
}

/// Steps `m` from row `from` until a solve is pending with Kish's size at
/// `rows_per_p` rows a coefficient or more; the next row.
fn run_to(m: &mut EwRidge, s: &Stream, from: usize, rows_per_p: f64) -> usize {
    let p = (s.k + 1) as f64;
    let mut solved_at = f64::NAN;
    for r in from..s.y.len() {
        let before = m.solves.0;
        s.step(m, r);
        if m.solves.0 != before {
            solved_at = kish(m);
        }
        if solved_at >= rows_per_p * p && m.ready.pending[0].is_some() {
            return r + 1;
        }
    }
    panic!("the stream ended before a solve at {rows_per_p} rows a coefficient");
}

/// The outputs read off one solve's shares: `edf`, the shares themselves
/// and the gate's statistic at Kish's size `n`.
struct Outputs {
    edf: f64,
    support: Vec<f64>,
    inflation: f64,
}

fn outputs(p: &Pending, inv: &[f64], n: f64) -> Outputs {
    let (edf, support) = p.shares_of(inv);
    Outputs {
        edf,
        support,
        inflation: InflationForm::Bound.ratio(edf, n).unwrap(),
    }
}

/// One solve's outputs by the full solve (`.0`) and by the columns (`.1`)
/// against the exact shares of its factor: a share's largest error and
/// the sum of its squares over `shares` columns, in units of `U`; `edf`'s
/// error and the statistic's in their own last places; and how far the two
/// forms are apart in each, with the shares that differ counted.
#[derive(Default)]
struct Off {
    support: (f64, f64),
    support_sq: (f64, f64),
    shares: usize,
    edf: (f64, f64),
    inflation: (f64, f64),
    moved: usize,
    support_apart: f64,
    edf_apart: f64,
    inflation_apart: f64,
    /// The columns' statistic is that of an `edf` within [`EDF`] last
    /// places of the exact one, and within [`APART`]'s of the full solve's.
    inflation_held: bool,
}

impl Off {
    /// The root mean square of a share's error, in units of `U`.
    fn support_rms(&self) -> (f64, f64) {
        let n = self.shares as f64;
        (
            (self.support_sq.0 / n).sqrt(),
            (self.support_sq.1 / n).sqrt(),
        )
    }

    /// The larger of each error and the sum of each count.
    fn with(&mut self, o: &Off) {
        let max2 = |a: (f64, f64), b: (f64, f64)| (a.0.max(b.0), a.1.max(b.1));
        self.support = max2(self.support, o.support);
        self.support_sq = (
            self.support_sq.0 + o.support_sq.0,
            self.support_sq.1 + o.support_sq.1,
        );
        self.shares += o.shares;
        self.edf = max2(self.edf, o.edf);
        self.inflation = max2(self.inflation, o.inflation);
        self.moved += o.moved;
        self.support_apart = self.support_apart.max(o.support_apart);
        self.edf_apart = self.edf_apart.max(o.edf_apart);
        self.inflation_apart = self.inflation_apart.max(o.inflation_apart);
        self.inflation_held &= o.inflation_held;
    }
}

fn off(p: &Pending, n: f64) -> Off {
    let k = p.to.len();
    let exact = InverseDiagonal::of_factor(&p.factor.lower_columns(), k);
    let lam: Vec<f64> = (0..k).map(|i| p.lam_at(i)).collect();
    let full = outputs(p, &p.factor.inverse_diagonal(k), n);
    let cols = outputs(p, &p.factor.inverse_diagonal_columns(), n);
    let mut o = Off {
        shares: k,
        inflation_held: true,
        ..Off::default()
    };
    for (i, to) in p.to.iter().enumerate() {
        let zi = to.expect("an eliminated intercept is no column");
        let (a, b) = (full.support[zi], cols.support[zi]);
        let (ea, eb) = (
            exact.share_off(i, lam[i], a) / U,
            exact.share_off(i, lam[i], b) / U,
        );
        o.support = (o.support.0.max(ea), o.support.1.max(eb));
        o.support_sq = (o.support_sq.0 + ea * ea, o.support_sq.1 + eb * eb);
        o.moved += usize::from(a.to_bits() != b.to_bits());
        o.support_apart = o.support_apart.max((a - b).abs() / U);
    }
    let edf = exact.edf(p.edf0, &lam);
    o.edf = (
        exact.edf_off(p.edf0, &lam, full.edf) / ulp(edf),
        exact.edf_off(p.edf0, &lam, cols.edf) / ulp(edf),
    );
    o.edf_apart = (full.edf - cols.edf).abs() / ulp(edf);
    // The statistic at the exact `edf`, rounded once: a double's distance
    // from it is the form's error and at most one rounding of the oracle's.
    let want = InflationForm::Bound.ratio(edf, n).unwrap();
    if want.is_finite() {
        o.inflation = (
            (full.inflation - want).abs() / ulp(want),
            (cols.inflation - want).abs() / ulp(want),
        );
        o.inflation_apart = (full.inflation - cols.inflation).abs() / ulp(want);
    }
    o.inflation_held =
        between(cols.inflation, edf, EDF, n) && between(cols.inflation, full.edf, APART.1, n);
    o
}

/// The grid of [`off`]: each design at `k` features, read at the first
/// solve past each of `stops` rows a coefficient. Each cell printed.
fn grid(k: usize, stops: &[f64], seed: u64) -> Off {
    let mut all = Off {
        inflation_held: true,
        ..Off::default()
    };
    for design in DESIGNS {
        let s = Stream::of(design, 4 * k, k, seed);
        let mut m = wide(k);
        let mut at = 0;
        for &stop in stops {
            at = run_to(&mut m, &s, at, stop);
            let n = kish(&m);
            let p = m.ready.pending[0].clone().unwrap();
            let o = off(&p, n);
            let rms = o.support_rms();
            eprintln!(
                "k {k} {design:?} n_kish/p {:.3}: support worst {:.1} -> {:.1} U, rms {:.3} -> \
                 {:.3} U ({} of {k} moved, by {:.1} U at most), edf {:.1} -> {:.1} ulp ({:.1} \
                 apart), inflation {:.1} -> {:.1} ulp ({:.1} apart)",
                n / (k + 1) as f64,
                o.support.0,
                o.support.1,
                rms.0,
                rms.1,
                o.moved,
                o.support_apart,
                o.edf.0,
                o.edf.1,
                o.edf_apart,
                o.inflation.0,
                o.inflation.1,
                o.inflation_apart
            );
            all.with(&o);
        }
    }
    let rms = all.support_rms();
    eprintln!(
        "k {k} over the grid: support worst {:.1} -> {:.1} U, rms {:.3} -> {:.3} U, {} of {} \
         moved by {:.1} U at most; edf {:.1} -> {:.1} ulp, {:.1} apart; inflation {:.1} -> {:.1} \
         ulp, {:.1} apart",
        all.support.0,
        all.support.1,
        rms.0,
        rms.1,
        all.moved,
        all.shares,
        all.support_apart,
        all.edf.0,
        all.edf.1,
        all.edf_apart,
        all.inflation.0,
        all.inflation.1,
        all.inflation_apart
    );
    all
}

/// What the columns' shares are held to, on every design from the first
/// solve (a row a coefficient, where the Gram is nearest singular) to
/// twice that. Against the exact ones: a share within [`SUPPORT`]
/// roundings of 1, and `edf` within [`EDF`] of its last places (the error
/// of summing the shares, which is either form's). And against the full
/// solve's, which a state written before holds: within [`APART`] of those
/// units in each. The gate's statistic is a function of `edf` that rises
/// with it, so it is held through `edf` ([`between`]): it divides by `n −
/// edf − 1`, which the first solves leave near 0, and its own last places
/// are then hundreds to one of `edf`'s, in either form.
fn held(o: &Off) {
    assert!(o.support.1 <= SUPPORT, "support {:?}", o.support);
    assert!(o.edf.1 <= EDF, "edf {:?}", o.edf);
    assert!(o.support_apart <= APART.0, "support {}", o.support_apart);
    assert!(o.edf_apart <= APART.1, "edf {}", o.edf_apart);
    assert!(o.inflation_held, "the statistic outside its edf's bound");
}

const SUPPORT: f64 = 8.0;
const EDF: f64 = 32.0;
/// A share's distance between the two forms in units of `U`, and `edf`'s
/// in its last places.
const APART: (f64, f64) = (8.0, 4.0);

/// Whether the statistic `got` at Kish's size `n` is the statistic of an
/// `edf` within `ulps` last places of `edf`, to the four roundings of
/// forming it.
fn between(got: f64, edf: f64, ulps: f64, n: f64) -> bool {
    let at = |e: f64| InflationForm::Bound.ratio(e, n).unwrap();
    let (lo, hi) = (at(edf - ulps * ulp(edf)), at(edf + ulps * ulp(edf)));
    lo * (1.0 - 4.0 * f64::EPSILON) <= got && got <= hi * (1.0 + 4.0 * f64::EPSILON)
}

#[test]
fn wide_shares_are_within_their_bound_of_the_exact_ones() {
    let pool = crate::test_pool::pool(4);
    let o = pool.install(|| grid(WIDE_SHARES, &[1.0, 1.25, 2.0], 5));
    held(&o);
    // No farther than the full solve's over the grid, a share's root mean
    // square, to the tenth by which two sets of roundings of `1 − λ d`
    // differ (each share's last rounding is most of either form's error:
    // `U / sqrt(12)` is 0.29). Measured on arm64, the full solve's against the columns': at
    // 256 features 0.355 and 0.355 of `U` (the largest 2.4 and 3.1; 108 of
    // 3,072 shares differ, by 2 at most), at 500 0.351 and 0.346 (2.6 and
    // 2.8; 206 of 6,000, by 3), at 1,000 0.357 and 0.345 (2.5 and 2.3; 308
    // of 8,000, by 2); `edf` 5.3, 9.1 and 10.5 of its last places in
    // either form, the two a last place apart in one solve of the 32.
    let rms = o.support_rms();
    assert!(rms.1 <= 1.1 * rms.0 && rms.1 <= 0.5, "{rms:?}");
}

#[test]
#[ignore = "extended: exact shares of 500-column fits in 320-bit floats, twelve solves"]
fn wide_shares_are_within_their_bound_of_the_exact_ones_at_500() {
    let pool = crate::test_pool::pool(4);
    let o = pool.install(|| grid(500, &[1.0, 1.25, 2.0], 6));
    held(&o);
    let rms = o.support_rms();
    assert!(rms.1 <= 1.1 * rms.0 && rms.1 <= 0.5, "{rms:?}");
}

/// Both sides of the cut, in a pool of several threads: one column short
/// of it a fit's shares are the full solve's to the bit and the columns
/// are never taken; at it they are the columns', taken once a solve read.
/// A wide solve whose inverse is not sure to be numbers reads the full
/// solve too, so where a share is not a number is where it was.
#[test]
fn the_cut_is_at_wide_shares_columns() {
    let pool = crate::test_pool::pool(3);
    pool.install(|| {
        for (k, wide_form) in [(WIDE_SHARES - 1, false), (WIDE_SHARES, true)] {
            let s = Stream::of(Design::Factors, 2 * k, k, 3);
            let mut m = wide(k);
            run_to(&mut m, &s, 0, 1.0);
            let p = m.ready.pending[0].clone().unwrap();
            assert!(p.numbers && p.shares.get().is_none(), "k {k}");
            assert_eq!(p.to.len(), k);
            let before = COLUMNS_TAKEN.with(std::cell::Cell::get);
            let (edf, support) = (m.ready.edf_at(0), m.ready.support_at(0).to_vec());
            // Read again: the shares are taken once.
            assert_eq!(m.ready.edf_at(0).to_bits(), edf.to_bits());
            let taken = COLUMNS_TAKEN.with(std::cell::Cell::get) - before;
            assert_eq!(taken, usize::from(wide_form), "k {k}");
            let inv = if wide_form {
                p.factor.inverse_diagonal_columns()
            } else {
                p.factor.inverse_diagonal(k)
            };
            let (want_edf, want_support) = p.shares_of(&inv);
            assert_eq!(edf.to_bits(), want_edf.to_bits(), "k {k}");
            assert!(same_bits(&support, &want_support), "k {k}");

            // The same solve with no certificate of a finite inverse.
            let unsure = Pending {
                factor: SpdFactor::of_lower_columns(k, &p.factor.lower_columns()).unwrap(),
                lam: p.lam,
                lam_intercept: p.lam_intercept,
                lam_diag: p.lam_diag.clone(),
                to: p.to.clone(),
                edf0: p.edf0,
                sup0: p.sup0.clone(),
                proj: None,
                numbers: false,
                shares: OnceLock::new(),
            };
            let before = COLUMNS_TAKEN.with(std::cell::Cell::get);
            let (edf, support) = unsure.shares().clone();
            assert_eq!(COLUMNS_TAKEN.with(std::cell::Cell::get), before, "k {k}");
            let (want_edf, want_support) = p.shares_of(&p.factor.inverse_diagonal(k));
            assert_eq!(edf.to_bits(), want_edf.to_bits(), "k {k}");
            assert!(same_bits(&support, &want_support), "k {k}");
        }
    });
}

/// The columns are read from 256 columns on, the order from which the full
/// solve is cut in two: a narrower fit, 200 features here, keeps the full
/// solve's shares to the bit.
#[test]
fn under_256_columns_the_shares_stay_the_full_solves() {
    let k = 200;
    let s = Stream::of(Design::Factors, 2 * k, k, 3);
    let mut m = wide(k);
    run_to(&mut m, &s, 0, 1.0);
    let p = m.ready.pending[0].clone().unwrap();
    assert!(p.numbers && p.shares.get().is_none());
    let before = COLUMNS_TAKEN.with(std::cell::Cell::get);
    let edf = m.ready.edf_at(0);
    assert_eq!(COLUMNS_TAKEN.with(std::cell::Cell::get), before);
    let (want, _) = p.shares_of(&p.factor.inverse_diagonal(k));
    assert_eq!(edf.to_bits(), want.to_bits());
}

fn reload(m: &EwRidge) -> EwRidge {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    EwRidge::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap()
}

/// A state written before the columns were read holds the full solve's
/// shares of its last wide solve. Loaded, it goes on within the bound
/// (CLAUDE.md rule 5, tier (b)): its `edf` and `support_coef` are within
/// [`APART`] of this build's and its gate statistic that of such an `edf`,
/// until the next solve, from which they are this build's to the bit;
/// every prediction and weight is to the bit throughout, and the state it
/// then writes is the uninterrupted model's.
#[test]
fn a_state_with_the_full_solves_shares_goes_on_within_the_bound() {
    let k = WIDE_SHARES;
    let pool = crate::test_pool::pool(3);
    pool.install(|| {
        // A collinear stream: a tenth of its shares differ between the
        // forms, where an independent one's are the same doubles.
        let s = Stream::of(Design::Collinear, 3 * k, k, 11);
        let mut whole = wide(k);
        let at = run_to(&mut whole, &s, 0, 1.0);
        let p = whole.ready.pending[0].clone().unwrap();
        // The state the build before wrote here: this one's, with the
        // shares its full solve gave.
        let (edf_full, support_full) = p.shares_of(&p.factor.inverse_diagonal(k));
        let mut written = whole.clone();
        written.ready.settle();
        written.ready.edf[0] = edf_full;
        written.ready.support[0].clone_from(&support_full);
        let mut loaded = reload(&written);
        assert!(loaded.ready.pending.iter().all(Option::is_none));

        let n = kish(&whole);
        held(&off(&p, n));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        assert!(whole.error_inflation_into(&mut a) && loaded.error_inflation_into(&mut b));
        let edf = whole.ready.edf_at(0);
        assert_eq!(loaded.ready.edf_at(0).to_bits(), edf_full.to_bits());
        assert!((edf_full - edf).abs() <= APART.1 * ulp(edf));
        assert!(between(b[0], edf, APART.1, n), "{a:?} vs {b:?}");
        let (sa, sb) = (
            whole.support_coef().unwrap(),
            loaded.support_coef().unwrap(),
        );
        assert!(same_bits(&sb[0], &support_full));
        let mut moved = 0;
        for (x, y) in sa[0].iter().zip(&sb[0]).skip(1) {
            assert!((x - y).abs() <= APART.0 * U, "{x} vs {y}");
            moved += usize::from(x.to_bits() != y.to_bits());
        }
        // The state does hold other shares than this build reads.
        assert!(moved > 0);

        // On to the next solve and past it.
        let solves = whole.solves.0;
        let mut r = at;
        while whole.solves.0 < solves + 2 {
            let (x, y) = (s.step(&mut whole, r), s.step(&mut loaded, r));
            assert!(same_bits(&x.pred, &y.pred), "row {r}");
            assert_eq!(x.n_eff.to_bits(), y.n_eff.to_bits(), "row {r}");
            r += 1;
        }
        assert!(whole.error_inflation_into(&mut a) && loaded.error_inflation_into(&mut b));
        assert!(same_bits(&a, &b));
        assert!(same_bits(
            &whole.support_coef().unwrap()[0],
            &loaded.support_coef().unwrap()[0]
        ));
        assert_eq!(
            rmp_serde::to_vec_named(&whole.state()).unwrap(),
            rmp_serde::to_vec_named(&loaded.state()).unwrap()
        );
    });
}
