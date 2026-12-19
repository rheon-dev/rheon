//! A Lomb-Scargle `detrend` target without a window counts its sums'
//! roundings (PLAN 800): `G = λ G + A` a learned row, read as `2G/A` where
//! Kish's rows `A²/Q` were. Kish's rows count them only at weights of one
//! size; after one row far heavier than the rest every later row rounds at
//! its size, and a series of one value read its own value again as a
//! departure, was set to a mean off it, and read a power where there is
//! none.

use super::tests::{lcg, normal};
use super::*;

fn live(h: f64) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        ..super::tests::cfg(vec![0.2, 0.45], Decay::Halflife(h))
    })
    .unwrap()
}

fn step_of(i: usize) -> f64 {
    if i == 0 { 0.0 } else { 1.0 }
}

/// A series of one value, five values, with one row of weight from `1e4`
/// to `1e12` times the rest at one of four places, without a window, under
/// half-lives of 5, 20 and 300 rows and none: every read is withheld, as
/// the definition has no spread to read. Before, at a half-life of 20, 60
/// of 60 such series at `1e6` read a power (46 after the linear sums'
/// certificate), 22 of 60 at `1e8`.
#[test]
fn a_constant_with_one_heavy_row_reads_no_power_without_a_window() {
    let values = [std::f64::consts::PI * 1e6, 0.1, 1.0 / 3.0, 7.3, 1e3 / 7.0];
    for h in [5.0, 20.0, 300.0, f64::INFINITY] {
        for heavy in [1e4, 1e6, 1e8, 1e10, 1e12] {
            for (k, at) in [3usize, 50, 100, 151].into_iter().enumerate() {
                let c = values[k % values.len()];
                let mut m = live(h);
                for i in 0..260 {
                    let w = if i == at { heavy } else { 1.0 };
                    let read = m.step(&[], &[Some(c)], step_of(i), w);
                    assert!(
                        read.pred.iter().all(|p| p.is_nan()),
                        "h {h}, heavy {heavy} at {at}, c {c}, row {i}: {:?}",
                        read.pred
                    );
                }
            }
        }
    }
}

/// The same with lognormal weights of `σ` 3, a stale price under volume
/// weights: every read withheld, and the value never read as departing
/// from itself. A guard: Kish's rows already held these.
#[test]
fn a_constant_under_lognormal_weights_reads_no_power_without_a_window() {
    let mut seed = 31u64;
    for h in [10.0, 50.0, f64::INFINITY] {
        for c in [std::f64::consts::PI * 1e6, 1e3 / 7.0, -3.7e9 / 7.0] {
            let mut m = live(h);
            for i in 0..600 {
                let w = (3.0 * normal(&mut seed)).exp();
                let d = if i == 0 {
                    0.0
                } else {
                    0.2 + 1.6 * lcg(&mut seed)
                };
                let read = m.step(&[], &[Some(c)], d, w);
                assert!(
                    read.pred.iter().all(|p| p.is_nan()),
                    "h {h}, c {c}, row {i}: {:?}",
                    read.pred
                );
            }
            // Its own value is never read as a departure: the sums stay
            // about the first row's value, 0, and no anchor is kept.
            assert!(m.anchors.is_empty(), "h {h}, c {c}: {:?}", m.anchors);
        }
    }
}

/// `G = λ G + A` after each row that adds to the sums or decays them:
/// `2G/A` is `n + 1` after `n` rows of weight 1 and no decay; a row of
/// weight 0 at no clock step leaves it; a null target under a decay counts
/// the decay's rounding; a restart of the sums and a break zero it. Every
/// other model keeps none.
#[test]
fn the_count_is_the_sums_of_a_at_each_row() {
    let mut m = live(f64::INFINITY);
    for i in 0..10 {
        m.step(&[], &[Some(1e6 + (i % 3) as f64)], step_of(i), 1.0);
        let (g, a) = (m.counts[0], m.sums[0].a);
        assert_eq!(rounding_count(g, a), (i + 2) as f64, "row {i}");
    }
    let g = m.counts[0];
    m.step(&[], &[Some(1e6)], 0.0, 0.0);
    assert_eq!(m.counts[0], g, "a row of weight 0 at no step");
    let mut m = live(10.0);
    m.step(&[], &[Some(1.0)], 0.0, 1.0);
    m.step(&[], &[Some(2.0)], 1.0, 2.0);
    let lam = Decay::Halflife(10.0).factor(1.0);
    assert_eq!(m.counts[0], lam * 1.0 + (lam + 2.0));
    let (g, a) = (m.counts[0], m.sums[0].a);
    m.step(&[], &[None], 1.0, 1.0);
    assert_eq!(m.counts[0], lam * g + lam * a, "a null target, decayed");
    m.clear_lags();
    assert!(m.counts.iter().all(|g| *g == 0.0), "a break");
    for window in [Some(15.0), None] {
        for (method, detrend) in [
            (SpectralMethod::LombScargle, false),
            (SpectralMethod::Dft, true),
            (SpectralMethod::LombScargle, window.is_none()),
        ] {
            let m = Spectral::new(SpectralCfg {
                method,
                detrend,
                window,
                ..super::tests::cfg(vec![0.2], Decay::Halflife(10.0))
            })
            .unwrap();
            let keeps = method == SpectralMethod::LombScargle && detrend && window.is_none();
            assert_eq!(
                m.counts.len(),
                usize::from(keeps),
                "{method:?} {detrend} {window:?}"
            );
        }
    }
}

/// A series that restarts (raw sums at a level of `1e8` whose linear sums
/// certify a spread) counts from the restart: its count is that of the
/// rows since.
#[test]
fn a_restart_counts_from_its_row() {
    let mut m = live(f64::INFINITY);
    let mut seed = 3u64;
    for i in 0..60 {
        let v = 1e8 + 2.0 * (std::f64::consts::TAU * 0.2 * i as f64).sin() + normal(&mut seed);
        let s = &mut m.sums[0];
        s.a += 1.0;
        s.q += 1.0;
        s.b += v;
        s.s += v * v;
        for (k, f) in [0.2f64, 0.45].iter().enumerate() {
            let [c, sn] = rotation(std::f64::consts::TAU * f * i as f64);
            s.x[k] = [s.x[k][0] + v * c, s.x[k][1] - v * sn];
            s.u[k] = [s.u[k][0] + c, s.u[k][1] - sn];
        }
        m.counts[0] += s.a;
    }
    m.step(&[], &[Some(1e8 + 5.0)], 1.0, 1.0);
    assert_eq!(m.sums[0].a, 1.0, "the target restarted");
    assert_eq!(rounding_count(m.counts[0], m.sums[0].a), 2.0);
}

/// A state saved before the counts were kept loads with `G = A³/(2Q)`, so
/// that `2G/A` is Kish's rows, the count it was read by, and goes on
/// counting from there; saved, it loads back the same. A count where the
/// model keeps none, a list of another length, one not a number or below 0, is
/// damage.
#[test]
fn a_state_without_counts_loads_with_kishs_rows() {
    let mut m = live(20.0);
    let mut seed = 5u64;
    for i in 0..40 {
        let w = 0.5 + lcg(&mut seed);
        m.step(&[], &[Some(3.0 + normal(&mut seed))], step_of(i), w);
    }
    let mut old = m.clone();
    old.counts.clear();
    let back = Spectral::restore(&old.state()).unwrap();
    for (g, s) in back.counts.iter().zip(&back.sums) {
        assert_eq!(*g, s.a * s.a * s.a / (2.0 * s.q));
        assert!((rounding_count(*g, s.a) - s.a * s.a / s.q).abs() <= 1e-12 * s.a * s.a / s.q);
    }
    assert_eq!(Spectral::restore(&back.state()).unwrap(), back);
    let fresh = Spectral::restore(&live(20.0).state()).unwrap();
    assert_eq!(fresh.counts, vec![0.0]);
    for bad in [
        vec![1.0, 1.0],
        vec![f64::NAN],
        vec![-1.0],
        vec![f64::INFINITY],
    ] {
        let mut b = m.clone();
        b.counts = bad.clone();
        assert!(Spectral::restore(&b.state()).is_err(), "{bad:?}");
    }
    let mut w = Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(15.0),
        ..super::tests::cfg(vec![0.2], Decay::Halflife(10.0))
    })
    .unwrap();
    w.counts = vec![1.0];
    assert!(
        Spectral::restore(&w.state()).is_err(),
        "a window keeps none"
    );
}
