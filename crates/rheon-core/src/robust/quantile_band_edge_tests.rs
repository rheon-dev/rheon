//! Each piece of the band against its definition (the module docs), computed
//! here from `libm`'s `erfc`, bisection and central differences, and against
//! reference values of `φ` and of `H(u) = u Φ(u) + φ(u)`.

use super::*;

/// `Φ(u)`.
fn phi_cap(u: f64) -> f64 {
    0.5 * libm::erfc(-u * std::f64::consts::FRAC_1_SQRT_2)
}

/// The mean of `Φ` over `[c − w, c + w]`, by Simpson's rule.
fn mean(c: f64, w: f64) -> f64 {
    let n = 4000;
    let h = 2.0 * w / f64::from(n);
    let mut sum = phi_cap(c - w) + phi_cap(c + w);
    for i in 1..n {
        let at = c - w + f64::from(i) * h;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * phi_cap(at);
    }
    sum * h / 3.0 / (2.0 * w)
}

/// Where that mean is `t`, by bisection over `[z − w, z + w]`.
fn solved(t: f64, z: f64, w: f64) -> f64 {
    let (mut lo, mut hi) = (z - w, z + w);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mean(mid, w) >= t {
            hi = mid
        } else {
            lo = mid
        }
    }
    0.5 * (lo + hi)
}

/// The share of the errors in the band of half-width `w` about `c(w)`.
fn share_at(t: f64, z: f64, w: f64) -> f64 {
    if w == 0.0 {
        return 0.0;
    }
    let c = solved(t, z, w);
    phi_cap(c + w) - phi_cap(c - w)
}

fn near(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol
}

/// `φ(u) = e^(−u²/2)/√(2π)`, and `H = ∫Φ`.
#[test]
fn the_density_and_the_integral_of_the_cdf_are_theirs() {
    for (u, density, integral) in [
        (0.0, 0.398_942_280_401_432_7, 0.398_942_280_401_432_7),
        (1.0, 0.241_970_724_519_143_37, 1.083_315_470_587_686_4),
        (-1.0, 0.241_970_724_519_143_37, 0.083_315_470_587_686_29),
        (2.5, 0.017_528_300_493_568_54, 2.502_004_137_179_128_4),
        (
            -3.0,
            0.004_431_848_411_938_007_5,
            0.000_382_154_317_047_720_54,
        ),
    ] {
        assert!(near(pdf(u), density, 1e-15), "{u}: {}", pdf(u));
        let got = cdf_integral(u);
        assert!(near(got, integral, 1e-14), "{u}: {got}");
    }
}

#[test]
fn the_mean_of_the_cdf_over_a_band_is_its_integral_over_the_width() {
    for c in [-2.3, -0.4, 0.7, 1.9] {
        for w in [1e-3, 0.3, 1.7, 5.5] {
            let got = mean_cdf(c, w);
            assert!(near(got, mean(c, w), 1e-10), "{c} {w}: {got}");
        }
        assert!(near(mean_cdf(c, 0.0), phi_cap(c), 1e-15), "{c}");
    }
    // Even about 0, to the bit.
    for w in [0.0, 0.3, 4.0] {
        assert_eq!(mean_cdf(0.0, w), 0.5, "{w}");
    }
}

/// The larger root of `n² − (2k + 1) n + k + 1`, or `2k + 1` through the
/// origin.
#[test]
fn the_rows_needed_are_the_larger_root() {
    for k in [1usize, 2, 3, 11, 51] {
        let b = 2.0 * k as f64 + 1.0;
        let n = need_rows(k, true);
        let residual = n * n - b * n + k as f64 + 1.0;
        assert!(near(residual, 0.0, 1e-11 * b * b), "{k}: {n}");
        assert!(n > b / 2.0, "{k}: {n}");
        assert_eq!(need_rows(k, false), b);
    }
    assert_eq!(need_rows(1, true), 2.0);
}

#[test]
fn a_bisection_returns_where_the_condition_starts_to_hold() {
    for (lo, hi, edge) in [(0.0, 1.0, 0.3), (-2.0, 7.0, 5.25), (1.0, 3.0, 2.0)] {
        // It stops where the ends are neighbours, and not at its cap of 200.
        let asked = std::cell::Cell::new(0);
        let ask = |x: f64| {
            asked.set(asked.get() + 1);
            x >= edge
        };
        assert_eq!(bisect(lo, hi, ask), edge);
        assert!(asked.get() <= 60, "{} asked", asked.get());
    }
    let root = bisect(0.0, 2.0, |x| x * x >= 2.0);
    assert!(near(root, std::f64::consts::SQRT_2, 1e-15), "{root}");
}

/// `c(w)` puts the mean of `Φ` over the band at `t`, in a few Newton steps,
/// and tends to `z` as the band narrows.
#[test]
fn the_centre_is_where_the_mean_of_the_cdf_is_the_level() {
    for t in [1e-4, 0.01, 0.1, 0.25, 0.45] {
        let z = ndtri(t);
        for w in [1e-2, 0.3, 1.0, 2.5, 6.0] {
            let before = CENTRE_STEPS.with(std::cell::Cell::get);
            let c = centre(t, z, w);
            let steps = CENTRE_STEPS.with(std::cell::Cell::get) - before;
            assert!(near(c, solved(t, z, w), 1e-9), "{t} {w}: {c}");
            assert!(steps <= STEPS, "{t} {w}: {steps} steps");
        }
        assert!(near(centre(t, z, 1e-6), z, 1e-6), "{t}");
    }
}

/// The most Newton steps the cases above take; halving alone takes over 25
/// to close a bracket `2w` wide to `1e-9 w`.
const STEPS: usize = 12;

/// The cubic through a cubic's own values and slopes at the ends is that
/// cubic.
#[test]
fn the_hermite_cubic_reproduces_a_cubic() {
    let f = |x: f64| 1.0 + x * (2.0 + x * (-3.0 + 0.5 * x));
    let d = |x: f64| 2.0 - 6.0 * x + 1.5 * x * x;
    let (a, b) = (0.3, 1.9);
    let h = b - a;
    for s in [0.0, 0.1, 0.5, 0.8, 1.0] {
        let got = hermite([f(a), d(a)], [f(b), d(b)], h, s);
        assert!(near(got, f(a + s * h), 1e-13), "{s}: {got}");
    }
}

/// The table's nodes are the definition: the band's share and its slope at
/// `w = i · STEP`, and the mean of `Φ` about `z` with its slope; the levels
/// past a half are the mirrored ones.
#[test]
fn the_tables_are_the_share_and_the_level_with_their_slopes() {
    for tau in [0.03, 0.3, 0.5, 0.8, 0.999] {
        let b = QuantileBand::build(tau, 4, true, 1e-6);
        if tau != 0.5 {
            assert_eq!(b.upper, tau > 0.5, "{tau}");
        }
        let t = tau.min(1.0 - tau);
        let z = ndtri(t);
        assert_eq!(b.z, z);
        for i in [1usize, 3, 40, 85, 250, 500] {
            let w = i as f64 * STEP;
            let [share, slope] = b.share[i];
            assert!(near(share, share_at(t, z, w), 1e-9), "{tau} {i}: {share}");
            let e = 1e-4;
            let want = (share_at(t, z, w + e) - share_at(t, z, w - e)) / (2.0 * e);
            assert!(near(slope, want, 1e-6), "{tau} {i}: {slope} {want}");
            let [level, dl] = b.level[i];
            if tau == 0.5 {
                assert_eq!((level, dl), (0.5, 0.0));
            } else {
                assert!(near(level, mean(z, w), 1e-10), "{tau} {i}: {level}");
                let want = (mean(z, w + e) - mean(z, w - e)) / (2.0 * e);
                assert!(near(dl, want, 1e-6), "{tau} {i}: {dl} {want}");
            }
        }
        // At no width the band holds nothing, grows at `2φ(c)`, and the level
        // is `t`.
        let [share, slope] = b.share[0];
        assert_eq!(share, 0.0);
        assert!(near(slope, 2.0 * pdf(z), 1e-12), "{tau}: {slope}");
        assert_eq!(b.level[0], [t, 0.0]);
    }
}

/// The level over a band of any half-width is the mean of `Φ` about `z` there,
/// between the table's nodes and past its end.
#[test]
fn the_level_is_the_mean_at_any_width() {
    for tau in [0.03, 0.8] {
        let b = QuantileBand::build(tau, 4, true, 1e-6);
        let z = ndtri(tau.min(1.0 - tau));
        for w in [1e-4, 0.0137, 0.5, 3.33, 5.999, 6.0, 7.5, 40.0] {
            let low = if w > 10.0 {
                // Past here `mean` is `z + w` over `2w`: only the part above
                // `-c` is not 0.
                (z + w).max(0.0) / (2.0 * w)
            } else {
                mean(z, w)
            };
            let want = if tau > 0.5 { 1.0 - low } else { low };
            let tol = if w > 10.0 { 1e-9 } else { 1e-8 };
            let got = b.level(w);
            assert!(near(got, want, tol), "{tau} {w}: {got} {want}");
        }
    }
}

/// The band that holds a share `q` of the errors: its share is `q`, none for
/// no share and the table's widest past what it holds.
#[test]
fn the_width_that_holds_a_share_holds_it() {
    for tau in [0.03, 0.5, 0.9] {
        let b = QuantileBand::build(tau, 4, true, 1e-6);
        let t = tau.min(1.0 - tau);
        let z = ndtri(t);
        let most = share_at(t, z, WIDEST);
        for f in [0.002, 0.1, 0.5, 0.9, 0.999] {
            let q = f * most;
            let w = b.need_width(q);
            let held = share_at(t, z, w);
            assert!(near(held, q, 1e-6), "{tau} {q}: {w} holds {held}");
        }
        assert_eq!(b.need_width(0.0), 0.0);
        assert_eq!(b.need_width(1.5 * most), WIDEST);
    }
}

/// `w_n³ n = 3p/(z_e² φ(z_e))`, `|z|` read as at least `√2`; a band is no
/// wider than the scale, and no narrower than `quantile_eps`.
#[test]
fn the_width_without_a_floor_is_kaplan_and_suns() {
    for (tau, k) in [(0.5, 3usize), (0.9, 11), (0.99, 2)] {
        let b = QuantileBand::build(tau, k, true, 0.05);
        let z = ndtri(1.0_f64.min(1.0 - tau).min(tau))
            .abs()
            .max(2f64.sqrt());
        let cube = 3.0 * k as f64 / (z * z * pdf(z));
        assert!(near(b.cube / cube, 1.0, 1e-14), "{tau}: {}", b.cube);
        let n = 10.0 * cube;
        assert!(near(b.rate(n), 0.1f64.cbrt(), 1e-14), "{}", b.rate(n));
        assert_eq!(b.rate(cube / 8.0), 1.0);
        assert_eq!(b.rate(1e30), 0.05);
    }
}

/// The floor binds below `free` rows and not from there: at `free` the band
/// that holds the rows is as wide as the rest of the width.
#[test]
fn the_floor_stops_binding_where_the_rest_of_the_width_holds_the_rows() {
    for (tau, k, eps) in [(0.9, 11, 1e-6), (0.99, 3, 1e-6), (0.5, 4, 0.7)] {
        let b = QuantileBand::build(tau, k, true, eps);
        let n = b.free;
        assert!(n.is_finite() && n > b.enter, "{tau}: {n} {}", b.enter);
        let held = b.need_width(b.need / n);
        assert!(
            near(held / b.rate(n), 1.0, 1e-5),
            "{tau}: {held} {}",
            b.rate(n)
        );
        let below = 0.99 * n;
        assert!(b.need_width(b.need / below) > b.rate(below), "{tau}");
        assert_eq!(b.width(below), Some(b.need_width(b.need / below)));
        assert_eq!(b.width(2.0 * n), Some(b.rate(2.0 * n)));
    }
}

#[test]
fn a_band_is_drawn_from_enter_rows_and_carries_its_level() {
    let b = QuantileBand::build(0.9, 11, true, 1e-6);
    let n = b.enter;
    assert!(b.drawn(n));
    assert!(!b.drawn(n * (1.0 - 1e-12)));
    assert_eq!(b.width(n * (1.0 - 1e-12)), None);
    assert_eq!(b.drawn_at(n * (1.0 - 1e-12)), None);
    let d = b.drawn_at(n).expect("drawn at enter");
    assert_eq!(Some(d.width), b.width(n));
    assert_eq!(d.tau, b.level(d.width));
}

/// `c(w)` stays within `w` of `z` at any width, `t` lying between the `Φ` of
/// the band's ends: at widths so narrow that `mean_cdf` keeps few digits, no
/// Newton step leaves the bracket.
#[test]
fn the_centre_stays_within_its_width_at_any_width() {
    for i in 1..200 {
        let t = 0.5 * f64::from(i) / 200.0;
        let z = ndtri(t);
        for w in [0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5] {
            let c = centre(t, z, w);
            assert!((c - z).abs() <= w, "{t} {w}: {}", c - z);
        }
    }
}

/// At no width the share grows at `2φ(c)`, and `c(0) = z`, at every level.
#[test]
fn a_band_of_no_width_grows_at_twice_the_density_at_z() {
    for i in 1..50 {
        let t = f64::from(i) / 100.0;
        let b = QuantileBand::build(t, 3, true, 1e-6);
        let [share, slope] = b.share[0];
        assert_eq!(share, 0.0, "{t}");
        assert!(near(slope, 2.0 * pdf(ndtri(t)), 1e-12), "{t}: {slope}");
    }
}

/// A level above a half is its mirror below one, computed as it: the same
/// widths to the bit, and the level one minus the other's. The levels here
/// mirror exactly in doubles.
#[test]
fn a_level_above_a_half_is_the_mirror_of_the_one_below() {
    for low in [0.125, 0.25, 0.0625, 0.001_953_125] {
        let a = QuantileBand::build(low, 5, true, 1e-6);
        let b = QuantileBand::build(1.0 - low, 5, true, 1e-6);
        for n in [a.enter, 2.0 * a.enter, 40.0 * a.enter, 1e7] {
            let (x, y) = (a.drawn_at(n).unwrap(), b.drawn_at(n).unwrap());
            assert_eq!(x.width, y.width, "{low} {n}");
            assert_eq!(1.0 - x.tau, y.tau, "{low} {n}");
        }
    }
}
