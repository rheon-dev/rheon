//! The proximal steps at the ends of the doubles. The roots and the minima
//! were found outside the crate, by bisection at 60 digits.

use super::*;

fn near(got: Option<Root>, want: f64, rel: f64, at: &str) {
    let u = got.unwrap_or_else(|| panic!("{at}: no step")).u;
    assert!((u / want - 1.0).abs() <= rel, "{at}: {u:e} for {want:e}");
}

/// The power link far from 2 on either side: `u^(−m)` at `m = 1/(p − 1)` of
/// 1,000 and of 1/1,000, where Newton's steps from the start stalled short of
/// the root, ran to their cap or found none.
#[test]
fn the_power_links_step_reaches_its_root_at_extreme_powers() {
    for (eta, c, y, m, want) in [
        (0.0, 1000.0, 0.0, 1000.0, 1.006_924_720_186_917_8),
        (1.1, 1.0, 1.0, 1000.0, 1.000_105_249_117_331_2),
        (0.9, 1000.0, 0.0, 1000.0, 1.009_164_393_858_762_2),
        (-10.0, 10.0, 0.0, 0.001, 0.033_900_567_987_083_585),
        (-3.0, 2.0, 0.5, 1000.0, 0.999_084_311_920_948_5),
        (2.0, 0.001, 3.0, 0.001, 1.997_999_308_093_144),
        (
            -10.0,
            10.0,
            1.0,
            285.714_285_714_280_95,
            0.997_407_019_081_309_6,
        ),
        (
            0.5,
            3.0,
            2.0,
            1_000.000_000_000_110_2,
            0.999_227_227_749_265_1,
        ),
        (0.3, 0.01, 4.0, 0.001, 0.270_013_101_422_849),
    ] {
        let at = format!("eta {eta} c {c} y {y} m {m}");
        let got = prox_root(eta, c, y, m);
        near(got, want, 1e-12, &at);
        let r = got.unwrap();
        assert!((r.mu.ln() + m * r.u.ln()).abs() < 1e-9, "{at}: {}", r.mu);
    }
}

/// A root whose mean is no double gives no step: `4^(−1000)`.
#[test]
fn the_power_links_step_is_none_where_its_mean_underflows() {
    assert!(prox_root(5.0, 1.0, 1.0, 1000.0).is_none());
}

/// `f(u) = u − η + c (y − u^(−m))` is below 0 just under the step's index
/// and above it just over, over random rows of every power.
#[test]
fn the_power_links_step_is_a_root_over_random_rows() {
    let mut s = 3u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut off = Vec::new();
    for _ in 0..200_000 {
        let m = (14.0 * u() - 7.0).exp();
        let c = (16.0 * u() - 8.0).exp();
        let eta = if u() < 0.5 {
            20.0 * u() - 10.0
        } else {
            (12.0 * u() - 6.0).exp()
        };
        let y = if u() < 0.2 {
            0.0
        } else {
            (12.0 * u() - 6.0).exp()
        };
        // The root as `f`'s sign has it: in the logarithm, where the whole
        // range of the doubles is 1,500 wide.
        let f = |l: f64| l.exp() - eta + c * (y - (-m * l).exp());
        if !(f(-700.0) < 0.0 && f(700.0) > 0.0) {
            continue;
        }
        let (mut lo, mut hi) = (-700.0, 700.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if f(mid) < 0.0 { lo = mid } else { hi = mid }
        }
        let got = prox_root(eta, c, y, m).map(|r| r.u.ln());
        // A mean past the doubles' range is no step.
        if (m * lo).abs() > 700.0 {
            continue;
        }
        // The terms cancel to a few ulps of the largest, over the slope.
        let (e, p) = (lo.exp(), c * (-m * lo).exp());
        let size = e + eta.abs() + c * y + p * (1.0 + m * lo.abs());
        let tol = 1e-13 + 64.0 * f64::EPSILON * size / (e + m * p);
        if got.is_none_or(|g| (g - lo).abs() > tol) {
            off.push(format!(
                "eta {eta:?} c {c:?} y {y:?} m {m:?}: {got:?} for {lo:?}"
            ));
        }
    }
    println!("OFF {}", off.len());
    assert!(off.is_empty(), "{} rows, {}", off.len(), off[0]);
}

fn nb(alpha: f64) -> Family {
    Family {
        family: GlmFamily::NegativeBinomial,
        link: GlmLink::Identity,
        power: alpha,
    }
}

fn gamma() -> Family {
    Family {
        family: GlmFamily::Gamma,
        link: GlmLink::Identity,
        power: 0.0,
    }
}

/// Where `α y` is large the negative binomial's deviance is a difference of
/// two terms `α y` times its size, so the higher of two minima could read as
/// the lower.
#[test]
fn a_large_dispersion_takes_the_lower_of_two_minima() {
    near(
        nb_identity_root(&nb(1e18), 1.0, 2e17, 0.01),
        0.010_550_715_596_299_046,
        1e-12,
        "alpha 1e18",
    );
    near(
        nb_identity_root(
            &nb(1.0),
            1.771_944_439_620_899e17,
            3.549_579_146_257_622_4e33,
            4_537_487_280_691_419.0,
        ),
        1.549_585_598_274_066_1e17,
        1e-12,
        "alpha 1",
    );
}

/// `(α, y, μ, d)`.
const NB_DEVIANCE: [(f64, f64, f64, f64); 10] = [
    (1e18, 0.01, 0.73, 6.608_316_142_570_755e-18),
    (1e18, 0.01, 0.0105, 2.342_233_100_768_772e-21),
    (
        1.0,
        4_537_487_280_691_419.0,
        1.5e17,
        5.057_023_625_734_462_5,
    ),
    (2.0, 1.0, 1.5, 0.052_116_001_139_014_02),
    (2.0, 0.5, 0.6, 0.008_298_802_814_695_09),
    (0.01, 3.0, 5.0, 0.896_706_814_548_901_6),
    (1e-3, 20.0, 1.0, 81.470_911_937_443_43),
    (1e6, 3.0, 3.001, 1.110_617_098_946_280_3e-13),
    (50.0, 1e-3, 2.0, 0.176_584_069_893_132_58),
    (1.0, 1e-300, 1e29, 133.549_935_393_654_64),
];

/// The deviance itself there, and on the side where the direct form is the
/// accurate one.
#[test]
fn the_negative_binomials_deviance_keeps_its_digits() {
    for (alpha, y, mu, want) in NB_DEVIANCE {
        let got = prox_unit_deviance(&nb(alpha), y, mu);
        assert!(
            (got / want - 1.0).abs() < 1e-11,
            "{alpha:e} {y:e} {mu:e}: {got:e} for {want:e}"
        );
    }
}

/// `y / s` underflows: the lower minimum is beside `y`, not at 0, and is
/// taken where it is the lower.
#[test]
fn a_target_that_underflows_the_scale_keeps_its_minimum() {
    let at_y = |got: Option<Root>, y: f64, at: &str| {
        let u = got.unwrap_or_else(|| panic!("{at}: no step")).u;
        assert!(u >= y && u <= 2.0 * y, "{at}: {u:e} for {y:e}");
    };
    at_y(
        gamma_identity_root(&gamma(), 1e30, 1e59, 1e-300),
        1e-300,
        "gamma 1e30",
    );
    at_y(
        nb_identity_root(&nb(1.0), 1e30, 1e59, 1e-300),
        1e-300,
        "nb 1e30",
    );
    let least = f64::from_bits(1);
    at_y(
        gamma_identity_root(&gamma(), 3.0, 1.0, least),
        least,
        "gamma least",
    );
    at_y(
        gamma_identity_root(&gamma(), 3.0, 2.0, 1e-310),
        1e-310,
        "gamma 1e-310",
    );
    // One minimum alone, with no crossing above it.
    at_y(
        gamma_identity_root(&gamma(), 3.0, 4.4, least),
        least,
        "gamma one minimum",
    );
    at_y(
        nb_identity_root(&nb(1.0), 3.0, 40.0, least),
        least,
        "nb one minimum",
    );
    // A weight too light to hold the row down there: the upper minimum.
    near(
        gamma_identity_root(&gamma(), 3.0, 1e-3, least),
        2.999_666_629_621_397,
        1e-10,
        "gamma light",
    );
    near(
        nb_identity_root(&nb(1.0), 3.0, 1e-3, least),
        2.999_749_984_373_046_6,
        1e-10,
        "nb light",
    );
}

/// Products past the largest double, whose root is an ordinary number.
#[test]
fn poisson_steps_hold_where_a_product_overflows() {
    let top = f64::MAX;
    for (eta, c, y, want) in [
        (1.0, 1e154, 1.0, 1.0),
        (1.0, 1e160, 1.0, 1.0),
        (2.0, 1.7e308, 1e10, 1e5),
        (-3.0, 1e200, 7.0, 7f64.sqrt()),
        (5.0, 3.4e148, 1e10, 1e5),
        (1.0, 8e307, 1.0, 1.0),
        (1e3, 1e300, 1e-300, 1e-150),
    ] {
        near(
            poisson_sqrt_root(eta, c, y),
            want,
            1e-14,
            &format!("sqrt {eta} {c:e} {y:e}"),
        );
    }
    for (eta, c, y, want) in [
        (1.0, top, 1.0, 1.0),
        (3.0, top, 1e10, 1e10),
        (-1e3, 1e300, 1e200, 1e200),
        (1e300, 1e290, 1e200, 1e300),
    ] {
        near(
            poisson_identity_root(eta, c, y),
            want,
            1e-9,
            &format!("identity {eta:e} {c:e} {y:e}"),
        );
    }
}
