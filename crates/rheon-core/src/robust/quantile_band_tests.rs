//! The band by `scipy`: every literal is held to its definition by
//! `tests/test_quantile_band.py`, which reads the two tables below.

use super::*;

/// The level, the coefficients, an intercept among them or not,
/// `quantile_eps`, and the rows by Kish's size from which a band is drawn.
#[rustfmt::skip]
const ENTERS: &[(f64, usize, bool, f64, f64)] = &[
    (0.9, 3, true, 1e-6, 8.713_700_437_303_048),
    (0.9, 11, true, 1e-6, 30.475_173_557_445_33),
    (0.9, 51, true, 1e-6, 138.577_076_949_188_95),
    (0.75, 11, true, 1e-6, 22.579_527_159_386_62),
    (0.99, 3, true, 1e-6, 53.769_732_584_791_534),
    (0.99, 11, true, 1e-6, 186.407_115_297_799_92),
    (0.01, 11, true, 1e-6, 186.407_115_297_798_73),
    (0.9999, 11, true, 1e-6, 15_209.705_647_241_022),
    (0.5, 11, true, 1e-6, 22.465_856_144_059_728),
    (0.5, 2, true, 1e-6, 4.302_775_646_222_13),
    (0.9, 5, false, 1e-6, 15.150_998_881_170_255),
    (0.99, 11, true, 4.5, 133.139_018_819_782_42),
    (0.99, 11, true, 1.5, 186.407_115_297_799_92),
    (0.99, 11, true, 7.0, 94.301_365_256_515_44),
];

/// The same four, the rows by Kish's size, the band's half-width in units of
/// the scale, and the level the smoothed equation is run at.
#[rustfmt::skip]
const BANDS: &[(f64, usize, bool, f64, f64, f64, f64)] = &[
    (0.9, 11, true, 1e-6, 31.0, 3.832_036_948_002_183, 0.666_992_065_757_915_5),
    (0.9, 11, true, 1e-6, 86.0, 1.0, 0.864_994_559_529_928_1),
    (0.9, 11, true, 1e-6, 300.0, 0.720_967_523_177_493, 0.881_194_379_424_616_6),
    (0.9, 11, true, 1e-6, 5000.0, 0.282_249_242_682_123, 0.897_029_888_646_992_1),
    (0.99, 11, true, 1e-6, 190.0, 2.899_468_742_972_856_7, 0.870_789_038_390_394_3),
    (0.99, 11, true, 1e-6, 1000.0, 0.611_614_116_367_274, 0.985_966_381_809_665_7),
    (0.99, 11, true, 1e-6, 1e6, 0.061_161_411_636_727_4, 0.989_961_327_136_484_1),
    (0.01, 11, true, 1e-6, 190.0, 2.899_468_742_972_877_6, 0.129_210_961_609_607_13),
    (0.5, 11, true, 1e-6, 25.0, 1.638_268_210_703_159, 0.5),
    (0.5, 11, true, 1e-6, 2000.0, 0.383_071_158_303_462_83, 0.5),
    (0.9999, 3, true, 1e-6, 9000.0, 0.956_466_289_201_497, 0.999_549_260_092_325_4),
    (0.9, 5, false, 1e-6, 40.0, 1.0, 0.864_994_559_529_928_1),
    (0.9, 11, true, 0.7, 5000.0, 0.7, 0.882_236_086_981_212),
    (0.9, 11, true, 0.7, 86.0, 1.0, 0.864_994_559_529_928_1),
    (0.99, 11, true, 7.0, 100.0, 7.0, 0.666_167_684_388_011_4),
];

/// A band is drawn from the first row `scipy` says it is and not a rounding
/// sooner, and at a level's mirror image from the same row.
#[test]
fn a_band_is_drawn_from_the_rows_its_shift_allows() {
    for &(tau, k, intercept, eps, want) in ENTERS {
        for t in [tau, 1.0 - tau] {
            let b = QuantileBand::build(t, k, intercept, eps);
            assert!(b.width(want * (1.0 + 1e-9)).is_some(), "{t} {k} {eps}");
            assert!(b.width(want * (1.0 - 1e-9)).is_none(), "{t} {k} {eps}");
        }
        let b = QuantileBand::build(tau, k, intercept, eps);
        assert_eq!(b.width(0.0), None);
        assert_eq!(b.width(f64::NAN), None);
    }
}

/// The width and the level over it are `scipy`'s, the table's interpolation
/// adding less than a hundred-thousandth of either's meaning: on both sides
/// of a half, where `w_need` binds and where it does not, and at a
/// `quantile_eps` narrower than, wider than and past the table of `w_need`.
#[test]
fn the_width_and_the_level_are_the_definitions() {
    for &(tau, k, intercept, eps, n, width, level) in BANDS {
        let what = format!("{tau} {k} {eps} {n}");
        let d = QuantileBand::build(tau, k, intercept, eps)
            .drawn_at(n)
            .expect(&what);
        assert!(
            (d.width / width - 1.0).abs() < 1e-6,
            "{what}: {} for {width}",
            d.width
        );
        // In the upper tail the tail's own share, which is what a row weighs.
        let tail = level.min(1.0 - level);
        assert!(
            (d.tau - level).abs() < 1e-6 * tail,
            "{what}: {} for {level}",
            d.tau
        );
        let m = QuantileBand::build(1.0 - tau, k, intercept, eps)
            .drawn_at(n)
            .expect(&what);
        assert!(
            (m.width / width - 1.0).abs() < 1e-6,
            "{what}: mirror {}",
            m.width
        );
        assert!(
            (m.tau - (1.0 - level)).abs() < 1e-6 * tail,
            "{what}: mirror {}",
            m.tau
        );
    }
}

/// The width never rises as rows come, and nothing jumps where one part of it
/// hands over to the next; so the level runs from the one the widest band
/// needs to `τ`.
#[test]
fn the_width_falls_and_the_level_settles_on_the_one_asked() {
    for tau in [0.02, 0.5, 0.7, 0.9, 0.995] {
        for (k, intercept) in [(1, true), (2, false), (11, true), (60, true)] {
            let b = QuantileBand::build(tau, k, intercept, 1e-6);
            let mut n = b.enter;
            let mut last = b.drawn_at(n).expect("the edge is in");
            while n < 1e9 {
                n *= 1.001;
                let d = b.drawn_at(n).unwrap();
                assert!(d.width <= last.width * (1.0 + 1e-9), "{tau} {k} {n}");
                // By the errors held, as the width itself runs off to the
                // widest where nearly all of them are.
                let held = norm_cdf(last.width) - norm_cdf(d.width);
                assert!(held < 3e-3, "{tau} {k} {n}: {d:?} {last:?}");
                assert!(
                    (d.tau - last.tau).abs() < 0.01,
                    "{tau} {k} {n}: {d:?} {last:?}"
                );
                last = d;
            }
            assert!(
                (last.tau - tau).abs() < 1e-3 * tau.min(1.0 - tau),
                "{tau} {k}: {last:?}"
            );
        }
    }
}

/// Every fit of one configuration reads one table, and another's is its own.
#[test]
fn a_configurations_fits_share_one_table() {
    let a = QuantileBand::of(0.83, 4, true, 1e-6);
    assert!(Arc::ptr_eq(&a, &QuantileBand::of(0.83, 4, true, 1e-6)));
    for b in [
        QuantileBand::of(0.84, 4, true, 1e-6),
        QuantileBand::of(0.83, 5, true, 1e-6),
        QuantileBand::of(0.83, 4, false, 1e-6),
        QuantileBand::of(0.83, 4, true, 1e-5),
    ] {
        assert!(!Arc::ptr_eq(&a, &b));
    }
}

/// The rows a fit needs are where [`crate::Robust`]'s variance rule turns.
#[test]
fn the_rows_needed_are_where_a_fit_leans() {
    for k in 1..40 {
        for intercept in [true, false] {
            let n = need_rows(k, intercept);
            assert!(
                crate::Robust::leans(n * (1.0 + 1e-12), k, intercept),
                "{k} {intercept}"
            );
            assert!(
                !crate::Robust::leans(n * (1.0 - 1e-12), k, intercept),
                "{k} {intercept}"
            );
        }
    }
}

/// At the median the band is even about the fit, so the level over it is one
/// half to the bit at every width, in the table and past it: one an ulp off
/// makes the negated data's fit no mirror.
#[test]
fn the_medians_level_is_one_half_to_the_bit() {
    let b = QuantileBand::build(0.5, 4, true, 1e-6);
    for i in 0..2_000 {
        let w = f64::from(i) * 0.0041;
        assert_eq!(b.level(w), 0.5, "{w}");
    }
}
