//! What `expectile`'s settings, accessors, saved fields and load checks do,
//! each at both sides of its threshold.

use super::tests::{cfg_of, stream_of};
use super::*;
use std::collections::BTreeMap;

fn keys<T: Serialize>(v: &T) -> Vec<String> {
    let bytes = rmp_serde::to_vec_named(v).unwrap();
    let map: BTreeMap<String, serde::de::IgnoredAny> = rmp_serde::from_slice(&bytes).unwrap();
    map.into_keys().collect()
}

fn round_trip<T: Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug>(v: &T) {
    let bytes = rmp_serde::to_vec_named(v).unwrap();
    assert_eq!(&rmp_serde::from_slice::<T>(&bytes).unwrap(), v);
}

/// A setting or a buffer's field at its default is not saved; one that is not
/// is saved and read back.
#[test]
fn a_field_at_its_default_is_not_saved() {
    let cfg = cfg_of(2, 0.7);
    let set = ExpectileCfg {
        adaptive_refit: true,
        standardize: false,
        ..cfg.clone()
    };
    for key in ["adaptive_refit", "standardize"] {
        assert!(!keys(&cfg).contains(&key.into()), "{key}");
        assert!(keys(&set).contains(&key.into()), "{key}");
    }
    round_trip(&cfg);
    round_trip(&set);

    let fresh = Refit::new();
    let used = Refit {
        decay: 0.5,
        tried: 3,
        kept: 0.5,
        kept_mid: 0.75,
        frozen: 2,
        at_room: true,
        replayed: true,
        ..Refit::new()
    };
    for key in [
        "decay", "tried", "kept", "kept_mid", "frozen", "at_room", "replayed",
    ] {
        assert!(!keys(&fresh).contains(&key.into()), "{key}");
        assert!(keys(&used).contains(&key.into()), "{key}");
    }
    round_trip(&fresh);
    round_trip(&used);
}

/// The default refit is kept where the cap holds `2k` rows beside the sums,
/// and off below that.
#[test]
fn a_default_refit_needs_room_for_two_rows_a_coefficient() {
    let (nf, m) = (2, 1);
    let fixed = Expectile::sums_bytes(nf, m, true, false)
        + Expectile::moments_bytes(nf, m, true, false, 0.0);
    let row = 8 * (nf as u64 + 2);
    let at = |rows: u64| default_expectile_refit_rows(nf, m, true, false, fixed + rows * row, 0.0);
    assert_eq!(at(6), 6);
    assert_eq!(at(7), 7);
    assert_eq!(at(5), 0);
}

/// An adaptive refit picks its own buffer, so it takes neither a row count
/// nor a span, and needs room for a row a coefficient.
#[test]
fn an_adaptive_refit_takes_no_count_or_span_and_needs_room() {
    let adaptive = ExpectileCfg {
        adaptive_refit: true,
        ..cfg_of(2, 0.7)
    };
    assert!(adaptive.validate().is_ok());
    let refused = |c: ExpectileCfg, what: &str| {
        let err = c.validate().unwrap_err();
        assert!(err.contains(what), "{err}");
    };
    refused(
        ExpectileCfg {
            refit_rows: 5,
            ..adaptive.clone()
        },
        "cannot be combined",
    );
    refused(
        ExpectileCfg {
            refit_clock: Some(5.0),
            ..adaptive.clone()
        },
        "cannot be combined",
    );
    let fixed = adaptive.sums_bytes();
    let row = 8 * 4;
    let with_room = |rows: u64| ExpectileCfg {
        max_state_bytes: Some(fixed + rows * row),
        ..adaptive.clone()
    };
    assert!(with_room(3).validate().is_ok());
    refused(with_room(2), "needs room for at least 3 rows");
}

/// Settings whose state is as large as the cap are taken; a byte more is not.
#[test]
fn a_state_may_be_as_large_as_its_cap() {
    let cfg = ExpectileCfg {
        refit_rows: 10,
        ..cfg_of(2, 0.7)
    };
    let bytes = cfg.fixed_bytes();
    let at = |cap| ExpectileCfg {
        max_state_bytes: Some(cap),
        ..cfg.clone()
    };
    assert!(at(bytes).validate().is_ok());
    assert!(at(bytes - 1).validate().is_err());
}

/// The kept shares age by a row's factor; the midway row's only once the
/// buffer holds it, after a first check.
#[test]
fn the_midway_share_ages_once_the_midway_row_is_held() {
    let aged = |tried: u32, learned: u32| {
        let mut r = Refit {
            tried,
            learned,
            ..Refit::new()
        };
        r.age_kept(0.5);
        (r.kept, r.kept_mid)
    };
    // midway(10) = 15.
    assert_eq!(aged(10, 15), (0.5, 1.0));
    assert_eq!(aged(10, 16), (0.5, 0.5));
    assert_eq!(aged(0, 5), (0.5, 1.0));
}

fn count_cfg() -> ExpectileCfg {
    ExpectileCfg {
        refit_rows: 20,
        ..cfg_of(2, 0.7)
    }
}

fn adaptive_cfg() -> ExpectileCfg {
    ExpectileCfg {
        adaptive_refit: true,
        ..cfg_of(2, 0.7)
    }
}

/// A sliding adaptive buffer: ten rows learned, four of them frozen.
fn sliding() -> Refit {
    Refit {
        rows: vec![0.0; 6 * 4],
        decay: 0.5,
        learned: 10,
        tried: 8,
        kept: 0.5,
        kept_mid: 0.75,
        frozen: 4,
        frozen_gram: vec![0.0; 6],
        frozen_cross: vec![0.0; 5],
        ..Refit::new()
    }
}

/// A saved buffer is taken only where its fields are ones a stream writes.
#[test]
fn a_buffer_no_stream_writes_is_refused() {
    let adaptive = adaptive_cfg();
    assert!(sliding().fits(4, &adaptive));
    let bad = |what: &str, change: &dyn Fn(&mut Refit)| {
        let mut r = sliding();
        change(&mut r);
        assert!(!r.fits(4, &adaptive), "{what}");
    };
    let good = |what: &str, change: &dyn Fn(&mut Refit)| {
        let mut r = sliding();
        change(&mut r);
        assert!(r.fits(4, &adaptive), "{what}");
    };
    bad("more frozen than learned", &|r| {
        r.frozen = 11;
        r.rows.clear();
        r.decay = 1.0;
    });
    good("all learned rows frozen", &|r| {
        r.frozen = 10;
        r.rows.clear();
        r.decay = 1.0;
    });
    bad("tried more than learned", &|r| r.tried = 11);
    good("tried as many as learned", &|r| r.tried = 10);
    bad("a share past 1", &|r| {
        r.kept = 1.5;
        r.kept_mid = 1.5;
    });
    bad("a share below 0", &|r| r.kept = -0.5);
    bad("a midway share below the last check's", &|r| {
        r.kept_mid = 0.25
    });
    bad("a midway share past 1", &|r| r.kept_mid = 1.5);
    bad("a short frozen gram", &|r| {
        r.frozen_gram.pop();
    });
    bad("a short frozen cross", &|r| {
        r.frozen_cross.pop();
    });
    bad("a frozen gram past the doubles", &|r| {
        r.frozen_gram[0] = f64::INFINITY;
    });
    bad("a frozen cross that is no number", &|r| {
        r.frozen_cross[0] = f64::NAN;
    });
    bad("done with frozen rows", &|r| r.done = true);
    bad("a decay of 0", &|r| r.decay = 0.0);
    bad("a decay past 1", &|r| r.decay = 1.5);
    bad("a decay that is no number", &|r| r.decay = f64::NAN);
    bad("a row short", &|r| {
        r.rows.pop();
    });
    bad("frozen sums and no frozen rows", &|r| {
        r.frozen = 0;
        r.rows = vec![0.0; 40];
        r.frozen_cross.clear();
    });

    let count = count_cfg();
    let plain = Refit {
        rows: vec![0.0; 3 * 4],
        learned: 3,
        ..Refit::new()
    };
    assert!(plain.fits(4, &count));
    for (what, r) in [
        (
            "tried",
            Refit {
                tried: 1,
                ..plain.clone()
            },
        ),
        (
            "a kept share",
            Refit {
                kept: 0.5,
                ..plain.clone()
            },
        ),
        (
            "a midway share",
            Refit {
                kept_mid: 0.5,
                ..plain.clone()
            },
        ),
        (
            "frozen rows",
            Refit {
                frozen: 1,
                rows: vec![0.0; 8],
                frozen_gram: vec![0.0; 6],
                frozen_cross: vec![0.0; 5],
                ..plain.clone()
            },
        ),
        (
            "frozen gram",
            Refit {
                frozen_gram: vec![0.0; 6],
                ..plain.clone()
            },
        ),
        (
            "frozen cross",
            Refit {
                frozen_cross: vec![0.0; 5],
                ..plain.clone()
            },
        ),
        (
            "a decay and no rows",
            Refit {
                decay: 0.5,
                ..Refit::new()
            },
        ),
        (
            "a replay once done",
            Refit {
                done: true,
                replayed: true,
                ..Refit::new()
            },
        ),
    ] {
        assert!(!r.fits(4, &count), "{what}");
    }
}

/// A window's weight and Kish's size are of the rows carrying a target.
#[test]
fn a_windows_weight_is_of_the_rows_carrying_the_target() {
    let mut w = RowWindow::new();
    let rows = [
        (1.0, [true, false]),
        (2.0, [false, true]),
        (3.0, [true, true]),
    ];
    for (weight, present) in rows {
        w.w.push_back(weight);
        w.present.extend(present);
    }
    assert_eq!(w.weight(2, None), 6.0);
    assert_eq!(w.weight(2, Some(0)), 4.0);
    assert_eq!(w.weight(2, Some(1)), 5.0);
    assert!((w.kish(2, None) - 36.0 / 14.0).abs() < 1e-12);
    assert!((w.kish(2, Some(0)) - 16.0 / 10.0).abs() < 1e-12);
    assert!((w.kish(2, Some(1)) - 25.0 / 13.0).abs() < 1e-12);
    assert_eq!(RowWindow::new().kish(2, None), 0.0);
}

/// A matrix with a zero pivot has no factor, however small its floor.
#[test]
fn a_zero_pivot_is_no_factor() {
    let mut l = Vec::new();
    assert!(!chol_factor_floor::<true>(&[1.0, 0.0, 0.0], 2, &mut l));
    assert!(chol_factor_floor::<true>(&[1.0, 0.0, 1.0], 2, &mut l));
}

fn windowed(closed: WindowClosed) -> ExpectileCfg {
    ExpectileCfg {
        window_clock: Some(100.0),
        closed,
        n_targets: 2,
        ..cfg_of(2, 0.7)
    }
}

/// The accessors answer for the state they hold.
#[test]
fn the_accessors_answer_for_the_state() {
    let data = stream_of(2, 12, 3);
    let mut m = Expectile::new(cfg_of(2, 0.7)).unwrap();
    let mut dst = [9.0; 3];
    assert!(!m.has_fit());
    assert!(!m.coefficient_row_into(0, &mut dst));
    assert_eq!(dst, [9.0; 3]);
    assert_eq!(m.last_stamp(), None);
    assert_eq!(m.target_weights(), [0.0]);
    for (i, (x, y)) in data.iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * 7));
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.has_fit());
    assert_eq!(m.last_stamp(), Some(Stamp::Ns(11 * 7)));
    assert_eq!(m.target_weights(), [12.0]);
    assert!(m.coefficient_row_into(0, &mut dst));
    assert_eq!(dst.to_vec(), m.coefficients()[0]);
    let mut short = [9.0; 2];
    assert!(!m.coefficient_row_into(0, &mut short));
    assert!(!m.coefficient_row_into(1, &mut dst));
    let mut long = [9.0; 4];
    assert!(!m.coefficient_row_into(0, &mut long));
    assert_eq!(long, [9.0; 4]);

    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
    m.set_state_cap(Some(12_345));
    assert_eq!(m.cfg.cap(), 12_345);

    m.discard_next();
    m.stamp_next(Stamp::Ns(100));
    m.discard_next();
    // A discarded stamp is not the next row's: the row is stamped its step,
    // one unit, past the last.
    m.step(&data[0].0, &[Some(data[0].1)], 1.0, 1.0);
    assert_eq!(m.last_stamp(), Some(Stamp::Ns(11 * 7 + 1_000_000_000)));
}

/// The floor reads Kish's size where it is turned on: of the window's rows
/// under a window, of the decayed weights without.
#[test]
fn the_kish_size_is_kept_where_asked() {
    for windowed_rows in [false, true] {
        let cfg = ExpectileCfg {
            window_rows: windowed_rows.then_some(50),
            ..cfg_of(2, 0.7)
        };
        let mut m = Expectile::new(cfg).unwrap();
        let mut out = vec![9.0];
        assert!(!m.min_weight_kish());
        assert!(!m.target_kish_into(&mut out));
        assert!(out.is_empty());
        assert_eq!(m.kish_of(0, 1.0), None);
        m.set_min_weight_kish(true);
        assert!(m.min_weight_kish());
        let data = stream_of(2, 3, 5);
        for ((x, y), w) in data.iter().zip([1.0, 3.0, 0.5]) {
            m.step(x, &[Some(*y)], 1.0, w);
        }
        let size = 4.5 * 4.5 / (1.0 + 9.0 + 0.25);
        assert!(m.target_kish_into(&mut out));
        assert!((out[0] - size).abs() < 1e-12, "{out:?}");
        assert!((m.kish_of(0, 4.5).unwrap() - size).abs() < 1e-12);
        m.set_min_weight_kish(false);
        assert!(!m.min_weight_kish());
        assert!(!m.target_kish_into(&mut out));
    }
}

/// Only a clock window or a refit over a span holds bytes that grow with the
/// rows, and says what a row costs.
#[test]
fn a_state_that_grows_with_its_rows_says_what_a_row_costs() {
    let data = stream_of(2, 4, 5);
    let fill = |m: &mut Expectile| {
        for (i, (x, y)) in data.iter().enumerate() {
            m.stamp_next(Stamp::Ns(i as i128 * 1_000_000_000));
            m.step(x, &[Some(*y), Some(*y)], 1.0, 1.0);
        }
    };
    let mut clock = Expectile::new(windowed(WindowClosed::Right)).unwrap();
    fill(&mut clock);
    let held = Expectile::clock_state_bytes(2, 2, true, 4);
    let next = Expectile::clock_state_bytes(2, 2, true, 5);
    assert_eq!(clock.held_state(), Some((held, clock.cfg.cap())));
    assert_eq!(clock.state_row_bytes(), Some(next - held));
    let span = clock.state_clock_span().unwrap();
    assert_eq!((span.span, span.inclusive), (100.0, false));
    let both = Expectile::new(windowed(WindowClosed::Both)).unwrap();
    assert!(both.state_clock_span().unwrap().inclusive);

    let mut spanned = Expectile::new(ExpectileCfg {
        refit_clock: Some(1e6),
        n_targets: 2,
        ..cfg_of(2, 0.7)
    })
    .unwrap();
    fill(&mut spanned);
    assert_eq!(
        spanned.held_state(),
        Some((spanned.refit_clock_bytes(0), spanned.cfg.cap()))
    );
    assert_eq!(
        spanned.state_row_bytes(),
        Some(spanned.refit_clock_bytes(2) - spanned.refit_clock_bytes(0))
    );
    assert!(spanned.state_clock_span().is_none());

    let plain = Expectile::new(cfg_of(2, 0.7)).unwrap();
    assert_eq!(plain.held_state(), None);
    assert_eq!(plain.state_row_bytes(), None);
    assert!(plain.state_clock_span().is_none());
}

/// A refit's reservation is every target's rows of `k + 2` numbers.
#[test]
fn an_adaptive_refit_reserves_its_cap_of_rows_for_each_target() {
    let cfg = ExpectileCfg {
        n_features: 3,
        n_targets: 2,
        max_state_bytes: Some(20_000),
        ..adaptive_cfg()
    };
    let rows = cfg.adaptive_cap_rows() as usize;
    assert!(rows > 10);
    let m = Expectile::new(cfg).unwrap();
    assert_eq!(m.refit_reservation(), 2 * 8 * rows * 5);
}
