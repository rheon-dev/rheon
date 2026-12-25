//! Tests for surviving mutants in the first half of `glm.rs`: each states the
//! behaviour of its lines, from a definition or a closed form.

use super::tests::cfg_of;
use super::*;

/// A refit buffer's state omits the fields at their defaults (a decay of 1,
/// shares of 1, no try yet), and a state that has none of them, as a state
/// of an earlier schema, reads those defaults; a field that is not at its
/// default is written and reads back as it was.
#[test]
fn a_refit_buffers_default_fields_are_omitted_and_read_back_as_the_defaults() {
    let plain = GlmRefit {
        rows: vec![1.0, 2.0, 3.0, 1.0],
        learned: 1,
        ..GlmRefit::new()
    };
    let v = serde_json::to_value(&plain).unwrap();
    for key in ["decay", "tried", "kept", "kept_mid", "frozen"] {
        assert!(v.get(key).is_none(), "{key} is written at its default: {v}");
    }
    let back: GlmRefit = serde_json::from_value(v).unwrap();
    assert_eq!((back.decay, back.kept, back.kept_mid), (1.0, 1.0, 1.0));
    assert_eq!((back.tried, back.frozen), (0, 0));
    assert_eq!(back, plain);

    let aged = GlmRefit {
        decay: 0.5,
        tried: 16,
        kept: 0.25,
        kept_mid: 0.75,
        ..plain
    };
    let v = serde_json::to_value(&aged).unwrap();
    for key in ["decay", "tried", "kept", "kept_mid"] {
        assert!(v.get(key).is_some(), "{key} is missing: {v}");
    }
    let back: GlmRefit = serde_json::from_value(v).unwrap();
    assert_eq!(back, aged);
}

/// A row of decay factor `λ` ages the share the rows of the last try keep
/// (`kept`) on every row, and the midway row's (`kept_mid`) only once the
/// buffer holds that row, which is past `tried + tried/2` learned rows
/// ([`crate::refit_rule::midway`]); before the first try (`tried = 0`)
/// there is no midway row.
#[test]
fn the_shares_age_and_the_midway_share_only_once_its_row_is_held() {
    let aged = |tried: u32, learned: u32| {
        let mut r = GlmRefit {
            tried,
            learned,
            kept: 0.5,
            kept_mid: 0.75,
            ..GlmRefit::new()
        };
        r.age_kept(0.5);
        (r.kept, r.kept_mid)
    };
    // The midway row of a try at 4 is the sixth.
    assert_eq!(aged(4, 6), (0.25, 0.75));
    assert_eq!(aged(4, 7), (0.25, 0.375));
    assert_eq!(aged(4, 3), (0.25, 0.75));
    // Before the first try, however many rows.
    assert_eq!(aged(0, 1), (0.25, 0.75));
    assert_eq!(aged(0, 40), (0.25, 0.75));
}

/// The rows a buffer holds are those learned less those frozen out of it,
/// and it has frozen sums only where rows were frozen; the frozen sums age
/// by the row's decay factor, as the buffer's weights do.
#[test]
fn the_frozen_sums_are_the_frozen_rows_and_age_with_the_weights() {
    let none = GlmRefit {
        learned: 7,
        ..GlmRefit::new()
    };
    assert_eq!(none.held(), 7);
    assert!(none.frozen().is_none());

    let mut some = GlmRefit {
        learned: 7,
        frozen: 3,
        frozen_gram: vec![8.0, 2.0, 4.0],
        frozen_score: vec![1.0, -6.0],
        ..GlmRefit::new()
    };
    assert_eq!(some.held(), 4);
    let f = some.frozen().expect("three rows are frozen");
    assert_eq!((f.gram, f.score), (&[8.0, 2.0, 4.0][..], &[1.0, -6.0][..]));
    some.age_frozen(0.25);
    assert_eq!(some.frozen_gram, [2.0, 0.5, 1.0]);
    assert_eq!(some.frozen_score, [0.25, -1.5]);
    assert_eq!(some.held(), 4, "aging is not freezing");
}

/// The buffer's shape is what its mode allows; each way a loaded state can
/// break it is refused on its own. Two features with an intercept (`k = 3`,
/// so the frozen information is `k(k+1)/2 = 6` numbers), rows of 4 numbers,
/// and room for 8 rows.
#[test]
fn a_buffer_that_breaks_one_rule_of_its_shape_is_refused() {
    let width = 4;
    let count = GlmCfg {
        ..cfg_of(GlmFamily::Poisson, 2, 6)
    };
    let span = GlmCfg {
        refit_clock: Some(10.0),
        ..cfg_of(GlmFamily::Poisson, 2, 6)
    };
    let adaptive = GlmCfg {
        adaptive_refit: true,
        max_state_bytes: Some(8 * width as u64 * 8),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    assert_eq!(adaptive.adaptive_cap_rows(), 8);
    assert_eq!(adaptive.k_total(), 3);

    let waiting = |learned: u32, held: usize| GlmRefit {
        rows: vec![0.0; held * width],
        learned,
        ..GlmRefit::new()
    };
    let done = || GlmRefit {
        done: true,
        learned: 9,
        ..GlmRefit::new()
    };
    let frozen_two = || GlmRefit {
        tried: 4,
        frozen: 2,
        frozen_gram: vec![0.0; 6],
        frozen_score: vec![0.0; 3],
        ..waiting(7, 5)
    };
    let spanned = |learned: u32| GlmRefit {
        first: Some(Stamp::from(0.0)),
        ..waiting(learned, learned as usize)
    };

    // Shapes that are a buffer's.
    assert!(waiting(3, 3).fits(width, &count));
    assert!(waiting(3, 3).fits(width, &adaptive));
    assert!(frozen_two().fits(width, &adaptive));
    assert!(spanned(3).fits(width, &span));
    assert!(done().fits(width, &count));
    assert!(done().fits(width, &adaptive));
    assert!(
        done().fits(width, &span),
        "a done span needs no first stamp"
    );
    assert!(
        GlmRefit::new().fits(width, &span),
        "no row yet, so no first stamp"
    );
    // Every one of the rows held may be frozen.
    let all_frozen = GlmRefit {
        rows: Vec::new(),
        learned: 4,
        frozen: 4,
        tried: 4,
        frozen_gram: vec![0.0; 6],
        frozen_score: vec![0.0; 3],
        ..GlmRefit::new()
    };
    assert!(all_frozen.fits(width, &adaptive));
    // A decayed buffer's factor, and an adaptive one's shares at their ends.
    let decayed = GlmRefit {
        decay: 0.5,
        ..waiting(3, 3)
    };
    assert!(decayed.fits(width, &count));
    let shares = |kept: f64, kept_mid: f64| GlmRefit {
        kept,
        kept_mid,
        ..waiting(3, 3)
    };
    assert!(shares(0.0, 0.0).fits(width, &adaptive));
    assert!(shares(1.0, 1.0).fits(width, &adaptive));
    assert!(shares(0.25, 0.25).fits(width, &adaptive));

    // Each rule broken alone.
    let refused: Vec<(&str, GlmRefit, &GlmCfg)> = vec![
        (
            "more rows frozen than learned",
            GlmRefit {
                learned: 1,
                frozen: 2,
                frozen_gram: vec![0.0; 6],
                frozen_score: vec![0.0; 3],
                ..GlmRefit::new()
            },
            &adaptive,
        ),
        ("rows other than those held", waiting(3, 2), &count),
        ("a row too long", waiting(3, 4), &count),
        ("an adaptive buffer at its room", waiting(8, 8), &adaptive),
        ("a fixed count reached", waiting(6, 6), &count),
        (
            "a try later than the rows learned",
            GlmRefit {
                tried: 4,
                ..waiting(3, 3)
            },
            &adaptive,
        ),
        ("a share above 1", shares(1.5, 1.5), &adaptive),
        ("a midway share above 1", shares(0.5, 1.5), &adaptive),
        ("a midway share under kept", shares(0.5, 0.25), &adaptive),
        (
            "a try without the adaptive refit",
            GlmRefit {
                tried: 2,
                ..waiting(3, 3)
            },
            &count,
        ),
        (
            "a share without the adaptive refit",
            shares(0.5, 1.0),
            &count,
        ),
        (
            "a midway share without the adaptive refit",
            shares(1.0, 0.5),
            &count,
        ),
        (
            "frozen sums with no frozen row",
            GlmRefit {
                frozen_gram: vec![0.0; 6],
                ..waiting(3, 3)
            },
            &adaptive,
        ),
        (
            "a frozen score with no frozen row",
            GlmRefit {
                frozen_score: vec![0.0; 3],
                ..waiting(3, 3)
            },
            &adaptive,
        ),
        (
            "frozen rows without the adaptive refit",
            GlmRefit {
                tried: 0,
                ..frozen_two()
            },
            &count,
        ),
        (
            "frozen rows once done",
            GlmRefit {
                done: true,
                rows: Vec::new(),
                ..frozen_two()
            },
            &adaptive,
        ),
        (
            "a frozen information of the wrong length",
            GlmRefit {
                frozen_gram: vec![0.0; 5],
                ..frozen_two()
            },
            &adaptive,
        ),
        (
            "a frozen score of the wrong length",
            GlmRefit {
                frozen_score: vec![0.0; 2],
                ..frozen_two()
            },
            &adaptive,
        ),
        (
            "a frozen information that is not finite",
            GlmRefit {
                frozen_gram: vec![f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0],
                ..frozen_two()
            },
            &adaptive,
        ),
        (
            "a frozen score that is not finite",
            GlmRefit {
                frozen_score: vec![0.0, 0.0, f64::INFINITY],
                ..frozen_two()
            },
            &adaptive,
        ),
        (
            "a factor that is not finite",
            GlmRefit {
                decay: f64::NAN,
                ..waiting(3, 3)
            },
            &count,
        ),
        (
            "a factor of 0",
            GlmRefit {
                decay: 0.0,
                ..waiting(3, 3)
            },
            &count,
        ),
        (
            "a factor above 1",
            GlmRefit {
                decay: 1.5,
                ..waiting(3, 3)
            },
            &count,
        ),
        (
            "a factor on an empty buffer",
            GlmRefit {
                decay: 0.5,
                ..GlmRefit::new()
            },
            &count,
        ),
        (
            "a replay that passed once done",
            GlmRefit {
                replayed: true,
                ..done()
            },
            &adaptive,
        ),
        (
            "a cut step once done",
            GlmRefit {
                cut_step: true,
                ..done()
            },
            &adaptive,
        ),
        (
            "a fallback once done",
            GlmRefit {
                fallback: true,
                ..done()
            },
            &adaptive,
        ),
        (
            "a first stamp without a span",
            GlmRefit {
                first: Some(Stamp::from(0.0)),
                ..waiting(3, 3)
            },
            &count,
        ),
        ("a span's rows with no first stamp", waiting(3, 3), &span),
    ];
    for (what, r, cfg) in &refused {
        assert!(!r.fits(width, cfg), "{what} is accepted: {r:?}");
    }

    // While it waits each of these is the buffer's own to hold.
    for r in [
        GlmRefit {
            replayed: true,
            ..waiting(3, 3)
        },
        GlmRefit {
            cut_step: true,
            ..waiting(3, 3)
        },
        GlmRefit {
            fallback: true,
            ..waiting(3, 3)
        },
    ] {
        assert!(r.fits(width, &adaptive), "{r:?}");
    }
}

/// `[(G + P)⁻¹]_ee` and what is read from it, against the oracle's LU on a
/// dense `G` (no zero off the diagonal, so every term of the forward solve
/// is in play): `edf = tr(G (G + P)⁻¹)` and the largest share of a penalty,
/// `max_e P_e [(G + P)⁻¹]_ee`. A coefficient no row touches (`G_ee = 0`) is
/// the penalty's whole, and is not read.
#[test]
fn the_shares_of_a_dense_information_are_those_of_its_inverse() {
    let full = [9.0, 3.0, -2.0, 3.0, 8.0, 1.0, -2.0, 1.0, 7.0];
    let packed = |f: &[f64; 9]| [f[0], f[3], f[4], f[6], f[7], f[8]];
    let inverse_diag = |f: &[f64; 9], pen: &[f64; 3]| {
        let mut a = *f;
        for i in 0..3 {
            a[i * 3 + i] += pen[i];
        }
        let col: Vec<Vec<f64>> = (0..3)
            .map(|e| {
                let mut unit = [0.0; 3];
                unit[e] = 1.0;
                crate::oracle::solve(&a, &unit)
            })
            .collect();
        let diag: Vec<f64> = (0..3).map(|e| col[e][e]).collect();
        let tr: f64 = (0..3)
            .map(|e| (0..3).map(|m| f[e * 3 + m] * col[e][m]).sum::<f64>())
            .sum();
        (diag, tr)
    };

    let pen = [0.5, 1.0, 2.0];
    let (diag, tr) = inverse_diag(&full, &pen);
    let g = packed(&full);
    let (mut l, mut v) = (Vec::new(), Vec::new());
    let edf = edf_of(&g, &pen, 3, &mut l, &mut v).unwrap();
    assert!((edf - tr).abs() < 1e-13, "{edf} against {tr}");
    for (e, want) in diag.iter().enumerate() {
        let got = inverse_diagonal(&l, 3, e, &mut v);
        assert!((got - want).abs() < 1e-15, "{e}: {got} against {want}");
    }
    let share = (0..3).map(|e| pen[e] * diag[e]).fold(0.0, f64::max);
    let got = ridge_share(&g, &l, &pen, 3, &mut v);
    assert!((got - share).abs() < 1e-15, "{got} against {share}");

    // A column of zeros: the third coefficient is the penalty's alone, its
    // share 1, and it is left out of the largest.
    let empty = [9.0, 3.0, 0.0, 3.0, 8.0, 0.0, 0.0, 0.0, 0.0];
    let (diag, _) = inverse_diag(&empty, &pen);
    let g = packed(&empty);
    assert!(edf_of(&g, &pen, 3, &mut l, &mut v).is_some());
    let share = (0..2).map(|e| pen[e] * diag[e]).fold(0.0, f64::max);
    assert!(share < 0.5 && (pen[2] * diag[2] - 1.0).abs() < 1e-15);
    let got = ridge_share(&g, &l, &pen, 3, &mut v);
    assert!((got - share).abs() < 1e-15, "{got} against {share}");
}

/// An intercept's information below [`RESCALE_MIN_G00`] (`MIN_POSITIVE /
/// ε`, about 1e-292), where `G₀₀` and `√G₀₀` have lost precision, is not
/// read alone: the intercept is held by `R` toward where it stands. At the
/// floor and above it the unpenalized factor is used.
#[test]
fn an_intercepts_information_under_the_normal_floor_is_held() {
    let floor = f64::MIN_POSITIVE / f64::EPSILON;
    let mut l = Vec::new();
    for (g00, held) in [
        (floor * 0.5, true),
        (1e-300, true),
        (floor, false),
        (1e-280, false),
        (4.0, false),
    ] {
        let mut pen = [0.0, 1.0];
        let got = factor_held(&[g00, 0.0, 2.0], &mut pen, 3.0, 2, &mut l);
        assert_eq!(got, Some(held), "G00 = {g00:e}");
        assert_eq!(pen, [0.0, 1.0], "the penalty is left as it came");
        let pivot = if held { g00 + 3.0 } else { g00 };
        assert!((l[0] - pivot.sqrt()).abs() <= 1e-15 * pivot.sqrt());
    }
}

/// A linear predictor at or past its link's clip (`±30` under the log and
/// logit, `±7.35` under the probit, `−30` and `3.4` under the complementary
/// log-log) is at the clip; a link not defined at 0 has none.
#[test]
fn a_predictor_at_or_past_its_links_clip_is_at_the_clip() {
    let fam = |family, link| Family::new("glm", family, link, 3.0).unwrap();
    for (f, lo, hi) in [
        (fam(GlmFamily::Poisson, GlmLink::Log), -30.0, 30.0),
        (fam(GlmFamily::Binomial, GlmLink::Logit), -30.0, 30.0),
        (fam(GlmFamily::Binomial, GlmLink::Probit), -7.35, 7.35),
        (fam(GlmFamily::Binomial, GlmLink::CLogLog), -30.0, 3.4),
    ] {
        for eta in [lo, hi, lo - 1.0, hi + 1.0, f64::NAN] {
            assert!(at_clip(&f, eta), "{:?} at {eta}", f.link);
        }
        for eta in [lo + 1e-9, 0.0, hi - 1e-9] {
            assert!(!at_clip(&f, eta), "{:?} at {eta}", f.link);
        }
    }
    let inverse = fam(GlmFamily::Gamma, GlmLink::Inverse);
    assert!(!at_clip(&inverse, 1e9) && !at_clip(&inverse, -30.0));
}

/// Under the log link a Tweedie's unit deviance is formed from the Fisher
/// weight in hand, `w = μ^(2−p)` and `w/μ = μ^(1−p)`, so that `y^(2−p)` is
/// the only power it takes: the number is the family's own, and a weight
/// scaled by 2 scales the two terms it stands for.
#[test]
fn a_tweedies_log_link_deviance_reads_the_means_powers_from_the_weight() {
    for p in [1.5, 3.0] {
        let fam = Family::new("glm", GlmFamily::Tweedie, GlmLink::Log, p).unwrap();
        let (y, mu) = (2.5_f64, 1.7_f64);
        let w = mu.powf(2.0 - p);
        let d = log_link_unit_deviance(&fam, y, mu, w);
        let want = fam.unit_deviance(y, mu);
        assert!((d - want).abs() <= 1e-13 * want, "{d} against {want}");
        let doubled = log_link_unit_deviance(&fam, y, mu, 2.0 * w);
        let terms = 2.0 * (-y * (w / mu) / (1.0 - p) + w / (2.0 - p));
        assert!(
            ((doubled - d) - terms).abs() <= 1e-13 * terms.abs().max(d),
            "p = {p}: {doubled} from {d}, the terms {terms}"
        );
    }
}

/// The gate's default limit on the linear predictor's variance is the
/// default standard error squared.
#[test]
fn the_default_variance_limit_is_the_default_standard_error_squared() {
    assert_eq!(LINEAR_PRED_VAR_CUT, DEFAULT_GLM_MAX_SE.powi(2));
}

/// A refit buffer with no weight has no scale to measure a feature by: each
/// slope takes `R` itself, the intercept nothing, whether the buffer is
/// empty or its rows weigh nothing.
#[test]
fn a_buffer_of_no_weight_penalizes_each_slope_by_the_ridge() {
    let cfg = GlmCfg {
        standardize: Some(true),
        ridge: 2.5,
        ..cfg_of(GlmFamily::Poisson, 2, 6)
    };
    assert_eq!(buffer_penalties_at(&cfg, &[], 2, 1.0), [0.0, 2.5, 2.5]);
    let weightless = [1.0, 2.0, 1.0, 0.0, 3.0, 4.0, 0.0, 0.0];
    assert_eq!(
        buffer_penalties_at(&cfg, &weightless, 2, 1.0),
        [0.0, 2.5, 2.5]
    );
}

/// A feature constant over a buffer's rows has no spread, whatever the
/// rounding of its weighted mean leaves (`4.9e-32` at 1.3 under weights
/// 0.1, 0.2, 0.3): its slope takes `R` itself, and one that varies `R` times
/// its spread about the weighted mean.
#[test]
fn a_constant_features_slope_takes_the_ridge_whatever_its_means_rounding() {
    let cfg = GlmCfg {
        standardize: Some(true),
        ridge: 2.5,
        ..cfg_of(GlmFamily::Poisson, 2, 6)
    };
    let weights = [0.1_f64, 0.2, 0.3];
    let xs = [-1.0_f64, 0.5, 2.0];
    let rows: Vec<f64> = (0..3).flat_map(|i| [1.3, xs[i], 1.0, weights[i]]).collect();
    let pen = buffer_penalties_at(&cfg, &rows, 2, 1.0);
    let sv: f64 = weights.iter().sum();
    let mean: f64 = (0..3).map(|i| weights[i] * xs[i]).sum::<f64>() / sv;
    let spread: f64 = (0..3)
        .map(|i| weights[i] * (xs[i] - mean).powi(2))
        .sum::<f64>()
        / sv;
    assert_eq!(pen[..2], [0.0, 2.5]);
    assert!((pen[2] - 2.5 * spread).abs() <= 1e-14 * 2.5 * spread);
}

/// Where the factor fails with the intercept penalized (the failure is not
/// the intercept's), there is no solve, and the penalty is left as it came.
#[test]
fn a_solve_that_fails_elsewhere_leaves_a_penalized_intercept_as_it_came() {
    // The second coordinate has no information and no penalty.
    let a = [4.0, 0.0, 0.0];
    let mut pen = [1.0, 0.0];
    let (mut l, mut x) = (Vec::new(), Vec::new());
    let got = solve_held(&a, &mut pen, 3.0, &[1.0, 1.0], 2, &mut l, &mut x);
    assert_eq!(got, None);
    assert_eq!(pen, [1.0, 0.0]);
}

/// A refit at its room slides under every link defined at 0 (log, logit,
/// probit, complementary log-log), and commits under the inverse and power
/// links, whose frozen rows' quadratic stands for nothing away from their
/// fit.
#[test]
fn a_refit_slides_under_a_link_defined_at_zero_alone() {
    for (family, link, slides) in [
        (GlmFamily::Poisson, GlmLink::Log, true),
        (GlmFamily::Binomial, GlmLink::Logit, true),
        (GlmFamily::Binomial, GlmLink::Probit, true),
        (GlmFamily::Binomial, GlmLink::CLogLog, true),
        (GlmFamily::Gamma, GlmLink::Inverse, false),
        (GlmFamily::Tweedie, GlmLink::Power, false),
    ] {
        let mut c = cfg_of(family, 1, 6);
        c.link = link;
        let m = Glm::new(c).unwrap();
        assert_eq!(m.refit_slides(), slides, "{family:?} {link:?}");
    }
}

/// A target's coefficient row is written only where there is such a target
/// and the destination has its length, and nothing is written otherwise.
#[test]
fn a_coefficient_row_is_written_only_into_a_slot_of_its_length() {
    let mut m = Glm::new(GlmCfg {
        n_targets: 2,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap();
    m.beta = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    let mut dst = [0.0; 3];
    assert!(m.coefficient_row_into(1, &mut dst));
    assert_eq!(dst, [4.0, 5.0, 6.0]);
    for j in [2, 7] {
        let mut dst = [9.0; 3];
        assert!(!m.coefficient_row_into(j, &mut dst));
        assert_eq!(dst, [9.0; 3]);
    }
    for len in [2, 4] {
        let mut dst = vec![9.0; len];
        assert!(!m.coefficient_row_into(0, &mut dst));
        assert_eq!(dst, vec![9.0; len]);
    }
}

/// The bytes the refit buffers can hold: rows of `n_features + 2` numbers of
/// 8 bytes, `refit_rows` of them a target under a count, the room's under
/// the adaptive refit, `max_state_bytes` under a span, and none with no
/// refit.
#[test]
fn the_refit_reservation_is_the_buffers_of_every_target() {
    let of = |c: GlmCfg| Glm::new(c).unwrap().refit_reservation();
    let base = GlmCfg {
        n_targets: 2,
        ..cfg_of(GlmFamily::Poisson, 3, 0)
    };
    assert_eq!(of(base.clone()), 0);
    let count = GlmCfg {
        refit_rows: 7,
        ..base.clone()
    };
    assert_eq!(of(count), 2 * 7 * 5 * 8);
    let span = GlmCfg {
        refit_clock: Some(10.0),
        max_state_bytes: Some(4000),
        ..base.clone()
    };
    assert_eq!(of(span), 4000);
    // Room for 4000 / (8 · 2 · 5) = 50 rows a target.
    let adaptive = GlmCfg {
        adaptive_refit: true,
        max_state_bytes: Some(4000),
        ..base
    };
    assert_eq!(adaptive.adaptive_cap_rows(), 50);
    assert_eq!(of(adaptive), 4000);
}

/// The share of `(G + P)⁻¹` that is the fit's variance under decay, at a row
/// of weight `w` under a decay factor `λ`: `λ d/w_target`, and 1 where no
/// row has carried the target or where the history is lost against the row's
/// weight (`λ w_target + w = w`), read as the history the decay has
/// forgotten.
#[test]
fn the_decay_share_is_one_where_the_history_is_lost_against_the_row() {
    let share = |w_target: f64, d: f64, lam: f64, weight: f64| {
        let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 1, 0)).unwrap();
        m.w_target[0] = w_target;
        m.w_target_d2[0] = d;
        m.decay_share(0, lam, weight)
    };
    assert_eq!(share(4.0, 2.0, 0.5, 1.0), 0.25);
    assert_eq!(share(4.0, 2.0, 1.0, 1.0), 0.5);
    assert_eq!(share(0.0, 0.0, 0.5, 1.0), 1.0);
    // A history too small to move the row's weight.
    assert_eq!(share(1e-20, 0.25e-20, 0.5, 1.0), 1.0);
    // Against a weight of 0 nothing is lost.
    assert_eq!(share(1e-20, 0.25e-20, 0.5, 0.0), 0.125);
}

/// Under the inverse and power links a fit gives a mean only where its
/// predictor, the offset in it, is above 0.
#[test]
fn a_fit_gives_a_mean_where_its_predictor_and_offset_are_above_zero() {
    let mut c = cfg_of(GlmFamily::Gamma, 1, 6);
    c.link = GlmLink::Inverse;
    let mut m = Glm::new(c).unwrap();
    m.beta = vec![vec![1.0, 2.0]];
    assert!(m.beta_has_mean(0, &[0.5], 0.0), "eta = 2");
    assert!(m.beta_has_mean(0, &[0.5], -1.5), "eta = 0.5");
    assert!(!m.beta_has_mean(0, &[0.5], -2.0), "eta = 0");
    assert!(!m.beta_has_mean(0, &[0.5], -3.0), "eta = -1");
    assert!(!m.beta_has_mean(0, &[-1.0], 0.0), "eta = -1");
}

/// A gated model of `family` at `var_power`, one feature, its sums to be set
/// by hand.
fn gated(family: GlmFamily, var_power: f64) -> Glm {
    let c = GlmCfg {
        standardize: Some(true),
        var_power,
        ..cfg_of(family, 1, 0)
    };
    Glm::new(c).unwrap().unlevelled()
}

/// The sums of a target's dispersion: `[S_D, W, S_P, W_P]`, its weight and
/// squared-decay weight (`ρ = d/w`), the positive and all rows' counts of a
/// Tweedie, and the intercept's information `G₀₀`.
#[derive(Clone, Copy)]
struct Sums {
    disp: [f64; 4],
    w: f64,
    d: f64,
    pos: f64,
    rows: f64,
    g00: f64,
}

fn read_with_sums(mut m: Glm, s: Sums) -> (f64, f64) {
    m.dispersion = s.disp.to_vec();
    m.w_target[0] = s.w;
    m.w_target_d2[0] = s.d;
    if !m.tweedie_pos.is_empty() {
        m.tweedie_pos = vec![s.pos, s.rows];
    }
    m.gram[0][0] = s.g00;
    m.dispersion_read(0).expect("the dispersion is estimated")
}

/// The compound Poisson's bound from the zeros: a row is positive with
/// probability `q = 1 − e^(−λ)`, `λ = μ^(2−p)/(φ(2−p))`, so from the share
/// of positive rows `q` and the mean `μ^(2−p)` (`G₀₀` over the weight of its
/// rows) `φ = μ^(2−p)/((2−p) λ)`, `λ = −ln(1−q)`; its count is the Kish
/// count `ν = 2 n (1−q) λ²/q` of `n = rows/ρ` rows' information on `ln φ`,
/// and the bound is `φ` times the upper bound's factor at `ν`.
fn zero_bound(p: f64, q: f64, n: f64, mean: f64, z: f64) -> f64 {
    let lambda = -(1.0 - q).ln();
    let phi = mean / ((2.0 - p) * lambda);
    phi * upper_bound_factor(2.0 * n * (1.0 - q) * lambda * lambda / q, z)
}

fn close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs(),
        "{got} against {want}"
    );
}

/// The dispersion the gate reads: `φ̃` at its upper bound, and for a Tweedie
/// with many zeros (`q <= 0.75`) the larger of that and the bound from the
/// zeros; Pearson's estimate of the precise rows is its floor, and the bound
/// without the floor is the second value. Infinite where there is no bound.
#[test]
fn a_tweedies_dispersion_bound_is_read_from_its_zeros() {
    let p = 1.5;
    // ρ = 1/2: d = w/2. 40 rows, 10 positive (q = 1/4), mean 30/40.
    let s = Sums {
        disp: [0.4, 40.0, 0.0, 0.0],
        w: 40.0,
        d: 20.0,
        pos: 10.0,
        rows: 40.0,
        g00: 30.0,
    };
    let m = || gated(GlmFamily::Tweedie, p);
    let z = m().bound_z;
    let dev = |s: Sums| {
        let nu = s.disp[1] / (s.d / s.w);
        s.disp[0] / s.disp[1] * upper_bound_factor(nu, z)
    };
    let zeros = |s: Sums| {
        let n = s.rows / (s.d / s.w);
        zero_bound(p, s.pos / s.rows, n, s.g00 / s.rows, z)
    };
    assert!(zeros(s) > 10.0 * dev(s), "the zeros' bound governs");
    let (got, bound) = read_with_sums(m(), s);
    close(got, zeros(s));
    close(bound, zeros(s));
    // The share of zeros at its limit is read, and past it is not.
    let at = Sums { pos: 30.0, ..s };
    close(read_with_sums(m(), at).1, zeros(at).max(dev(at)));
    assert!(zeros(at) > dev(at));
    let past = Sums { pos: 31.0, ..s };
    close(read_with_sums(m(), past).1, dev(past));
    // The deviance's bound where it is the larger.
    let wide = Sums {
        disp: [400.0, 40.0, 0.0, 0.0],
        ..s
    };
    close(read_with_sums(m(), wide).1, dev(wide));
    // The floor is the precise rows' Pearson estimate.
    let floored = Sums {
        disp: [0.4, 40.0, 5000.0, 10.0],
        ..s
    };
    let (got, bound) = read_with_sums(m(), floored);
    close(got, 500.0);
    close(bound, zeros(floored));
    // With no precise row there is no floor, whatever its sum of squares is
    // left at.
    let residue = Sums {
        disp: [0.4, 40.0, 1e-300, 0.0],
        ..s
    };
    close(read_with_sums(m(), residue).0, zeros(residue));
    // No positive row, or no row: no bound.
    for empty in [
        Sums { pos: 0.0, ..s },
        Sums {
            pos: 0.0,
            rows: 0.0,
            ..s
        },
    ] {
        assert_eq!(read_with_sums(m(), empty), (f64::INFINITY, f64::INFINITY));
    }
    // A mean of 0 gives a zero estimate, which is no bound.
    assert_eq!(
        read_with_sums(m(), Sums { g00: 0.0, ..s }),
        (f64::INFINITY, f64::INFINITY)
    );
}

/// Where the weights carry their own size (`Σ w²` other than the decayed
/// count), `G₀₀` is over the weight of its rows, not their count, and the
/// deviance's count is in units of the mean row.
#[test]
fn a_tweedies_zeros_read_the_rows_mean_over_their_weight() {
    let p = 1.5;
    let mut m = gated(GlmFamily::Tweedie, p);
    let z = m.bound_z;
    // u = q/d = 3: rows of weight 3, 120 in weight over 40 rows.
    m.w_target_sq.set_on(true, &[180.0]);
    let s = Sums {
        disp: [1.2, 120.0, 0.0, 0.0],
        w: 120.0,
        d: 60.0,
        pos: 10.0,
        rows: 40.0,
        g00: 90.0,
    };
    let (_, bound) = read_with_sums(m, s);
    // Rows of weight 3: the mean is G₀₀/W, the deviance's count W/(ρ u).
    let rho = s.d / s.w;
    let dev = s.disp[0] / s.disp[1] * upper_bound_factor(s.w / (rho * 3.0), z);
    let zeros = zero_bound(p, s.pos / s.rows, s.rows / rho, s.g00 / s.w, z);
    assert!(zeros > dev);
    close(bound, zeros);
}

/// Where the estimate is 0 there is no bound, whatever the count.
#[test]
fn a_gammas_dispersion_estimate_of_zero_is_no_bound() {
    let s = Sums {
        disp: [0.0, 40.0, 0.0, 0.0],
        w: 40.0,
        d: 20.0,
        pos: 0.0,
        rows: 0.0,
        g00: 30.0,
    };
    let m = gated(GlmFamily::Gamma, 1.5);
    assert_eq!(read_with_sums(m, s), (f64::INFINITY, f64::INFINITY));
}

/// The positive-row counts of the zeros' bound are a gated Tweedie's alone,
/// at a power under 2: a state with them for another model is refused.
#[test]
fn a_state_with_positive_row_counts_it_does_not_keep_is_refused() {
    let ok = gated(GlmFamily::Tweedie, 1.5);
    assert_eq!(ok.tweedie_pos.len(), 2);
    assert!(Glm::restore(&ok.state()).is_ok());
    let plain = |family, var_power| {
        Glm::new(GlmCfg {
            var_power,
            ..cfg_of(family, 1, 0)
        })
        .unwrap()
    };
    let without = [
        gated(GlmFamily::Gamma, 1.5),
        gated(GlmFamily::Poisson, 1.5),
        gated(GlmFamily::Tweedie, 2.5),
        plain(GlmFamily::Tweedie, 1.5),
        plain(GlmFamily::Gamma, 1.5),
    ];
    for m in without {
        assert!(m.tweedie_pos.is_empty());
        assert!(Glm::restore(&m.state()).is_ok());
        let mut bad = m.clone();
        bad.tweedie_pos = vec![0.0; 2];
        assert!(
            Glm::restore(&bad.state()).is_err(),
            "{:?} at {}",
            bad.cfg.family,
            bad.cfg.var_power
        );
    }
}

/// The factor caches a gated model keeps are reserved at the factor's size,
/// `k(k+1)/2` numbers a target, so that the learn that fills one allocates
/// nothing.
#[test]
fn a_gated_models_factor_caches_are_reserved_at_the_factors_size() {
    for nf in [1, 2, 5] {
        let c = GlmCfg {
            standardize: Some(true),
            n_targets: 2,
            ..cfg_of(GlmFamily::Poisson, nf, 0)
        };
        let k = nf + 1;
        let mut m = Glm::new(c).unwrap();
        m.ensure_work();
        assert_eq!(m.work.l_cache.len(), 2);
        for l in &m.work.l_cache {
            assert_eq!(l.capacity(), k * (k + 1) / 2, "{nf} features");
        }
    }
}

/// The reading of a Poisson's or binomial's row with `s² = 3`, under `ρ =
/// d/w` of `rho`, from `e` weighted events in `w` of weight, the intercept's
/// information `g00`, at `x = 0` and the fit's `η = 0`.
fn counted_reading(family: GlmFamily, e: f64, w: f64, rho: f64, g00: f64) -> f64 {
    let mut m = gated(family, 1.5);
    m.obs_events = vec![e];
    m.w_target[0] = w;
    m.w_target_d2[0] = rho * w;
    m.gram[0][0] = g00;
    m.reading_with(0, &[0.0], 0.0, 3.0, None)
}

/// A Poisson's plug-in information `G₀₀` is held to what its events count:
/// `e − ρ/2`, the information on a log rate from `e` events (`ψ′(e) ≈ 1/(e
/// − ½)`), and a reading past that is scaled by `G₀₀` over it; with no
/// information left in the events the row is not identified.
#[test]
fn a_poissons_information_is_held_to_its_events() {
    let of = |e, g00| counted_reading(GlmFamily::Poisson, e, 100.0, 0.5, g00);
    close(of(3.25, 12.0), 3.0 * 12.0 / 3.0);
    // At the events' information, and under it, the reading is the fit's.
    assert_eq!(of(3.25, 3.0), 3.0);
    assert_eq!(of(3.25, 2.0), 3.0);
    assert_eq!(of(0.25, 2.0), f64::INFINITY);
    assert_eq!(of(0.1, 2.0), f64::INFINITY);
}

/// A binomial's is held to the information on a log-odds from `e1` events in
/// `w` of weight: `1 / (1/(e1 − ρ/2) + 1/(e0 − ρ/2))`, `e0 = w − e1`, and
/// none where either count is at or under `ρ/2`.
#[test]
fn a_binomials_information_is_held_to_both_of_its_counts() {
    let of = |e, w, rho, g00| counted_reading(GlmFamily::Binomial, e, w, rho, g00);
    let info = 1.0 / (1.0 / (4.0 - 0.25) + 1.0 / (6.0 - 0.25));
    close(of(4.0, 10.0, 0.5, 10.0), 3.0 * 10.0 / info);
    assert_eq!(of(4.0, 10.0, 0.5, 2.0), 3.0);
    for (e, w) in [(0.25, 10.0), (9.75, 10.0), (0.0, 10.0), (10.0, 10.0)] {
        assert_eq!(of(e, w, 0.5, 2.0), f64::INFINITY, "{e} of {w}");
    }
    // One count under ρ/2 and the other just over it: the harmonic form of
    // the two differences is positive there, and is no information.
    assert_eq!(of(0.3, 0.9, 1.0, 2.0), f64::INFINITY);
    assert_eq!(of(0.6, 0.9, 1.0, 2.0), f64::INFINITY);
}

/// A row the fit gives no mean (past the log link's clip) reads the fit's
/// `s²`, whatever the counts or the dispersion, and a row off a feature's one
/// value is not identified.
#[test]
fn a_reading_without_a_mean_is_the_fits_own_and_off_a_flat_feature_none() {
    let mut m = gated(GlmFamily::Poisson, 1.5);
    m.obs_events = vec![0.1];
    m.w_target[0] = 10.0;
    m.w_target_d2[0] = 10.0;
    m.gram[0][0] = 5.0;
    m.beta = vec![vec![40.0, 0.0]];
    assert_eq!(m.reading_with(0, &[0.0], 0.0, 3.0, None), 3.0);
    let dr = Some((2.5, 2.5));
    assert_eq!(m.reading_with(0, &[0.0], 0.0, 3.0, dr), 3.0);
    // With the offset back inside the clip the dispersion scales it.
    close(m.reading_with(0, &[0.0], -39.0, 3.0, dr), 7.5);
    assert_eq!(m.reading_with(0, &[1.0], -39.0, 3.0, dr), f64::INFINITY);
}

/// The gate's limit is `max_se` squared, and a fit gives a prediction at a
/// row where its predictor, the offset in it, is inside the log link's clip.
#[test]
fn the_gates_limit_is_max_se_squared_and_a_mean_reads_the_offset() {
    for (max_se, cut) in [(1.0, 1.0), (2.0, 4.0), (0.5, 0.25)] {
        let mut m = gated(GlmFamily::Poisson, 1.5);
        m.cfg.max_se = max_se;
        assert_eq!(m.gate_cut(), cut);
    }
    let mut m = gated(GlmFamily::Poisson, 1.5);
    m.beta = vec![vec![20.0, 0.0]];
    assert!(m.has_mean(0, &[0.0], 0.0));
    assert!(m.has_mean(0, &[0.0], 9.0));
    assert!(!m.has_mean(0, &[0.0], 10.0));
    assert!(!m.has_mean(0, &[0.0], -50.0));
}

/// While a refit waits, a target whose last step was cut, or which still
/// runs on the bounded start, has no identified prediction, each by itself:
/// the step's cut with no gate on, the start's under the standard error's.
#[test]
fn a_cut_step_or_a_bounded_start_alone_withholds_a_pending_refits_row() {
    let ungated = Glm::new(cfg_of(GlmFamily::Poisson, 1, 6))
        .unwrap()
        .unlevelled();
    assert!(ungated.identified_at_ref(0, &[0.0], 0.0));
    let mut cut = ungated.clone();
    cut.refit[0].cut_step = true;
    assert!(!cut.identified_at_ref(0, &[0.0], 0.0));
    assert!(!cut.identified_at_mut(0, &[0.0], 0.0, None).0);

    let c = GlmCfg {
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 6)
    };
    let mut start = Glm::new(c).unwrap().unlevelled();
    start.w_target[0] = 5.0;
    start.w_target_d2[0] = 5.0;
    start.gram[0] = vec![5.0, 0.0, 5.0];
    start.obs_events = vec![10.0];
    start.ensure_work();
    start.work.x = vec![1.0, 0.0];
    assert!(start.identified_at_ref(0, &[0.0], 0.0));
    start.refit[0].fallback = true;
    assert!(!start.identified_at_ref(0, &[0.0], 0.0));
    assert!(!start.identified_at_mut(0, &[0.0], 0.0, None).0);
}

/// `se_eta` is the root of the gate's reading beside a prediction that is
/// served, and nothing beside one that is not.
#[test]
fn se_eta_is_read_only_beside_a_prediction_that_is_served() {
    let c = GlmCfg {
        standardize: Some(true),
        emit_se_eta: true,
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = Glm::new(c).unwrap().unlevelled();
    m.w_target[0] = 5.0;
    m.w_target_d2[0] = 5.0;
    m.gram[0] = vec![5.0, 0.0, 5.0];
    m.obs_events = vec![10.0];
    let reading = m.reading_at_ref(0, &[0.0], 0.0).expect("the gate reads");
    assert!(reading > 0.0 && reading.is_finite());
    let read = |pred: f64| match m.se_eta_ref(&[0.0], 0.0, &[pred]) {
        Some(crate::Extra::Glm { se_eta }) => se_eta[0],
        other => panic!("{other:?}"),
    };
    assert_eq!(read(1.0), reading.sqrt());
    assert!(read(f64::NAN).is_nan());
    assert!(read(f64::INFINITY).is_nan());
}
