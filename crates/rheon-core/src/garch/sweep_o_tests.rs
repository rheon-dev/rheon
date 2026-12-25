//! The garch family's names, reports and counts (the survivors of a mutation
//! sweep, 2026-12-24).

use super::filter::Filter;
use super::*;

fn cfg(vol: GarchVol, dist: GarchDist, n_targets: usize) -> GarchCfg {
    GarchCfg {
        n_targets,
        vol,
        dist,
        truncation: None,
        variance_targeting: false,
        warm_rows: 500,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: Decay::Halflife(f64::INFINITY),
    }
}

/// Each process's and distribution's names are those the outputs and the
/// refusals give.
#[test]
fn each_process_and_distribution_is_named() {
    for (vol, name, params) in [
        (GarchVol::Garch, "garch", &["omega", "alpha", "beta"][..]),
        (GarchVol::Gjr, "gjr", &["omega", "alpha", "gamma", "beta"]),
        (
            GarchVol::Egarch,
            "egarch",
            &["omega", "alpha", "gamma", "beta"],
        ),
        (GarchVol::Figarch, "figarch", &["omega", "phi", "d", "beta"]),
    ] {
        assert_eq!(vol.name(), name);
        assert_eq!(vol.names(), params, "{name}");
    }
    for (dist, name, shape) in [
        (GarchDist::Normal, "normal", &[][..]),
        (GarchDist::T, "t", &["nu"]),
        (GarchDist::Skewt, "skewt", &["nu", "lambda"]),
    ] {
        assert_eq!(dist.name(), name);
        assert_eq!(dist.names(), shape, "{name}");
    }
}

/// The models' counts are their settings', and the bytes a held state has are
/// reported.
#[test]
fn the_targets_and_the_bytes_are_the_models() {
    let m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 2)).unwrap();
    assert_eq!(m.n_targets(), 2);
    assert_eq!(m.grown_bytes(), Some(m.bytes()));
}

/// EGARCH's guard reads each started series' own parameters and residuals, 0
/// before the start whatever its bins hold.
#[test]
fn the_invertibility_is_read_from_a_started_series_only() {
    let mut m = Garch::new(cfg(GarchVol::Egarch, GarchDist::Normal, 2)).unwrap();
    for s in &mut m.series {
        s.theta = vec![0.1, 0.2, 0.05, 0.9];
        s.zbins[guard::bin(1.5)] = 3.0;
    }
    m.series[0].started = true;
    let want = guard::mean_log_mu(&m.series[0].theta, &m.series[0].zbins);
    assert!(want < 0.0);
    assert_eq!(m.invertibility(), [want, 0.0]);
    // A process without the guard keeps no bins and reads 0.
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 1)).unwrap();
    m.series[0].started = true;
    m.series[0].theta = vec![0.1, 0.1, 0.8];
    assert_eq!(m.invertibility(), [0.0]);
}

/// A variance that is not a positive number (a state from outside this build
/// can hold one) is not reported and has no score: the row is not learned.
#[test]
fn a_zero_variance_is_neither_reported_nor_learned() {
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 1)).unwrap();
    m.series[0].started = true;
    m.series[0].theta = vec![0.0, 0.0, 0.0];
    m.series[0].filter = Filter::new(GarchVol::Garch, 3, 0, 1.0);
    m.series[0].w_sum = 10.0;
    let out = m.step(&[], &[Some(0.3)], 1.0, 1.0);
    assert!(out.pred[0].is_nan(), "{}", out.pred[0]);
    assert_eq!(m.series[0].w_sum, 10.0);
}

/// `split` gives `x = m 2^e` with `m` in `[1, 2)`, for a subnormal `x` too.
#[test]
fn split_gives_the_mantissa_and_exponent_of_any_positive_finite() {
    let min = f64::MIN_POSITIVE;
    for x in [1.0, 3.5, 1e300, min, 2.0 * min, min / 8.0, 5e-324] {
        let (m, e) = decay::split(x);
        assert!((1.0..2.0).contains(&m), "{x:e}: {m}");
        assert_eq!(libm::scalbn(m, e), x, "{x:e}");
    }
}

fn decaying(vol: GarchVol) -> GarchCfg {
    GarchCfg {
        decay: Decay::Halflife(100.0),
        ..cfg(vol, GarchDist::Normal, 1)
    }
}

/// A decayed bin is empty only once it falls below the smallest normal
/// double: one at it exactly keeps its count.
#[test]
fn a_bin_at_the_smallest_normal_keeps_its_count() {
    let c = decaying(GarchVol::Egarch);
    let mut s = series::Series::new(&c);
    s.started = true;
    s.zbins[0] = 2.0 * f64::MIN_POSITIVE;
    s.zbins[1] = f64::MIN_POSITIVE;
    s.decay_by(&c, 0.5);
    assert_eq!(s.zbins[0], f64::MIN_POSITIVE);
    assert_eq!(s.zbins[1], 0.0);
}

/// A started series restarts where the weight it would hold, `d W + w`, is
/// under `n_free` rows of weight `w`, not at it.
#[test]
fn a_series_restarts_only_under_n_free_rows_of_weight() {
    let c = decaying(GarchVol::Garch);
    let mut s = series::Series::new(&c);
    s.started = true;
    s.w_sum = c.n_free() as f64 - 1.0;
    assert!(!s.restarts(&c, 1.0, 1.0), "at n_free rows");
    s.w_sum -= 0.5;
    assert!(s.restarts(&c, 1.0, 1.0));
}

/// A variance of 0, which only a state from outside this build holds, leaves
/// the variance's slopes as they are rather than dividing by it.
#[test]
fn a_zero_variance_leaves_the_slopes_undivided() {
    let f = Filter::new(GarchVol::Garch, 3, 0, 1.0);
    let mut dl = [9.0; 3];
    let s = f.predict(GarchVol::Garch, &[0.0; 3], &[], &mut dl, 0.0);
    assert_eq!(s, 0.0);
    assert!(dl.iter().all(|d| d.is_finite()), "{dl:?}");
    assert_eq!(dl[0], 1.0);
}

/// EGARCH's start may fit parameters whose filter contracts on the
/// standardized residuals `e/√s` it gives the rows, counted by weight, over
/// parameters that admit some streams and refuse others.
#[test]
fn the_egarch_start_reads_the_standardized_residuals() {
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut admitted, mut refused) = (0, 0);
    for _ in 0..400 {
        let theta = [
            next() - 0.5,
            next() * 6.0,
            next() - 0.5,
            0.5 + 0.49 * next(),
        ];
        let scale = 0.2 + 40.0 * next();
        let rows: Vec<[f64; 2]> = (0..30).map(|_| [scale * (next() - 0.5), 1.0]).collect();
        let level = rows.iter().map(|r| r[0] * r[0]).sum::<f64>() / 30.0;
        let mut f = Filter::new(GarchVol::Egarch, 4, 0, 1.0);
        let mut counts = vec![0.0; guard::BINS];
        let mut dl = [0.0; 4];
        for r in &rows {
            let s = f.predict(GarchVol::Egarch, &theta, &[], &mut dl, level);
            counts[guard::bin(r[0] / s.sqrt())] += r[1];
            f.push(GarchVol::Egarch, r[0], s, &dl);
        }
        let want = guard::admits(&theta, &counts);
        let got = fit::egarch_start_admits(&theta, &rows, &[], 0, 1.0);
        assert_eq!(got, want, "{theta:?} at {scale}");
        admitted += usize::from(want);
        refused += usize::from(!want);
    }
    assert!(admitted > 20 && refused > 20, "{admitted} {refused}");
}

/// The default start's rows: `max(64, 8 n_free` rounded up to a power of
/// two`)`, `n_free` the parameters the steps move.
#[test]
fn the_default_start_is_eight_rows_a_free_parameter_at_least_64() {
    use GarchDist::{Normal, Skewt, T};
    use GarchVol::{Egarch, Garch as G};
    for (vol, dist, targeting, inputs, want) in [
        (G, Normal, false, 0, 64),
        // nine free parameters: 72, so 128
        (G, Normal, false, 6, 128),
        (G, Skewt, false, 4, 128),
        (Egarch, Normal, false, 4, 64),
        (Egarch, Normal, false, 5, 128),
        (Egarch, T, false, 4, 128),
        // variance targeting moves two
        (G, T, true, 8, 64),
        (Egarch, Skewt, false, 8, 128),
    ] {
        assert_eq!(
            default_garch_warm_rows(vol, dist, targeting, inputs),
            want,
            "{vol:?} {dist:?} {targeting} {inputs}"
        );
    }
}

/// A FIGARCH try reads at most `2^24` lag terms; the variance equation holds
/// at most four process parameters and eight inputs.
#[test]
fn the_familys_limits_are_their_numbers() {
    assert_eq!(FIGARCH_TRY_WORK, 16_777_216);
    assert_eq!(figarch_try_rows(1000), 16_777);
    assert_eq!(figarch_try_rows(0), 16_777_216);
    assert_eq!(MAX_INPUTS, 8);
    assert_eq!(MAX_K, 12);
}

/// The settings are written with as many fields as they need: 11, and one
/// more each for inputs, the default start and a decay, in that order.
#[test]
fn the_settings_are_written_with_the_fields_they_use() {
    let len = |c: &GarchCfg| {
        let bytes = rmp_serde::to_vec(c).unwrap();
        let v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        v.as_array().unwrap().len()
    };
    let base = cfg(GarchVol::Garch, GarchDist::Normal, 1);
    assert_eq!(len(&base), 11);
    let inputs = GarchCfg {
        n_inputs: 1,
        ..base.clone()
    };
    assert_eq!(len(&inputs), 12);
    let adaptive = GarchCfg {
        adaptive_start: true,
        ..base.clone()
    };
    assert_eq!(len(&adaptive), 13);
    let decay = GarchCfg {
        decay: Decay::Halflife(50.0),
        ..base
    };
    assert_eq!(len(&decay), 14);
}

/// `coefficients` brings `ω` and the inputs' `π`, variances' coefficients,
/// back from the series' units, and leaves the others.
#[test]
fn the_coefficients_are_in_the_returns_units() {
    let mut c = cfg(GarchVol::Garch, GarchDist::Normal, 1);
    c.n_inputs = 1;
    let mut m = Garch::new(c).unwrap();
    let s = &mut m.series[0];
    s.started = true;
    s.unit = 3;
    s.theta = vec![0.5, 0.1, 0.8, 0.2];
    let back = 2.0f64.powi(-6);
    assert_eq!(m.coefficients()[0], [0.5 * back, 0.1, 0.8, 0.2 * back]);
}

/// A series waits at its bound where its start's fit did not identify its
/// process and rows have left its buffer.
#[test]
fn a_wait_is_at_the_bound_once_rows_have_left_the_buffer() {
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 2)).unwrap();
    let withheld = |m: &mut Garch, dropped| {
        m.series[1].theta = vec![0.1, 0.0, 0.9];
        m.series[1].dropped = dropped;
    };
    assert!(!m.no_effect_at_bound(1) && !m.any_no_effect_at_bound());
    withheld(&mut m, 0);
    assert!(!m.no_effect_at_bound(1) && !m.any_no_effect_at_bound());
    withheld(&mut m, 1);
    assert!(m.no_effect_at_bound(1) && m.any_no_effect_at_bound());
    assert!(!m.no_effect_at_bound(0), "the other target");
    assert!(!m.no_effect_at_bound(2), "no such target");
    // A withheld fit that dropped rows, but not of this process's kind.
    m.series[1].theta = vec![f64::NAN; 3];
    m.series[0].dropped = 5;
    assert!(!m.no_effect_at_bound(1) && !m.no_effect_at_bound(0));
    assert!(!m.any_no_effect_at_bound());
}

/// `A x = b` with pivots that must be chosen: the solution is faer's.
#[test]
fn the_solve_picks_its_pivots() {
    let mut s = 1u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for trial in 0..40 {
        let n = 3 + trial % 3;
        let mut a: Vec<f64> = (0..n * n).map(|_| next()).collect();
        for i in 0..n {
            a[i * n + i] *= 1e-13;
        }
        let b: Vec<f64> = (0..n).map(|_| next()).collect();
        let want = crate::oracle::solve(&a, &b);
        let got = linalg::lu_solve(&a, n, &b).expect("a solution");
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() < 1e-7 * w.abs().max(1.0),
                "trial {trial}: {got:?} {want:?}"
            );
        }
    }
}

/// A point short of a constraint by rounding, of its size, is in the set; a
/// constraint through the origin reads its size from its terms.
#[test]
fn a_set_holds_a_point_within_its_size_of_a_constraint() {
    let set = linalg::HalfSpaces {
        a: vec![1.0, -1.0],
        b: vec![0.0],
        n: 2,
    };
    assert!(set.holds(&[1.0, 1.0 + 1e-13], 1e-12));
    assert!(!set.holds(&[1.0, 1.0 + 1e-11], 1e-12));
}

/// Of two grid points equally good, the fit starts from the first.
#[test]
fn a_fit_starts_from_the_first_of_the_best_grid_points() {
    let obj = |x: &[f64], _grad: bool| {
        let t = x[0];
        optim::Eval {
            f: -(t * t - 1.0) * (t * t - 1.0),
            g: vec![-4.0 * t * (t * t - 1.0)],
            h: vec![12.0 * t * t - 4.0],
        }
    };
    let project = |x: &[f64]| x.to_vec();
    let grid = vec![vec![-1.0], vec![1.0]];
    let fit = optim::maximize(&obj, &project, &grid, &[1.0], None).expect("a fit");
    assert_eq!(fit.theta, [-1.0]);
}

/// A t's `ν` is read from a started series; a normal, a series before its
/// start and a target past the last have none.
#[test]
fn nu_is_a_started_t_series_own() {
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::T, 2)).unwrap();
    for s in &mut m.series {
        s.theta = vec![0.1, 0.1, 0.8, 6.0];
    }
    m.series[0].started = true;
    assert_eq!([m.nu(0), m.nu(1), m.nu(2)], [Some(6.0), None, None]);
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 1)).unwrap();
    m.series[0].started = true;
    m.series[0].theta = vec![0.1, 0.1, 0.8];
    assert_eq!(m.nu(0), None);
}

/// Under a start of a span, a buffer grows after a try only while the whole
/// state, the other targets' buffers included, holds a row more under the cap.
#[test]
fn a_buffer_grows_only_while_the_whole_state_holds_a_row_more() {
    let mut c = cfg(GarchVol::Garch, GarchDist::Normal, 2);
    c.warm_span = Some(1000.0);
    let empty = Garch::series_bytes(&c, 0);
    // 20 rows between them, and a share of 10 each
    c.max_state_bytes = Some(16 + 2 * empty + 16 * 20);
    let mut m = Garch::new(c).unwrap();
    for (s, rows) in m.series.iter_mut().zip([4, 16]) {
        s.buffer = vec![[0.5, 1.0]; rows];
        s.w_sum = rows as f64;
    }
    m.series[0].tried = 100;
    assert_eq!(m.bytes(), m.cfg().cap());
    m.step(&[], &[Some(0.5), None], 1.0, 1.0);
    assert_eq!((m.series[0].buffer.len(), m.series[0].dropped), (4, 1));
    assert_eq!(m.bytes(), m.cfg().cap());
}

/// A report withheld for want of weight withholds the standardized residual
/// too.
#[test]
fn a_withheld_variance_withholds_the_standardized_residual() {
    let mut c = cfg(GarchVol::Garch, GarchDist::Normal, 1);
    c.min_weight = 10.0;
    let mut m = Garch::new(c).unwrap();
    m.series[0].started = true;
    m.series[0].theta = vec![0.1, 0.1, 0.8];
    m.series[0].w_sum = 1.0;
    let mut out = [0.0; 2];
    m.report::<false>(0, 2.0, Some(1.0), &mut out);
    assert!(out[0].is_nan() && out[1].is_nan(), "{out:?}");
}

/// The horizons' forecasts are variances, taken back to the returns' units as
/// the variance is.
#[test]
fn the_forecasts_are_in_the_returns_units() {
    let report = |unit: i32| {
        let mut c = cfg(GarchVol::Garch, GarchDist::Normal, 1);
        c.horizons = vec![1, 3];
        let mut m = Garch::new(c).unwrap();
        m.series[0].started = true;
        m.series[0].theta = vec![0.1, 0.1, 0.8];
        m.series[0].w_sum = 1.0;
        m.series[0].unit = unit;
        let mut out = vec![0.0; m.cfg().slots()];
        m.report::<false>(0, 2.0, None, &mut out);
        out
    };
    let (plain, scaled) = (report(0), report(2));
    for i in [0, 2, 3, 4, 5] {
        assert!(plain[i] > 0.0);
        assert_eq!(scaled[i], plain[i] / 16.0, "slot {i}");
    }
}

/// The cap set on a model is the cap it holds its state to, and the bytes it
/// reports against it are those of a start of a span.
#[test]
fn the_held_state_is_reported_under_a_start_of_a_span() {
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 2)).unwrap();
    assert_eq!((m.held_state(), m.state_row_bytes()), (None, None));
    m.set_state_cap(Some(999_999));
    assert_eq!(m.cfg().max_state_bytes, Some(999_999));
    let mut c = cfg(GarchVol::Garch, GarchDist::Normal, 2);
    c.warm_span = Some(1000.0);
    let mut m = Garch::new(c).unwrap();
    m.set_state_cap(Some(999_999));
    for s in &mut m.series {
        s.buffer = vec![[0.5, 1.0]; 3];
    }
    assert_eq!(m.held_state(), Some((m.bytes(), 999_999)));
    // a row of 16 bytes to each buffer still starting
    assert_eq!(m.state_row_bytes(), Some(32));
    m.series[0].started = true;
    m.series[0].buffer.clear();
    assert_eq!(m.state_row_bytes(), Some(16));
}

/// The inputs are the model's features.
#[test]
fn the_features_are_the_inputs() {
    let mut c = cfg(GarchVol::Garch, GarchDist::Normal, 1);
    assert_eq!(Garch::new(c.clone()).unwrap().n_features(), 0);
    c.n_inputs = 2;
    assert_eq!(Garch::new(c).unwrap().n_features(), 2);
}

/// A load refuses a weight below 0 or not finite, and takes a state exactly at
/// its cap.
#[test]
fn a_load_holds_the_weight_and_the_cap() {
    let mut c = cfg(GarchVol::Garch, GarchDist::Normal, 1);
    c.warm_rows = 10;
    c.max_state_bytes = Some(Garch::state_bytes(&c, 10));
    let mut m = Garch::new(c).unwrap();
    m.series[0].buffer = vec![[0.5, 1.0]; 10];
    m.series[0].w_sum = 10.0;
    m.series[0].tried = 10;
    m.w_sum = 10.0;
    assert_eq!(m.bytes(), m.cfg().cap());
    assert_eq!(Garch::restore(&m.state()).unwrap().bytes(), m.cfg().cap());
    for w in [-1.0, f64::INFINITY] {
        m.w_sum = w;
        assert!(Garch::restore(&m.state()).is_err(), "{w}");
    }
}
