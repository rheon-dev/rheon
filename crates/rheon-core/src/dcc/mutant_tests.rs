//! Behaviour of `dcc`'s configuration, restore checks, state caps, clock
//! stamps, online step and start against their definitions, and its small
//! algebra.

use super::*;
use crate::{GarchVol, OnlineModel, Reason, oracle};

/// One damage to a saved state: its name, and the edit that makes it.
type Damage<T> = (&'static str, fn(&mut T));

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    // `libm`, so the streams are the same on every platform.
    (-2.0 * libm::log(u)).sqrt() * libm::cos(std::f64::consts::TAU * v)
}

/// `n` rows of `k` residuals, every pair correlated at about `rho`, with
/// negative parts.
fn rows(k: usize, n: usize, rho: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let f = normal(&mut s);
            (0..k)
                .map(|_| rho.sqrt() * f + (1.0 - rho).sqrt() * normal(&mut s))
                .collect()
        })
        .collect()
}

/// A DCC(1,1) stream at `(a, b) = (0.08, 0.9)` about a correlation of `rho`,
/// with its own dynamics for the start to identify.
fn dcc_rows(k: usize, n: usize, rho: f64, seed: u64) -> Vec<Vec<f64>> {
    let (a, b) = (0.08, 0.9);
    let mut s = seed;
    let kk = k * k;
    let mut qbar = vec![rho; kk];
    for i in 0..k {
        qbar[i * k + i] = 1.0;
    }
    let mut q = qbar.clone();
    let mut l = vec![0.0; kk];
    (0..n)
        .map(|_| {
            let r: Vec<f64> = (0..kk)
                .map(|ij| q[ij] / (q[(ij / k) * (k + 1)] * q[(ij % k) * (k + 1)]).sqrt())
                .collect();
            assert!(mat::cholesky(&r, k, &mut l));
            let x: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
            let z: Vec<f64> = (0..k)
                .map(|i| (0..=i).map(|j| l[i * k + j] * x[j]).sum())
                .collect();
            for i in 0..k {
                for j in 0..k {
                    let ij = i * k + j;
                    q[ij] = (1.0 - a - b) * qbar[ij] + a * z[i] * z[j] + b * q[ij];
                }
            }
            z
        })
        .collect()
}

fn cfg(k: usize, asymmetric: bool, params: Option<Vec<f64>>) -> DccCfg {
    DccCfg {
        n_targets: k,
        asymmetric,
        margins: None,
        params,
        decay: Decay::Halflife(f64::INFINITY),
        warm_rows: DCC_WARM_ROWS,
        warm_span: None,
        min_weight: 0.0,
        max_state_bytes: None,
        adaptive_start: false,
    }
}

fn margins_cfg(k: usize) -> GarchCfg {
    GarchCfg {
        n_targets: k,
        vol: GarchVol::Garch,
        dist: GarchDist::Normal,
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

/// Returns of `k` GARCH(1,1) series.
fn returns(k: usize, n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut v = vec![1.0; k];
    let mut e = vec![0.0_f64; k];
    rows(k, n, 0.4, seed)
        .iter()
        .map(|z| {
            for i in 0..k {
                v[i] = 0.05 + 0.1 * e[i] * e[i] + 0.85 * v[i];
                e[i] = v[i].sqrt() * z[i];
            }
            e.clone()
        })
        .collect()
}

fn ys(z: &[f64]) -> Vec<Option<f64>> {
    z.iter().map(|v| Some(*v)).collect()
}

fn feed(m: &mut Dcc, rows: &[Vec<f64>]) {
    for z in rows {
        m.step(&[], &ys(z), 1.0, 1.0);
    }
}

fn value<T: Serialize>(t: &T) -> rmpv::Value {
    rmpv::decode::read_value(&mut rmp_serde::to_vec_named(t).unwrap().as_slice()).unwrap()
}

fn from_value<T: serde::de::DeserializeOwned>(v: &rmpv::Value) -> T {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, v).unwrap();
    rmp_serde::from_slice(&bytes).unwrap()
}

fn field<'a>(v: &'a mut rmpv::Value, name: &str) -> &'a mut rmpv::Value {
    let rmpv::Value::Map(map) = v else {
        panic!("not a map")
    };
    &mut map
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some(name))
        .unwrap_or_else(|| panic!("no {name}"))
        .1
}

#[test]
fn a_configuration_names_and_sizes_its_parts() {
    assert_eq!(cfg(3, false, None).names(), ["alpha", "beta"]);
    assert_eq!(cfg(3, true, None).names(), ["alpha", "beta", "gamma"]);
    let mut c = cfg(3, false, None);
    assert_eq!(c.own_bytes(), 32);
    assert_eq!(c.n_outputs(), 4);
    c.margins = Some(margins_cfg(3));
    assert_eq!(c.own_bytes(), 32 + 17 * 3);
    assert_eq!(c.n_outputs(), 7);
}

/// The default start's mark is written only where it is set.
#[test]
fn a_fixed_start_writes_no_adaptive_mark() {
    let has = |c: &DccCfg| {
        value(c)
            .as_map()
            .unwrap()
            .iter()
            .any(|(k, _)| k.as_str() == Some("adaptive_start"))
    };
    let mut c = cfg(2, false, None);
    assert!(!has(&c));
    c.adaptive_start = true;
    assert!(has(&c));
    let back: DccCfg = from_value(&value(&c));
    assert_eq!(back, c);
}

/// The margins take this model's series and no horizon or `min_weight` of
/// their own, and what the cap leaves beside the stage.
#[test]
fn the_margins_take_the_models_series_and_cap() {
    let mut c = cfg(3, false, None);
    c.margins = Some(GarchCfg {
        n_targets: 1,
        horizons: vec![5],
        min_weight: 3.0,
        max_state_bytes: Some(10),
        ..margins_cfg(3)
    });
    c.max_state_bytes = Some(200_000);
    let m = Dcc::new(c.clone()).unwrap();
    let got = m.margins().unwrap().cfg();
    assert_eq!(got.n_targets, 3);
    assert!(got.horizons.is_empty());
    assert_eq!(got.min_weight, 0.0);
    assert_eq!(
        got.max_state_bytes,
        Some(200_000 - c.stage_bytes() - c.own_bytes())
    );
}

#[test]
fn a_start_span_is_finite_and_above_0() {
    let mut c = cfg(2, false, None);
    for (span, ok) in [
        (1e-9, true),
        (5.0, true),
        (0.0, false),
        (-1.0, false),
        (f64::INFINITY, false),
        (f64::NAN, false),
    ] {
        c.warm_span = Some(span);
        assert_eq!(c.validate().is_ok(), ok, "{span}");
    }
}

/// A restored stage is refused where any one of its sizes is off.
#[test]
fn a_stage_of_another_shape_is_refused() {
    let c = cfg(3, true, None);
    let good = Stage::new(&c);
    assert!(good.has_shape(&c));
    let damage: Vec<Damage<Stage>> = vec![
        ("theta", |s| s.theta.push(0.0)),
        ("targets", |s| {
            s.qbar.pop();
        }),
        ("Q", |s| {
            s.q.pop();
        }),
        ("N", |s| {
            s.nbar.pop();
        }),
        ("sensitivities", |s| {
            s.dq.pop();
        }),
        ("information", |s| {
            s.h.pop();
        }),
        ("part of a row", |s| s.buffer = vec![0.0; 6]),
        ("head past the rows", |s| {
            s.buffer = vec![0.0; 5];
            s.head = 1;
        }),
        ("head at two rows", |s| {
            s.buffer = vec![0.0; 10];
            s.head = 2;
        }),
        ("started with rows", |s| {
            s.started = true;
            s.buffer = vec![0.0; 5];
        }),
        ("started after a try", |s| {
            s.started = true;
            s.tried = 3;
        }),
    ];
    for (what, f) in damage {
        let mut s = good.clone();
        f(&mut s);
        assert!(!s.has_shape(&c), "{what}");
    }
    let mut s = good.clone();
    s.buffer = vec![0.0; 5];
    assert!(s.has_shape(&c), "one buffered row");
    s.buffer = vec![0.0; 10];
    s.head = 1;
    assert!(s.has_shape(&c), "a head inside two rows");
    s.head = 0;
    s.started = true;
    s.buffer = Vec::new();
    assert!(s.has_shape(&c), "started, empty");
    let k2 = cfg(2, false, None);
    let mut two = Stage::new(&k2);
    two.buffer = vec![0.0; 4];
    assert!(two.has_shape(&k2));
}

/// A stage saved without its statistic reads it as not a number.
#[test]
fn a_saved_stage_without_its_statistic_reads_none() {
    let c = cfg(2, false, None);
    let mut v = value(&Stage::new(&c));
    let rmpv::Value::Map(map) = &mut v else {
        unreachable!()
    };
    map.retain(|(k, _)| k.as_str() != Some("lr"));
    let back: Stage = from_value(&v);
    assert!(back.lr.is_nan());
}

/// Before the start no fit is sound, and no wait is for one that did not
/// converge; a margin that tried and did not converge is that wait.
#[test]
fn a_margin_short_of_its_optimum_is_the_stages_wait() {
    let mut c = cfg(2, false, None);
    c.margins = Some(margins_cfg(2));
    let mut m = Dcc::new(c).unwrap();
    assert!(!m.start_sound() && !m.not_converged() && !m.no_effect());
    assert_eq!(m.own_reason(), Reason::WarmRows);
    let mut g = value(m.margins.as_ref().unwrap());
    let rmpv::Value::Array(series) = field(&mut g, "series") else {
        panic!("series")
    };
    *field(&mut series[0], "refits") = 1.into();
    m.margins = Some(from_value(&g));
    assert!(m.not_converged() && !m.no_effect() && !m.starting());
    assert_eq!(m.own_reason(), Reason::NotConverged);
    m.stage.started = true;
    assert!(!m.not_converged());
    m.stage.started = false;
    m.stage.withheld = true;
    assert!(!m.not_converged(), "a withheld fit is not that wait");
    assert_eq!(m.own_reason(), Reason::NotIdentified);
}

/// A `Q` that gives no correlation restarts from the targets, and is counted.
#[test]
fn a_q_with_no_correlation_restarts_from_the_target() {
    let k = 2;
    let mut m = Dcc::new(cfg(k, false, Some(vec![0.05, 0.9]))).unwrap();
    let data = rows(k, 100, 0.4, 3);
    feed(&mut m, &data);
    assert!(m.started());
    assert_eq!(m.repairs(), 0);
    assert_eq!(m.q(), &m.stage.q[..]);
    assert_eq!(m.q().len(), 4);
    m.stage.q = vec![0.0; 4];
    let z = &data[0];
    let (qbar0, w0) = (m.stage.qbar.clone(), m.stage.w);
    m.step(&[], &ys(z), 1.0, 1.0);
    assert_eq!(m.repairs(), 1);
    // `Q̄` took the row first, then `Q` stepped from it, not from 0.
    let r = 1.0 / (w0 + 1.0);
    for i in 0..2 {
        for j in 0..2 {
            let qb = qbar0[i * 2 + j] + r * (z[i] * z[j] - qbar0[i * 2 + j]);
            let want = 0.05 * qb + 0.05 * z[i] * z[j] + 0.9 * qb;
            assert!((m.q()[i * 2 + j] - want).abs() < 1e-14, "{i}{j}");
        }
    }
}

/// `min_weight` withholds the report and nothing else: the recursion and the
/// estimate go on as they would without it.
#[test]
fn a_withheld_report_learns_as_a_reported_one() {
    let data = dcc_rows(2, 2000, 0.4, 5);
    let run = |min_weight: f64| {
        let mut c = cfg(2, false, None);
        c.min_weight = min_weight;
        let mut m = Dcc::new(c).unwrap();
        feed(&mut m, &data);
        (m.coefficients(), m.q().to_vec(), m.stage.h.clone())
    };
    let (a, b) = (run(0.0), run(1e18));
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
    assert_eq!(a.2, b.2);
}

/// Each learned row moves the information toward the row's own by `w/W`.
#[test]
fn the_information_is_the_weighted_mean_of_the_rows() {
    let data = dcc_rows(2, 2000, 0.5, 8);
    let mut m = Dcc::new(cfg(2, false, None)).unwrap();
    feed(&mut m, &data[..1500]);
    assert!(m.started(), "{}", m.start_lr());
    let mut checked = 0;
    for (t, z) in data[1500..1520].iter().enumerate() {
        let s = m.stage.clone();
        let w = 0.5 + (t % 3) as f64;
        let mut work = rows::Work::default();
        rows::read(&s.q, 2, &mut work).unwrap();
        rows::quad(z, 2, &mut work);
        rows::score_info(&s.q, &s.dq, 2, 2, &mut work);
        m.step(&[], &ys(z), 1.0, w);
        let r = w / (s.w + w);
        for i in 0..4 {
            let want = s.h[i] + r * (work.info[i] - s.h[i]);
            assert!(
                (m.stage.h[i] - want).abs() < 1e-12 * want.abs().max(1.0),
                "row {t}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 80);
}

/// Given parameters the targets leave outside the set are read at the
/// nearest point of it.
#[test]
fn given_parameters_outside_the_set_are_projected_each_row() {
    let given = vec![0.05, 0.9, 0.2];
    let data = rows(3, 200, 0.5, 12);
    let mut m = Dcc::new(cfg(3, true, Some(given.clone()))).unwrap();
    feed(&mut m, &data[..100]);
    for z in &data[100..] {
        m.step(&[], &ys(z), 1.0, 1.0);
        let d = m.delta();
        assert!(d > 0.25, "{d}");
        let want = region::project(
            &given,
            &region::identity(3),
            &[1.0, 1.0, d],
            PERSISTENCE_CAP,
        );
        for (got, want) in m.coefficients().iter().zip(&want) {
            assert!((got - want).abs() < 1e-12, "{got} {want}");
        }
    }
}

/// Under its cap the start keeps the latest rows the cap holds, oldest
/// first after a try, a ring between tries.
#[test]
fn a_bounded_start_keeps_the_latest_rows() {
    let k = 3;
    // Series 0 and 1 the same: the target never has full rank.
    let data: Vec<Vec<f64>> = rows(k, 100, 0.3, 4)
        .into_iter()
        .map(|z| vec![z[0], z[0], z[2]])
        .collect();
    let mut c = cfg(k, false, None);
    c.warm_rows = 8;
    let held = c.stage_bytes() + c.own_bytes() + 20 * c.row_bytes();
    c.max_state_bytes = Some(held);
    let mut m = Dcc::new(c).unwrap();
    let mut ringed = 0;
    for (t, z) in data.iter().enumerate() {
        let w = 1.0 + t as f64;
        m.step(&[], &ys(z), 1.0, w);
        let s = &m.stage;
        let stride = k + 2;
        let n = s.buffer.len() / stride;
        assert_eq!(n, (t + 1).min(20), "row {t}");
        assert!(s.head < n, "row {t}");
        for i in 0..n {
            let at = ((s.head + i) % n) * stride;
            let from = t + 1 - n + i;
            assert_eq!(&s.buffer[at..at + k], &data[from][..], "row {t}");
            assert_eq!(s.buffer[at + k], 1.0 + from as f64, "row {t}");
            assert_eq!(s.buffer[at + k + 1], 1.0, "row {t}");
        }
        ringed += usize::from(s.head != 0);
    }
    assert!(ringed > 10, "{ringed}");
    assert_eq!(m.dropped(), 80);
    assert!(!m.started());
}

/// The start's targets, weight and information are those of its rows at
/// their weights decayed to the last.
#[test]
fn a_started_stage_holds_its_rows_weighted_means() {
    for asym in [false, true] {
        let k = 2;
        let n = 1500;
        let data = dcc_rows(k, n, 0.5, 21);
        let mut c = cfg(k, asym, None);
        c.warm_rows = n;
        c.decay = Decay::Halflife(1e5);
        let weight = |t: usize| 0.5 + (t % 4) as f64 * 0.5;
        let mut m = Dcc::new(c).unwrap();
        for (t, z) in data.iter().enumerate() {
            m.step(&[], &ys(z), 1.0, weight(t));
        }
        assert!(m.started(), "asym {asym}: {}", m.start_lr());
        let f = 0.5f64.powf(1.0 / 1e5);
        let wts: Vec<f64> = (0..n)
            .map(|t| weight(t) * f.powi((n - 1 - t) as i32))
            .collect();
        let total: f64 = wts.iter().sum();
        let neg = |v: f64| v.min(0.0);
        let (mut qbar, mut nbar) = (vec![0.0; 4], vec![0.0; 4]);
        for (w, z) in wts.iter().zip(&data) {
            for i in 0..2 {
                for j in 0..2 {
                    qbar[i * 2 + j] += w * z[i] * z[j] / total;
                    nbar[i * 2 + j] += w * neg(z[i]) * neg(z[j]) / total;
                }
            }
        }
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9 * b.abs().max(1.0);
        assert!(close(m.stage.w, total), "{} {total}", m.stage.w);
        for i in 0..4 {
            assert!(close(m.stage.qbar[i], qbar[i]));
            if asym {
                assert!(close(m.stage.nbar[i], nbar[i]));
            }
        }
        // The information at the fit is the rows', weighted, over the weight.
        let stride = k + 2;
        let buf: Vec<f64> = data
            .iter()
            .enumerate()
            .flat_map(|(t, z)| [z[0], z[1], weight(t), f])
            .collect();
        let (qb, nb) = (m.stage.qbar.clone(), m.stage.nbar.clone());
        let r = fit::Rows {
            z: &buf,
            stride,
            w: &wts,
            k,
            qbar: &qb,
            nbar: &nb,
        };
        let mut work = rows::Work::default();
        let (_, _, h) = fit::objective(&r, &m.stage.theta, true, &mut work).unwrap();
        for (got, want) in m.stage.h.iter().zip(&h) {
            assert!(close(*got, want / total), "{got} {}", want / total);
        }
    }
}

/// The start fits only where Kish's count of its rows is above the number of
/// series.
#[test]
fn a_start_fits_only_past_as_many_rows_as_series() {
    let fitted = |warm: usize, w: f64| {
        let mut c = cfg(2, false, None);
        c.warm_rows = warm;
        let mut m = Dcc::new(c).unwrap();
        for z in rows(2, warm, 0.3, 17) {
            m.step(&[], &ys(&z), 1.0, w);
        }
        assert_eq!(m.refits(), 1);
        m.start_lr().is_finite()
    };
    assert!(!fitted(2, 1.0), "as many rows as series");
    assert!(fitted(5, 1.0));
    assert!(
        fitted(5, 0.1),
        "Kish's count does not move with the weights' scale"
    );
    assert!(fitted(5, 10.0));
}

/// A report shorter than two values a series reads the missing ones as not
/// a number; the margins' own two a series are each read in their place.
#[test]
fn a_margins_report_is_read_two_a_series() {
    let mut c = cfg(3, false, None);
    c.margins = Some(margins_cfg(3));
    let m = Dcc::new(c).unwrap();
    let step = |pred: Vec<f64>| Step {
        pred,
        ..Default::default()
    };
    let (mut vars, mut zs) = (Vec::new(), Vec::new());
    let full = step(vec![1.0, 0.1, 2.0, 0.2, 3.0, f64::INFINITY]);
    m.residuals(&full, None, false, &mut vars, &mut zs);
    assert_eq!(vars, [1.0, 2.0, 3.0]);
    assert_eq!(&zs[..2], &[0.1, 0.2]);
    assert!(zs[2].is_nan());
    let short = step(vec![1.0, 0.5, 2.0]);
    m.residuals(&short, None, false, &mut vars, &mut zs);
    assert_eq!(vars.len(), 3);
    assert_eq!(vars[..2], [1.0, 2.0]);
    assert!(vars[2].is_nan());
    assert_eq!(zs[0], 0.5);
    assert!(zs[1].is_nan() && zs[2].is_nan());
}

/// A series reads by its constant variance only where its margin waits at
/// its bound, and only where that variance is a number above 0.
#[test]
fn a_null_residual_needs_a_margin_at_its_bound_and_a_spread() {
    let mut c = cfg(2, false, None);
    c.margins = Some(margins_cfg(2));
    let mut m = Dcc::new(c).unwrap();
    let y = [Some(3.0), Some(3.0)];
    m.null_e2 = vec![4.0, 4.0];
    let g = m.margins.clone().unwrap();
    assert!(m.null_z(&g, 0, Some(&y)).is_nan(), "no margin at its bound");
    let mut v = value(&g);
    let rmpv::Value::Array(series) = field(&mut v, "series") else {
        panic!("series")
    };
    *field(&mut series[0], "theta") = rmpv::Value::Array(vec![0.1.into(); 3]);
    *field(&mut series[0], "dropped") = 5.into();
    let g: Garch = from_value(&v);
    assert!(g.no_effect_at_bound(0) && !g.no_effect_at_bound(1));
    assert_eq!(m.null_z(&g, 0, Some(&y)), 1.5);
    assert!(m.null_z(&g, 1, Some(&y)).is_nan());
    assert!(m.null_z(&g, 0, Some(&[None, Some(1.0)])).is_nan());
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        m.null_e2[0] = bad;
        assert!(m.null_z(&g, 0, Some(&y)).is_nan(), "{bad}");
    }
}

#[test]
fn a_model_reports_its_counts() {
    let mut c = cfg(3, false, None);
    let m = Dcc::new(c.clone()).unwrap();
    assert_eq!(
        (m.n_targets(), m.n_features(), OnlineModel::n_outputs(&m)),
        (3, 0, 4)
    );
    c.margins = Some(margins_cfg(3));
    let m = Dcc::new(c).unwrap();
    assert_eq!(OnlineModel::n_outputs(&m), 7);
}

/// A saved state with a null or margins that are not those of its
/// configuration is refused.
#[test]
fn a_damaged_margin_state_is_refused() {
    let mut c = cfg(2, false, None);
    c.margins = Some(margins_cfg(2));
    let good = Dcc::new(c).unwrap();
    assert!(Dcc::restore(&good.state()).is_ok());
    let damage: Vec<Damage<Dcc>> = vec![
        ("null mean count", |m| m.null_e2.push(0.0)),
        ("null weight count", |m| {
            m.null_w.pop();
        }),
        ("marks count", |m| m.nulled.push(false)),
        ("negative null mean", |m| m.null_e2[0] = -1.0),
        ("negative null weight", |m| m.null_w[1] = -1.0),
        ("no margins", |m| m.margins = None),
        ("a stage of another shape", |m| {
            m.stage.qbar.pop();
        }),
    ];
    for (what, f) in damage {
        let mut m = good.clone();
        f(&mut m);
        assert!(Dcc::restore(&m.state()).is_err(), "{what}");
    }
}

/// A span's state is held, its bytes and cap and a row's cost; a start of
/// rows holds none of these.
#[test]
fn a_span_start_reports_what_it_holds() {
    let mut c = cfg(2, false, None);
    let rows_start = Dcc::new(c.clone()).unwrap();
    assert_eq!(rows_start.held_state(), None);
    assert_eq!(rows_start.state_row_bytes(), None);
    c.warm_span = Some(10.0);
    let mut m = Dcc::new(c.clone()).unwrap();
    assert_eq!(
        m.held_state(),
        Some((m.bytes(), crate::clock_span::DEFAULT_STATE_BYTES))
    );
    assert_eq!(m.state_row_bytes(), Some(c.row_bytes()));
    m.set_state_cap(Some(50_000));
    assert_eq!(m.held_state(), Some((m.bytes(), 50_000)));
    c.margins = Some(GarchCfg {
        warm_span: Some(10.0),
        ..margins_cfg(2)
    });
    let m = Dcc::new(c.clone()).unwrap();
    let margins = m.margins().unwrap().state_row_bytes().unwrap();
    assert!(margins > 0);
    assert_eq!(m.state_row_bytes(), Some(c.row_bytes() + margins));
}

/// A new cap reaches the margins as what the stage leaves of it.
#[test]
fn a_new_cap_reaches_the_margins() {
    let mut c = cfg(2, false, None);
    c.margins = Some(margins_cfg(2));
    let mut m = Dcc::new(c.clone()).unwrap();
    m.set_state_cap(Some(100_000));
    assert_eq!(m.cfg().max_state_bytes, Some(100_000));
    assert_eq!(
        m.margins().unwrap().cfg().max_state_bytes,
        Some(100_000 - c.stage_bytes() - c.own_bytes())
    );
}

/// A clock span's start reads the stamps it is handed.
#[test]
fn a_span_start_closes_on_the_stamps() {
    let mut c = cfg(2, false, Some(vec![0.05, 0.9]));
    c.warm_span = Some(10.0);
    let mut m = Dcc::new(c).unwrap();
    for (t, z) in rows(2, 3, 0.4, 9).iter().enumerate() {
        assert!(!m.started(), "{t}");
        m.stamp_next(Stamp::Ns(t as i128 * 5_000_000_000));
        m.step(&[], &ys(z), 1.0, 1.0);
    }
    assert!(m.started(), "10 s have passed at the third row");
}

/// A start of rows raises no warning, however near its cap it runs.
#[test]
fn a_rows_start_raises_no_cap_warning() {
    let mut c = cfg(2, false, None);
    c.max_state_bytes = Some(c.peak_bytes());
    let mut m = Dcc::new(c).unwrap();
    feed(&mut m, &rows(2, 63, 0.4, 2));
    assert!(m.bytes() * 2 > m.cfg().cap());
    assert_eq!(m.take_state_warning(), None);
    assert_eq!(m.state_over_cap(), None);
}

/// A span's stage is refused at the row that would pass its cap, and only a
/// row it would learn counts toward it.
#[test]
fn a_span_start_is_refused_only_by_a_row_it_would_learn() {
    let mut c = cfg(2, false, None);
    c.warm_span = Some(1e12);
    let data = rows(2, 40, 0.4, 7);
    let mut m = Dcc::new(c).unwrap();
    feed(&mut m, &data[..10]);
    m.set_state_cap(Some(m.bytes()));
    m.step(&[], &[Some(0.5), None], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), None, "a row with a series missing");
    m.step(&[], &ys(&data[10]), 1.0, 1.0);
    assert!(m.state_over_cap().is_some());
}

/// With margins the stage counts a row once every margin gives its residual.
#[test]
fn a_span_start_with_margins_is_refused_once_they_give_residuals() {
    let mut c = cfg(2, false, None);
    c.margins = Some(margins_cfg(2));
    c.warm_span = Some(1e12);
    let data = returns(2, 1500, 31);
    let mut m = Dcc::new(c).unwrap();
    feed(&mut m, &data[..1200]);
    assert_eq!(m.margins().unwrap().started(), [true, true]);
    assert!(!m.started());
    m.set_state_cap(Some(m.bytes()));
    let held = m.bytes();
    m.step(&[], &ys(&data[1200]), 1.0, 1.0);
    assert!(m.state_over_cap().is_some(), "both margins give residuals");
    assert_eq!(m.bytes(), held);
}

/// A span's margins are refused at the first row past the cap, not at the
/// row that fills it.
#[test]
fn a_span_margin_takes_the_row_that_fills_its_cap() {
    let mut c = cfg(2, false, None);
    c.margins = Some(GarchCfg {
        warm_span: Some(1e12),
        ..margins_cfg(2)
    });
    let data = returns(2, 41, 6);
    let mut probe = Dcc::new(c.clone()).unwrap();
    feed(&mut probe, &data[..40]);
    let margins = probe.margins().unwrap().bytes();
    let mut m = Dcc::new(c.clone()).unwrap();
    m.set_state_cap(Some(margins + c.stage_bytes() + c.own_bytes()));
    feed(&mut m, &data[..40]);
    assert_eq!(m.state_over_cap(), None);
    m.step(&[], &ys(&data[40]), 1.0, 1.0);
    assert!(m.state_over_cap().is_some());
}

/// The factor is lower triangular whatever `l` held, and `A` is taken where
/// `tr A · tr A⁻¹ · k ε` is below 1.
#[test]
fn definite_is_the_conditioning_cut() {
    let mut l = vec![7.0; 9];
    let a = [4.0, 2.0, 0.0, 2.0, 5.0, 1.0, 0.0, 1.0, 3.0];
    assert!(mat::cholesky(&a, 3, &mut l));
    assert_eq!((l[1], l[2], l[5]), (0.0, 0.0, 0.0));
    // A = L Lᵀ with L = [[1,0,0],[p,1,0],[q,r,d]], whose L⁻¹ has last row
    // ((pr − q)/d, −r/d, 1/d).
    let k_eps = 3.0 * f64::EPSILON;
    for (p, q, r) in [(1.0f64, 3.0f64, 2.0f64), (1.0, -3.0, 2.0), (2.0, 1.0, 1.0)] {
        for m in 19..=25 {
            let d = 2f64.powi(-m);
            let lo = [1.0, 0.0, 0.0, p, 1.0, 0.0, q, r, d];
            let a: Vec<f64> = (0..9)
                .map(|ij| {
                    (0..3)
                        .map(|k| lo[ij / 3 * 3 + k] * lo[ij % 3 * 3 + k])
                        .sum()
                })
                .collect();
            let tail = (p * r - q).powi(2) + r * r + 1.0;
            let inv = 1.0 + p * p + 1.0 + tail / (d * d);
            let trace = 1.0 + (p * p + 1.0) + (q * q + r * r + d * d);
            let kappa = trace * inv * k_eps;
            if !(0.5..2.0).contains(&kappa) {
                let mut l = vec![0.0; 9];
                assert_eq!(mat::definite(&a, 3, &mut l), kappa < 1.0, "{p} {q} {r} {m}");
            }
        }
    }
    // Exactly at the cut: `κ k ε = 1` is not taken.
    let mut l = vec![0.0; 4];
    assert!(!mat::definite(
        &[4.0, 0.0, 0.0, 9007199254740984.0],
        2,
        &mut l
    ));
    assert!(mat::definite(
        &[4.0, 0.0, 0.0, 4503599627370000.0],
        2,
        &mut l
    ));
}

/// The largest eigenvalue of matrices whose off-diagonal entries lie off the
/// first row, or off the diagonal's scale, against faer's.
#[test]
fn the_largest_eigenvalue_reads_every_coupling() {
    let close = |a: &[f64], k: usize| {
        let want = *oracle::sym_eigen(a).0.last().unwrap();
        let got = mat::max_eigenvalue(&mut a.to_vec(), k);
        assert!(
            (got - want).abs() <= 1e-12 * want.abs(),
            "{a:?}: {got} {want}"
        );
    };
    close(&[1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0], 3);
    close(&[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], 3);
    close(&[1e-20, 1e-20, 1e-20, 1e-20], 2);
    close(&[1.0, 1.0, 1.0, 1.0 + 1e-7], 2);
    let nan = mat::max_eigenvalue(&mut [f64::INFINITY, 0.0, 0.0, 1.0], 2);
    assert!(nan.is_nan(), "{nan}");
}

/// The pivoted solve past four unknowns, against faer's LU, and the systems
/// it refuses.
#[test]
fn the_solve_pivots_at_every_size() {
    let mut s = 77;
    for p in [2usize, 3, 4, 5, 6] {
        for _ in 0..40 {
            let a: Vec<f64> = (0..p * p).map(|_| normal(&mut s)).collect();
            let b: Vec<f64> = (0..p).map(|_| normal(&mut s)).collect();
            let got = mat::solve_small(&a, p, &b).unwrap();
            let want = oracle::solve(&a, &b);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-8 * w.abs().max(1.0), "{p}: {g} {w}");
            }
        }
    }
    // A row swap below the first column, and one a non-zero pivot above must
    // not take.
    let swap = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    assert_eq!(
        mat::solve_small(&swap, 3, &[1.0, 2.0, 3.0]),
        Some(vec![1.0, 3.0, 2.0])
    );
    let upper = [1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0];
    assert_eq!(
        mat::solve_small(&upper, 3, &[1.0, 5.0, 2.0]),
        Some(vec![1.0, 1.0, 2.0])
    );
    // No pivot, or one that is not finite.
    assert_eq!(mat::solve_small(&[f64::INFINITY], 1, &[1.0]), None);
    let inf = [1.0, 0.0, 0.0, f64::INFINITY];
    assert_eq!(mat::solve_small(&inf, 2, &[1.0, 1.0]), None);
    let mut singular = vec![0.0; 25];
    for i in 0..4 {
        singular[i * 6] = 1.0;
    }
    assert_eq!(mat::solve_small(&singular, 5, &[1.0; 5]), None);
}

/// `R`'s reading needs each variance above 0 and finite.
#[test]
fn a_q_is_read_only_with_finite_variances_above_0() {
    let mut w = rows::Work::default();
    assert!(rows::read(&[0.0], 1, &mut w).is_none());
    assert!(rows::read(&[-1.0], 1, &mut w).is_none());
    assert!(rows::read(&[f64::INFINITY, 0.0, 0.0, 1.0], 2, &mut w).is_none());
    assert!(rows::read(&[1.0], 1, &mut w).is_some());
}

#[test]
fn the_set_is_persistence_at_most_0_9999() {
    assert_eq!(PERSISTENCE_CAP, 0.9999);
    let (qbar, nbar) = ([1.0, 0.0, 0.0, 1.0], [0.5, 0.0, 0.0, 0.5]);
    let mut work = Vec::new();
    for theta in [vec![0.0, 0.5], vec![0.0, 0.0], vec![0.05, 0.9, 0.0]] {
        assert!(inside(&theta, &qbar, &nbar, 2, &mut work), "{theta:?}");
    }
    let h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(region::identity(3), h);
}

/// A metric that does not solve projects in the Euclidean one.
#[test]
fn a_metric_that_does_not_solve_is_the_euclidean_one() {
    for p in [2usize, 3] {
        let c = vec![1.0; p];
        for x in [
            [0.6, 0.6, 0.3],
            [-0.2, 1.4, 0.1],
            [0.7, -0.1, 0.9],
            [0.1, 0.2, -1.0],
        ] {
            let x = &x[..p];
            let want = region::project(x, &region::identity(p), &c, PERSISTENCE_CAP);
            let got = region::project(x, &vec![0.0; p * p], &c, PERSISTENCE_CAP);
            assert_eq!(got, want, "{x:?}");
        }
    }
}

/// A point a hair past the cap, within the tolerance the faces take, stays
/// where it is to that hair.
#[test]
fn a_point_a_hair_past_the_cap_barely_moves() {
    let c = [1.0, 1.0];
    let x = [0.5, PERSISTENCE_CAP - 0.5 + 5e-13];
    let y = region::project(&x, &region::identity(2), &c, PERSISTENCE_CAP);
    assert!(y[0] + y[1] <= PERSISTENCE_CAP, "{y:?}");
    for (a, b) in y.iter().zip(&x) {
        assert!((a - b).abs() < 1e-12, "{y:?}");
    }
}

/// `δ` against faer's eigenvalues at four and five series, where each entry
/// of `M` is symmetrized and read.
#[test]
fn delta_is_the_generalized_eigenvalue_at_more_series() {
    let mut s = 5;
    for k in [4usize, 5] {
        for _ in 0..10 {
            let data = rows(k, 3 * k, 0.5, lcg(&mut s).to_bits());
            let n = data.len() as f64;
            let (mut qbar, mut nbar) = (vec![0.0; k * k], vec![0.0; k * k]);
            for z in &data {
                for i in 0..k {
                    for j in 0..k {
                        qbar[i * k + j] += z[i] * z[j] / n;
                        nbar[i * k + j] += z[i].min(0.0) * z[j].min(0.0) / n;
                    }
                }
            }
            let (vals, vecs) = oracle::sym_eigen(&qbar);
            let half: Vec<f64> = (0..k * k)
                .map(|ij| {
                    (0..k)
                        .map(|m| vecs[m][ij / k] * vecs[m][ij % k] / vals[m].sqrt())
                        .sum()
                })
                .collect();
            let m: Vec<f64> = (0..k * k)
                .map(|ij| {
                    let (i, j) = (ij / k, ij % k);
                    (0..k * k)
                        .map(|ab| half[i * k + ab / k] * nbar[ab] * half[(ab % k) * k + j])
                        .sum()
                })
                .collect();
            let want = *oracle::sym_eigen(&m).0.last().unwrap();
            let got = region::delta(&qbar, &nbar, k, &mut Vec::new()).unwrap();
            assert!(
                (got - want).abs() < 1e-8 * want.max(1.0),
                "{k}: {got} {want}"
            );
        }
    }
}

/// Weights whose squares underflow give no count of the rows, so no fit,
/// where a count read as `(Σw)²/0` would be infinite.
#[test]
fn weights_whose_squares_underflow_fit_nothing() {
    let mut c = cfg(2, false, None);
    c.warm_rows = 64;
    let mut m = Dcc::new(c).unwrap();
    let w = 1e-162;
    assert!(w > 0.0 && w * w == 0.0);
    for z in dcc_rows(2, 64, 0.5, 40) {
        m.step(&[], &ys(&z), 1.0, w);
    }
    assert!(!m.started());
    assert_eq!(m.refits(), 1);
    assert!(m.start_lr().is_nan(), "{}", m.start_lr());
}

/// A matrix already diagonal to `1e-16` of its scale is read as it stands:
/// further sweeps would only add their rounding.
#[test]
fn a_matrix_diagonal_to_its_scale_is_read_as_it_stands() {
    let (a, b, c) = (
        -2.4061369526097453e-18,
        -9.295427940609885e-19,
        -6.303593413536069e-18,
    );
    let mut m = [3.0, a, b, a, 3.0, c, b, c, 3.0];
    assert_eq!(mat::max_eigenvalue(&mut m, 3), 3.0);
}

/// A rotation at an angle whose square underflows is still the exact one.
#[test]
fn a_rotation_by_nearly_45_degrees_keeps_the_eigenvalue() {
    let got = mat::max_eigenvalue(&mut [0.0, 1.0, 1.0, 1e-300], 2);
    assert!((got - 1.0).abs() < 1e-15, "{got}");
}

/// `δ` near the top of the floats is still finite: each diagonal entry of
/// `M` is read, not summed with itself.
#[test]
fn delta_near_the_largest_float_is_finite() {
    let qbar = [1.0, 0.0, 0.0, 1.0];
    let nbar = [1.5e308, 0.0, 0.0, 1.5e308];
    let got = region::delta(&qbar, &nbar, 2, &mut Vec::new());
    assert_eq!(got, Some(1.5e308));
}
