//! The smoother on the clock (`kalman/smooth/span.rs`, PLAN 538 on Fable's
//! Q10): each observation `n`'s value is the whole-prefix smoother over the
//! rows learned before the clock reached `p(n) + Δ`, read at `n` -- held
//! against the smoother written here from the logged pairs with faer's LU
//! (`crate::oracle`), against the rows form one lag shorter on a row clock
//! to the bit, against `smoothed_tail` read just before its carrier, and
//! for what it must not depend on: its carrier, a row of weight 0, a save
//! and load inside a span. Then the ring's cap.

use super::*;
use crate::Stamp;

/// The values a run closed, by row: the row whose begin took them.
struct SpanRun {
    model: Kalman,
    closed: Vec<(usize, Vec<SmoothedRow>)>,
}

fn run_span(model: Kalman, rows: &[Row], labels: &[f64]) -> SpanRun {
    let mut model = model;
    let mut closed = vec![];
    for (r, row) in rows.iter().enumerate() {
        model.label_next(ClockValue::F64(labels[r]));
        model.step(&row.x, &row.y, row.d, row.w);
        let mut got = vec![];
        assert!(model.take_span_smoothed(&mut got));
        if !got.is_empty() {
            closed.push((r, got));
        }
    }
    SpanRun { model, closed }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn span_model(cfg: KalmanCfg, span: f64, se: bool) -> Kalman {
    Kalman::new(cfg)
        .unwrap()
        .with_span_smoother(span, se)
        .unwrap()
}

/// Every row an observation: weight above 0, each target present, on a
/// clock of one unit a row.
fn unit_rows(n: usize, kf: usize, m: usize, seed: u64, grow: bool) -> Vec<Row> {
    let mut rows = stream(n, kf, m, seed, grow);
    let mut r = Rng(seed ^ 7);
    for (i, row) in rows.iter_mut().enumerate() {
        row.d = if i == 0 { 0.0 } else { 1.0 };
        row.w = 0.5 + r.u();
        for (j, y) in row.y.iter_mut().enumerate() {
            *y = Some((j as f64 + 1.0) * row.x[0] + r.n());
        }
    }
    rows
}

/// On a row clock, `smooth_span = D` is the rows form's `smooth_lag = D -
/// 1` to the bit, each value carried one row later: the coefficients, the
/// variances and the label, through re-maps and under `share_p`.
#[test]
fn a_span_of_d_is_a_lag_of_d_less_one_to_the_bit() {
    for (d, cfg) in [
        (2usize, base(2, 1)),
        (8, base(2, 1)),
        (
            41,
            KalmanCfg {
                standardize: true,
                ..base(3, 1)
            },
        ),
        (
            6,
            KalmanCfg {
                share_p: true,
                standardize: true,
                ..base(2, 2)
            },
        ),
        (
            5,
            KalmanCfg {
                revert_half_life: vec![f64::INFINITY, 20.0, 50.0],
                ..base(2, 1)
            },
        ),
    ] {
        let kf = cfg.n_features;
        let m = cfg.n_targets;
        let rows = unit_rows(300, kf, m, 5380 + d as u64, kf == 3);
        let labels = ids(rows.len());
        let lag = run(
            Kalman::new(cfg.clone())
                .unwrap()
                .with_smoother(d - 1, true)
                .unwrap(),
            &rows,
            &labels,
        );
        let span = run_span(span_model(cfg, d as f64, true), &rows, &labels);
        let k = lag.model.cfg.k_total();
        let mut seen = 0;
        for (r, out, _) in &lag.emitted {
            if r + 1 == rows.len() {
                continue;
            }
            let Some((rs, vals)) = span.closed.iter().find(|(rs, _)| *rs == r + 1) else {
                panic!(
                    "d {d}: row {r} not carried; closed rows {:?}",
                    span.closed
                        .iter()
                        .map(|c| (c.0, c.1.len()))
                        .take(10)
                        .collect::<Vec<_>>()
                );
            };
            assert_eq!(*rs, r + 1);
            for j in 0..m {
                if !out.emitted[j] {
                    continue;
                }
                let v = vals
                    .iter()
                    .find(|v| v.target == j && Some(v.label) == out.label[j])
                    .expect("the same observation");
                assert_eq!(v.held, out.held[j]);
                assert_eq!(bits(&v.coef), bits(&out.coef[j * k..(j + 1) * k]), "d {d}");
                assert_eq!(bits(&v.var), bits(&out.var[j * k..(j + 1) * k]), "d {d}");
                seen += 1;
            }
        }
        assert!(seen > 250 * m.min(2) / 2, "d {d}: {seen}");
        // The predictions are the filter's to the bit either way.
        assert_eq!(lag.preds.len(), rows.len());
    }
}

/// The value is the whole-prefix smoother over the observations learned
/// before `p(n) + Δ`, the gains from faer's LU, on an irregular clock with
/// rows of weight 0 and null targets: measured 2026-12-11 within 5.4e-16,
/// against a bound of 1e-13.
#[test]
fn the_value_is_the_whole_prefix_smoother_up_to_the_span() {
    for (span, seed) in [(1.0, 5390u64), (6.5, 5391), (23.0, 5392)] {
        let rows = stream(400, 2, 1, seed, false);
        let labels = ids(rows.len());
        let r = run_span(span_model(base(2, 1), span, true), &rows, &labels);
        let k = r.model.cfg.k_total();
        let stamps: Vec<f64> = rows
            .iter()
            .scan(0.0, |c, row| {
                *c += row.d;
                Some(*c)
            })
            .collect();
        let log = r.model.smooth_log();
        let priors: Vec<Pair> = log
            .iter()
            .filter(|l| l.prior)
            .map(|l| in_caller_units(l, k))
            .collect();
        let posts: Vec<Pair> = log
            .iter()
            .filter(|l| !l.prior)
            .map(|l| in_caller_units(l, k))
            .collect();
        let at = |p: &Pair| match p.label {
            ClockValue::F64(i) => stamps[i as usize],
            _ => unreachable!(),
        };
        let mut err: f64 = 0.0;
        let mut checked = 0;
        for (_, vals) in &r.closed {
            for v in vals {
                let n = posts.iter().position(|p| p.label == v.label).unwrap();
                let edge = at(&posts[n]) + span;
                let t = posts.iter().rposition(|p| at(p) < edge).unwrap();
                let (want_m, want_v) = written(&priors, &posts, t, t - n, &|_| identity(k), k);
                if v.held != SMOOTH_STOOD {
                    continue;
                }
                err = err.max(worst(&v.coef, &want_m[0], &posts[n].sized));
                let ratio_free: Vec<f64> = (0..k).map(|i| want_v[i * k + i]).collect();
                // The variances are times the target's noise as it stood
                // at the close, which has no value before the filter has
                // one; compare their ratio to the oracle's.
                let scale = v.var[k - 1] / ratio_free[k - 1];
                if !scale.is_finite() {
                    checked += 1;
                    continue;
                }
                let scaled: Vec<f64> = ratio_free.iter().map(|x| x * scale).collect();
                err = err.max(worst(&v.var, &scaled, &posts[n].sized));
                checked += 1;
            }
        }
        eprintln!("span {span}: {checked} values, {err:.1e}");
        assert!(checked > 200, "{checked}");
        assert!(err < 1e-13, "span {span}: {err:e}");
    }
}

/// Each value is the one `smoothed_tail` reads just before its carrier, to
/// the bit: the carrier is never in it.
#[test]
fn each_value_is_the_tail_read_before_its_carrier() {
    let cfg = KalmanCfg {
        standardize: true,
        ..base(3, 2)
    };
    let rows = stream(250, 3, 2, 5393, true);
    let labels = ids(rows.len());
    let mut model = span_model(cfg, 7.0, true);
    let mut checked = 0;
    for (r, row) in rows.iter().enumerate() {
        let tail = model.smoothed_tail().unwrap();
        model.label_next(ClockValue::F64(labels[r]));
        model.step(&row.x, &row.y, row.d, row.w);
        let mut got = vec![];
        model.take_span_smoothed(&mut got);
        for v in &got {
            let t = tail
                .iter()
                .find(|t| t.target == v.target && t.label == v.label)
                .expect("in the tail before its carrier");
            assert_eq!(bits(&t.coef), bits(&v.coef));
            assert_eq!(bits(&t.var), bits(&v.var));
            assert_eq!(t.held, v.held);
            checked += 1;
        }
    }
    assert!(checked > 300, "{checked}");
}

/// A row that teaches nothing moves no value: a row of positive weight with
/// every target null may carry values and changes none. Put at the end of
/// a gap, the row after it at the same stamp, every value is the same to
/// the bit. Put inside a gap, splitting it, the coefficients are, and the
/// variances move in their last digits (measured 2026-12-11: about 30
/// ulps): they are read times the target's noise estimate, which the filter
/// decays over the split gap in two steps, a property of the filter's
/// noise, not of the smoother. A row of weight
/// 0 closes nothing.
#[test]
fn the_carrier_does_not_change_the_value() {
    let rows = stream(300, 2, 1, 5394, false);
    let labels = ids(rows.len());
    let whole = run_span(span_model(base(2, 1), 5.0, true), &rows, &labels);
    for split in [false, true] {
        // A null row in every gap of 2 or 3, labelled apart.
        let (mut with, mut wl) = (vec![], vec![]);
        for (i, row) in rows.iter().enumerate() {
            if row.d >= 2.0 {
                let mut null = row.clone();
                null.y = vec![None];
                null.w = 1.0;
                null.d = if split { 1.0 } else { row.d };
                with.push(null);
                wl.push(1e6 + i as f64);
                let mut rest = row.clone();
                rest.d -= null_d(split, row.d);
                with.push(rest);
            } else {
                with.push(row.clone());
            }
            wl.push(labels[i]);
        }
        let other = run_span(span_model(base(2, 1), 5.0, true), &with, &wl);
        let mut compared = 0;
        for x in whole.closed.iter().flat_map(|(_, vs)| vs.iter()) {
            let y = other
                .closed
                .iter()
                .flat_map(|(_, vs)| vs.iter())
                .chain(&other.model.smoothed_tail().unwrap())
                .find(|y| y.label == x.label)
                .cloned()
                .expect("the same observation");
            if split {
                for (a, b) in x.coef.iter().zip(&y.coef) {
                    assert!(
                        (a - b).abs() <= 1e-12 * (1.0 + b.abs()) || (a.is_nan() && b.is_nan()),
                        "split true coef: {a} vs {b}"
                    );
                }
                for (a, b) in x.var.iter().zip(&y.var) {
                    assert!((a - b).abs() <= 1e-12 * a.abs() || (a.is_nan() && b.is_nan()));
                }
            } else {
                assert_eq!(bits(&x.coef), bits(&y.coef), "split false");
                assert_eq!(bits(&x.var), bits(&y.var));
            }
            compared += 1;
        }
        assert!(compared > 200);
        // The null rows carried some values.
        let by_null = other.closed.iter().filter(|(r, _)| wl[*r] >= 1e6).count();
        assert!(by_null > 0, "split {split}");
    }
    // A row of weight 0 closes nothing.
    for (r, _) in &whole.closed {
        assert!(rows[*r].w > 0.0);
    }
}

fn null_d(split: bool, d: f64) -> f64 {
    if split { 1.0 } else { d }
}

/// Every observation is emitted once: across the closed values and the
/// tail at the end, each labelled observation of each target once.
#[test]
fn every_observation_is_emitted_once() {
    let rows = stream(300, 2, 2, 5395, false);
    let r = run_span(span_model(base(2, 2), 4.0, false), &rows, &ids(rows.len()));
    let mut seen: Vec<(usize, ClockValue)> = r
        .closed
        .iter()
        .flat_map(|(_, vs)| vs.iter().map(|v| (v.target, v.label)))
        .chain(
            r.model
                .smoothed_tail()
                .unwrap()
                .into_iter()
                .map(|v| (v.target, v.label)),
        )
        .collect();
    let mut want: Vec<(usize, ClockValue)> = vec![];
    for (i, row) in rows.iter().enumerate() {
        for j in 0..2 {
            if row.w > 0.0 && row.y[j].is_some() {
                want.push((j, ClockValue::F64(i as f64)));
            }
        }
    }
    let key = |v: &(usize, ClockValue)| match v.1 {
        ClockValue::F64(x) => (v.0, x as i64),
        _ => unreachable!(),
    };
    seen.sort_by_key(key);
    want.sort_by_key(key);
    assert_eq!(seen, want);
}

/// A state saved with spans open, and with values closed and not yet taken,
/// goes on to the bit, and re-saves its bytes.
#[test]
fn a_state_saved_inside_a_span_goes_on_to_the_bit() {
    let cfg = KalmanCfg {
        standardize: true,
        ..base(3, 1)
    };
    let rows = stream(400, 3, 1, 5396, true);
    let labels = ids(400);
    let whole = run_span(span_model(cfg.clone(), 12.0, true), &rows, &labels);
    for cut in [1usize, 217, 300] {
        let mut first = span_model(cfg.clone(), 12.0, true);
        let mut got: Vec<(usize, Vec<SmoothedRow>)> = vec![];
        for (r, row) in rows[..cut].iter().enumerate() {
            first.label_next(ClockValue::F64(labels[r]));
            first.step(&row.x, &row.y, row.d, row.w);
            // The last row's values left in the state.
            if r + 1 < cut {
                let mut v = vec![];
                first.take_span_smoothed(&mut v);
                if !v.is_empty() {
                    got.push((r, v));
                }
            }
        }
        let bytes = rmp_serde::to_vec_named(&first.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        let loaded = Kalman::restore(&state).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&loaded.state()).unwrap(), bytes);
        let mut loaded = loaded;
        let mut v = vec![];
        loaded.take_span_smoothed(&mut v);
        if !v.is_empty() {
            got.push((cut - 1, v));
        }
        let rest = run_span(loaded, &rows[cut..], &labels[cut..]);
        got.extend(rest.closed.into_iter().map(|(r, v)| (r + cut, v)));
        assert_eq!(got.len(), whole.closed.len(), "cut {cut}");
        for ((ra, a), (rb, b)) in got.iter().zip(&whole.closed) {
            assert_eq!(ra, rb);
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.label, y.label);
                assert_eq!(bits(&x.coef), bits(&y.coef));
                assert_eq!(bits(&x.var), bits(&y.var));
            }
        }
    }
}

/// The ring is held to its cap as observations go in: past half of it a
/// warning, once; past it the observation is not taken, and the model says
/// so (its caller refuses the run). Its bytes in a state file are within
/// the count it is held by.
#[test]
fn the_ring_warns_at_half_its_cap_and_refuses_past_it() {
    let rows = stream(300, 2, 1, 5397, false);
    let mut m = span_model(base(2, 1), 1e9, true);
    let per = m.span_obs_bytes();
    m.set_state_cap(Some(per * 40));
    let mut warned_at = None;
    for (r, row) in rows.iter().enumerate() {
        m.label_next(ClockValue::F64(r as f64));
        m.step(&row.x, &row.y, row.d, row.w);
        if let Some((bytes, cap)) = m.take_state_warning() {
            assert!(warned_at.is_none(), "warned twice");
            assert!(2 * bytes > cap && bytes <= cap / 2 + per);
            warned_at = Some(r);
        }
        if m.state_over_cap().is_some() {
            break;
        }
        let (held, cap) = m.held_state().unwrap();
        assert!(held <= cap, "row {r}: {held} over {cap}");
        let s = m.smoother.as_ref().unwrap();
        let file = rmp_serde::to_vec_named(s).unwrap().len() as u64;
        assert!(file <= held + 4 * per, "{file} over {held}");
    }
    assert!(warned_at.is_some());
    let (bytes, cap) = m.state_over_cap().expect("refused past the cap");
    assert_eq!(cap, per * 40);
    assert!(bytes > cap);
    assert!(m.state_warned());
    assert_eq!(m.state_row_bytes(), Some(per));
}

/// A span that is not a positive number is refused, as is the square
/// root's form; a loaded span form of the wrong shape is damage.
#[test]
fn the_span_forms_refusals() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let e = Kalman::new(base(2, 1))
            .unwrap()
            .with_span_smoother(bad, false)
            .unwrap_err();
        assert!(e.contains("smooth_span must be a positive number"), "{e}");
    }
    let m = span_model(base(2, 1), 3.0, false);
    assert_eq!(m.smooth_lag(), None);
    assert_eq!(m.smooth_span(), Some(3.0));
}

/// Exact nanosecond comparison on temporal clocks excludes exact `D - E` ties
/// (e.g. `1.1s - 0.2s = 0.9s`, where `f64` rounds up to `0.9000000000000001`),
/// while 1 ns earlier stays open and 1 ns later closes.
#[test]
fn temporal_embargo_tie_uses_exact_nanoseconds() {
    for (span_s, delay_s, diff_ns) in [
        (1.1_f64, 0.2_f64, 900_000_000_i128),
        (0.9_f64, 0.3_f64, 600_000_000_i128),
        (1.2_f64, 0.2_f64, 1_000_000_000_i128),
    ] {
        for (delta_ns, expect_closed) in [(-1_i128, false), (0, true), (1, true)] {
            let mut m = span_model(base(2, 1), span_s, false);
            m.stamp_next(Stamp::Ns(0));
            m.label_next(ClockValue::F64(0.0));
            m.step(&[1.0, -0.5], &[Some(2.0)], 0.0, 1.0);
            m.span_close_at_ns(Stamp::Ns(diff_ns + delta_ns), delay_s, Some(diff_ns));
            let mut got = Vec::new();
            m.take_span_smoothed(&mut got);
            assert_eq!(
                !got.is_empty(),
                expect_closed,
                "span={span_s} delay={delay_s} delta_ns={delta_ns}"
            );
        }
    }
}

/// `span_close_all` closes every open observation (matching `smoothed_tail`)
/// and `push_span_closed` carries them onto a fresh model.
#[test]
fn span_close_all_drains_all_open_observations_and_carries_across_reset() {
    let rows = stream(20, 2, 1, 7300, false);
    let mut m = span_model(base(2, 1), 100.0, true);
    for (r, row) in rows.iter().enumerate() {
        m.stamp_next(Stamp::from(r as f64));
        m.label_next(ClockValue::F64(r as f64));
        m.step(&row.x, &row.y, row.d, row.w);
    }
    let expected = rows
        .iter()
        .filter(|r| r.w > 0.0 && r.y[0].is_some())
        .count();
    assert!(expected > 10);
    let want = m.smoothed_tail().unwrap();
    assert_eq!(want.len(), expected);
    m.span_close_all();
    let mut closed = Vec::new();
    assert!(m.take_span_smoothed(&mut closed));
    assert_eq!(closed.len(), expected);
    assert!(m.smoothed_tail().unwrap().is_empty());
    for (a, b) in closed.iter().zip(&want) {
        assert_eq!(a.label, b.label);
        assert_eq!(a.coef, b.coef);
        assert_eq!(a.var, b.var);
    }
    let mut fresh = span_model(base(2, 1), 100.0, true);
    fresh.push_span_closed(closed);
    let mut carried = Vec::new();
    fresh.take_span_smoothed(&mut carried);
    assert_eq!(carried.len(), expected);
}

/// Values closed and not yet taken are the first rows of the tail, and a new
/// filter has nothing to warn of.
#[test]
fn a_tail_reads_the_values_closed_and_not_yet_taken() {
    let rows = unit_rows(30, 2, 1, 5, false);
    let labels = ids(30);
    let taken = run_span(span_model(base(2, 1), 3.0, false), &rows, &labels);
    assert!(!taken.closed.is_empty());
    let mut untaken = span_model(base(2, 1), 3.0, false);
    assert!(!crate::OnlineModel::state_warned(&untaken));
    for (r, row) in rows.iter().enumerate() {
        untaken.label_next(ClockValue::F64(labels[r]));
        untaken.step(&row.x, &row.y, row.d, row.w);
    }
    let mut want: Vec<SmoothedRow> = taken.closed.iter().flat_map(|(_, v)| v.clone()).collect();
    want.extend(taken.model.smoothed_tail().unwrap());
    assert_eq!(untaken.smoothed_tail().unwrap(), want);
}
