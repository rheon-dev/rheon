//! The bins' warm-up and Huber refit over a span of the clock
//! (`bin_warm_span`, `bin_refit_span`; docs/PLAN.md task 538): the span `D`
//! on a clock of one unit a row is the count `D + 1` to the bit, the end is
//! read off the exact stamps, the rows held are checked against the cap as
//! they come, and a state without a span writes none of it.

use super::*;
use crate::{OnlineModel, Stamp};

const S: i128 = 1_000_000_000;

/// A row: its features, its targets and its weight.
type Row = (Vec<f64>, Vec<Option<f64>>, f64);

/// Two targets, three features, the second target missing on every fifth
/// row, spikes on one row in thirteen, weights of 1 to 2 (none 0: a row of
/// weight 0 is in no clock, which the stream keeps by never stepping one).
fn rows(n: usize) -> Vec<Row> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut u = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..3).map(|_| 2.0 * u()).collect();
            let spike = if i % 13 == 5 { 30.0 } else { 0.0 };
            let y0 = (3.0 * x[0]).sin() + 0.3 * u() + spike;
            let y1 = (i % 5 != 2).then(|| 50.0 + x[1] + 0.2 * u() - spike);
            (x, vec![Some(y0), y1], 1.0 + 0.5 * (i % 3) as f64)
        })
        .collect()
}

/// The bins' settings: learned edges from `warm` rows or over `warm_clock`,
/// or given edges where both are `None`; a Huber refit after `refit` rows
/// or over `refit_clock`.
#[derive(Clone, Copy, Default)]
struct Bins {
    warm: Option<usize>,
    warm_clock: Option<f64>,
    refit: u32,
    refit_clock: Option<f64>,
}

fn cfg(b: Bins) -> MarginalCfg {
    let learned = b.warm.is_some() || b.warm_clock.is_some();
    MarginalCfg {
        n_features: 3,
        n_targets: 2,
        decay: Decay::Halflife(60.0),
        min_weight: vec![0.0; 2],
        lags: Vec::new(),
        serial_rule: None,
        cross_lags: None,
        bins: Some(Box::new(crate::BinCfg {
            n_bins: 4,
            edges: (!learned).then(|| vec![vec![-0.5, 0.0, 0.5]; 3]),
            rule: crate::BinRule::Quantile,
            warm_rows: b.warm.unwrap_or(0),
            stat: crate::BinStat::Huber { delta: 1.345 },
            refit_rows: b.refit,
            mad_anchor: true,
            budget_mib: None,
            warm_clock: b.warm_clock,
            refit_clock: b.refit_clock,
        })),
        feature_moments: FeatureMomentLayout::PerTarget,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    }
}

fn model(b: Bins) -> Marginal {
    Marginal::new(cfg(b)).unwrap()
}

/// Every pair's read, the bins' edges and the refit's standing: what the
/// model says, as text so a NaN compares equal to itself.
fn read(m: &Marginal) -> String {
    let pairs: Vec<String> = (0..2)
        .flat_map(|t| (0..3).map(move |j| (t, j)))
        .map(|(t, j)| format!("{:?}", m.pair(t, j)))
        .collect();
    let b = m.bins.as_deref().unwrap();
    format!(
        "{pairs:?} {:?} {:?} {}",
        b.hist.as_ref().map(|h| format!("{h:?}")),
        b.refit,
        b.held.len()
    )
}

/// Step `m` through `data`, the `i`-th row stamped by `stamp(i)`, and read
/// it after every row.
fn run(m: &mut Marginal, data: &[Row], stamp: impl Fn(usize) -> Stamp) -> Vec<String> {
    data.iter()
        .enumerate()
        .map(|(i, (x, y, w))| {
            m.stamp_next(stamp(i));
            m.step(x, y, 1.0, *w);
            read(m)
        })
        .collect()
}

fn on_rows(i: usize) -> Stamp {
    Stamp::from(i as f64)
}

fn on_seconds(i: usize) -> Stamp {
    Stamp::Ns(1_700_000_000 * S + i as i128 * S)
}

/// On a clock of one unit a row the warm-up over `D` is the count `D + 1`,
/// every pair and every cell to the bit, on the row clock and on a
/// temporal clock of one-second steps; and the count one more is not.
#[test]
fn a_warm_span_of_d_is_the_count_d_plus_one() {
    let data = rows(160);
    for d in [5.0, 11.0, 40.0] {
        let n = d as usize + 1;
        let want = run(
            &mut model(Bins {
                warm: Some(n),
                ..Default::default()
            }),
            &data,
            on_rows,
        );
        let not = run(
            &mut model(Bins {
                warm: Some(n + 1),
                ..Default::default()
            }),
            &data,
            on_rows,
        );
        assert_ne!(want, not, "the count matters: {d}");
        let got = run(
            &mut model(Bins {
                warm_clock: Some(d),
                ..Default::default()
            }),
            &data,
            on_rows,
        );
        assert_eq!(got, want, "rows, {d}");
        let got = run(
            &mut model(Bins {
                warm_clock: Some(d),
                ..Default::default()
            }),
            &data,
            on_seconds,
        );
        assert_eq!(got, want, "seconds, {d}");
    }
}

/// The refit over `D`, beside given edges and beside a learned warm-up
/// shorter and longer than it, is the count `D + 1` to the bit; under a
/// learned warm-up longer than the span it runs at the freeze, as the
/// count does.
#[test]
fn a_refit_span_of_d_is_the_count_d_plus_one() {
    let data = rows(200);
    for (warm, d) in [(None, 30.0), (Some(12), 30.0), (Some(40), 9.0)] {
        let n = d as u32 + 1;
        let count = Bins {
            warm,
            refit: n,
            ..Default::default()
        };
        let span = Bins {
            warm,
            refit_clock: Some(d),
            ..Default::default()
        };
        let want = run(&mut model(count), &data, on_rows);
        assert!(
            want.last().unwrap().contains("done: true"),
            "the refit ran: {warm:?}"
        );
        assert_eq!(run(&mut model(span), &data, on_rows), want, "{warm:?}, {d}");
        let seconds = span;
        assert_eq!(run(&mut model(seconds), &data, on_seconds), want);
    }
    // A warm-up and a refit both over spans: the rows wait for the later.
    let want = run(
        &mut model(Bins {
            warm: Some(8),
            refit: 26,
            ..Default::default()
        }),
        &data,
        on_rows,
    );
    let both = Bins {
        warm_clock: Some(7.0),
        refit_clock: Some(25.0),
        ..Default::default()
    };
    assert_eq!(run(&mut model(both), &data, on_rows), want);
}

/// The end on the exact stamps: a span of 3 s closes at the row 3 s after
/// the first, and a span a nanosecond longer at the row after it; a span
/// reached with fewer rows than bins waits for them.
#[test]
fn the_end_is_read_off_the_stamps_and_waits_for_a_row_a_bin() {
    let data = rows(40);
    let frozen_at = |span: f64, stamp: &dyn Fn(usize) -> Stamp| {
        let mut m = model(Bins {
            warm_clock: Some(span),
            ..Default::default()
        });
        data.iter()
            .enumerate()
            .find_map(|(i, (x, y, w))| {
                m.stamp_next(stamp(i));
                m.step(x, y, 1.0, *w);
                m.bins.as_ref().unwrap().hist.is_some().then_some(i)
            })
            .unwrap()
    };
    // Four bins: the first four rows are at 0, 1, 2 and 3 s.
    assert_eq!(frozen_at(3.0, &on_seconds), 3);
    assert_eq!(frozen_at(3.000_000_001, &on_seconds), 4);
    // A span of 1 is run at the second row, and waits for the fourth.
    assert_eq!(frozen_at(1.0, &on_rows), 3);
    // Uneven steps: 0, 0.5, 3, 3.25, 7 s.
    let uneven = |i: usize| Stamp::Ns([0, S / 2, 3 * S, 13 * S / 4, 7 * S][i.min(4)] + i as i128);
    assert_eq!(frozen_at(3.25, &uneven), 3);
    assert_eq!(frozen_at(3.250_000_004, &uneven), 4);
}

/// The rows held under a span are checked as they come: past half of the
/// cap a warning, once; a row that would pass the cap is not learned, nor
/// any after it, and the state is left as it was but for the mark; the
/// cap is the tighter of `max_state_bytes` and `bin_budget`.
#[test]
fn the_rows_held_warn_at_half_and_stop_at_the_cap() {
    let data = rows(120);
    let row = crate::margbins::hold_bytes(1, 3, 2) as u64;
    for b in [
        Bins {
            warm_clock: Some(1e6),
            ..Default::default()
        },
        Bins {
            refit_clock: Some(1e6),
            ..Default::default()
        },
    ] {
        let mut m = model(b);
        m.set_state_cap(Some(20 * row + 5));
        let mut warned_at = None;
        let mut over_at = None;
        for (i, (x, y, w)) in data.iter().enumerate() {
            let before = rmp_serde::to_vec_named(&m.state()).unwrap();
            m.stamp_next(on_rows(i));
            m.step(x, y, 1.0, *w);
            if let Some((bytes, cap)) = m.take_state_warning() {
                assert!(warned_at.is_none(), "said once");
                assert!(2 * bytes > cap && bytes <= cap, "{bytes} {cap}");
                warned_at = Some(i);
            }
            if let Some((bytes, cap)) = m.state_over_cap() {
                assert_eq!(cap, 20 * row + 5);
                assert!(bytes > cap);
                let mut after = m.clone();
                after.bins.as_mut().unwrap().over = None;
                let after = rmp_serde::to_vec_named(&after.state()).unwrap();
                if over_at.is_none() {
                    over_at = Some(i);
                    assert_eq!(after, before, "the refused row moved the state");
                } else {
                    let now = rmp_serde::to_vec_named(&m.state()).unwrap();
                    let mut prev = m.clone();
                    prev.step(x, y, 1.0, *w);
                    assert_eq!(rmp_serde::to_vec_named(&prev.state()).unwrap(), now);
                }
            }
        }
        let (w, o) = (warned_at.unwrap(), over_at.unwrap());
        assert!(w < o, "{w} {o}");
        assert!(m.state_warned());
        let (held, cap) = m.held_state().unwrap();
        assert!(held <= cap);
        assert!(m.state_row_bytes().unwrap() >= row);
    }
    // `bin_budget` below `max_state_bytes` is the cap.
    let mut c = cfg(Bins {
        warm_clock: Some(1e6),
        ..Default::default()
    });
    c.bins.as_mut().unwrap().budget_mib = Some(10.0 * row as f64 / (1u64 << 20) as f64);
    let mut m = Marginal::new(c).unwrap();
    m.set_state_cap(Some(1 << 20));
    for (i, (x, y, w)) in data.iter().enumerate() {
        m.stamp_next(on_rows(i));
        m.step(x, y, 1.0, *w);
    }
    assert!(m.state_over_cap().unwrap().1 <= 10 * row);
}

/// A model without a span keeps no place, checks nothing and says
/// nothing of a cap; its state writes none of the span's keys, and one
/// with a span writes them and reads back to the bit, going on as the
/// model that was not saved.
#[test]
fn a_state_writes_the_span_only_when_set_and_goes_on_from_inside_it() {
    let data = rows(90);
    let keys = [
        "warm_clock",
        "refit_clock",
        "first",
        "place",
        "over",
        "warned",
    ];
    // The keys of the bins' map and of their settings' map, by name.
    let keys_of = |m: &Marginal| -> Vec<String> {
        let mut out = Vec::new();
        let bins = serde_json::to_value(m.bins.as_deref().unwrap()).unwrap();
        let cfg = serde_json::to_value(m.cfg.bins.as_deref().unwrap()).unwrap();
        for v in [bins, cfg] {
            for (k, _) in v.as_object().unwrap() {
                out.push(k.clone());
            }
        }
        out
    };
    let has = |m: &Marginal, k: &str| keys_of(m).iter().any(|x| x == k);
    for b in [
        Bins {
            warm: Some(10),
            refit: 30,
            ..Default::default()
        },
        Bins {
            refit: 30,
            ..Default::default()
        },
    ] {
        let mut m = model(b);
        run(&mut m, &data[..20], on_rows);
        for k in keys {
            assert!(!has(&m, k), "{k}");
        }
        assert_eq!(m.held_state(), None);
        assert_eq!(m.state_row_bytes(), None);
        m.set_state_cap(Some(1));
        run(&mut m, &data[20..], |i| on_rows(i + 20));
        assert_eq!(m.state_over_cap(), None);
    }
    for b in [
        Bins {
            warm_clock: Some(15.0),
            refit_clock: Some(40.0),
            ..Default::default()
        },
        Bins {
            refit_clock: Some(40.0),
            ..Default::default()
        },
    ] {
        let mut whole = model(b);
        let want = run(&mut whole, &data, on_rows);
        for cut in [3, 12, 30, 60] {
            let mut m = model(b);
            run(&mut m, &data[..cut], on_rows);
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            assert!(has(&m, "refit_clock") && has(&m, "place"));
            assert!(has(&m, "first"), "{cut}");
            let st: crate::State = rmp_serde::from_slice(&bytes).unwrap();
            let mut back = Marginal::restore(&st).unwrap();
            assert_eq!(back, m);
            let rest = run(&mut back, &data[cut..], |i| on_rows(i + cut));
            assert_eq!(rest, want[cut..], "{cut}");
        }
    }
}

/// The sharded step holds the same rows and closes the same spans as the
/// row step, to the byte of the state.
#[test]
fn the_sharded_step_is_the_row_step_under_a_span() {
    let data = rows(150);
    let shards = Shards {
        count: 3,
        run: &run_in_order,
    };
    for b in [
        Bins {
            warm_clock: Some(9.0),
            refit_clock: Some(33.0),
            ..Default::default()
        },
        Bins {
            refit_clock: Some(20.0),
            ..Default::default()
        },
    ] {
        let mut plain = model(b);
        run(&mut plain, &data, on_rows);
        let mut m = model(b);
        for (i, (x, y, w)) in data.iter().enumerate() {
            m.stamp_next(on_rows(i));
            m.step_sharded(x, y, 1.0, *w, &shards);
        }
        m.flush(&shards);
        assert_eq!(
            rmp_serde::to_vec_named(&m.state()).unwrap(),
            rmp_serde::to_vec_named(&plain.state()).unwrap()
        );
    }
}

/// Each span refused where it means nothing, in its own words.
#[test]
fn the_spans_are_refused_where_they_mean_nothing() {
    let err = |c: MarginalCfg| Marginal::new(c).unwrap_err();
    let mut c = cfg(Bins {
        warm_clock: Some(5.0),
        ..Default::default()
    });
    c.bins.as_mut().unwrap().edges = Some(vec![vec![0.0]; 3]);
    assert!(err(c).contains("bin_warm_span learns the bin edges"));
    let c = cfg(Bins {
        warm: Some(10),
        warm_clock: Some(5.0),
        ..Default::default()
    });
    assert!(err(c).contains("bin_warm_span and bin_warm_rows both say"));
    let c = cfg(Bins {
        refit: 10,
        refit_clock: Some(5.0),
        ..Default::default()
    });
    assert!(err(c).contains("bin_refit_span and bin_refit_rows both say"));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let c = cfg(Bins {
            warm_clock: Some(bad),
            ..Default::default()
        });
        assert!(
            err(c).contains("bin_warm_span must be finite and above 0"),
            "{bad}"
        );
        let c = cfg(Bins {
            refit_clock: Some(bad),
            ..Default::default()
        });
        assert!(
            err(c).contains("bin_refit_span must be finite and above 0"),
            "{bad}"
        );
    }
    let mut c = cfg(Bins {
        refit_clock: Some(5.0),
        ..Default::default()
    });
    c.bins.as_mut().unwrap().stat = crate::BinStat::Mean;
    assert!(err(c).contains("bin_refit_span applies only under bin_stat=\"huber\""));
    // A warm-up over a span holds fewer rows than bins until the span
    // closes: no count is checked against them up front.
    assert!(
        Marginal::new(cfg(Bins {
            warm_clock: Some(1.0),
            ..Default::default()
        }))
        .is_ok()
    );
}
