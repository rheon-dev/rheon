//! The window core with carried cross operators of every statistic and
//! both closed forms, against the definition written out row by row: at a
//! stamp, each group's latest row at or before it (`"right"`) or before it
//! (`"left"`), the groups whose row has no value or weight left out, each
//! value that is `max_age` old or past `gap_cap` left out, and nothing from
//! before a break of the stream's clock.

use super::super::{RowIn, Windows, ZeroRowIn};
use super::*;
use rheon_core::ClockCfg;

const GAP_CAP: f64 = 10.0;

fn carried(stat: CrossStat, closed: CrossClosed, max_age: Option<f64>) -> CrossDef {
    CrossDef {
        stat,
        closed,
        input: 0,
        weight: None,
        bias: false,
        cap: CROSS_STATE_BYTES,
        rank: RankMethod::Average,
        descending: false,
        quantile: 0.5,
        interpolation: Interp::Nearest,
        neighbors: None,
        pick: None,
        carry: true,
        max_age,
        max_age_ns: None,
    }
}

fn defs() -> Vec<CrossDef> {
    vec![
        CrossDef {
            weight: Some(1),
            ..carried(CrossStat::Mean, CrossClosed::Right, Some(6.0))
        },
        carried(CrossStat::Std, CrossClosed::Left, None),
        CrossDef {
            rank: RankMethod::Dense,
            descending: true,
            ..carried(CrossStat::Rank, CrossClosed::Right, Some(4.0))
        },
        CrossDef {
            quantile: 0.3,
            interpolation: Interp::Linear,
            ..carried(CrossStat::Quantile, CrossClosed::Left, Some(5.0))
        },
        carried(CrossStat::Min, CrossClosed::Right, Some(3.0)),
        carried(CrossStat::Max, CrossClosed::Left, None),
        CrossDef {
            weight: Some(1),
            bias: true,
            ..carried(CrossStat::Std, CrossClosed::Right, Some(7.0))
        },
        CrossDef {
            rank: RankMethod::Average,
            ..carried(CrossStat::Rank, CrossClosed::Left, Some(9.0))
        },
    ]
}

/// One row fed: its stamp, group, value and weight, and whether it is a
/// zero-weight row (`like=spec`'s), which reads and takes no part.
#[derive(Clone, Copy)]
struct Fed {
    t: f64,
    g: usize,
    x: f64,
    w: f64,
    zero: bool,
}

/// What `def` reads for the row `i` of `rows`.
fn expected(def: &CrossDef, rows: &[Fed], i: usize) -> f64 {
    let r = rows[i];
    // The stream's stamps that broke: a step past gap_cap. Nothing before
    // the last break at or before the row's stamp is read.
    let mut start = f64::NEG_INFINITY;
    let mut last: Option<f64> = None;
    for f in rows.iter().filter(|f| !f.zero && f.t <= r.t) {
        if let Some(l) = last
            && f.t - l > GAP_CAP
        {
            start = f.t;
        }
        last = Some(f.t);
    }
    if let Some(l) = last
        && r.zero
        && r.t - l > GAP_CAP
    {
        return f64::NAN;
    }
    // The rows a stamp's cross-section is drawn from: for a zero-weight
    // row, the rows in so far; for a row of the stamp under "right", every
    // row of its stamp, later ones included.
    let taken = |j: usize| {
        let f = rows[j];
        !f.zero
            && f.t >= start
            && (!r.zero || j < i)
            && match def.closed {
                CrossClosed::Left => f.t < r.t,
                CrossClosed::Right => f.t <= r.t,
            }
    };
    let mut latest: std::collections::BTreeMap<usize, usize> = Default::default();
    for j in (0..rows.len()).filter(|&j| taken(j)) {
        latest.insert(rows[j].g, j);
    }
    let w_of = |f: &Fed| if def.weight.is_some() { f.w } else { 1.0 };
    let members: Vec<usize> = latest
        .values()
        .copied()
        .filter(|&j| {
            let f = rows[j];
            let age = r.t - f.t;
            !f.x.is_nan() && w_of(&f) > 0.0 && age <= GAP_CAP && def.max_age.is_none_or(|a| age < a)
        })
        .collect();
    // Under "left" a row is ranked in its group's place: the group's
    // earlier value leaves the cross-section the row is ranked in, which
    // then holds the row and the other groups.
    let in_place = def.stat == CrossStat::Rank && def.closed == CrossClosed::Left && !r.zero;
    let members: Vec<usize> = if in_place {
        members.into_iter().filter(|&j| rows[j].g != r.g).collect()
    } else {
        members
    };
    let n = members.len();
    if n < 2 - usize::from(in_place) {
        return f64::NAN;
    }
    let xs: Vec<f64> = members.iter().map(|&j| rows[j].x).collect();
    let ws: Vec<f64> = members.iter().map(|&j| w_of(&rows[j])).collect();
    let mut sorted = xs.clone();
    sorted.sort_by(f64::total_cmp);
    match def.stat {
        CrossStat::Mean => {
            let v1: f64 = ws.iter().sum();
            xs.iter().zip(&ws).map(|(x, w)| x * w).sum::<f64>() / v1
        }
        CrossStat::Std => {
            let v1: f64 = ws.iter().sum();
            let v2: f64 = ws.iter().map(|w| w * w).sum();
            let m = xs.iter().zip(&ws).map(|(x, w)| x * w).sum::<f64>() / v1;
            let m2: f64 = xs.iter().zip(&ws).map(|(x, w)| w * (x - m) * (x - m)).sum();
            let var = if def.bias {
                m2 / v1
            } else {
                m2 / v1 * v1 * v1 / (v1 * v1 - v2)
            };
            var.sqrt()
        }
        CrossStat::Rank => {
            if r.x.is_nan() {
                return f64::NAN;
            }
            // A member where the row is its group's carried row.
            let member = !r.zero && members.contains(&i);
            let (below, above) = (
                xs.iter().filter(|&&v| v < r.x).count(),
                xs.iter().filter(|&&v| v > r.x).count(),
            );
            let eq = xs.iter().filter(|&&v| v == r.x).count();
            let e = (eq + usize::from(!member)) as f64;
            let l = if def.descending { above } else { below } as f64;
            let mut distinct = sorted.clone();
            distinct.dedup();
            let d = if def.descending {
                distinct.iter().filter(|&&v| v > r.x).count()
            } else {
                distinct.iter().filter(|&&v| v < r.x).count()
            } as f64;
            match def.rank {
                RankMethod::Average => l + (e + 1.0) / 2.0,
                RankMethod::Min => l + 1.0,
                RankMethod::Max => l + e,
                RankMethod::Dense => d + 1.0,
                RankMethod::Ordinal => unreachable!(),
            }
        }
        CrossStat::Quantile => {
            assert_eq!(def.interpolation, Interp::Linear);
            let h = (n as f64 - 1.0) * def.quantile;
            let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
            let (a, b) = (sorted[lo], sorted[hi]);
            if a == b {
                a
            } else {
                (h - lo as f64) * (b - a) + a
            }
        }
        CrossStat::Min => sorted[0],
        CrossStat::Max => sorted[n - 1],
        CrossStat::Ref => unreachable!(),
    }
}

/// Every row's every operator against the definition; the core's check
/// after every row, and its state round-tripped to the byte.
#[test]
fn a_carried_cross_section_is_each_groups_latest_row() {
    let defs = defs();
    let cfg = ClockCfg {
        gap_cap: GAP_CAP,
        ..ClockCfg::default()
    };
    let mut core = Windows::with_cross(Vec::new(), Vec::new(), defs.clone(), cfg).unwrap();
    core.set_grouped(true);
    let mut s = 3u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut rows: Vec<Fed> = Vec::new();
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); defs.len()];
    let mut t = 0.0;
    let mut zero_rows = 0;
    while t < 120.0 {
        let n = 1 + (next() * 5.0) as usize;
        for _ in 0..n {
            let g = (next() * 8.0) as usize;
            // Small whole values, so ranks tie; a missing value and a zero
            // weight now and then.
            let x = if next() < 0.1 {
                f64::NAN
            } else {
                (next() * 6.0).floor() - 2.0 + 0.25
            };
            let w = if next() < 0.1 { 0.0 } else { 0.5 + next() };
            let gi = core.group(Some(&format!("g{g}")));
            core.push(&RowIn {
                group: gi,
                clock: Some(ClockValue::F64(t)),
                session: None,
                values: &[x, w],
                accept: true,
                lists: &[],
            })
            .unwrap();
            rows.push(Fed {
                t,
                g,
                x,
                w,
                zero: false,
            });
            if next() < 0.15 {
                // A zero-weight row of an existing group, at the stamp or
                // just after it.
                let tz = if next() < 0.5 { t } else { t + 0.5 };
                let xz = (next() * 6.0).floor() - 2.0 + 0.25;
                core.push_zero_weight(
                    Some(gi),
                    &ZeroRowIn {
                        clock: Some(ClockValue::F64(tz)),
                        session: None,
                        values: &[xz, 1.0],
                        lists: &[],
                    },
                );
                rows.push(Fed {
                    t: tz,
                    g,
                    x: xz,
                    w: 0.0,
                    zero: true,
                });
                zero_rows += 1;
            }
            core.check().unwrap();
            let bytes = rmp_serde::to_vec_named(&core).unwrap();
            let back: Windows = rmp_serde::from_slice(&bytes).unwrap();
            back.check().unwrap();
            assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
            // Go on from the loaded copy half the time: the rebuilt sums
            // and trees read as the kept ones do.
            if next() < 0.5 {
                core = back;
            }
            for (o, col) in core.drain().values.iter().enumerate() {
                out[o].extend(col);
            }
        }
        // Mostly one step; now and then a few, and once a break.
        t += if (59.0..60.0).contains(&t) {
            GAP_CAP + 2.0
        } else if next() < 0.2 {
            1.0 + (next() * 3.0).floor()
        } else {
            1.0
        };
    }
    for (o, col) in core.finish().values.iter().enumerate() {
        out[o].extend(col);
    }
    assert!(zero_rows > 20, "{zero_rows}");
    assert_eq!(out[0].len(), rows.len());
    let mut read = 0;
    for (o, def) in defs.iter().enumerate() {
        for i in 0..rows.len() {
            let (got, want) = (out[o][i], expected(def, &rows, i));
            let same = match def.stat {
                CrossStat::Mean | CrossStat::Std => {
                    (got.is_nan() && want.is_nan())
                        || (got - want).abs() <= 1e-12 * want.abs().max(1.0)
                }
                _ => got.to_bits() == want.to_bits(),
            };
            assert!(
                same,
                "operator {o} ({:?}, {:?}) row {i} at {}: {got} against {want}",
                def.stat, def.closed, rows[i].t
            );
            read += usize::from(!want.is_nan());
        }
    }
    assert!(read > rows.len() * defs.len() / 2, "{read}");
}

/// A state whose carried entries are not a carried cross-section is
/// refused at its check: a group twice, a value it could not have taken,
/// rows out of order, a value the open stamp does not read.
#[test]
fn a_state_that_is_not_a_carried_cross_section_is_refused() {
    let defs = vec![carried(CrossStat::Mean, CrossClosed::Left, Some(5.0))];
    let cfg = ClockCfg {
        gap_cap: GAP_CAP,
        ..ClockCfg::default()
    };
    let mut core = Windows::with_cross(Vec::new(), Vec::new(), defs, cfg).unwrap();
    core.set_grouped(true);
    for (t, g, x) in [
        (0.0, "a", 1.0),
        (1.0, "b", 2.0),
        (2.0, "c", 3.0),
        (3.0, "a", 4.0),
    ] {
        let gi = core.group(Some(g));
        core.push(&RowIn {
            group: gi,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[x],
            accept: true,
            lists: &[],
        })
        .unwrap();
    }
    core.check().unwrap();
    let mutate = |f: &dyn Fn(&mut std::collections::VecDeque<carry::Entry>)| -> String {
        let mut bad = core.clone();
        let c = bad.cross.as_mut().unwrap().carry[0].as_mut().unwrap();
        f(&mut c.entries);
        bad.check().unwrap_err()
    };
    // a, b and c carried; the open stamp's row of a waits.
    let e = mutate(&|es| {
        let first = es[0];
        es.push_back(first);
    });
    assert!(e.contains("twice") || e.contains("order"), "{e}");
    let e = mutate(&|es| es[0].x = 1e300);
    assert!(e.contains("could not have taken"), "{e}");
    let e = mutate(&|es| es.swap(0, 1));
    assert!(e.contains("order"), "{e}");
    let e = mutate(&|es| es[0].stamp = ClockValue::F64(-10.0));
    assert!(e.contains("does not read") || e.contains("order"), "{e}");
}

/// A clock restart under every cross form, `"right"` and `"left"`, carried
/// and not: three groups a stamp holding 30, 10 and 20, the clock stepping
/// back past `restart_after_step_back` once. The restart row opens its own
/// stamp, so it reads what the other rows of its stamp read (the mean 20,
/// the ranks 3, 1, 2), the stamp before it read nothing under `"left"`,
/// every row is drained as its stamp closes, and the state checks and loads
/// at every row. The restart row once opened no stamp: it read null, its
/// stamp's ranks were shifted by a row, every later row waited for the end
/// of the input, and every state saved after it was refused at its load.
#[test]
fn a_clock_restart_opens_the_restart_rows_stamp() {
    let mut defs = Vec::new();
    for carry in [false, true] {
        for closed in [CrossClosed::Right, CrossClosed::Left] {
            for stat in [CrossStat::Mean, CrossStat::Rank] {
                defs.push(CrossDef {
                    carry,
                    max_age: None,
                    ..carried(stat, closed, None)
                });
            }
        }
    }
    let cfg = ClockCfg {
        gap_cap: GAP_CAP,
        on_clock_reset: rheon_core::OnClockReset::ResetState,
        min_backwards_jump: 0.5,
        ..ClockCfg::default()
    };
    let mut core = Windows::with_cross(Vec::new(), Vec::new(), defs.clone(), cfg).unwrap();
    core.set_grouped(true);
    let stamps: Vec<f64> = (0..6).map(f64::from).chain((0..6).map(f64::from)).collect();
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); defs.len()];
    let mut fed = 0;
    for &t in &stamps {
        for (g, x) in [(0, 30.0), (1, 10.0), (2, 20.0)] {
            let gi = core.group(Some(&format!("g{g}")));
            core.push(&RowIn {
                group: gi,
                clock: Some(ClockValue::F64(t)),
                session: None,
                values: &[x, 1.0],
                accept: true,
                lists: &[],
            })
            .unwrap();
            fed += 1;
            core.check().unwrap();
            let bytes = rmp_serde::to_vec_named(&core).unwrap();
            let back: Windows = rmp_serde::from_slice(&bytes).unwrap();
            back.check().unwrap();
            core = back;
            let drained = core.drain();
            for (o, col) in drained.values.iter().enumerate() {
                out[o].extend(col);
            }
            // Nothing waits past its stamp: at most the open stamp's rows.
            assert!(
                fed - out[0].len() <= 3,
                "{} rows held at {t}",
                fed - out[0].len()
            );
        }
    }
    for (o, col) in core.finish().values.iter().enumerate() {
        out[o].extend(col);
    }
    for (o, def) in defs.iter().enumerate() {
        assert_eq!(out[o].len(), stamps.len() * 3);
        for (s, &t) in stamps.iter().enumerate() {
            // The first stamp of each run has no stamp before it, and the
            // stamp open at the restart is discarded: its `"right"` values,
            // read as it closes, are not read.
            let first = s == 0 || s == 6;
            let got = &out[o][3 * s..3 * s + 3];
            let want: [f64; 3] = match (def.stat, def.closed) {
                (_, CrossClosed::Right) if s == 5 => [f64::NAN; 3],
                (CrossStat::Mean, CrossClosed::Right) => [20.0; 3],
                (CrossStat::Rank, CrossClosed::Right) => [3.0, 1.0, 2.0],
                _ if first => [f64::NAN; 3],
                (CrossStat::Mean, CrossClosed::Left) => [20.0; 3],
                // Each row in its group's place among the stamp before's.
                (CrossStat::Rank, CrossClosed::Left) if def.carry => [3.0, 1.0, 2.0],
                // The stamp form ranks the row beside the stamp before's
                // three values.
                (CrossStat::Rank, CrossClosed::Left) => [3.5, 1.5, 2.5],
                _ => unreachable!(),
            };
            for (g, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "operator {o} ({:?}, {:?}, carry {}) stamp {s} at {t} group {g}: {a} against {b}",
                    def.stat,
                    def.closed,
                    def.carry
                );
            }
        }
    }
}
