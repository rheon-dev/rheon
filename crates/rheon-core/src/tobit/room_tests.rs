//! A buffer at its room: the fit it takes over the frozen rows and the held
//! ones together, the commit on the replay alone once it slides, and the
//! shedding of rows past a smaller room.

#![allow(clippy::needless_range_loop)]

use super::tests::{cfg, stream};
use super::*;
use crate::OnlineModel;

/// A cap whose room is `rows` rows of one target of two features.
fn cap_of_rows(rows: u64) -> u64 {
    let c = cfg(2, Some(0.0), None);
    // A row of two features, its `t`, censoring and weight.
    c.fixed_bytes().unwrap() + 8 * 5 * rows
}

/// The gradient of the sums' likelihood at `b`: the frozen rows' `h_f − G_f b
/// + n_f e_θ/θ` and each held row's score at its weight.
fn gradient(m: &Tobit, b: &[f64]) -> (Vec<f64>, f64) {
    let d = m.cfg.design();
    let (np, p, width) = (d.np(), d.p(), d.width());
    let s = &m.start[0];
    let mut g = vec![0.0; np];
    if s.frozen > 0 {
        for i in 0..np {
            let gb: f64 = (0..np)
                .map(|j| {
                    let (a, c) = (i.max(j), i.min(j));
                    s.frozen_gram[a * (a + 1) / 2 + c] * b[j]
                })
                .sum();
            g[i] = s.frozen_score[i] - gb;
        }
        g[p] += s.frozen_exact / b[p];
    }
    let mut weight = s.frozen_w;
    for row in s.rows.chunks_exact(width) {
        let (f, t, kind, v) = (
            &row[..d.nf],
            row[d.nf],
            row[d.nf + 1],
            row[width - 1] * s.decay,
        );
        let r = fit::read_row(d.zg(f, b), b[p], t, kind).unwrap();
        let mut w = vec![0.0; np];
        d.tilde(f, t, &mut w);
        for i in 0..np {
            g[i] += v * r.g * w[i];
        }
        if r.exact {
            g[p] += v / b[p];
        }
        weight += v;
    }
    (g, weight)
}

/// Once rows are frozen, a try's fit is the maximum of the frozen rows' sums
/// and the held rows together, at any size of the weights: read at the try
/// that commits, over the buffer before it and its row.
#[test]
fn a_fit_over_frozen_rows_is_the_maximum_of_both() {
    for weight in [1.0, 1e8] {
        let mut m = Tobit::new(TobitCfg {
            max_state_bytes: Some(cap_of_rows(20)),
            ..cfg(2, Some(0.0), None)
        })
        .unwrap();
        let mut last = None;
        for (x, y) in stream(2, 3000, 9, Some(0.0), None) {
            let before = m.clone();
            let tries = m.tried.len();
            m.step(&x, &[Some(y)], 1.0, weight);
            // Sliding, a try's replay alone decides (no decay, no plateau).
            if before.start[0].frozen > 0 {
                for t in &m.tried[tries..] {
                    let cut = crate::refit_rule::REPLAY_CUT;
                    assert_eq!(t.commit, t.taken && t.replay <= cut, "{t:?}");
                }
            }
            if m.start[0].done {
                last = Some((before, x, y));
                break;
            }
        }
        let (mut before, x, y) = last.expect("a commit");
        assert!(before.start[0].frozen > 0, "frozen rows");
        let (t, kind) = classify(y, 0.0, Some(0.0), None).unwrap();
        before.start[0]
            .rows
            .extend_from_slice(&[x[0], x[1], t, kind, weight]);
        let (g, held) = gradient(&before, &m.psi[0]);
        for v in &g {
            assert!(v.abs() <= 1e-7 * held, "weight {weight}: {v} of {held}");
        }
    }
}

/// A buffer too small for the leverage rule still commits once it slides, on
/// its replay alone, keeping its row count and that it reached its room.
#[test]
fn a_sliding_buffer_commits_on_its_replay() {
    let mut m = Tobit::new(TobitCfg {
        max_state_bytes: Some(cap_of_rows(20)),
        ..cfg(2, Some(0.0), None)
    })
    .unwrap();
    assert_eq!(m.cfg.room_rows(), 20);
    let mut fed = 0;
    for (x, y) in stream(2, 20_000, 4, Some(0.0), None) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        fed += 1;
        if m.start[0].done {
            break;
        }
    }
    let status = m.refit_status()[0];
    assert!(status.done, "no commit in {fed} rows");
    assert_eq!(status.learned, fed);
    assert!(status.at_room);
}

/// A state loaded under a smaller cap sheds its oldest rows until they fit
/// its room: with a fit, into the frozen sums; without one, dropped. A try
/// that already made room sheds no more.
#[test]
fn rows_past_a_smaller_room_are_shed() {
    // All at the limit: no fit, the buffer only holds and drops.
    let mut waiting = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    for (x, _) in stream(2, 300, 2, Some(0.0), None) {
        waiting.step(&x, &[Some(0.0)], 1.0, 1.0);
    }
    let width = waiting.cfg.design().width();
    let held = |m: &Tobit| m.start[0].rows.len() / width;
    assert!(!waiting.started(0) && held(&waiting) == 300);
    for room in [20u64, 100, 241, 299] {
        let mut m = waiting.clone();
        m.set_state_cap(Some(cap_of_rows(room)));
        assert_eq!(u64::from(m.cfg.room_rows()), room);
        m.step(&[0.1, 0.2], &[Some(0.0)], 1.0, 1.0);
        let block = u64::from(crate::refit_rule::slide_block(m.cfg.room_rows()));
        let n = held(&m) as u64;
        assert!(
            n <= room && n > room.saturating_sub(block),
            "room {room}: {n}"
        );
    }
    // A room one block short of the rows: the try's drop leaves exactly the
    // room, and nothing more goes.
    let room = (20..300u32)
        .find(|&r| r + crate::refit_rule::slide_block(r) == 301)
        .unwrap();
    let mut m = waiting.clone();
    m.set_state_cap(Some(cap_of_rows(u64::from(room))));
    m.step(&[0.1, 0.2], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(held(&m), room as usize);
}

/// Sums with no factor leave the fit where it was and count one failure each
/// time.
#[test]
fn sums_with_no_factor_count_a_failure_each_time() {
    let mut m = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    for (x, y) in stream(2, 100, 6, Some(0.0), None) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.started(0));
    let (psi, failures) = (m.psi[0].clone(), m.solve_failures());
    m.gram[0].iter_mut().for_each(|v| *v = 0.0);
    for n in 1..=3 {
        m.solve(0);
        assert_eq!(m.solve_failures(), failures + n);
        assert_eq!(m.psi[0], psi);
        assert!(!m.work.fac_ok[0]);
    }
}
