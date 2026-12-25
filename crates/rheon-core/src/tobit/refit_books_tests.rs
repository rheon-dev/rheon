//! `tobit`'s start keeps books on the rows it buffers: their effective
//! weights, which kinds they are, what the exact ones among them weigh, and
//! when the next try is due. Each is held here against the rows fed.

use super::super::tests::{cfg, normal};
use super::super::{Tobit, TobitCfg};
use super::fit;
use crate::{Decay, OnlineModel};

/// The held rows as `(features, kind, effective weight)`.
fn held(m: &Tobit) -> Vec<(Vec<f64>, f64, f64)> {
    let d = m.cfg.design();
    let width = d.width();
    let s = &m.start[0];
    s.rows
        .chunks_exact(width)
        .map(|r| (r[..d.nf].to_vec(), r[width - 2], r[width - 1] * s.decay))
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs()
}

fn decayed(c: TobitCfg, half_life: f64) -> TobitCfg {
    TobitCfg {
        decay: Decay::Halflife(half_life),
        ..c
    }
}

/// A buffer of rows all censored on one side has no maximum, and its tries
/// come at doublings. The first rows of another kind make it worth trying at
/// every row again, so a stream leaving its limit starts within
/// `max(2(k + 2), 16)` rows, not at the next doubling: on either side, with
/// no decay to forget the old rows.
#[test]
fn a_stream_leaving_a_one_sided_limit_is_tried_at_every_row_again() {
    for right in [false, true] {
        let (lo, hi) = if right {
            (None, Some(0.0))
        } else {
            (Some(0.0), None)
        };
        let mut m = Tobit::new(cfg(1, lo, hi)).unwrap();
        let mut s = 91_u64;
        for _ in 0..200 {
            m.step(&[normal(&mut s)], &[Some(0.0)], 1.0, 1.0);
        }
        assert!(!m.started(0), "right {right}");
        let side = if right { -1.0 } else { 1.0 };
        let mut took = None;
        for i in 1..=40 {
            let x = normal(&mut s);
            let y = side * (1.0 + 0.5 * x + 0.3 * normal(&mut s)).max(0.1);
            m.step(&[x], &[Some(y)], 1.0, 1.0);
            if m.started(0) {
                took = Some(i);
                break;
            }
        }
        assert!(took.is_some_and(|n| n <= 16), "right {right}: {took:?}");
    }
}

/// Before a fit the buffer is tried at every learned row from `k + 2` to
/// `max(2(k + 2), 16)`, then at each doubling of that. A row of another kind
/// that comes before the first try moves no part of that schedule.
#[test]
fn a_new_kind_before_the_first_try_moves_no_try() {
    let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
    // A constant feature: never identified, so every try fails.
    for i in 0..40 {
        let y = if i == 0 {
            0.0
        } else {
            1.0 + 0.1 * f64::from(i)
        };
        m.step(&[1.0], &[Some(y)], 1.0, 1.0);
    }
    assert!(!m.started(0));
    let tried: Vec<u32> = m.tried.iter().map(|t| t.rows).collect();
    let want: Vec<u32> = (3..=16).chain([32]).collect();
    assert_eq!(tried, want);
}

/// A null target under a gap ages the buffer past what its running factor
/// holds (`2⁻⁵⁰⁰`): the weights are folded into the rows, each still `w` by
/// its age, the factor is 1 again, and the kinds held are the rows'.
#[test]
fn a_gap_that_rewrites_the_weights_keeps_every_row() {
    let mut m = Tobit::new(decayed(cfg(1, Some(0.0), None), 1.0)).unwrap();
    for i in 0..3 {
        m.step(&[f64::from(i)], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(m.start[0].held_kinds, 2);
    m.step(&[9.0], &[None], 500.0, 1.0);
    assert_eq!(m.start[0].decay, 1.0);
    assert_eq!(m.start[0].held_kinds, 2);
    let rows = held(&m);
    assert_eq!(rows.len(), 3);
    for (i, (x, kind, w)) in rows.iter().enumerate() {
        let want = 0.5_f64.powi(500 + 2 - i as i32);
        assert_eq!((x[0], *kind), (i as f64, fit::LEFT));
        assert!(close(*w, want), "row {i}: {w} {want}");
    }
}

/// A weight that the running factor cannot hold (`w / decay` past `1e300`)
/// folds the factor into the rows first. A row whose weight that rounds to 0
/// leaves, the rows after it close up, and the exact rows' weights are
/// counted again from the rows left. Four features keep the buffer under the
/// `k + 2` rows a try needs, so nothing else touches it.
#[test]
fn a_rewrite_that_loses_a_row_counts_the_rows_left() {
    let fresh = || Tobit::new(decayed(cfg(4, Some(0.0), None), 1.0)).unwrap();
    let take = |m: &mut Tobit, i: f64, y: f64, w: f64| {
        m.step(&[i, 1.0, 1.0, 1.0], &[Some(y)], 0.0, w);
    };
    let mut m = fresh();
    take(&mut m, 0.0, 1.5, 1e-80);
    take(&mut m, 1.0, 0.0, 1.0);
    take(&mut m, 2.0, 2.5, 2.0);
    // No state a stream builds has so small a factor: it stays above 1e-150.
    m.start[0].decay = 1e-250;
    take(&mut m, 3.0, 0.0, 1e80);
    assert_eq!(m.start[0].decay, 1.0);
    let got: Vec<(f64, f64, f64)> = held(&m).iter().map(|(x, k, w)| (x[0], *k, *w)).collect();
    let want = [
        (1.0, fit::LEFT, 1e-250),
        (2.0, fit::EXACT, 2e-250),
        (3.0, fit::LEFT, 1e80),
    ];
    assert_eq!(got.len(), 3, "{got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(g.0 == w.0 && g.1 == w.1 && close(g.2, w.2), "{got:?}");
    }
    assert!(close(m.exact_w[0], 2e-250), "{}", m.exact_w[0]);
    // `w2` is `(2e-250)²`, which no double holds.
    assert_eq!(m.exact_w2[0], 0.0);

    // With the only exact row lost, nothing is left of its weight.
    let mut m = fresh();
    take(&mut m, 0.0, 1.5, 1e-80);
    take(&mut m, 1.0, 0.0, 1.0);
    m.start[0].decay = 1e-250;
    take(&mut m, 2.0, 0.0, 1e80);
    assert_eq!(m.start[0].held(7), 2);
    assert_eq!((m.exact_w[0], m.exact_w2[0]), (0.0, 0.0));
}

/// `w / decay` past `1e300` is rewritten though a double still holds it.
#[test]
fn a_stored_weight_past_1e300_rewrites_the_factor() {
    let mut m = Tobit::new(decayed(cfg(1, Some(0.0), None), 1.0)).unwrap();
    m.step(&[0.0], &[Some(0.0)], 0.0, 1.0);
    m.start[0].decay = 1e-250;
    m.step(&[1.0], &[Some(0.0)], 0.0, 1e52);
    assert_eq!(m.start[0].decay, 1.0);
    assert_eq!(held(&m)[1].2, 1e52);
}

/// Under decay, after every row: the buffer holds the newest rows, each at
/// `w` by its age, every one still worth a rounding of their total among
/// them, and `exact_w`, `exact_w2` and the kinds held are those rows'.
#[test]
fn a_pruned_buffers_counts_are_of_the_rows_it_holds() {
    let mut m = Tobit::new(decayed(cfg(2, Some(0.0), None), 1.0)).unwrap();
    for i in 0..400_i32 {
        // Constant second feature: never identified. Exact rows end at 200.
        let y = if i < 200 && i % 3 == 0 { 1.5 } else { 0.0 };
        m.step(&[f64::from(i), 1.0], &[Some(y)], 1.0, 1.0);
        let rows = held(&m);
        let n = rows.len() as i32;
        assert!(n >= (i + 1).min(52) && n <= 70, "row {i}: {n} held");
        let (mut ex_w, mut ex_w2, mut kinds) = (0.0, 0.0, 0);
        for (at, (x, kind, w)) in (i + 1 - n..).zip(&rows) {
            assert_eq!(x[0], f64::from(at), "row {i}");
            assert!(close(*w, 0.5_f64.powi(i - at)), "row {i}: {w}");
            if *kind == fit::EXACT {
                assert!(at < 200 && at % 3 == 0, "row {i}: {at} exact");
                ex_w += w;
                ex_w2 += w * w;
                kinds |= 1;
            } else {
                assert_eq!(*kind, fit::LEFT, "row {i}");
                kinds |= 2;
            }
        }
        if ex_w == 0.0 {
            assert_eq!((m.exact_w[0], m.exact_w2[0]), (0.0, 0.0), "row {i}");
        } else {
            assert!(close(m.exact_w[0], ex_w), "row {i}");
            assert!(close(m.exact_w2[0], ex_w2), "row {i}");
        }
        assert_eq!(m.start[0].held_kinds, kinds, "row {i}");
    }
    assert!(!m.started(0));
    // The exact rows are long gone.
    assert_eq!((m.exact_w[0], m.start[0].held_kinds), (0.0, 2));
}

/// A buffer at its room with no fit drops its oldest rows, and its sums are
/// then those of the rows left, at their decayed weights.
#[test]
fn a_drop_at_the_room_counts_the_rows_left_at_their_decayed_weights() {
    let base = decayed(cfg(2, Some(0.0), None), 1000.0);
    let width = base.design().width();
    let c = TobitCfg {
        max_state_bytes: Some(base.fixed_bytes().unwrap() + 64 * width as u64 * 8),
        ..base
    };
    let mut m = Tobit::new(c).unwrap();
    m.set_min_weight_kish(true);
    assert_eq!(m.cfg.room_rows(), 64);
    let mut dropped = 0;
    for i in 0..200_u32 {
        let y = if i % 3 == 0 { 1.5 } else { 0.0 };
        let w = 1.0 + f64::from(i % 2);
        m.step(&[f64::from(i), 1.0], &[Some(y)], 1.0, w);
        if m.start[0].dropped == dropped {
            continue;
        }
        dropped = m.start[0].dropped;
        let rows = held(&m);
        let (mut all, mut all2, mut ex, mut ex2, mut kinds) = (0.0, 0.0, 0.0, 0.0, 0);
        for (x, kind, w_eff) in &rows {
            let at = x[0] as u32;
            let want = (1.0 + f64::from(at % 2)) * 0.5_f64.powf(f64::from(i - at) / 1000.0);
            assert!((w_eff - want).abs() <= 1e-12 * want, "row {i}");
            all += w_eff;
            all2 += w_eff * w_eff;
            if *kind == fit::EXACT {
                ex += w_eff;
                ex2 += w_eff * w_eff;
                kinds |= 1;
            } else {
                kinds |= 2;
            }
        }
        assert!(close(m.w_target[0], all), "row {i}");
        assert!(close(m.w2[0], all2), "row {i}");
        assert!(close(m.exact_w[0], ex), "row {i}");
        assert!(close(m.exact_w2[0], ex2), "row {i}");
        assert_eq!(m.start[0].held_kinds, kinds, "row {i}");
        let mut kish = Vec::new();
        assert!(m.target_kish_into(&mut kish));
        assert!(close(kish[0], all * all / all2), "row {i}: {}", kish[0]);
    }
    assert!(dropped >= 32, "{dropped}");
}

/// The first fit of a decayed buffer is its rows' weighted maximum however
/// small the running factor has grown: 1,600 rows at the limit under a
/// half-life of 4 put it near `2⁻⁴⁰⁰`. The Newton decrement `S'H⁻¹S` at the
/// fit taken is a rounding of the rows' weight.
#[test]
fn a_fit_taken_under_a_tiny_running_factor_is_at_its_maximum() {
    let mut m = Tobit::new(decayed(cfg(1, Some(0.0), None), 4.0)).unwrap();
    let mut s = 93_u64;
    for _ in 0..1600 {
        m.step(&[normal(&mut s)], &[Some(0.0)], 1.0, 1.0);
    }
    assert!(!m.started(0));
    for _ in 0..60 {
        let x = normal(&mut s);
        let y = (1.0 + 0.5 * x + normal(&mut s)).max(0.0);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
        if m.started(0) {
            break;
        }
    }
    assert!(m.started(0) && !m.start[0].done);
    assert!(m.start[0].decay < 1e-100, "{}", m.start[0].decay);
    let width = m.cfg.design().width();
    let psi = m.psi[0].clone();
    let theta = psi[2];
    let (mut score, mut info, mut total) = ([0.0; 3], [0.0; 9], 0.0);
    for r in m.start[0].rows.chunks_exact(width) {
        let (x, t, kind, w) = (r[0], r[1], r[2], r[3] * m.start[0].decay);
        let w_t = [1.0, x, -t];
        let e = theta * t - psi[0] - psi[1] * x;
        let (g, c) = if kind == fit::EXACT {
            (e, 1.0)
        } else {
            let phi = (-0.5 * e * e).exp() / std::f64::consts::TAU.sqrt();
            let lambda = phi / crate::special::norm_cdf(e);
            (-lambda, lambda * (e + lambda))
        };
        for a in 0..3 {
            score[a] += w * g * w_t[a];
            for b in 0..3 {
                info[3 * a + b] += w * c * w_t[a] * w_t[b];
            }
        }
        if kind == fit::EXACT {
            score[2] += w / theta;
            info[8] += w / (theta * theta);
        }
        total += w;
    }
    let step = crate::oracle::solve(&info, &score);
    let decrement: f64 = score.iter().zip(&step).map(|(a, b)| a * b).sum();
    assert!(
        (0.0..=1e-10 * total).contains(&decrement),
        "{decrement} of weight {total}"
    );
}

/// A slide freezes a block of a quarter of the room, the exact rows first and
/// then the oldest others. The rows left are the others, in order, at the
/// weights they had, and the kinds held are theirs.
#[test]
fn a_slide_takes_one_block_and_leaves_the_rest_as_they_were() {
    let base = cfg(1, Some(0.0), None);
    let d = base.design();
    let width = d.width();
    let c = TobitCfg {
        max_state_bytes: Some(base.fixed_bytes().unwrap() + 16 * width as u64 * 8),
        ..base
    };
    let mut m = Tobit::new(c).unwrap();
    assert_eq!(m.cfg.room_rows(), 16);
    // Rows 2 and 3 are exact; every other row is at the limit.
    for i in 0..12 {
        let (t, kind) = if i == 2 || i == 3 {
            (1.5, fit::EXACT)
        } else {
            (0.0, fit::LEFT)
        };
        m.start[0]
            .rows
            .extend_from_slice(&[f64::from(i), t, kind, 4.0]);
    }
    m.start[0].decay = 0.25;
    let left = |m: &Tobit| -> Vec<f64> { held(m).iter().map(|r| r.0[0]).collect() };
    let b = [0.5, 0.2, 1.0];
    // The block is 4: the two exact rows, then the two oldest others.
    m.slide(0, &d, &b);
    assert_eq!(left(&m), [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
    assert!(held(&m).iter().all(|r| r.2 == 1.0 && r.1 == fit::LEFT));
    assert_eq!(m.start[0].held_kinds, 2);
    assert_eq!(
        (
            m.start[0].frozen,
            m.start[0].frozen_w,
            m.start[0].frozen_exact
        ),
        (4, 4.0, 2.0)
    );
    m.slide(0, &d, &b);
    assert_eq!(left(&m), [8.0, 9.0, 10.0, 11.0]);
    assert!(held(&m).iter().all(|r| r.2 == 1.0));
    // The last block empties the buffer, and the factor starts afresh.
    m.slide(0, &d, &b);
    assert!(m.start[0].rows.is_empty());
    assert_eq!((m.start[0].decay, m.start[0].held_kinds), (1.0, 0));
    assert_eq!((m.start[0].frozen, m.start[0].frozen_w), (12, 12.0));
}

/// The exact rows' weights are counted again only where a row has left the
/// buffer: a row that only joins it adds to them, and costs no pass over the
/// rows held.
#[test]
fn a_row_that_only_joins_the_buffer_recounts_nothing() {
    let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
    // A constant feature: never identified, the buffer only grows.
    let before = super::recounts();
    for i in 0..100 {
        m.step(&[1.0], &[Some(1.0 + 0.1 * f64::from(i))], 1.0, 1.0);
    }
    assert!(!m.started(0));
    assert_eq!(m.start[0].held(4), 100);
    assert_eq!(super::recounts(), before);
}

/// The prune's cut is a share of the buffer's total, so weights of any size
/// prune alike: under a half-life of one row about 53 rows are worth a
/// rounding of the total, whether each weighs `1e-50` or `1e50`.
#[test]
fn the_prune_reads_each_weight_against_the_total() {
    for w in [1e-50, 1e50] {
        let mut m = Tobit::new(decayed(cfg(2, Some(0.0), None), 1.0)).unwrap();
        for i in 0..400_i32 {
            m.step(&[f64::from(i), 1.0], &[Some(0.0)], 1.0, w);
        }
        let n = m.start[0].held(5);
        assert!((52..=70).contains(&n), "w {w}: {n}");
    }
}

/// Rows frozen out of the buffer add their weight to the total the cut is a
/// share of; rows worth that share stay.
#[test]
fn a_prune_after_a_slide_keeps_the_rows_still_worth_their_share() {
    let mut m = Tobit::new(decayed(cfg(1, Some(0.0), None), 1.0)).unwrap();
    for i in 0..4 {
        m.start[0]
            .rows
            .extend_from_slice(&[f64::from(i), 0.0, fit::LEFT, 1e50]);
    }
    (m.start[0].frozen, m.start[0].frozen_w) = (4, 4e50);
    m.w_target[0] = 8e50;
    m.prune_negligible(0);
    assert_eq!(m.start[0].held(4), 4);
}

/// A weight the decay has rounded to 0 is a row no fit can read: it leaves,
/// also where the whole total has rounded to 0 with it.
#[test]
fn a_row_whose_weight_has_rounded_to_0_leaves() {
    let mut m = Tobit::new(decayed(cfg(1, Some(0.0), None), 1.0)).unwrap();
    m.step(&[0.0], &[Some(1.5)], 1.0, 1e-100);
    // Folded into the row: `1e-100 · 2⁻⁵³¹`.
    m.step(&[0.0], &[None], 531.0, 1.0);
    assert_eq!(m.start[0].held(4), 1);
    assert!(m.start[0].rows[3] > 0.0);
    // Held by the running factor, `2⁻⁴⁹⁵`: the product is 0.
    m.step(&[0.0], &[None], 495.0, 1.0);
    assert_eq!(m.w_target[0], 0.0);
    assert!(m.start[0].rows.is_empty());
    assert_eq!((m.start[0].decay, m.start[0].held_kinds), (1.0, 0));
    assert_eq!((m.exact_w[0], m.exact_w2[0]), (0.0, 0.0));
}
