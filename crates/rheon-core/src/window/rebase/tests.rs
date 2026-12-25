use super::super::{truncated, truncated_diag};
use super::*;
use crate::{Cadence, Decay, WindowBudget};

/// Both marks, from both sides.
#[test]
fn a_loss_is_told_at_its_two_marks() {
    let up = |v: f64| f64::from_bits(v.to_bits() + 1);
    let half = 2f64.powi(26);
    assert_eq!(loss(half, 1.0, 100), Loss::None);
    assert_eq!(loss(up(half), 1.0, 100), Loss::Half);
    // Under 64 rows the subtraction's own rounding counts for 64.
    for (rows, n) in [(0, 64.0), (64, 64.0), (65, 65.0), (1000, 1000.0)] {
        let floor = n * f64::EPSILON * 8.0;
        assert_eq!(loss(8.0, floor, rows), Loss::All, "{rows}");
        assert_eq!(loss(8.0, up(floor), rows), Loss::Half, "{rows}");
    }
    assert_eq!(loss(1.0, 0.0, 10), Loss::All);
    assert_eq!(loss(0.0, 0.0, 10), Loss::None);
    for not in [f64::NAN, f64::INFINITY] {
        assert_eq!(loss(not, 1.0, 10), Loss::None);
    }
    assert_eq!(loss(1.0, f64::NAN, 10), Loss::None);
    assert!(Loss::None < Loss::Half && Loss::Half < Loss::All);
}

#[test]
fn a_weight_left_is_none_at_a_rounding_of_the_whole() {
    assert_eq!(weight_left(3.0, 1.0), 2.0);
    assert_eq!(weight_left(1e12, 1e12 - 1.0), 0.0);
    assert_eq!(weight_left(1e12, 1e12 - 1.5), 1.5);
    assert_eq!(weight_left(f64::INFINITY, 1.0), 0.0);
    assert_eq!(shares(4.0, 3.0), Some((3.0, 4.0)));
    assert_eq!(shares(4.0, 4.0), None);
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

type Row = ([f64; 3], f64);

/// Rows at a level, their third feature held at one value from row 30 on.
fn rows(n: usize) -> Vec<Row> {
    let mut s = 7u64;
    (0..n)
        .map(|i| {
            let x = [lcg(&mut s), 100.0 + lcg(&mut s), lcg(&mut s)];
            let x = if i < 30 { x } else { [x[0], x[1], 0.7] };
            (x, 1.5 + lcg(&mut s))
        })
        .collect()
}

/// The rows' weight, means, co-moments and squared weights, each row decayed
/// by `lam` a row to the last, by the definition.
fn direct(rows: &[Row], lam: f64) -> (f64, Vec<f64>, Vec<f64>, f64) {
    let w: Vec<f64> = (0..rows.len())
        .map(|i| rows[i].1 * lam.powi((rows.len() - 1 - i) as i32))
        .collect();
    let sum: f64 = w.iter().sum();
    let mean = |f: &dyn Fn(&[f64; 3]) -> f64| {
        rows.iter().zip(&w).map(|(r, w)| w * f(&r.0)).sum::<f64>() / sum
    };
    let m: Vec<f64> = (0..3).map(|i| mean(&|x| x[i])).collect();
    let c = (0..3)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .map(|(i, j)| mean(&|x| (x[i] - m[i]) * (x[j] - m[j])))
        .collect();
    (sum, m, c, w.iter().map(|w| w * w).sum())
}

fn near(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-11 * w.abs().max(1.0), "{what}: {g} {w}");
    }
}

/// A snapshot less an earlier one holds the rows between them, as their
/// definition has them, in full and on the diagonal; and nothing where no
/// row lies between.
#[test]
fn a_snapshot_less_an_earlier_one_is_of_the_rows_between() {
    let all = rows(60);
    let mut work = TruncWork::default();
    for lam in [1.0, 0.97] {
        let mut cov = EwCov::new(3);
        cov.keep_square_lo();
        let mut taken = Vec::new();
        for (x, w) in &all {
            taken.push(Moments::of(&cov, 1.0));
            cov.update(x, lam, *w);
        }
        for (then, now) in [(0, 20), (12, 13), (12, 59), (31, 50)] {
            let f = lam.powi((now - then) as i32);
            let want = direct(&all[then..now], lam);
            let mut got = taken[now].clone();
            got.less(&taken[then], f, &mut work);
            let what = format!("{then}..{now} at {lam}");
            near(&[got.w, got.q.unwrap()], &[want.0, want.3], &what);
            near(&got.m, &want.1, &what);
            near(got.c.packed(), &want.2, &what);
            assert_eq!((got.rows, got.ql), (Some(now as u64), Some(0.0)));

            let mut diag = DiagMoments::of_full(&taken[now]);
            diag.less(&DiagMoments::of_full(&taken[then]), f, &mut work);
            assert_eq!((diag.w, diag.q, diag.rows), (got.w, got.q, got.rows));
            assert_eq!((&diag.m, diag.ql), (&got.m, got.ql));
            for (i, v) in diag.v.iter().enumerate() {
                assert_eq!(*v, got.c.get(3, i, i), "{what}");
            }
        }
        let mut itself = taken[40].clone();
        itself.less(&taken[40], 1.0, &mut work);
        assert_eq!((itself.w, itself.q), (0.0, Some(0.0)));
        assert!(itself.m.iter().chain(itself.c.packed()).all(|v| *v == 0.0));
        assert_eq!(itself.rows, Some(40));
        let mut diag = DiagMoments::of_full(&taken[40]);
        diag.less(&DiagMoments::of_full(&taken[40]), 1.0, &mut work);
        assert_eq!((diag.w, diag.q), (0.0, Some(0.0)));
        assert!(diag.m.iter().chain(&diag.v).all(|v| *v == 0.0));
    }
}

/// A rebuilt accumulator and ring read, at the edge they stand at to the bit
/// and at every later one to rounding, what they read before; the ring
/// counts its bytes as it did, and the next rows go on alike.
#[test]
fn a_rebuilt_ring_reads_the_same_windows() {
    let all = rows(90);
    for h in [f64::INFINITY, 15.0] {
        let decay = Decay::Halflife(h);
        let lam = decay.factor(1.0);
        let mut cov = EwCov::new(3);
        let mut ring =
            Snapshots::<Moments>::with_cadence(25.0, Cadence::of(None, Some(1))).unwrap();
        ring.set_budget(Some(WindowBudget::Refuse(1.0)));
        let mut clock = 0.0;
        for (x, w) in &all[..60] {
            ring.learn_decayed(&mut clock, 1.0, &[lam], || Moments::of(&cov, lam));
            cov.update(x, lam, *w);
        }
        let (mut cov2, mut ring2, mut clock2) = (cov.clone(), ring.clone(), clock);
        let view = |cov: &EwCov, ring: &Snapshots<Moments>, clock| {
            let (f, old) = ring.cut(clock, decay, 0).unwrap();
            truncated(cov, old, f).unwrap()
        };
        let before = view(&cov, &ring, clock);
        cov2.stand_on(&before);
        let mut work = TruncWork::default();
        ring2.rebase(&[decay], |edge, s, f| s.less(edge, f[0], &mut work));
        assert_eq!((ring.len(), ring.bytes()), (ring2.len(), ring2.bytes()));
        assert_eq!(ring.limit.held, ring2.limit.held);
        assert_eq!(ring2.boundary().unwrap().1.w, 0.0);
        let after = view(&cov2, &ring2, clock2);
        assert_eq!(after.means(), before.means());
        assert_eq!(after.comoments().packed(), before.comoments().packed());
        assert_eq!(after.n_eff(), before.n_eff());
        assert_eq!(after.n_kish(), before.n_kish());
        for (x, w) in &all[60..] {
            ring.learn_decayed(&mut clock, 1.0, &[lam], || Moments::of(&cov, lam));
            cov.update(x, lam, *w);
            ring2.learn_decayed(&mut clock2, 1.0, &[lam], || Moments::of(&cov2, lam));
            cov2.update(x, lam, *w);
            let (a, b) = (view(&cov, &ring, clock), view(&cov2, &ring2, clock2));
            near(b.means(), a.means(), "means");
            near(b.comoments().packed(), a.comoments().packed(), "co-moments");
            near(
                &[b.n_eff(), b.n_kish().unwrap()],
                &[a.n_eff(), a.n_kish().unwrap()],
                "weights",
            );
            // The third feature is held from row 30, which its run still says.
            assert_eq!(b.var(2), 0.0);
        }
    }
}

/// A feature whose spread the edge would take is told, live and on the
/// diagonal; one its run says is held is not.
#[test]
fn a_held_feature_loses_nothing() {
    let (mut full, mut diag) = (
        EwCov::new(2),
        EwCovDiag::with_precision_prior(2, 1.0).unwrap(),
    );
    let mut s = 3u64;
    let step = |full: &mut EwCov, diag: &mut EwCovDiag, x: [f64; 2]| {
        full.update(&x, 1.0, 1.0);
        diag.update(&x, 1.0, 1.0);
    };
    for _ in 0..20 {
        step(&mut full, &mut diag, [lcg(&mut s), 1e9 * lcg(&mut s)]);
    }
    let old = (Moments::of(&full, 1.0), DiagMoments::of(&diag, 1.0));
    let both = |full: &EwCov, diag: &EwCovDiag| {
        let l = moments_loss(full, &old.0, 1.0);
        assert_eq!(diag_loss(diag, &old.1, 1.0), l);
        l
    };
    assert_eq!(both(&full, &diag), Loss::None, "no row since");
    for _ in 0..10 {
        step(&mut full, &mut diag, [lcg(&mut s), 5.0]);
    }
    assert_eq!(both(&full, &diag), Loss::None);
    step(&mut full, &mut diag, [lcg(&mut s), 5.5]);
    assert_eq!(both(&full, &diag), Loss::All);
    step(&mut full, &mut diag, [lcg(&mut s), 1e5]);
    assert_eq!(both(&full, &diag), Loss::Half);
    step(&mut full, &mut diag, [lcg(&mut s), 1e9]);
    assert_eq!(both(&full, &diag), Loss::None);
    let view = truncated(&full, &old.0, 1.0).unwrap();
    assert_eq!(
        truncated_diag(&diag, &old.1, 1.0).unwrap().var(1),
        view.var(1)
    );
}

/// A window that starts over holds the next row alone, whatever its cadence.
#[test]
fn a_window_starts_over_from_the_next_row() {
    let mut ring = Snapshots::<super::super::Bytes>::new(100.0, 7).unwrap();
    let mut clock = 0.0;
    for i in 0..20 {
        ring.learn(&mut clock, 1.0, || super::super::Bytes(i));
    }
    ring.start_over(clock, super::super::Bytes(99));
    assert!(ring.is_emptied());
    assert_eq!(ring.iter().map(|b| b.0).collect::<Vec<_>>(), [99]);
    ring.learn(&mut clock, 1.0, || super::super::Bytes(50));
    assert!(!ring.is_emptied());
    assert_eq!(ring.iter().map(|b| b.0).collect::<Vec<_>>(), [50]);
}

/// Where a ring is guarded no edge it comes to loses digits, on ordinary
/// rows, wild ones, a drifting level, a jump of scale and a column that
/// stops moving; and on ordinary rows it is guarded on nearly all.
#[test]
fn a_guarded_ring_loses_nothing_at_any_edge() {
    let stream = |kind: usize, i: usize, s: &mut u64| {
        let e = lcg(s);
        match kind {
            0 => e,
            1 if i % 90 == 40 => 1e6,
            2 => e * 10f64.powi((i / 50 % 9) as i32 - 4),
            3 => 100.0 * i as f64 + e,
            4 if i / 60 % 2 == 1 => 0.25,
            5 if i.is_multiple_of(7) => e * 10f64.powf(12.0 * lcg(s)),
            _ => e,
        }
    };
    let mut losses = 0;
    for kind in 0..6 {
        for h in [f64::INFINITY, 12.0] {
            let decay = Decay::Halflife(h);
            let lam = decay.factor(1.0);
            let (mut cov, mut s) = (EwCov::new(2), 11 + kind as u64);
            let mut ring = Snapshots::<Moments>::new(40.0, 1).unwrap();
            let (mut clock, mut guarded) = (0.0, 0);
            for i in 0..1500 {
                let x = [lcg(&mut s), stream(kind, i, &mut s)];
                let w = 1.0 + 0.5 * lcg(&mut s);
                ring.learn_decayed(&mut clock, 1.0, &[lam], || Moments::of(&cov, lam));
                cov.update(&x, lam, w);
                let (f, old) = ring.cut(clock, decay, 0).unwrap();
                let l = moments_loss(&cov, old, f);
                if ring.is_guarded() {
                    guarded += 1;
                    assert_eq!(l, Loss::None, "{kind} {h} row {i}");
                } else if l == Loss::None {
                    ring.guard_by(clock, decay, |mid, f| moments_stay(&cov, mid, f));
                } else {
                    losses += 1;
                }
            }
            if kind == 0 {
                assert!(guarded > 1350, "{h}: {guarded}");
            }
        }
    }
    assert!(losses > 100, "{losses}");
}

/// A guard is spent once the edge has passed the snapshot it stands on, and
/// dropped where the ring's snapshots change.
#[test]
fn a_guard_holds_for_the_edges_it_was_found_for() {
    let build = || {
        let mut ring = Snapshots::<super::super::Bytes>::new(20.0, 1).unwrap();
        let mut clock = 0.0;
        for _ in 0..40 {
            ring.learn(&mut clock, 1.0, || super::super::Bytes(8));
        }
        (ring, clock)
    };
    let flat = Decay::Halflife(f64::INFINITY);
    let (mut ring, mut clock) = build();
    ring.guard_by(clock, flat, |_, _| true);
    let mut held = 0;
    while ring.is_guarded() {
        ring.learn(&mut clock, 1.0, || super::super::Bytes(8));
        held += 1;
    }
    // The snapshot at 10 of 20 is the edge after 10 moves, and gone after 11.
    assert_eq!((ring.len(), held), (20, 11));
    ring.guard_by(clock, flat, |_, _| false);
    assert!(!ring.is_guarded());
    let mut asked = false;
    ring.guard_by(clock, flat, |_, _| {
        asked = true;
        true
    });
    assert!(!asked, "asked again before the edge had moved");

    let (mut ring, clock) = build();
    ring.guard_by(clock, flat, |_, _| true);
    ring.stamp_next(crate::Stamp::from(clock - 3.5));
    ring.absorb_late(&[], |_, _| {});
    assert!(!ring.is_guarded());
    let (mut ring, clock) = build();
    ring.guard_by(clock, flat, |_, _| true);
    ring.rebase(&[], |_, _, _| {});
    assert!(!ring.is_guarded());
    ring.guard_by(clock, flat, |_, _| true);
    ring.start_over(clock, super::super::Bytes(8));
    assert!(!ring.is_guarded());
    ring.guard_by(clock, flat, |_, _| true);
    assert!(!ring.is_guarded(), "a ring of one is tested on every row");
}

/// A weight is no wild value: a window whose spread is small by its weights
/// alone, light rows after heavy ones or one heavy row among light ones, is
/// left as it was. The same values with a wild one before them are told.
#[test]
fn a_weight_is_not_a_wild_value() {
    // 200 rows of 1, and the window's 12 at `light` but its fifth, `heavy`.
    let run = |light: f64, heavy: f64, wild: f64| {
        let (mut full, mut s) = (EwCov::new(1), 5u64);
        let mut diag = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
        let mut old = None;
        for i in 0..212 {
            if i == 200 {
                old = Some((Moments::of(&full, 1.0), DiagMoments::of(&diag, 1.0)));
            }
            let x = lcg(&mut s) * if i == 100 { wild } else { 1.0 };
            let w = match i {
                204 => heavy,
                _ if i < 200 => 1.0,
                _ => light,
            };
            full.update(&[x], 1.0, w);
            diag.update(&[x], 1.0, w);
        }
        let old = old.unwrap();
        let l = moments_loss(&full, &old.0, 1.0);
        assert_eq!(diag_loss(&diag, &old.1, 1.0), l);
        l
    };
    for light in [1.0, 1e-3, 1e-7, 1e-9] {
        assert_eq!(run(light, light, 1.0), Loss::None, "{light}");
        assert_eq!(run(light, 1.0, 1.0), Loss::None, "{light}, one of 1");
    }
    for heavy in [1e3, 1e12, 1e100] {
        assert_eq!(run(1.0, heavy, 1.0), Loss::None, "{heavy}");
    }
    assert_eq!(run(1.0, 1.0, 1e6), Loss::Half);
    assert_eq!(run(1.0, 1.0, 1e9), Loss::All);
    assert_eq!(run(1e-3, 1e-3, 1e9), Loss::All);
}

/// What the weights make of a variance's two sides.
#[test]
fn a_loss_is_read_at_equal_weights() {
    let of = |g, rows, all, w, q| {
        let b = ByWeight::of(g, rows, all, w, q);
        (b.heavier, b.spread)
    };
    assert_eq!(of(10.0, 5, 50, 5.0, Some((5.0, true))), (1.0, 0.8));
    assert_eq!(of(1e6, 5, 50, 5.0, Some((9.0, false))), (1e5, 0.8));
    assert_eq!(of(1.0, 5, 50, 2.0, Some((4.0, true))), (1.0, 0.0));
    assert_eq!(of(1.0, 5, 50, 2.0, Some((4.1, true))), (1.0, 0.0));
    assert_eq!(of(1.0, 5, 0, 2.0, None), (5.0, 1.0));
    // One row, and a spread within the rounding of a weight 1e6 times less.
    assert_eq!(of(1.0, 1, 50, 2.0, Some((3.0, true))).1, 0.0);
    let near = 4.0 * (1.0 - 1e-9);
    assert_eq!(of(1e6, 5, 50, 2.0, Some((near, true))).1, 0.0);
    assert!(of(1e3, 5, 50, 2.0, Some((near, true))).1 > 0.0);
    let one_row = ByWeight::of(1.0, 5, 50, 2.0, Some((4.0, true)));
    assert_eq!(one_row.loss(1e30, 1e-9, 5), Loss::None);
    assert_eq!(one_row.loss(1e30, 0.0, 5), Loss::None);
    let half = ByWeight::of(1.0, 5, 50, 2.0, Some((2.0, true)));
    let mark = 2f64.powi(26);
    assert_eq!(half.loss(2.0 * mark, 1.0, 5), Loss::None);
    assert_eq!(half.loss(2.0 * mark + 1.0, 1.0, 5), Loss::Half);
}

/// A column that did not move leaves what one whose spread is lost does. With
/// its run forgotten, as after a late row, its mean tells them apart: the sums
/// are rebuilt, and the window begins again only for one that moved.
#[test]
fn a_column_whose_run_is_forgotten_starts_no_window_over() {
    let run = |level: f64, spread: f64, wild: f64| {
        let (mut cov, mut s) = (EwCov::new(1), 8u64);
        let mut old = None;
        for i in 0..240 {
            if i == 200 {
                old = Some(Moments::of(&cov, 1.0));
            }
            let x = match i {
                100 => wild,
                _ if i < 200 => level + lcg(&mut s),
                _ => level + spread * lcg(&mut s),
            };
            cov.update(&[x], 1.0, 1.0);
            if i == 230 {
                cov.forget_runs();
            }
        }
        moments_loss(&cov, &old.unwrap(), 1.0)
    };
    // Held, after a value past its own by 1e9 and after ordinary ones.
    for level in [0.0, 0.3, -1.0] {
        assert_eq!(run(level, 0.0, level + 1e9), Loss::Half, "{level}");
    }
    for level in [0.3, 1e3, -1e8] {
        assert_eq!(run(level, 0.0, level + 1.0), Loss::None, "{level}");
    }
    for level in [0.0, 0.3, 1e3] {
        assert_eq!(run(level, 1.0, 1e9), Loss::All, "{level}");
        assert_eq!(run(level, 1.0, 1e6), Loss::Half, "{level}");
        assert_eq!(run(level, 1.0, level), Loss::None, "{level}");
    }
    assert_eq!(
        run(0.0, 1.0, 1e17),
        Loss::Half,
        "the mean has no digit either"
    );
}

/// The mean's rounding, and both sides of what an unproven column's is held
/// to: half the digits of the value it holds.
#[test]
fn a_mean_is_good_to_the_largest_value_held() {
    let (mean, rounding) = mean_left((2.0, 3.0), (5.0, 4.0), 1.0, 4);
    assert_eq!(mean, 7.0);
    let terms = 2.0 + 3.0 * 5.0 + 2.0 * 4.0;
    assert_eq!(rounding, 64.0 * f64::EPSILON * terms);
    let mark = 2f64.powi(-26);
    for value in [1.0, -1.0] {
        assert_eq!(unproven(value, mark), Loss::None);
        assert_eq!(unproven(value, 1.001 * mark), Loss::Half);
    }
    assert_eq!(unproven(0.0, 1e-300), Loss::Half);
}
