//! The decay a long step takes: the step's own where the rows would still
//! count, by Kish's measure, as many as the floor, and else the one that
//! leaves exactly that many.

use super::*;

/// Kish's count of held rows of weight `v` and squared weight `sq`, decayed by
/// `f`, with a row of weight `w` in.
fn kish(f: f64, v: f64, sq: f64, w: f64) -> f64 {
    (f * v + w) * (f * v + w) / (f * f * sq + w * w)
}

#[test]
fn a_step_is_cut_only_where_it_would_leave_too_few_rows() {
    let s = Shape::new(2, 1, 1, true);
    let mut seen = [false, false];
    // Weight and squared weight of the rows held, the new row's weight and
    // the floor.
    for (v, sq) in [(4.0, 4.0), (6.0, 14.0), (10.0, 20.0), (0.5, 0.125)] {
        for w in [0.25, 1.0, 3.0, 5.0] {
            for floor in [1.5, 3.0, 4.5] {
                for lam in [0.01, 0.1, 0.3, 0.5, 0.8, 0.99] {
                    let mut stats = Stats::new(&s);
                    (stats.aa[0], stats.sq) = (v, sq);
                    let before = ROOTS.with(std::cell::Cell::get);
                    let got = stats.step_decay(lam, w, floor);
                    let solved = ROOTS.with(std::cell::Cell::get) - before;
                    let at = format!("V {v} V2 {sq} w {w} floor {floor} lam {lam}");
                    let count = kish(lam, v, sq, w);
                    if count >= floor * (1.0 + 1e-9) {
                        assert_eq!(got, lam, "{at}");
                        // Enough rows are left, so nothing is solved for.
                        assert_eq!(solved, 0, "{at}");
                        seen[0] = true;
                    } else if count < floor * (1.0 - 1e-9) {
                        // No more rows than are held now can be kept.
                        let want = floor.min(v * v / sq);
                        assert!((lam..=1.0).contains(&got), "{at}: {got}");
                        if got > lam && got < 1.0 {
                            let left = kish(got, v, sq, w);
                            assert!((left - want).abs() <= 1e-9 * want, "{at}: {left} {want}");
                            seen[1] = true;
                        } else {
                            // Already enough at the step's own decay, or
                            // never, however little is taken.
                            let end = kish(got, v, sq, w);
                            assert!(
                                got == lam && end >= want * (1.0 - 1e-9)
                                    || got == 1.0 && end <= want * (1.0 + 1e-9),
                                "{at}: {got} leaves {end} of {want}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(seen, [true, true], "both sides of the floor");
}

/// No decay to take, and nothing held, are the step's own.
#[test]
fn a_step_of_no_decay_or_of_no_rows_held_stands() {
    let s = Shape::new(2, 1, 1, true);
    let mut stats = Stats::new(&s);
    assert_eq!(stats.step_decay(0.01, 1.0, 5.0), 0.01);
    (stats.aa[0], stats.sq) = (4.0, 4.0);
    assert_eq!(stats.step_decay(1.0, 9.0, 1e9), 1.0);
}
