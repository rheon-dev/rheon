//! The residual spread's ring as its budget counts it: a snapshot holds a
//! weight, a variance and a row count a slot, `8 + 8 + 8` bytes.

use super::*;
use rheon_core::WindowBudget;

/// A ring that refuses past `bytes`.
fn ring(bytes: usize) -> ResidWindow {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    ResidWindow::new(
        1e6,
        Cadence::of(Some(1.0), None),
        WindowClosed::Right,
        Some(WindowBudget::Refuse(mib)),
    )
    .unwrap()
}

/// `rows` more snapshots of `3 × 24` bytes pass a budget of ten and a half
/// of them at the eleventh.
#[test]
fn a_spread_ring_could_refuse_from_the_row_that_passes_its_budget() {
    let n_slots = 3;
    let r = ring(72 * 10 + 36);
    assert!(!r.could_refuse(n_slots, 0));
    assert!(!r.could_refuse(n_slots, 10));
    assert!(r.could_refuse(n_slots, 11));
    // One slot's snapshot is 24 bytes: 31 rows are 744 of the 756.
    assert!(!r.could_refuse(1, 31));
    assert!(r.could_refuse(1, 32));
}

/// The shadow's snapshot is the spread's own size, so it passes the budget
/// at the row the ring would, the eleventh, and holds no snapshot past it.
#[test]
fn a_shadow_of_the_spread_ring_takes_the_spreads_bytes() {
    let mut shadow = ring(72 * 10 + 36).shadow(3);
    for row in 1..=11 {
        shadow.learn(1.0, None);
        assert_eq!(shadow.bytes(), 72 * row.min(10), "row {row}");
        assert_eq!(shadow.over_budget().is_some(), row > 10, "row {row}");
    }
}

/// A uniform draw on (-1, 1) from a 64-bit congruential step.
fn draw(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// One row of two slots: its step of the clock, its weight and residuals.
type Row = (f64, f64, [f64; 2]);

/// Rows at uneven steps and weights, the second slot absent on one in five;
/// the first slot of row 60 is `far` off, and of rows 200 to 260 is 0.
fn rows(far: f64) -> Vec<Row> {
    let mut s = 1205u64;
    (0..300)
        .map(|i| {
            let mut r = [draw(&mut s), 3.0 * draw(&mut s)];
            if i == 60 {
                r[0] = far;
            }
            if (200..260).contains(&i) {
                r[0] = 0.0;
            }
            if i % 5 == 4 {
                r[1] = f64::NAN;
            }
            (1.0 + 0.5 * draw(&mut s), 1.0 + 0.5 * draw(&mut s), r)
        })
        .collect()
}

/// The stream's own spread beside a window, stepped as the stream steps it.
struct Kept {
    ring: ResidWindow,
    w: Vec<f64>,
    var: Vec<f64>,
}

impl Kept {
    fn step(&mut self, decay: Decay, (d, w, r): &Row) {
        let lam = decay.factor(*d);
        let spread = (&mut self.w[..], &mut self.var[..]);
        let folds = self.ring.learn(*d, None, lam, spread, (r, *w));
        for s in 0..2 {
            let now = lam * self.w[s] + w;
            if folds && r[s].is_finite() {
                self.var[s] = (lam * self.w[s] * self.var[s] + w * r[s] * r[s]) / now;
                self.w[s] = now;
            } else {
                self.w[s] *= lam;
            }
        }
    }

    fn read(&self, s: usize) -> Option<f64> {
        self.ring.inside(s, self.w[s], self.var[s])
    }
}

/// The mean of slot `s`'s squares over the blocks inside the window at the
/// last of `rows`, the first of which begins at row `from`.
fn direct(rows: &[Row], from: usize, s: usize, decay: Decay) -> Option<f64> {
    let (mut num, mut den, mut age) = (0.0, 0.0, 0.0);
    for (d, w, r) in rows[from..].iter().rev() {
        if r[s].is_finite() {
            num += w * decay.factor(age) * r[s] * r[s];
            den += w * decay.factor(age);
        }
        age += d;
    }
    (den > 0.0).then_some(num / den)
}

/// Whatever has left the window leaves no digit behind: the spread is the
/// mean over its rows to the rounding, at a block a row and at blocks of
/// seven, on every row, a residual of `1e150` having passed and a run of
/// zeros read as 0; and a copy saved and loaded at every row says the same.
#[test]
fn a_spread_is_its_rows_after_a_far_residual_has_left() {
    for (every, far) in [(1, 1e9), (1, 1e150), (7, 1e9), (7, 1e150)] {
        for decay in [Decay::Halflife(25.0), Decay::Halflife(f64::INFINITY)] {
            let ring = ResidWindow::new(
                40.0,
                Cadence::of(None, Some(every)),
                WindowClosed::Right,
                None,
            );
            let mut kept = Kept {
                ring: ring.unwrap(),
                w: vec![0.0; 2],
                var: vec![0.0; 2],
            };
            let rows = rows(far);
            let mut clocks = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                kept.step(decay, row);
                clocks.push(clocks.last().copied().unwrap_or(0.0) + row.0);
                let bytes = rmp_serde::to_vec_named(&kept.ring).unwrap();
                let back: ResidWindow = rmp_serde::from_slice(&bytes).unwrap();
                assert!(back == kept.ring && back.fits(2), "row {i}");
                kept.ring = back;
                // The window's oldest block is the first to begin inside it.
                let inside = |b: &usize| clocks[i] - clocks[*b] < 40.0;
                let from = (0..=i).step_by(every).find(inside).unwrap_or(i);
                for s in 0..2 {
                    let want = direct(&rows[..=i], from, s, decay);
                    let got = kept.read(s);
                    let case = format!("{every} {far:e} {decay:?} row {i} slot {s}");
                    match (got, want) {
                        (Some(g), Some(w)) => {
                            assert!((g - w).abs() <= 1e-13 * w, "{case}: {g} {w}");
                        }
                        _ => assert_eq!(got, want, "{case}"),
                    }
                }
            }
        }
    }
}

/// Two entries pooled as the words a turn-over writes are the two pooled as
/// sums, to the bit; entries with a mark are left to those.
#[test]
fn pooled_words_are_the_pooled_sums() {
    let of = |w: [f64; 2], n: [u64; 2]| Spread {
        w: w.to_vec(),
        var: vec![0.3, 7.0],
        n: n.to_vec(),
        lost: Vec::new(),
    };
    let words = |s: &Spread| {
        let n = s.n.iter().map(|&n| f64::from_bits(n));
        s.w.iter()
            .chain(&s.var)
            .copied()
            .chain(n)
            .collect::<Vec<f64>>()
    };
    let sets = [
        of([1.5, 0.0], [3, 0]),
        of([0.0, 2.5], [0, 1]),
        of([0.7, 0.9], [2, 8]),
    ];
    for a in &sets {
        for b in &sets {
            let mut want = a.clone();
            want.pool_in(b, &[0.9], true);
            let (x, y) = (words(a), words(b));
            let mut out = vec![f64::NAN; 6];
            let d = [2, 2, 2, 0];
            assert!(Spread::pool_words(&mut out, (&x, &d), (&y, &d), &[0.9]));
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out), bits(&words(&want)));
            assert!(!Spread::pool_words(
                &mut out,
                (&x, &[2, 2, 2, 2]),
                (&y, &d),
                &[0.9]
            ));
        }
    }
}

/// A file saved before the window kept its rows' own sums held, for each
/// row, every residual before it. Loaded, the window reads what that file
/// read then and at each row after, against its rows; and a slot whose far
/// residual took its digits says so while a row of the file's is inside.
#[test]
fn a_window_saved_as_differences_loads_as_its_rows() {
    #[derive(Serialize)]
    struct Saved {
        clock: f64,
        snaps: rheon_core::Snapshots<Old>,
        rows: Vec<u64>,
    }
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Old {
        w: Vec<f64>,
        var: Vec<f64>,
        n: Vec<u64>,
    }
    rheon_core::pack_fields!(Old { w, var, n });
    impl Footprint for Old {
        fn footprint(&self) -> usize {
            48
        }
    }
    for (far, decay) in [
        (5.0, Decay::Halflife(25.0)),
        (1e9, Decay::Halflife(f64::INFINITY)),
    ] {
        let rows = rows(far);
        let mut old = Saved {
            clock: 0.0,
            snaps: rheon_core::Snapshots::with_cadence(40.0, Cadence::EVERY_ROW).unwrap(),
            rows: vec![0; 2],
        };
        let (mut w, mut var) = (vec![0.0; 2], vec![0.0; 2]);
        let saved_at = 110;
        for (d, wt, r) in &rows[..saved_at] {
            let lam = decay.factor(*d);
            let before = Old {
                w: w.iter().map(|w| w * lam).collect(),
                var: var.clone(),
                n: old.rows.clone(),
            };
            old.snaps
                .learn_decayed(&mut old.clock, *d, &[lam], || before);
            for s in 0..2 {
                w[s] *= lam;
                if r[s].is_finite() {
                    var[s] = (w[s] * var[s] + wt * r[s] * r[s]) / (w[s] + wt);
                    w[s] += wt;
                    old.rows[s] += 1;
                }
            }
        }
        let bytes = rmp_serde::to_vec_named(&old).unwrap();
        let ring: ResidWindow = rmp_serde::from_slice(&bytes).unwrap();
        assert!(ring.fits(2) && !ring.fits(3));
        let mut kept = Kept { ring, w, var };
        kept.ring.convert(decay, (&mut kept.w, &mut kept.var));
        assert_eq!((&kept.w, &kept.var), (&vec![0.0; 2], &vec![0.0; 2]));
        // Saved again, it holds its rows' sums and the slots marked.
        let bytes = rmp_serde::to_vec_named(&kept.ring).unwrap();
        assert_eq!(bytes.windows(4).any(|b| b == b"lost"), far == 1e9);
        let again: ResidWindow = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&again).unwrap(), bytes);
        kept.ring = again;
        let mut marked = 0;
        for i in saved_at..rows.len() {
            let clock = |b: usize| rows[b + 1..i].iter().map(|r| r.0).sum::<f64>();
            let from = (0..i).find(|&b| clock(b) < 40.0).unwrap();
            for s in 0..2 {
                let got = kept.read(s).unwrap();
                let want = direct(&rows[..i], from, s, decay).unwrap();
                let lost = kept.ring.unresolved(s);
                marked += usize::from(lost);
                assert!(!lost || (s == 0 && far == 1e9 && from < saved_at));
                // The far square's rounding is what the file's rows keep.
                let tol = if far == 1e9 && s == 0 && from < saved_at {
                    1e18 * 1e-15
                } else {
                    1e-12 * want
                };
                assert!((got - want).abs() <= tol, "row {i} slot {s}: {got} {want}");
            }
            kept.step(decay, &rows[i]);
        }
        assert_eq!(marked > 20, far == 1e9, "{marked}");
    }
}
