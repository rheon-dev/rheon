//! The start's shared defaults.

use super::*;

/// A likelihood with only the required parts, whose guess reports what it was
/// handed.
struct Plain;

impl Likelihood<3, 6> for Plain {
    fn ll_score(&self, _y: f64, _theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
        None
    }
    fn info(&self, _theta: &[f64; 3]) -> Option<[f64; 6]> {
        None
    }
    fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
        ([0.0; 3], [1.0; 3])
    }
    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 3]> {
        Some([loc, sd, 0.0])
    }
    fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
        Vec::new()
    }
}

fn buffered(rows: &[(f64, f64)]) -> Start {
    let mut s = Start::default();
    for &(y, w) in rows {
        s.push(y, w, 100);
    }
    s
}

/// Where at least half the weight sits on one value, the guess's sd is the
/// weighted mean absolute deviation about it times `√(π/2)`, while the Kish
/// ratio is under a quarter, and 0 otherwise.
#[test]
fn a_tied_buffers_sd_is_the_mean_absolute_deviation() {
    let start = buffered(&[(5.0, 2.0), (5.0, 1.0), (7.0, 1.0), (11.0, 0.5)]);
    let w = 4.5;
    let mean_ad = (1.0 * 2.0 + 0.5 * 6.0) / w;
    let [loc, sd, _] = Plain.initial_guess(&start, w, 0.2, None).unwrap();
    assert_eq!(loc, 5.0);
    let want = (std::f64::consts::PI / 2.0).sqrt() * mean_ad;
    assert!((sd - want).abs() < 1e-12, "{sd} {want}");
    let [_, sd, _] = Plain.initial_guess(&start, w, 0.3, None).unwrap();
    assert_eq!(sd, 0.0);
}

/// By default a family has no cusp and no bound that is a limit of it.
#[test]
fn a_family_by_default_has_no_cusp_and_no_limit_edge() {
    for step in [0.0, 1e9] {
        assert!(!Plain.cusp(1.0, &[0.0; 3], step));
    }
    assert!(Plain.limit_edges().is_empty());
}

/// A row whose likelihood or score sums past the doubles leaves no total.
#[test]
fn a_total_that_overflows_is_no_total() {
    struct Scores;
    impl Likelihood<3, 6> for Scores {
        fn ll_score(&self, y: f64, _theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
            Some((1.0, [y, 0.0, 0.0]))
        }
        fn info(&self, _theta: &[f64; 3]) -> Option<[f64; 6]> {
            None
        }
        fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
            ([0.0; 3], [1.0; 3])
        }
        fn guess(&self, _loc: f64, _sd: f64) -> Option<[f64; 3]> {
            None
        }
        fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
            Vec::new()
        }
    }
    let rows = [[1e308, 1.0], [1e308, 1.0]];
    assert_eq!(Scores.total(&rows, &[0.0; 3]), None);
    assert_eq!(
        Scores.total(&rows[..1], &[0.0; 3]),
        Some((1.0, [1e308, 0.0, 0.0]))
    );
}

/// The buffer holds at most `bound` rows, its total the sum of them, and a
/// decay ages the total with the rows.
#[test]
fn the_buffer_keeps_the_newest_rows_and_their_total() {
    let mut s = Start::default();
    for i in 1..=5 {
        s.push(f64::from(i), f64::from(i), 3);
        let kept: f64 = s.rows.iter().map(|r| r[1]).sum();
        assert_eq!(s.total, Some(kept), "after {i}");
    }
    let ys: Vec<f64> = s.rows.iter().map(|r| r[0]).collect();
    assert_eq!(ys, [3.0, 4.0, 5.0]);
    s.decay(0.5);
    assert_eq!(s.total, Some(6.0));
}

/// A row whose weight is under `2⁻⁵³` of the total leaves, under the bound
/// too; one at exactly that share stays.
#[test]
fn a_row_of_negligible_weight_leaves() {
    for (w, kept) in [(NEGLIGIBLE * 1.5, 1), (NEGLIGIBLE * 2.5, 2)] {
        let mut s = Start::default();
        s.push(1.0, w, 10);
        s.push(2.0, 2.0, 10);
        assert_eq!(s.rows.len(), kept, "{w}");
    }
    // At exactly `2⁻⁵³` of the total, 1 + 2⁻⁵³ rounding to 1.
    let mut s = Start::default();
    s.push(1.0, NEGLIGIBLE, 10);
    s.push(2.0, 1.0, 10);
    assert_eq!(s.rows.len(), 2);
}

/// The newest row is kept though the total's rounding residue would call it
/// negligible.
#[test]
fn the_last_row_is_kept_whatever_the_total_says() {
    let mut s = Start::default();
    let c = 1.5 * NEGLIGIBLE;
    let tiny = 1e-40;
    s.push(1.0, 1.0, 2);
    s.push(2.0, c, 2);
    s.push(3.0, tiny, 2);
    s.push(4.0, tiny, 2);
    assert!(s.total.unwrap() * NEGLIGIBLE > tiny, "{:?}", s.total);
    assert_eq!(s.rows.len(), 1);
}

/// Each number of a buffer is checked: a row's value finite, its weight finite
/// and not negative, the total too, the candidate's length and values, and
/// the need in `[0, 1]`.
#[test]
fn a_buffer_is_sound_where_each_of_its_numbers_is() {
    let good = Start {
        rows: [[1.0, 2.0]].into(),
        cand: vec![0.0; 2],
        need: 0.5,
        total: Some(2.0),
        ..Start::default()
    };
    assert!(good.sound(2));
    let bad = |f: &dyn Fn(&mut Start)| {
        let mut s = good.clone();
        f(&mut s);
        assert!(!s.sound(2), "{s:?}");
    };
    bad(&|s| s.rows[0][0] = f64::INFINITY);
    bad(&|s| s.rows[0][1] = f64::INFINITY);
    bad(&|s| s.rows[0][1] = -1.0);
    bad(&|s| s.total = Some(f64::INFINITY));
    bad(&|s| s.total = Some(-1.0));
    bad(&|s| s.cand = vec![0.0; 3]);
    bad(&|s| s.cand = vec![f64::NAN; 2]);
    bad(&|s| s.need = 2.0);
    for f in [
        |s: &mut Start| s.total = None,
        |s: &mut Start| s.cand.clear(),
        |s: &mut Start| s.rows[0][1] = 0.0,
    ] {
        let mut s = good.clone();
        f(&mut s);
        assert!(s.sound(2), "{s:?}");
    }
}

/// A normal in `(μ, ln s)` with a third coordinate `h` in `[0, 1]` in which
/// the log likelihood rises by `c` a row per unit, so its maximum is at
/// `h = 1`; `h`'s information is `1 / unit`, and the start pins `ln s` and
/// the pinned gradient `dir`.
struct Edge {
    c: f64,
    unit: f64,
    dir: [f64; 3],
}

impl Likelihood<3, 6> for Edge {
    fn ll_score(&self, y: f64, theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
        let s = libm::exp(theta[1]);
        let z = (y - theta[0]) / s;
        let ll = -theta[1] - 0.5 * z * z + self.c * theta[2];
        Some((ll, [z / s, z * z - 1.0, self.c]))
    }
    fn info(&self, theta: &[f64; 3]) -> Option<[f64; 6]> {
        let s2 = libm::exp(2.0 * theta[1]);
        Some([1.0 / s2, 0.0, 0.0, 2.0, 0.0, 1.0 / self.unit])
    }
    fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    }
    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 3]> {
        Some([loc, libm::log(sd), 0.5])
    }
    fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
        vec![[0.0, 1.0, 0.0], self.dir]
    }
}

/// `n` rows of a fixed spread, each of weight 1.
fn spread(n: usize) -> Start {
    buffered(
        &(0..n)
            .map(|i| (((i * 7) % n) as f64 / n as f64 - 0.5, 1.0))
            .collect::<Vec<_>>(),
    )
}

/// A maximum held on a pinned coordinate's bound starts where the profile
/// falls by the likelihood-ratio test's `χ²₁` within `min(1.96/4,
/// √(0.2 · unit))` of the bound: at `unit = 0.05` that reach is 0.1, where
/// `c n = 10` falls by 2, short of 3.84.
#[test]
fn an_edge_maximum_starts_only_where_the_profile_falls_within_its_reach() {
    let n = 40;
    for (unit, starts) in [(0.05, false), (10.0, true)] {
        let lik = Edge {
            c: 10.0 / n as f64,
            unit,
            dir: [0.0, 0.0, 1.0],
        };
        let got = spread(n).fit(&lik, None);
        assert_eq!(got.is_some(), starts, "{unit}: {got:?}");
    }
}

/// An edge coordinate whose unit standard error is infinite pins nothing: no
/// start, however steeply the likelihood falls from it.
#[test]
fn an_edge_coordinate_without_information_is_no_start() {
    let n = 40;
    let lik = Edge {
        c: 10.0 / n as f64,
        unit: 1e-320,
        dir: [0.0, 0.0, 1.0],
    };
    // 1 / unit overflows to an information of infinity.
    assert!(spread(n).fit(&lik, None).is_none());
    let lik = Edge {
        c: 10.0 / n as f64,
        unit: 1e308,
        dir: [0.0, 0.0, 10.0],
    };
    assert!(spread(n).fit(&lik, None).is_none(), "unit = ∞");
}

/// A pinned quantity with no free direction, here a fixed location, has no
/// precision: no start.
#[test]
fn a_pinned_coordinate_held_fixed_is_no_start() {
    let lik = Edge {
        c: 0.0,
        unit: 1.0,
        dir: [1.0, 0.0, 0.0],
    };
    assert!(spread(40).fit(&lik, Some(0.0)).is_none());
}

/// A buffer of no weight is not tried: its wait stays 0.
#[test]
fn an_empty_or_overflowing_buffer_waits_for_nothing() {
    let lik = Edge {
        c: 0.0,
        unit: 1.0,
        dir: [0.0, 0.0, 1.0],
    };
    for rows in [vec![], vec![(1.0, 1e308), (2.0, 1e308)]] {
        let mut s = Start {
            rows: rows.iter().map(|&(y, w)| [y, w]).collect(),
            ..Start::default()
        };
        assert!(s.fit(&lik, None).is_none());
        assert_eq!((s.wait, s.cand.len()), (0, 0), "{rows:?}");
    }
}

/// While it backs off after a try that fell short, a warm start is tried only
/// once the Kish ratio is down to what that try asked for.
#[test]
fn a_backing_off_start_waits_for_its_kish_ratio() {
    let lik = Edge {
        c: 0.0,
        unit: 1.0,
        dir: [0.0, 0.0, 1.0],
    };
    let mut s = spread(10);
    assert!(s.fit(&lik, None).is_none(), "ten rows are too few");
    assert_eq!(s.cand.len(), 3);
    assert!(s.wait > 0);
    s.push(0.1, 1.0, 100);
    let before = s.clone();
    assert!(s.fit(&lik, None).is_none());
    assert_eq!(s, before);
}
