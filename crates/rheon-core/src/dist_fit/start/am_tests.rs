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
