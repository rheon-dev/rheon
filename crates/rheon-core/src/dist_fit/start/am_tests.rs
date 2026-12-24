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
