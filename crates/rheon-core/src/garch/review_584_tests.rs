//! The pre-release review's findings on the GARCH family (PLAN 584, M3): one
//! test or more a finding, named by its ID. Each was written before its fix
//! and failed on the build before it where the finding is a BUG or a TEST.

use super::series::Series;
use super::*;

fn one(vol: GarchVol, dist: GarchDist) -> GarchCfg {
    GarchCfg {
        n_targets: 1,
        vol,
        dist,
        truncation: None,
        variance_targeting: false,
        warm_rows: 4,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
    }
}

/// The rows a try would fit, in the order it fits them: the ring rotated to
/// its oldest row, as [`Series::start`] does.
fn in_order(s: &Series) -> (Vec<f64>, Vec<f64>) {
    let mut b = s.buffer.clone();
    b.rotate_left(s.head);
    let q = s.xbuf.len() / s.buffer.len().max(1);
    let mut x = s.xbuf.clone();
    x.rotate_left(s.head * q);
    (b.iter().map(|r| r[0]).collect(), x)
}

/// M3-4: a waiting start's ring that resumes growing (`grows` turns true
/// again once another target's buffer is freed) appends its rows in order.
/// Pushed with the ring's head off 0, row 7 landed between the ring's
/// newest rows and its oldest, and the next try fitted 3, 4, 7, 5, 6.
#[test]
fn m3_4_a_ring_that_grows_again_keeps_its_rows_in_order() {
    let c = GarchCfg {
        n_inputs: 1,
        ..one(GarchVol::Garch, GarchDist::Normal)
    };
    let mut s = Series::new(&c);
    let row = |t: usize| (t as f64, [10.0 * t as f64]);
    for t in 1..=4 {
        let (e, x) = row(t);
        let due = s.buffer_row(&c, e, &x, 1.0, None, true);
        assert_eq!(due, t == 4);
    }
    // a try that did not start: the buffer kept, the next try at 4 more
    s.tried = 4;
    s.since = 0;
    s.refits = 1;
    // at its share of the cap: a ring, the oldest leaving
    for t in 5..=6 {
        let (e, x) = row(t);
        s.buffer_row(&c, e, &x, 1.0, None, false);
    }
    assert_ne!(s.head, 0, "the ring's head moved");
    // the cap holds a row more again
    let (e, x) = row(7);
    s.buffer_row(&c, e, &x, 1.0, None, true);
    let (rows, xs) = in_order(&s);
    assert_eq!(rows, vec![3.0, 4.0, 5.0, 6.0, 7.0]);
    assert_eq!(xs, vec![30.0, 40.0, 50.0, 60.0, 70.0]);
    assert_eq!(s.w_sum, 5.0);
}
