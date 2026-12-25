use super::*;

/// The first try of a one-feature, three-class model is at 16 learned rows:
/// `max(2m, 16)` for `m = 3`.
const FIRST: usize = 16;

/// Sixteen rows with the classes at `1/2, 1/4, 1/4` and the feature balanced
/// within each: the batch fit is near the initial thresholds `0` and `1` and
/// slope 0.
fn near_the_initial_fit(i: usize) -> ([f64; 1], f64) {
    let y = [0.0, 0.0, 1.0, 2.0][(i / 2) % 4];
    ([if i % 2 == 0 { 1.0 } else { -1.0 }], y)
}

fn stepped(m: &mut Ordinal, rows: usize) {
    for i in 0..rows {
        let (x, y) = near_the_initial_fit(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
}

/// A batch fit that does not converge is counted as a failed solve.
#[test]
fn a_try_that_does_not_converge_is_counted() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    m.work.hook.unconverged = true;
    stepped(&mut m, FIRST - 1);
    assert_eq!((m.start.tried, m.solve_failures()), (0, 0));
    stepped(&mut m, 1);
    assert_eq!((m.start.tried, m.solve_failures()), (16, 1));
}

/// The replay compares the recursion's fit with a try's batch fit, so the
/// first try, with no recursion's fit to compare, passes none, however near
/// the initial parameters its batch fit lies.
#[test]
fn the_first_try_passes_no_replay() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    stepped(&mut m, FIRST);
    assert!(m.start.installed && !m.start.done);
    assert_eq!(m.start.tried, 16);
    assert!(!m.start.replayed);
}

/// A Newton step that is not finite is not taken and is counted: here a slope
/// at the doubles' end under a huge ridge makes the prior's gradient on it
/// infinite, while the information stays finite.
#[test]
fn a_step_that_is_not_finite_is_counted() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    stepped(&mut m, 40);
    assert_eq!(m.solve_failures(), 0);
    m.cfg.ridge = 1e100;
    m.spread[0] = 1e100;
    m.mean[0] = 0.0;
    m.params[2] = f64::MAX;
    let before = m.params.clone();
    m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!((m.solve_failures(), m.params), (1, before));
}
