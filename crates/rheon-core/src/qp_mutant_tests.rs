use super::*;

const INF: f64 = f64::INFINITY;

fn solve(
    h: &[f64],
    c: &[f64],
    lo: &[f64],
    hi: &[f64],
    eq: Option<(&[f64], f64)>,
    start: &[f64],
) -> (QpStatus, Vec<f64>) {
    let mut work = QpWork::default();
    let mut out = vec![0.0; c.len()];
    let r = solve_qp(h, c, c.len(), lo, hi, eq, start, &mut work, &mut out);
    (r.status, out)
}

/// A start within rounding, at the problem's scale, of a bound is on it, so
/// a solution there is exact: a step too short to take would otherwise leave
/// the start's offset in the answer.
#[test]
fn a_start_a_rounding_from_a_bound_is_put_on_it() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let start = [1e10, 1e-3];
    let (status, x) = solve(&h, &[1e10, 0.0], &[0.0; 2], &[INF; 2], None, &start);
    assert_eq!(status, QpStatus::Converged);
    assert_eq!(x, [1e10, 0.0]);
}

/// The tolerance is relative: a problem whose numbers are all small is not
/// put on its bounds, which would break its sum.
#[test]
fn a_small_problem_is_not_snapped_to_its_bounds() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let (c, a, start) = ([1e-10; 2], [1.0; 2], [5e-11; 2]);
    let (status, x) = solve(&h, &c, &[0.0; 2], &[INF; 2], Some((&a, 1e-10)), &start);
    assert_eq!(status, QpStatus::Converged);
    assert!(x.iter().all(|v| (v - 5e-11).abs() < 1e-20), "{x:?}");
}

/// Where the sum pins every coordinate it names, one it does not name (an
/// intercept) still takes its step, at any scale.
#[test]
fn an_intercept_moves_where_every_sum_coordinate_is_pinned() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let a = [1.0, 0.0];
    for at in [1.0, 1e-10, 0.0] {
        let (lo, hi) = ([at, -INF], [at, INF]);
        let (status, x) = solve(&h, &[0.0, at], &lo, &hi, Some((&a, at)), &[at, 0.0]);
        assert_eq!(status, QpStatus::Converged, "at {at}");
        assert_eq!(x, [at, at]);
    }
}

/// A nearly singular problem on which the working set drops and re-blocks
/// one bound: whatever the solver reports, it does not call a point
/// converged that is not the optimum (found by enumerating the active sets
/// in exact rationals).
#[test]
fn a_result_called_converged_is_the_optimum() {
    #[rustfmt::skip]
    let h = [
        1.999951800120697, 1.9999731888934837, 3.9999300213527405,
        1.9999731888934837, 1.9999945807770625, 3.9998798264826196,
        3.9999300213527405, 3.9998798264826196, 11.000133923950383,
    ];
    let c = [-3.0000243189287077, 1.000038635083871, 0.9999839953140409];
    let a = [3.0, 1.0, 3.0];
    let (status, x) = solve(&h, &c, &[0.0; 3], &[1.0; 3], Some((&a, 3.5)), &[0.5; 3]);
    let best = [
        0.8333292494721972,
        0.00018568376244816173,
        0.33327552260698673,
    ];
    let off = x
        .iter()
        .zip(best)
        .fold(0.0f64, |m, (v, w)| m.max((v - w).abs()));
    assert!(status != QpStatus::Converged || off < 1e-9, "{x:?}");
}
