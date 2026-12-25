//! The way down to a path's first penalty, where nothing says where to start.
//!
//! Over features the Gram cannot tell apart a descent is swept from the
//! penalty before it, and closes too slowly to forget its start: at the
//! defaults' 100 sweeps a lone penalty swept from 0 on 50 features at
//! `window_size=50` stood 2.2 to 2.5 noise standard deviations from the
//! lasso's optimum. 0 is the solution at the penalty where the last slope
//! vanishes, `max_i |d_i|`, and a solution moves little from one penalty to
//! the next, so the first is reached from there through penalties of its
//! own, each 3 times the next.
//!
//! The points are counted up from the first penalty, not down from where
//! every slope vanishes, which moves with each row: they stay where they
//! are, and one comes or goes only at the top, where its solution is 0, so
//! the fit stays a continuous function of the rows.

/// The `l1` parts of the penalties walked through on the way down to `l1`,
/// smallest first, written over `out`: `l1 · 3^j`, `j ≥ 1`, under
/// `vanishes`. A penalty under `limit`, the largest move that settles a
/// descent, cannot be told from 0, so a smaller first penalty, 0 among them,
/// is walked to from `limit`. `limit` is `tol` of `vanishes` or more, so
/// there are at most `log₃(1 / tol)` points and one more, 21 at the default,
/// and never more than 34.
pub(super) fn points(l1: f64, vanishes: f64, limit: f64, out: &mut Vec<f64>) {
    out.clear();
    let least = limit.max(f64::EPSILON * vanishes);
    let mut at = if l1 < least { least } else { 3.0 * l1 };
    while 0.0 < at && at < vanishes {
        // The bound above, which a loop that does not end passes at once,
        // before it has taken the machine's memory.
        #[cfg(test)]
        assert!(out.len() < 34, "a walk of more than 34 points");
        out.push(at);
        at *= 3.0;
    }
}

#[cfg(test)]
mod tests {
    use super::points;

    fn of(l1: f64, vanishes: f64, limit: f64) -> Vec<f64> {
        let mut out = vec![7.0];
        points(l1, vanishes, limit, &mut out);
        out
    }

    /// The points are the first penalty's, whatever the rows say of where
    /// the slopes vanish: one comes as that passes it, at the top, and the
    /// others stay to the bit.
    #[test]
    fn a_point_comes_only_at_the_top() {
        let top = 0.01 * 81.0;
        let (under, over) = (of(0.01, top * 0.999, 1e-10), of(0.01, top * 1.001, 1e-10));
        assert_eq!((under.len(), over.len()), (3, 4));
        assert_eq!(under, over[..3]);
        for (j, v) in over.iter().enumerate() {
            let want = 0.01 * 3f64.powi(j as i32 + 1);
            assert!((v / want - 1.0).abs() < 1e-15, "{v} for {want}");
        }
        // Nothing to walk where the first penalty is within 3 times it.
        assert!(of(0.5, 1.4, 1e-10).is_empty());
        assert_eq!(of(0.5, 1.6, 1e-10), [1.5]);
        assert!(of(2.0, 1.0, 1e-10).is_empty());
    }

    /// A first penalty under the settling limit is walked to from the limit,
    /// 0 as well, so the walk is no longer than `tol` makes it.
    #[test]
    fn a_penalty_the_descent_cannot_tell_from_zero_is_walked_to_from_the_limit() {
        for l1 in [0.0, 1e-300, 0.99e-10] {
            let walked = of(l1, 1.0, 1e-10);
            assert_eq!((walked[0], walked.len()), (1e-10, 21), "{l1:e}");
        }
        assert_eq!(of(1.01e-10, 1.0, 1e-10)[0], 3.0 * 1.01e-10);
        assert_eq!(of(0.0, 1.0, 1e-300).len(), 33);
    }

    /// No correlation with the target, none that is a number, or one too
    /// small to divide: no point, and an end.
    #[test]
    fn a_target_with_nothing_to_fit_is_not_walked() {
        for vanishes in [0.0, f64::NAN, f64::INFINITY, 5e-324] {
            assert!(of(0.0, vanishes, 0.0).is_empty(), "{vanishes:e}");
        }
        assert!(of(0.0, f64::INFINITY, f64::INFINITY).is_empty());
    }
}
