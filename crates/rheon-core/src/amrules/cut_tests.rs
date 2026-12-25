//! Which detector cuts count against a rule.

use super::*;

/// A cut whose newer part has the same mean error as the window had before
/// the row is not a rise. The errors: 27 rows of 2, 30 of 3, 30 of 1 and 9 of
/// 2. No row before the last is cut, so the window's mean before it is
/// 190/95 = 2; the last row's cuts leave a mean of exactly 2.
#[test]
fn a_cut_that_keeps_the_mean_error_is_not_a_rise() {
    let cfg = AmRulesCfg {
        n_features: 1,
        ..Default::default()
    };
    let mut dd = cfg.new_adwin().expect("a detector at the default delta");
    let errors: Vec<f64> = [(2.0, 27), (3.0, 30), (1.0, 30), (2.0, 9)]
        .into_iter()
        .flat_map(|(e, n)| std::iter::repeat_n(e, n))
        .collect();
    let (&last, rest) = errors.split_last().unwrap();
    for (i, &e) in rest.iter().enumerate() {
        assert!(!dd.clone().update_estimated(e).0, "a cut at row {i}");
        assert!(!error_rose(&mut dd, e), "a rise at row {i}");
    }
    assert_eq!(dd.estimation(), 2.0);
    assert_eq!(dd.clone().update_estimated(last), (true, 2.0));
    assert!(!error_rose(&mut dd, last));
}
