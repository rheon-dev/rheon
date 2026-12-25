use super::*;

/// The blocks of [`ln_sum_prod_1p`] taken one log at a time over `t`.
fn alone(t: &[f64]) -> usize {
    BLOCKS_ALONE.set(0);
    let got = ln_sum_prod_1p(t);
    assert!(got.is_finite() || t.iter().any(|v| v.is_nan()), "{got}");
    BLOCKS_ALONE.get()
}

/// A block's logs are taken as the one log of its product, and one at a time
/// only where the product nears the largest double or is not a number: eight
/// to a block, so 19 small values take three blocks and none alone.
#[test]
fn only_a_block_near_the_largest_double_takes_its_logs_one_at_a_time() {
    assert_eq!(alone(&[0.25; 19]), 0);
    assert_eq!(alone(&[1e-30; 8]), 0);
    assert_eq!(alone(&[9e279]), 0);
    assert_eq!(alone(&[2e280]), 1);
    let mut t = vec![0.5; 24];
    t[9] = 1e300;
    assert_eq!(alone(&t), 1, "the second block of three");
    assert_eq!(alone(&[f64::NAN, 1.0]), 1);
}
