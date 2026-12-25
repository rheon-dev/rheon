use super::*;

/// Below `ETA_EXPAND` the CDF inverts Fisher's expansion by Newton and the
/// quantile evaluates it, so one undoes the other. The point is the root of
/// the derivative's third-order coefficient (`x² ≈ 0.209`), where a wrong
/// derivative stalls a step.
#[test]
fn the_expansions_cdf_and_quantile_undo_each_other() {
    let eta = ETA_EXPAND.next_down();
    for z in [
        0.457_160_369_495_842_93,
        -0.457_160_369_495_842_93,
        -3.0,
        -0.2,
        0.7,
        4.0,
    ] {
        let back = ppf(cdf(z, eta), eta);
        assert!((back - z).abs() < 1e-11, "z = {z}: {back}");
    }
}
