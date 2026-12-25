//! The level's weighted mean where `held · pred` passes the largest double
//! and the mean does not.

use super::*;

/// The level is the weighted mean of the forecast, held at `λ_l · W`, and the
/// observation, at its weight. Where the forecast is near the largest double,
/// `held · pred` is past it and the mean is not: the level is then formed from
/// the shares, `held/(held + w)` of the forecast and `w/(held + w)` of the
/// observation. The trend's slope of `1e300` over one clock unit puts the
/// forecast there, in a state with no line fit (one saved before it), where the
/// textbook gain stands alone.
#[test]
fn a_level_whose_held_product_overflows_is_the_mean_of_the_shares() {
    let h = 2.0;
    for y in [1e-300, 1.0, -1e99] {
        let mut m = Holt::new(HoltCfg {
            level_half_life: h,
            trend_half_life: 4.0,
            ..Default::default()
        })
        .unwrap();
        m.step(&[], &[Some(0.0)], 0.0, 1.0);
        m.fit_weight.clear();
        m.fit_age.clear();
        m.fit_spread.clear();
        m.trend = vec![1e300];
        m.w_level = vec![1e10];
        m.step(&[], &[Some(y)], 1.0, 1e10);
        let held = (-1.0f64 / h).exp2() * 1e10;
        assert!(!(held * 1e300).is_finite(), "held · pred is past the range");
        let share = held / (held + 1e10);
        let want = share * 1e300 + (1.0 - share) * y;
        let got = m.level()[0];
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "{y:e}: {got:e}, {want:e}"
        );
    }
}
