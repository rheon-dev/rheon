//! What a restored fixed form's per-target weights must be.

use super::uneven_tests::fixed;
use super::*;

/// The level's weight is above 0 or not yet set (NaN), and the trend's is
/// never 0; anything else is not a state this form reaches.
#[test]
fn a_restored_weight_is_positive_or_unset_and_the_trends_is_not_zero() {
    for cfg in fixed(10.0) {
        let mut m = Holt::new(cfg).unwrap();
        for i in 0..20 {
            m.step(&[], &[Some(f64::from(i))], 1.0, 1.0);
        }
        assert!(m.fixed_shape_ok());
        for (w, ok) in [
            ([f64::NAN, 1.0], true),
            ([2.0, -1.0], true),
            ([0.0, 1.0], false),
            ([-1.0, 1.0], false),
            ([2.0, 0.0], false),
            ([f64::NAN, 0.0], false),
        ] {
            let mut t = m.clone();
            t.gain_w[0] = w;
            assert_eq!(t.fixed_shape_ok(), ok, "{w:?}");
        }
    }
}

fn two_warm(trend_half_life: f64) -> Holt {
    Holt::new(HoltCfg {
        level_half_life: 10.0,
        trend_half_life,
        n_targets: 2,
        ..Default::default()
    })
    .unwrap()
}

/// Marking a warm state's weights as counted by rows negates each one above
/// 0 and leaves a 0 as it is, sign and all.
#[test]
fn marking_slopes_by_rows_leaves_a_weight_of_0_alone() {
    let mut m = two_warm(8.0);
    m.w_trend = vec![0.0, 3.0];
    m.mark_slopes_by_rows();
    assert!(m.w_trend[0] == 0.0 && m.w_trend[0].is_sign_positive());
    assert_eq!(m.w_trend[1], -3.0);
}

/// The clock put behind a loaded slope, from a line fit of mean age 10: 20
/// units of steps of 1, each counted decayed by its age, or all 20 where the
/// trend never forgets.
#[test]
fn a_loaded_slopes_clock_is_the_steps_the_fit_covered() {
    let mut m = two_warm(8.0);
    m.fit_age = vec![10.0, 10.0];
    m.w_trend = vec![-5.0, -5.0];
    m.put_slopes_on_the_clock(0, 1.0);
    let want: f64 = (0..20).map(|i| 0.5_f64.powf(f64::from(i) / 8.0)).sum();
    assert!((m.w_trend[0] - want).abs() < 1e-12, "{}", m.w_trend[0]);
    // With no line fit, a trend that forgets still counts the whole series of
    // steps: `1 / (1 - λ)` of them.
    let mut m = two_warm(8.0);
    m.fit_age.clear();
    m.w_trend = vec![-5.0, -5.0];
    m.put_slopes_on_the_clock(0, 1.0);
    let want = 1.0 / (1.0 - 0.5_f64.powf(1.0 / 8.0));
    assert!(
        (m.w_trend[0] / want - 1.0).abs() < 1e-12,
        "{}",
        m.w_trend[0]
    );
    let mut m = two_warm(f64::INFINITY);
    m.fit_age = vec![10.0, 10.0];
    m.put_slopes_on_the_clock(1, 1.0);
    assert_eq!(m.w_trend[1], 20.0);
}
