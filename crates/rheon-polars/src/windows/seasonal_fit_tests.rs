//! Which decompositions share one fit of their group's ring: the components
//! of the same seasons, settings, window, lag and input.

use super::*;

fn def(component: StlComponent) -> StlDef {
    StlDef {
        seasons: vec![(4, 7)],
        iterate: 2,
        trend: None,
        low_pass: None,
        seasonal_deg: 1,
        trend_deg: 1,
        low_pass_deg: 1,
        seasonal_jump: 1,
        trend_jump: 1,
        low_pass_jump: 1,
        robust: false,
        inner_iter: None,
        outer_iter: None,
        window_rows: 24,
        lag: 5,
        closed: RingClosed::Right,
        component,
        input: 0,
        cap: 256 * 1024,
    }
}

#[test]
fn only_the_component_read_may_differ_for_two_operators_to_share_a_fit() {
    let trend = def(StlComponent::Trend);
    for component in [
        StlComponent::Trend,
        StlComponent::Resid,
        StlComponent::Seasonal(0),
    ] {
        assert!(trend.same_fit(&def(component)), "{component:?}");
    }
    let other = StlDef {
        input: 1,
        ..def(StlComponent::Resid)
    };
    assert!(!trend.same_fit(&other));
    let wider = StlDef {
        window_rows: 28,
        ..def(StlComponent::Trend)
    };
    assert!(!trend.same_fit(&wider));
}
