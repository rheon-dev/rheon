//! The slide of an adaptive buffer at its room: what the frozen sums hold,
//! and how much of the room they take.

use super::*;

/// The slide freezes its rows at the sides of the fit it is given: with the
/// buffer's decay on each weight, the lower triangle of `Σ c z z'`, then
/// `Σ c z y`, `Σ c y²` and `Σ c`, `c` the weight at the row's side. Every
/// number here is a dyadic fraction.
#[test]
fn a_slide_adds_each_rows_sided_sums_and_frees_it() {
    let c = ExpectileCfg {
        adaptive_refit: true,
        ..super::tests::cfg_of(2, 0.75)
    };
    let mut m = Expectile::new(c).unwrap();
    // `(x1, x2, y, v)`, the weights before the buffer's decay of 1/2.
    let rows = [
        [1.0, 2.0, 3.0, 4.0],
        [-1.0, 1.0, 0.0, 8.0],
        [2.0, 0.0, -2.0, 2.0],
    ];
    m.refit[0].rows = rows.concat();
    m.refit[0].decay = 0.5;
    m.refit[0].learned = 3;
    // At `b = (0, 1, 0)` the residuals are `y - x1`: 2, 1 and -4, so the
    // sided weights are 1.5, 3 and 0.25.
    m.slide(0, &[0.0, 1.0, 0.0]);
    let r = &m.refit[0];
    assert_eq!(r.frozen_gram, [4.75, -1.0, 5.5, 6.0, 0.0, 9.0]);
    assert_eq!(r.frozen_cross, [4.0, 3.5, 9.0, 14.5, 4.75]);
    assert!(r.rows.is_empty());
    assert_eq!((r.frozen, r.decay), (3, 1.0));
}

/// Once sliding, the rows held and the rows the frozen sums take fill the
/// room and no more. Three features and an intercept are 16 numbers of
/// frozen sums, four rows of five.
#[test]
fn a_sliding_buffer_fills_its_room_with_its_rows_and_its_sums() {
    let room = 40;
    let mut c = super::tests::cfg_of(3, 0.8);
    c.adaptive_refit = true;
    c.max_state_bytes = Some(c.sums_bytes() + 8 * 5 * room);
    assert_eq!(u64::from(c.adaptive_cap_rows()), room);
    let mut m = Expectile::new(c).unwrap();
    m.work.replay_refused = true;
    let mut most = 0;
    for (x, y) in super::tests::stream_of(3, 2000, 7) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        let r = &m.refit[0];
        assert!(!r.done);
        if r.frozen > 0 {
            most = most.max(r.held() + 4);
        }
    }
    assert!(m.refit[0].frozen > 0);
    assert_eq!(u64::from(most), room - 1);
}
