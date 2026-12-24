//! `EwDiag`'s one-slot and forgotten-history steps against `EwCov` and the
//! weighted moments' definition, its slices for a caller that writes them,
//! and a saved state's low parts.

use super::*;
use crate::EwCov;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// The bits of what one slot holds: the weight, the mean's pair and the
/// centred moment.
fn slot(d: &EwDiag) -> [u64; 4] {
    [d.w_sum, d.m[0], d.m_lo[0], d.c[0]].map(f64::to_bits)
}

/// The one-slot update is the update of a row of one, to the bit, over a
/// stream of weights and decays, with rows of no weight among them.
#[test]
fn the_one_slot_update_is_the_update() {
    let mut s = 5u64;
    let (mut one, mut many) = (EwDiag::new(1), EwDiag::new(1));
    for row in 0..500 {
        let x = 1e3 + (lcg(&mut s) - 0.5) * 50.0;
        let lam = [1.0, 0.97, 0.5][row % 3];
        let w = if row % 13 == 4 {
            0.0
        } else {
            0.1 + lcg(&mut s)
        };
        one.update_one(x, lam, w);
        many.update(&[x], lam, w);
        assert_eq!(slot(&one), slot(&many), "row {row}");
    }
}

/// A row after a gap that left the history a share `a` below a rounding of 1:
/// the moments are `a c + a b r²` of the old ones (`r` the row's deviation
/// from the old mean), as `EwCov`'s diagonal is, to the bit. The second case
/// keeps `b` a step below 1, where `a b` and `a / b` part.
#[test]
fn a_nearly_forgotten_history_weighs_its_variance_by_its_share() {
    for (lam, w) in [(2f64.powi(-60), 1.0), (1.5 * 2f64.powi(-52), 1.999_999_3)] {
        let rows = [(0.0, 0.5), (3.0, 0.5)];
        for x in [10.0, 1e9 + 0.3, -7.7] {
            let mut d = EwDiag::new(1);
            let mut one = EwDiag::new(1);
            let mut full = EwCov::new(1);
            for (v, weight) in rows {
                d.update(&[v], 1.0, weight);
                one.update_one(v, 1.0, weight);
                full.update(&[v], 1.0, weight);
            }
            let (mean, var, total) = (d.mean(0), d.var(0), d.n_eff());
            assert_eq!((mean, var, total), (1.5, 2.25, 1.0));
            d.update(&[x], lam, w);
            one.update_one(x, lam, w);
            full.update(&[x], lam, w);
            let a = lam * total / (lam * total + w);
            assert!(a < crate::comp::FORGOTTEN, "{a:e}");
            let b = w / (lam * total + w);
            let want = a * (var + b * (x - mean) * (x - mean));
            assert!(
                (d.var(0) - want).abs() <= 1e-12 * want,
                "{lam:e} {x}: {:e} against {want:e}",
                d.var(0)
            );
            assert_eq!(d.var(0).to_bits(), full.var(0).to_bits(), "{lam:e} {x}");
            assert_eq!(slot(&d), slot(&one), "{lam:e} {x}");
        }
    }
}

/// A history keeping exactly `FORGOTTEN` of the weight takes the forward
/// step, as `EwCov` and the one-slot update do: below it only is the mean
/// taken from the row back.
#[test]
fn a_share_of_exactly_forgotten_takes_the_forward_step() {
    let (lam, w) = (f64::EPSILON, 1.0 - f64::EPSILON);
    let mut d = EwDiag::new(1);
    let mut one = EwDiag::new(1);
    let mut full = EwCov::new(1);
    d.update(&[1e18], 1.0, 1.0);
    one.update_one(1e18, 1.0, 1.0);
    full.update(&[1e18], 1.0, 1.0);
    assert_eq!(lam / (lam + w), crate::comp::FORGOTTEN);
    d.update(&[1.0], lam, w);
    one.update_one(1.0, lam, w);
    full.update(&[1.0], lam, w);
    assert_eq!(d.mean(0).to_bits(), full.mean(0).to_bits());
    assert_eq!(slot(&d), slot(&one));
}

/// The slices to be written are the accumulator's own means, low parts and
/// moments: what is written there is read back, and the weight is set beside
/// them.
#[test]
fn the_slices_to_write_are_the_accumulators_own() {
    let mut d = EwDiag::new(3);
    d.update(&[1.0, 2.0, 3.0], 1.0, 1.0);
    d.update(&[2.0, 4.0, 9.0], 0.5, 1.0);
    let before = d.clone();
    {
        let (m, m_lo, c) = d.parts_mut();
        assert_eq!(
            (&m[..], &m_lo[..], &c[..]),
            (&before.m[..], &before.m_lo[..], &before.c[..])
        );
        m[1] = 7.0;
        m_lo[1] = 1e-20;
        c[2] = 11.0;
    }
    d.set_n_eff(4.5);
    assert_eq!(d.mean_pair(1), (7.0, 1e-20));
    assert_eq!(d.var(2), 11.0);
    assert_eq!(d.n_eff(), 4.5);
}

/// A state whose means, low parts or centred sums hold a value that is no
/// number is refused, each on its own.
#[test]
fn a_saved_value_that_is_no_number_is_refused_wherever_it_is() {
    let wire = |m: f64, m_lo: f64, c: f64, w_sum: f64| EwDiagWire {
        k: 1,
        w_sum,
        m: vec![m],
        c: vec![c],
        m_lo: vec![m_lo],
    };
    assert!(EwDiag::try_from(wire(1.0, 0.0, 0.5, 2.0)).is_ok());
    let bad = [
        wire(f64::NAN, 0.0, 0.5, 2.0),
        wire(f64::INFINITY, 0.0, 0.5, 2.0),
        wire(1.0, f64::NAN, 0.5, 2.0),
        wire(1.0, f64::INFINITY, 0.5, 2.0),
        wire(1.0, 0.0, f64::NAN, 2.0),
        wire(1.0, 0.0, 0.5, f64::NAN),
    ];
    for (i, w) in bad.into_iter().enumerate() {
        assert!(EwDiag::try_from(w).is_err(), "case {i}");
    }
}
