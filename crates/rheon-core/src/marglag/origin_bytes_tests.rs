//! The bytes a windowed `marginal`'s lags set aside before the first row,
//! against the vectors the model holds (PLAN 1062).

use super::*;

/// The bytes of every number and flag `m` holds beside its rings, counted
/// from the vectors themselves.
fn held(m: &MarginalLags) -> (u64, u64) {
    let doubles = |v: &[Vec<f64>]| {
        v.iter()
            .map(|v| std::mem::size_of_val(&v[..]))
            .sum::<usize>()
    };
    let sums = doubles(&m.cyy) + doubles(&m.cxx) + doubles(&m.cxy) + doubles(&m.cyx);
    let origin = m.origin.as_ref().map_or(0, |o| {
        doubles(&o.bx)
            + doubles(&o.by)
            + [&o.matched, &o.x, &o.y, &o.zeros]
                .map(|v| std::mem::size_of_val(&v[..]))
                .iter()
                .sum::<usize>()
            + std::mem::size_of_val(&o.x_set[..])
            + std::mem::size_of_val(&o.y_set[..])
    });
    (sums as u64, origin as u64)
}

/// The two counts are the bytes held, at every shape: features and targets
/// alone and several, cross moments at every lag, at some and at none. The
/// rings are the first count's and hold nothing yet.
#[test]
fn the_origins_bytes_are_the_vectors_it_holds() {
    for (p, t) in [(1, 1), (3, 2), (2, 5), (40, 3)] {
        for (lags, cross) in [
            (vec![1], None),
            (vec![1, 2, 4], None),
            (vec![1, 2, 4], Some(vec![2, 4])),
            (vec![3, 7], Some(vec![])),
        ] {
            let of = |windowed| {
                MarginalLags::with_origin(p, t, lags.clone(), cross.clone(), false, windowed)
                    .unwrap()
            };
            let (sums, origin) = held(&of(true));
            let ring = (*lags.last().unwrap() * ((p + t) * 8 + 48)) as u64;
            assert_eq!(
                marginal_lag_bytes(p, t, &lags, cross.as_deref()),
                ring + sums
            );
            assert_eq!(
                marginal_origin_bytes(p, t, &lags, cross.as_deref()),
                origin,
                "p {p} t {t} lags {lags:?} cross {cross:?}"
            );
            assert_eq!(held(&of(false)), (sums, 0), "no origin without a window");
        }
    }
}

/// The case the count was found short on: 10,000 features and 10 targets at
/// lags 1, 2 and 4 hold 14.4 MB of sums under a window, half of them the
/// origin's.
#[test]
fn a_wide_windowed_marginal_holds_twice_its_lagged_sums() {
    let (p, t, lags) = (10_000, 10, [1, 2, 4]);
    let ring = 4 * ((p + t) * 8 + 48) as u64;
    assert_eq!(marginal_lag_bytes(p, t, &lags, None) - ring, 7_200_240);
    assert_eq!(
        marginal_origin_bytes(p, t, &lags, None),
        7_201_200 + 170_090
    );
}

/// A shape no memory holds saturates, and is not a small number.
#[test]
fn a_shape_past_64_bits_saturates() {
    let most = usize::MAX;
    assert_eq!(marginal_origin_bytes(most, most, &[1], None), u64::MAX);
    assert_eq!(marginal_origin_bytes(1, most, &[1], None), u64::MAX);
    assert_eq!(marginal_origin_bytes(most, 1, &[1], Some(&[])), u64::MAX);
}
