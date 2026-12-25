//! `tobit`'s row handling at its edges: the sums at the end of the double
//! range, the state's room, what a saved start keeps, the offset on a
//! bracket, the narrow bracket's information and the weights' own size.

use super::tests::{cfg, normal, stream};
use super::*;
use crate::OnlineModel;

/// The smallest `max_state_bytes` a fit takes is its fixed part and 16 rows
/// a target: 416 and 512 bytes for one target of one feature, 1184 and 1536
/// for two targets of three.
#[test]
fn the_smallest_state_cap_is_the_fixed_part_and_sixteen_rows() {
    for (k, m, least) in [(1, 1, 928), (3, 2, 2720)] {
        let at = |cap| TobitCfg {
            n_targets: m,
            max_state_bytes: Some(cap),
            ..cfg(k, Some(0.0), None)
        };
        assert!(Tobit::new(at(least)).is_ok(), "{k} {m}");
        assert!(Tobit::new(at(least - 1)).is_err(), "{k} {m}");
    }
}

/// A state saved while the start still waits keeps which kinds its rows are:
/// loaded, a one-sided buffer is tried at every row again as soon as another
/// kind comes, as the one it was saved from is.
#[test]
fn a_saved_start_keeps_the_kinds_it_holds() {
    let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
    let mut s = 97_u64;
    for _ in 0..200 {
        m.step(&[normal(&mut s)], &[Some(0.0)], 1.0, 1.0);
    }
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut loaded = Tobit::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(loaded, m);
    for (i, (x, y)) in stream(1, 40, 99, Some(0.0), None).into_iter().enumerate() {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        loaded.step(&x, &[Some(y)], 1.0, 1.0);
        assert_eq!(loaded.started(0), m.started(0), "row {i}");
    }
    assert!(m.started(0));
}

/// A bracket open above, on a row with an offset, is a right-censored row at
/// its end less the offset.
#[test]
fn an_offset_moves_an_open_brackets_end() {
    let c = TobitCfg {
        brackets: vec![true],
        ..cfg(1, None, None)
    };
    let with = TobitCfg {
        offset: true,
        ..c.clone()
    };
    let mut a = Tobit::new(with).unwrap();
    let mut b = Tobit::new(c).unwrap();
    for (i, (x, y)) in stream(1, 300, 101, None, None).into_iter().enumerate() {
        let off = 0.5 * (i % 4) as f64;
        // Every third row is known only to lie above a value.
        let (lo, hi) = if i % 3 == 0 {
            (Some(y), None)
        } else {
            (Some(y), Some(y))
        };
        let shift = |v: Option<f64>| v.map(|v| v - off);
        a.step(&[x[0], off], &[None, lo, hi], 1.0, 1.0);
        b.step(&x, &[None, shift(lo), shift(hi)], 1.0, 1.0);
    }
    assert!(a.started(0));
    assert_eq!(a.olsen(), b.olsen());
}

/// The information a narrow bracket adds on `θ`, `G̃_θθ + nₑ/θ²`, is
/// `−∂² ln P/∂θ²` for `P = Φ(θb − μ) − Φ(θa − μ)`. Written as the integral
/// of `θ φ(θx − μ)` over `[a, b]`, that is `1/θ² + E[X²] − Var((θX − μ)X)`
/// under the row's own truncated density, here by a 5-point rule, which is
/// exact to rounding over so narrow a bracket. At a `θ` far from 1 as at
/// 1: the split between the exact part and the rest is in units of `1/θ²`.
#[test]
fn a_narrow_brackets_information_is_the_likelihoods() {
    // Gauss-Legendre on [-1, 1].
    let nodes = [
        (-0.906_179_845_938_664, 0.236_926_885_056_189),
        (-0.538_469_310_105_683, 0.478_628_670_499_366),
        (0.0, 0.568_888_888_888_889),
        (0.538_469_310_105_683, 0.478_628_670_499_366),
        (0.906_179_845_938_664, 0.236_926_885_056_189),
    ];
    let cases = [
        (1.0, -3.0, 6e-5),
        (1e4, -3.0, 6e-5),
        (1e4, 1.0, 1.9e-4),
        (1e-3, -1.0, 1.9e-4),
    ];
    for (theta, mu, d) in cases {
        let (a, b) = (-0.5 * d / theta, 0.5 * d / theta);
        let mut m = Tobit::new(TobitCfg {
            brackets: vec![true],
            ..cfg(1, None, None)
        })
        .unwrap();
        m.ensure_work();
        m.psi[0] = vec![mu, 0.0, theta];
        m.gram[0] = vec![0.0; 6];
        m.score[0] = vec![0.0; 3];
        m.recurse(0, &[0.0], (a, b), INTERVAL, 1.0);
        let got = m.gram[0][5] + m.exact[0] / (theta * theta);

        let pts: Vec<(f64, f64)> = nodes
            .iter()
            .map(|&(t, w)| {
                let x = 0.5 * (a + b) + 0.5 * (b - a) * t;
                let e = theta * x - mu;
                (x, w * (-0.5 * e * e).exp())
            })
            .collect();
        let total: f64 = pts.iter().map(|p| p.1).sum();
        let mean = |f: &dyn Fn(f64) -> f64| pts.iter().map(|&(x, w)| w * f(x)).sum::<f64>() / total;
        let s = |x: f64| (theta * x - mu) * x;
        let var = mean(&|x| (s(x) - mean(&s)).powi(2));
        let want = 1.0 / (theta * theta) + mean(&|x| x * x) - var;
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "{theta} {mu}: {got:.15e} {want:.15e}"
        );
    }
}

/// The weights' own size is their running mean over the history's count:
/// `u ← u + (w − u)/(λW/u + 1)`, `W` the decayed weight held.
#[test]
fn the_weights_own_size_is_their_decayed_running_mean() {
    let c = TobitCfg {
        decay: Decay::Halflife(7.0),
        ..cfg(1, Some(0.0), None)
    };
    let mut m = Tobit::new(c).unwrap();
    let (mut u, mut held) = (1.0, 0.0);
    for (i, (x, y)) in stream(1, 60, 103, Some(0.0), None).into_iter().enumerate() {
        let w = [2.0, 0.5, 3.0][i % 3];
        let lam = 0.5_f64.powf(1.0 / 7.0);
        u = if i == 0 {
            w
        } else {
            u + (w - u) / (lam * held / u + 1.0)
        };
        held = lam * held + w;
        m.step(&x, &[Some(y)], 1.0, w);
        let got = m.unit(0);
        assert!((got - u).abs() <= 1e-12 * u, "row {i}: {got} {u}");
    }
}

/// A row learned late is handed at its weight decayed by its age, with that
/// age held: it counts at its own weight in the weights' own size, which a
/// stream of weights all 2 then keeps at 2.
#[test]
fn a_late_rows_own_weight_is_what_it_weighed() {
    let mut m = Tobit::new(TobitCfg {
        decay: Decay::Halflife(7.0),
        ..cfg(1, Some(0.0), None)
    })
    .unwrap();
    for (i, (x, y)) in stream(1, 40, 105, Some(0.0), None).into_iter().enumerate() {
        if i % 5 == 4 {
            m.hold_row_age(0.25, 14.0);
            m.step(&x, &[Some(y)], 0.0, 2.0 * 0.25);
        } else {
            m.step(&x, &[Some(y)], 1.0, 2.0);
        }
        assert_eq!(m.unit(0), 2.0, "row {i}");
    }
}

/// A buffer under decay drops its faded rows in batches of about an eighth
/// of those it holds, not a few on every row: an amortised constant cost a
/// row. At a half-life of 8 it holds some 420 rows.
#[test]
fn a_decayed_buffer_drops_rows_an_eighth_at_a_time() {
    let mut m = Tobit::new(TobitCfg {
        decay: Decay::Halflife(8.0),
        ..cfg(2, Some(0.0), None)
    })
    .unwrap();
    let width = m.cfg.design().width();
    let (mut small, mut large) = (0, 0);
    for i in 0..3000_u32 {
        let before = m.start[0].held(width);
        m.step(&[f64::from(i), 1.0], &[Some(0.0)], 1.0, 1.0);
        let held = m.start[0].held(width);
        if held <= before {
            let dropped = before + 1 - held;
            if dropped * 10 >= before {
                large += 1;
            } else {
                small += 1;
            }
        }
    }
    assert!(!m.started(0));
    // Only the tries, at doublings of the rows, drop a few at a time.
    assert!(large >= 20 && small <= 10, "{large} batches, {small} small");
}

/// A renormalization of a waiting buffer counts the exact rows' weights
/// again only where it lost a row.
#[test]
fn a_renormalization_recounts_only_where_a_row_left() {
    let buffer = |first: f64| {
        let mut m = Tobit::new(TobitCfg {
            decay: Decay::Halflife(1.0),
            ..cfg(1, Some(0.0), None)
        })
        .unwrap();
        m.step(&[0.0], &[Some(1.5)], 1.0, first);
        m.step(&[1.0], &[Some(0.0)], 0.0, 1.0);
        m
    };
    // `2⁻⁵⁰⁰` is past the running factor: the weights are folded in.
    let mut m = buffer(1.0);
    let before = super::refit::recounts();
    m.step(&[2.0], &[None], 500.0, 1.0);
    assert_eq!(m.start[0].decay, 1.0);
    assert_eq!(m.start[0].held(4), 2);
    assert_eq!(super::refit::recounts(), before);

    // `1e-100 · 2⁻⁸⁰⁰` rounds to 0: the exact row leaves.
    let mut m = buffer(1e-100);
    let before = super::refit::recounts();
    m.step(&[2.0], &[None], 800.0, 1.0);
    assert_eq!(m.start[0].held(4), 1);
    assert_eq!(super::refit::recounts(), before + 1);
    assert_eq!(m.exact_w[0], 0.0);
}

/// The sums a row is added to, hand-set where no short stream reaches: the
/// end of the double range. A `psi` of two is a fit with no intercept.
#[derive(Clone, Copy)]
struct Sums {
    psi: &'static [f64],
    gram: f64,
    score: f64,
    exact: f64,
}

/// A row of one feature `x`, target `t` (a bracket to `t2`), at weight `w`,
/// stepped into `s`: the model after it, and whether any sum moved.
fn recursed(s: &Sums, x: f64, (t, t2): (f64, f64), kind: f64, w: f64) -> (Tobit, bool) {
    let np = s.psi.len();
    let mut m = Tobit::new(TobitCfg {
        fit_intercept: np == 3,
        ..cfg(1, Some(0.0), None)
    })
    .unwrap();
    m.ensure_work();
    m.psi[0] = s.psi.to_vec();
    let mut gram = vec![0.0; np * (np + 1) / 2];
    for i in 0..np {
        gram[fit::at(i, i)] = s.gram;
    }
    let score = vec![s.score; np];
    m.gram[0] = gram.clone();
    m.score[0] = score.clone();
    m.exact[0] = s.exact;
    m.recurse(0, &[x], (t, t2), kind, w);
    let moved = m.gram[0] != gram || m.score[0] != score || m.exact[0] != s.exact;
    let finite = m.gram[0].iter().chain(&m.score[0]).all(|v| v.is_finite());
    assert!(finite && m.exact[0].is_finite(), "a sum passed f64::MAX");
    (m, moved)
}

const EMPTY: Sums = Sums {
    psi: &[0.0, 0.0, 1.0],
    gram: 0.0,
    score: 0.0,
    exact: 0.0,
};

/// A row that would take a sum past the largest double is left out, the sums
/// as they were, and counted a solve failure. Each row is within the input
/// bound of 1e100; each sum is one a saved state may hold.
#[test]
#[allow(clippy::type_complexity)]
fn a_row_that_would_pass_the_largest_double_is_left_out() {
    let full = Sums {
        gram: f64::MAX,
        ..EMPTY
    };
    // The score's sum is full on the negative side, and a coefficient of
    // `1e20` makes the censored row's score a difference of numbers near
    // `3e111`, whose rounding alone passes the last place of `f64::MAX`.
    let low = Sums {
        psi: &[0.0, 1e20, 1.0],
        score: -f64::MAX,
        ..EMPTY
    };
    // Coefficients of `4e28` and `2e6` against a feature of `3e99`, and of
    // `6e22` with no intercept against one of `2e95`: the rounding of the
    // score's two large parts alone passes the last place of `f64::MAX`.
    let wide = Sums {
        psi: &[0.0, 3.976_788_120_564_064e28, 1.761_551_898_283_757e6],
        score: -f64::MAX,
        ..EMPTY
    };
    let through = Sums {
        psi: &[6.446_960_463_588_298e22, 6.455_339_346_847_208e22],
        score: -f64::MAX,
        ..EMPTY
    };
    // A steep fit with no intercept: slope 1 at `σ = 1/7e7`.
    let steep = Sums {
        psi: &[7e7, 7e7],
        ..EMPTY
    };
    let rows: [(&Sums, f64, (f64, f64), f64, f64); 10] = [
        (&full, 1e100, (0.0, 1.0), INTERVAL, 1e100),
        (&full, 1.0, (-1e100, -1e100 + 1e92), INTERVAL, 1e100),
        (&full, 1.0, (-1e100, -1e100), EXACT, 1e100),
        (&full, 1.0, (-1e100, -1e100), LEFT, 1e100),
        // `w x²` of `5e292`, just past the last place of `f64::MAX`.
        (&full, 1e100, (0.0, 0.0), EXACT, 5e92),
        (&low, 3.3e91, (-1e100, -1e100), LEFT, 7e99),
        (
            &wide,
            -2.868_661_220_859_385_7e99,
            (-1.038_593_030_304_876e90, -1.038_593_030_304_876e90),
            RIGHT,
            2.715_654_990_970_409_7e80,
        ),
        (
            &through,
            2.182_400_563_412_681e95,
            (-2.124_170_178_401_706_3e95, -2.124_170_178_401_706_3e95),
            LEFT,
            1.470_556_076_716_187_3e94,
        ),
        // The score's bound takes each part at its size: a bracket's two
        // ends together, and an exact row's part beside the features'
        // term, pass the largest double though no one of them does.
        (&steep, 1e100, (-1e100, -5e99), INTERVAL, 1e100),
        (&steep, 1e100, (0.0, 0.0), EXACT, 1e100),
    ];
    for (i, (s, x, t, kind, w)) in rows.into_iter().enumerate() {
        let (m, moved) = recursed(s, x, t, kind, w);
        assert!(!moved, "row {i}");
        assert_eq!(m.solve_failures(), 1, "row {i}");
    }
}

/// A row whose every sum stays finite is added, however near the end of the
/// range a sum stands, and however far its own terms reach.
#[test]
fn a_row_that_fits_is_added() {
    let tiny_scale = Sums {
        psi: &[0.0, 0.0, 1e-100],
        ..EMPTY
    };
    let rows: [(Sums, f64, f64, f64, f64); 9] = [
        // Empty sums have room for `w t² = 1e300`.
        (EMPTY, 1.0, -1e100, EXACT, 1e100),
        // So has a `G̃` half full.
        (
            Sums {
                gram: f64::MAX / 2.0,
                ..EMPTY
            },
            1.0,
            -1e100,
            EXACT,
            1e100,
        ),
        // And a score's sum half full.
        (
            Sums {
                score: f64::MAX / 2.0,
                ..EMPTY
            },
            1.0,
            -1e100,
            EXACT,
            1e100,
        ),
        // A weight adds nothing to an exact count that is full.
        (
            Sums {
                exact: f64::MAX,
                ..EMPTY
            },
            1.0,
            0.0,
            EXACT,
            1e50,
        ),
        (
            Sums {
                score: f64::MAX - 1e301,
                ..EMPTY
            },
            1.0,
            -1e100,
            EXACT,
            1e100,
        ),
        (
            Sums {
                score: f64::MAX,
                ..tiny_scale
            },
            1.0,
            -1e100,
            EXACT,
            1e100,
        ),
        (tiny_scale, 1.0, -1e92, LEFT, 1e50),
        (tiny_scale, 1.0, -1e92, EXACT, 1e50),
        // A row censored far on the side that says next to nothing has
        // next to no bound, whatever its size.
        (
            Sums {
                score: f64::MAX,
                ..EMPTY
            },
            1e100,
            30.0,
            LEFT,
            1e100,
        ),
    ];
    for (i, (s, x, t, kind, w)) in rows.into_iter().enumerate() {
        let (_, moved) = recursed(&s, x, (t, t), kind, w);
        assert!(moved, "row {i}");
    }
}

/// The guard reads the sums only where a row's bound could reach the end of
/// the range: an ordinary row costs no pass over them.
#[test]
fn an_ordinary_row_reads_no_sum_to_guard_it() {
    let mut m = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    let before = super::sums_read();
    for (x, y) in stream(2, 200, 107, Some(0.0), None) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.started(0));
    assert_eq!(super::sums_read(), before);
}
