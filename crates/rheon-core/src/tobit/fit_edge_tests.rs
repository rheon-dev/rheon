//! `tobit`'s row arithmetic where it changes form, and past what a double
//! holds.

use super::*;

/// `ln Φ(a)` alone is the number the reading with derivatives gives, to the
/// bit, at each switch of its form and beside it.
#[test]
fn ln_cdf_alone_is_the_readings_to_the_bit() {
    for a in [-5.0, 0.0, -0.0] {
        for a in [f64::next_down(a), a, f64::next_up(a)] {
            assert_eq!(ln_cdf(a).to_bits(), ln_cdf_at(a).ln.to_bits(), "{a:e}");
        }
    }
}

/// A row whose log-likelihood passes the largest double is no reading, though
/// its score and information are numbers.
#[test]
fn a_row_whose_likelihood_is_not_a_number_is_not_read() {
    assert!(read_row(0.0, 1.0, 1e200, EXACT).is_none());
    let far = read_row(0.0, 1.0, 1e150, EXACT).unwrap();
    assert_eq!((far.g, far.c), (1e150, 1.0));
}

/// The likelihood is read only where `θ` is a number above 0, though rows all
/// censored read as well at a negative one.
#[test]
fn the_likelihood_is_read_only_at_a_theta_above_zero() {
    let d = Design {
        nf: 0,
        icpt: true,
        two: false,
        about: None,
    };
    let rows = [1.0, LEFT, 1.0, -0.5, RIGHT, 2.0];
    let mut wk = Work::default();
    for theta in [-1.0, 0.0, f64::INFINITY, f64::NAN] {
        let got = evaluate(&d, &rows, 1.0, None, &[0.3, theta], true, &mut wk);
        assert!(got.is_none(), "{theta}: {got:?}");
    }
    assert!(evaluate(&d, &rows, 1.0, None, &[0.3, 0.5], true, &mut wk).is_some());
}

/// The yardstick is the diagonal of the information the rows would carry were
/// each seen exactly, at its target or its bracket's midpoint, `Σ v z_i²` and
/// for `θ`, `Σ v (t² + 1/θ²)`; the frozen rows add their own information's,
/// `n/θ²` of it for `θ`.
#[test]
fn the_yardstick_is_the_information_of_the_rows_seen_exactly() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
        about: None,
    };
    // Rows `[x, t, t₂, kind, weight]`.
    let rows = [
        [0.5, 1.0, 1.0, EXACT, 2.0],
        [-1.0, 0.25, 0.25, LEFT, 1.5],
        [2.0, 0.7, 0.7, RIGHT, 0.5],
        [1.0, -0.5, 1.9, INTERVAL, 1.25],
    ];
    let (psi, decay) = ([0.3, -0.4, 1.7], 0.5);
    let theta: f64 = 1.7;
    // The frozen rows' `G̃`, packed lower, and their exact rows' weight.
    let gram = [3.0, 0.2, 2.0, -0.1, 0.3, 4.0];
    let score = [0.1, -0.2, 0.3];
    let frozen = Frozen {
        gram: &gram,
        score: &score,
        exact: 2.5,
    };
    let mut want = [3.0, 2.0, 4.0 + 2.5 / (theta * theta)];
    for [x, t, t2, _, w] in rows {
        let (v, mid) = (decay * w, 0.5 * (t + t2));
        want[0] += v;
        want[1] += v * x * x;
        want[2] += v * (mid * mid + 1.0 / (theta * theta));
    }
    let mut wk = Work::default();
    evaluate(
        &d,
        rows.as_flattened(),
        decay,
        Some(frozen),
        &psi,
        true,
        &mut wk,
    )
    .unwrap();
    for (got, want) in wk.yard.iter().zip(want) {
        assert!((got - want).abs() <= 1e-13 * want, "{got} {want}");
    }
}

/// The frozen rows stand for `h'ψ − ½ ψ'G̃ψ + n ln θ` beside the rows held:
/// its value, its gradient `h − G̃ψ + (n/θ) e_θ` and its information `G̃ +
/// (n/θ²) e_θe_θ'`, `G̃` packed lower.
#[test]
fn the_frozen_rows_add_their_quadratic_its_gradient_and_its_information() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: false,
        about: None,
    };
    let rows = [0.5, 1.0, EXACT, 2.0, -1.0, 0.25, LEFT, 1.5];
    let psi = [0.3, -0.4, 1.7];
    let full = [[3.0, 0.2, -0.1], [0.2, 2.0, 0.3], [-0.1, 0.3, 4.0]];
    let gram = [3.0, 0.2, 2.0, -0.1, 0.3, 4.0];
    let score = [0.7, -0.2, 0.9];
    let n = 2.5;
    let frozen = Frozen {
        gram: &gram,
        score: &score,
        exact: n,
    };
    let (mut alone, mut wk) = (Work::default(), Work::default());
    let without = evaluate(&d, &rows, 0.5, None, &psi, true, &mut alone).unwrap();
    let with = evaluate(&d, &rows, 0.5, Some(frozen), &psi, true, &mut wk).unwrap();
    let theta = psi[2];
    let g_psi: Vec<f64> = full
        .iter()
        .map(|row| row.iter().zip(psi).map(|(g, p)| g * p).sum())
        .collect();
    let quad: f64 = (0..3)
        .map(|i| score[i] * psi[i] - 0.5 * psi[i] * g_psi[i])
        .sum();
    let want = without + quad + n * theta.ln();
    assert!((with - want).abs() <= 1e-13, "{with} {want}");
    for i in 0..3 {
        let barrier = if i == 2 { n / theta } else { 0.0 };
        let want = alone.grad[i] + score[i] - g_psi[i] + barrier;
        assert!((wk.grad[i] - want).abs() <= 1e-13, "grad {i}");
        for (m, g) in full[i].iter().enumerate().take(i + 1) {
            let barrier = if i == 2 && m == 2 {
                n / (theta * theta)
            } else {
                0.0
            };
            let want = alone.info[at(i, m)] + g + barrier;
            assert!((wk.info[at(i, m)] - want).abs() <= 1e-13, "info {i} {m}");
        }
    }
}

/// A likelihood is no reading where its value is no number, nor, with its
/// derivatives asked for, where one of them is none; asked for alone, it does
/// not read the derivatives a call before left.
#[test]
fn a_likelihood_or_derivative_past_a_double_is_no_reading() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: false,
        about: None,
    };
    let mut wk = Work::default();
    // The value and the score are numbers, `x²` in the information is not.
    let rows = [1e200, 1.0, EXACT, 1.0];
    let psi = [0.0, 0.0, 1.0];
    assert!(evaluate(&d, &rows, 1.0, None, &psi, true, &mut wk).is_none());
    assert!(evaluate(&d, &rows, 1.0, None, &psi, false, &mut wk).is_some());
    // The derivatives are numbers, the value, `v e²/2`, is not.
    let rows = [0.0, 0.0, EXACT, 1e300];
    let psi = [1e5, 0.0, 1.0];
    let mut wk = Work::default();
    assert!(evaluate(&d, &rows, 1.0, None, &psi, true, &mut wk).is_none());
    assert!(wk.grad.iter().chain(&wk.info).all(|v| v.is_finite()));
}

/// A positive root past the largest double is no solution, and `ψ` is left.
#[test]
fn a_theta_past_a_double_is_no_root() {
    let (mut y, mut psi) = ([0.0], [-7.0]);
    assert!(!root(&[1e-10], 1, &[0.0], 1e300, &mut y, &mut psi));
    assert_eq!(psi, [-7.0]);
    assert!(root(&[1e-10], 1, &[0.0], 1.0, &mut y, &mut psi));
    assert!((psi[0] - 1e10).abs() <= 1e-4, "{}", psi[0]);
}

/// The batch fit starts from the rows that weigh something, every slope 0:
/// with no intercept the first coefficient is a slope.
#[test]
fn a_start_reads_only_rows_of_weight_and_sets_no_slope() {
    let d = Design {
        nf: 1,
        icpt: false,
        two: false,
        about: None,
    };
    let rows = [0.3, 2.0, EXACT, 1.0, -1.0, 6.0, EXACT, 1.0];
    let got = start(&d, &rows, 1.0);
    assert_eq!(got, [0.0, 0.5]);
    let mut with_none = vec![5.0, 100.0, EXACT, 0.0];
    with_none.extend(rows);
    assert_eq!(start(&d, &with_none, 1.0), got);
}

/// Every weight times a power of 4 scales the likelihood, its derivatives,
/// the decrement's cut and the room left for rounding alike, so the batch fit
/// takes the same steps: the same `ψ` to the bit, in the same passes, and the
/// information times the factor. The streams are short and far from normal,
/// so that some of their Newton steps overshoot and are halved.
#[test]
fn a_factor_on_every_weight_leaves_every_step_of_a_batch_fit() {
    const FACTOR: f64 = (1_u64 << 40) as f64;
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
        about: None,
    };
    let mut s = 11_u64;
    let mut uniform = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut converged = 0;
    for stream in 0..400 {
        let n = 4 + stream % 17;
        let mut rows = Vec::new();
        for _ in 0..n {
            let x = 4.0 * uniform() - 2.0;
            let t = x + (8.0 * uniform() - 4.0).powi(3);
            let kind = [EXACT, EXACT, LEFT, RIGHT, INTERVAL][(5.0 * uniform()) as usize];
            let t2 = if kind == INTERVAL {
                t + 3.0 * uniform()
            } else {
                t
            };
            rows.extend([x, t, t2, kind, 0.25 + 2.0 * uniform()]);
        }
        let scale: f64 = rows.as_chunks::<5>().0.iter().map(|r| r[4]).sum();
        let heavy: Vec<f64> = rows
            .as_chunks::<5>()
            .0
            .iter()
            .flat_map(|&[x, t, t2, kind, w]| [x, t, t2, kind, w * FACTOR])
            .collect();
        let mut wk = Work::default();
        let one = fit(&d, &rows, 1.0, None, scale, &mut wk);
        let many = fit(&d, &heavy, 1.0, None, scale * FACTOR, &mut wk);
        match (one, many) {
            (
                Fit::Converged { psi, info, passes },
                Fit::Converged {
                    psi: psi2,
                    info: info2,
                    passes: passes2,
                },
            ) => {
                converged += 1;
                assert_eq!((psi, passes), (psi2, passes2), "stream {stream}");
                for (a, b) in info.iter().zip(info2) {
                    assert_eq!(a * FACTOR, b, "stream {stream}");
                }
            }
            (one, many) => assert_eq!(one, many, "stream {stream}"),
        }
    }
    assert!(converged > 200, "{converged}");
}

/// From these rows' start a full Newton step lands where the likelihood is far
/// lower; it is halved until the likelihood does not fall, but for its own
/// rounding, so it rises or stays from pass to pass. That room is a share of
/// the likelihood's size, so weights of `1e-30` in all, where a fall is as
/// small, take the same steps to the bit.
#[test]
fn the_likelihood_never_falls_from_one_pass_of_a_batch_fit_to_the_next() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
        about: None,
    };
    // Rows `[x, t, t₂, kind, weight]`.
    let streams: [&[f64]; 2] = [
        &[
            -0.9583705317632703,
            -0.16681867691950053,
            0.5544109803666168,
            2.0,
            0.019340448471594968,
            -0.6777043965077261,
            3.4755142907280225,
            4.376341444885526,
            2.0,
            0.0763768522899163,
            0.32474904940872973,
            0.30702791407631014,
            0.30702791407631014,
            -1.0,
            0.02693203856858183,
            -1.2915010272600362,
            0.1506549379923663,
            1.0418618448231536,
            2.0,
            36.704511846813375,
            -1.8823805612347346,
            0.5011082127579765,
            0.5011082127579765,
            1.0,
            18.546022097460956,
        ],
        &[
            -0.05288312247833815,
            0.39503070849123767,
            0.9603656673096744,
            2.0,
            4.691635698738357,
            -0.9815163638254738,
            -0.46084262997810344,
            -0.46084262997810344,
            -1.0,
            0.016506694262018416,
            -0.04558255023395885,
            0.21995345515665132,
            0.21995345515665132,
            1.0,
            0.012034042813911237,
            0.8723611174773338,
            0.5556338333386195,
            0.5556338333386195,
            0.0,
            0.03617560363646789,
        ],
    ];
    for rows in streams {
        let scale: f64 = rows.as_chunks::<5>().0.iter().map(|r| r[4]).sum();
        let mut wk = Work::default();
        let from = start(&d, rows, 1.0);
        let first = evaluate(&d, rows, 1.0, None, &from, true, &mut wk).unwrap();
        let mut l = Vec::new();
        assert!(factor(&wk.info, 3, &mut l));
        let mut step = wk.grad.clone();
        chol_solve_in(&l, 3, &mut step);
        let full: Vec<f64> = from.iter().zip(&step).map(|(a, b)| a + b).collect();
        let at_full = evaluate(&d, rows, 1.0, None, &full, false, &mut wk).unwrap();
        assert!(at_full < first - 1.0, "{at_full} {first}");

        LIKELIHOODS.set(Some(Vec::new()));
        let got = fit(&d, rows, 1.0, None, scale, &mut wk);
        let seen = LIKELIHOODS.take().unwrap();
        assert!(matches!(got, Fit::Converged { .. }), "{got:?}");
        assert!(seen.len() > 2, "{seen:?}");
        for pass in seen.windows(2) {
            assert!(pass[1] >= pass[0] - 1e-9 * scale, "{seen:?}");
        }

        // A power of 4, so that no root of a weight rounds.
        let tiny = 1.0 / (1_u128 << 100) as f64;
        let mut light = rows.to_vec();
        for row in light.as_chunks_mut::<5>().0 {
            row[4] *= tiny;
        }
        LIKELIHOODS.set(Some(Vec::new()));
        fit(&d, &light, 1.0, None, scale * tiny, &mut wk);
        let light_seen = LIKELIHOODS.take().unwrap();
        let want: Vec<f64> = seen.iter().map(|f| f * tiny).collect();
        assert_eq!(light_seen, want);
    }
}

/// Leverages are read only where the rows' weights sum to a number above 0;
/// where their squares are lost under it, they count no rows.
#[test]
fn leverages_need_weights_that_sum_to_a_number_above_zero() {
    let d = Design {
        nf: 0,
        icpt: true,
        two: false,
        about: None,
    };
    // The information of one exact row at `ψ = (0, 1)`, packed lower.
    let (psi, info) = ([0.0, 1.0], [1.0, 0.0, 1.0]);
    let mut wk = Work::default();
    for w in [0.0, f64::MAX] {
        let rows = [0.5, EXACT, w, -0.5, EXACT, w];
        let got = leverage(&d, &rows, 1.0, &psi, &info, &mut wk);
        assert!(got.is_none(), "{w:e}: {got:?}");
    }
    let got = leverage(&d, &[0.5, EXACT, 1e-200], 1.0, &psi, &info, &mut wk).unwrap();
    assert_eq!(got.n_kish, 0.0);
}
