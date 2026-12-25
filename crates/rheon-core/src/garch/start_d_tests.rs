//! FIGARCH's `d` where `φ = β`: the lag polynomials cancel, the information
//! has one direction no row tells apart, and `d` has no part in it.

use super::*;

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// `n` rows of a FIGARCH at `theta` after 3,000 discarded, weights of 1.
fn series(theta: [f64; 4], n: usize, seed: u64) -> Vec<[f64; 2]> {
    let (mut s, mut dl) = (seed, [0.0; 4]);
    let mut f = Filter::new(GarchVol::Figarch, 4, 100, 1.0);
    let mut out = Vec::new();
    for t in 0..n + 3_000 {
        let v = f.predict(GarchVol::Figarch, &theta, &[], &mut dl, 0.0);
        let (a, b) = (uniform(&mut s), uniform(&mut s));
        let e = v.sqrt() * (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos();
        f.push(GarchVol::Figarch, e, v, &dl);
        if t >= 3_000 {
            out.push([e, 1.0]);
        }
    }
    out
}

fn info(rows: &[[f64; 2]], theta: [f64; 4]) -> Vec<f64> {
    let e = figarch_likelihood(rows, backcast(rows), 100, &theta, true);
    assert!(e.f.is_finite());
    e.h
}

/// The oracle: with `φ = β = ψ` the slope in `β` is `ω/(1 − ψ)` of `ω`'s
/// less `φ`'s, so `(ω, φ, d)` alone span what the rows tell, and `d`'s error
/// is that of their information, inverted by faer's LU.
fn without_beta(h: &[f64], scale: f64) -> f64 {
    let three: Vec<f64> = (0..9).map(|e| h[e / 3 * 4 + e % 3] * scale).collect();
    crate::oracle::solve(&three, &[0.0, 0.0, 1.0])[2].sqrt()
}

#[test]
fn where_phi_is_beta_ds_error_is_that_of_what_the_rows_tell() {
    for psi in [0.0, 0.1, 0.25] {
        for seed in 0..6 {
            let rows = series([0.1, 0.2, 0.45, 0.4], 1_000, 40 + seed);
            for units in [1e-6, 1.0, 1e6] {
                let rows: Vec<[f64; 2]> = rows.iter().map(|r| [r[0] * units, r[1]]).collect();
                let h = info(&rows, [0.1 * units * units, psi, 0.45, psi]);
                let want = without_beta(&h, 1.0);
                assert!(want > 0.0 && want < 1.0, "{want}");
                let got = figarch_d_se(&h, 1.0);
                assert!(
                    (got / want - 1.0).abs() < 1e-6,
                    "{psi} {seed} {units:e}: {got} for {want}"
                );
            }
        }
    }
}

/// The last bits of the information do not decide: each entry moved by up to
/// two ulps, the error is the same number.
#[test]
fn rounding_does_not_decide_ds_error() {
    let rows = series([0.1, 0.2, 0.45, 0.4], 1_000, 3);
    let mut s = 8u64;
    for psi in [0.0, 0.2] {
        let h = info(&rows, [0.1, psi, 0.45, psi]);
        let want = without_beta(&h, 1.0);
        for _ in 0..500 {
            let mut near = h.clone();
            for i in 0..4 {
                for j in 0..=i {
                    let v = h[i * 4 + j] * (1.0 + f64::EPSILON * (4.0 * uniform(&mut s) - 2.0));
                    (near[i * 4 + j], near[j * 4 + i]) = (v, v);
                }
            }
            let got = figarch_d_se(&near, 1.0);
            assert!((got / want - 1.0).abs() < 1e-6, "{psi}: {got} for {want}");
        }
    }
}

/// Where the rows tell every parameter apart the error is the inverse's own
/// entry, to the bit, and where they tell `d` from nothing it has none.
#[test]
fn a_regular_information_gives_the_inverses_entry_to_the_bit() {
    let rows = series([0.1, 0.2, 0.45, 0.4], 1_000, 3);
    for beta in [0.0, 0.1, 0.19, 0.201, 0.3, 0.6] {
        let h = info(&rows, [0.1, 0.2, 0.45, beta]);
        for scale in [0.5, 1.0, 3.0] {
            let want = fisher_se(&h, 4, scale, 2);
            assert!(want.is_finite());
            assert_eq!(figarch_d_se(&h, scale).to_bits(), want.to_bits(), "{beta}");
        }
    }
    // `d` is another parameter's copy, or has no information of its own.
    let mut h = [0.0; 16];
    (0..4).for_each(|i| h[i * 5] = 1.0);
    (h[6], h[9]) = (1.0, 1.0);
    assert!(figarch_d_se(&h, 1.0).is_infinite());
    (h[6], h[9], h[10]) = (0.0, 0.0, 0.0);
    assert!(figarch_d_se(&h, 1.0).is_infinite());
}

/// The floor's two sides, for a direction of the other three and for `d`
/// itself: an information of slopes `φ` and `β` whose correlation leaves
/// `β` a pivot of `p`, in units far apart, `d` tied to `φ`.
#[test]
fn a_pivot_is_left_out_at_the_floor_and_kept_over_it() {
    let units = [1e-8, 3.0, 20.0, 5.0];
    let info = |c: [f64; 16]| -> Vec<f64> {
        (0..16)
            .map(|e| c[e] * units[e / 4] * units[e % 4])
            .collect()
    };
    let tied = |i: usize, j: usize, p: f64| {
        let mut c = [0.0; 16];
        (0..4).for_each(|i| c[i * 5] = 1.0);
        let r = (1.0 - p).sqrt();
        (c[i * 4 + j], c[j * 4 + i]) = (r, r);
        c
    };
    // `d` holds 0.6 of `φ` and as much of its near copy `β`.
    for (p, kept) in [(2e-10, true), (0.5e-10, false), (0.0, false)] {
        let mut c = tied(1, 3, p);
        let r = c[7];
        (c[6], c[9], c[11], c[14]) = (0.6, 0.6, 0.6 * r, 0.6 * r);
        let h = info(c);
        let got = figarch_d_se(&h, 2.0);
        // Without `β`, `d` keeps `1 − 0.36` of its information.
        let want = 1.0 / (20.0 * (2.0_f64 * 0.64).sqrt());
        assert!((got / want - 1.0).abs() < 1e-5, "{p:e}: {got} for {want}");
        let whole = fisher_se(&h, 4, 2.0, 2);
        assert_eq!(
            got.to_bits() == whole.to_bits(),
            kept,
            "{p:e}: {got} and {whole}"
        );
    }
    // `d` itself all but `φ`'s copy: an error over the floor, none under it.
    for (p, some) in [(2e-10, true), (0.5e-10, false)] {
        assert_eq!(
            figarch_d_se(&info(tied(1, 2, p)), 1.0).is_finite(),
            some,
            "{p:e}"
        );
        // The same beside `φ = β`, where the other form reads it.
        let mut c = tied(1, 2, p);
        let r = c[6];
        (c[7], c[13], c[11], c[14]) = (1.0, 1.0, r, r);
        assert_eq!(
            figarch_d_se(&info(c), 1.0).is_finite(),
            some,
            "beside: {p:e}"
        );
    }
}

/// `t` at which `1 − r² − t²`, taken in that order, is the floor to the bit,
/// and one just over it.
fn at_the_floor(r: f64) -> [f64; 2] {
    let left = 1.0 - r * r;
    let t = (left - PIVOT_FLOOR).sqrt();
    assert_eq!((left - t * t).to_bits(), PIVOT_FLOOR.to_bits());
    let over = 0.5 * t;
    assert!(left - over * over > PIVOT_FLOOR);
    [t, over]
}

/// A pivot of exactly the floor is not over it, for a direction of the other
/// three and for `d` itself.
#[test]
fn a_pivot_of_exactly_the_floor_is_left_out() {
    let mut r = (1.0 - PIVOT_FLOOR).sqrt();
    while 1.0 - r * r <= PIVOT_FLOOR {
        r = r.next_down();
    }
    let unit = |pairs: &[(usize, usize, f64)]| {
        let mut h = [0.0; 16];
        (0..4).for_each(|i| h[i * 5] = 1.0);
        for &(i, j, v) in pairs {
            (h[i * 4 + j], h[j * 4 + i]) = (v, v);
        }
        h
    };
    let [at, over] = at_the_floor(r);
    // `φ` keeps the floor beside `β` and `ω`, and holds 1e-6 of `d`: taken
    // in, it would leave `d` 0.99 of its information.
    for (t, own) in [(at, 1.0), (over, 0.99)] {
        let got = figarch_d_se(&unit(&[(1, 3, r), (0, 1, t), (1, 2, 1e-6)]), 1.0);
        assert!((got * got * own - 1.0).abs() < 1e-5, "{t:e}: {got}");
    }
    // `d` keeps the floor beside `β`, of which `φ` is the copy, and `ω`.
    for (t, some) in [(at, false), (over, true)] {
        let h = unit(&[(1, 3, 1.0), (1, 2, r), (2, 3, r), (0, 2, t)]);
        assert_eq!(figarch_d_se(&h, 1.0).is_finite(), some, "{t:e}");
    }
}

fn start(rows: &[[f64; 2]], truncation: usize) -> StartFit {
    let v = mean_square(rows);
    let bc = backcast(rows);
    fit(
        GarchVol::Figarch,
        GarchDist::Normal,
        false,
        false,
        truncation,
        rows,
        &[],
        bc,
        v,
    )
    .unwrap()
}

/// How often a fit meets it. Ordinary rows: next to never. Rows whose level
/// falls by 1e-5 half way: the fit goes to `φ = β = 0`, and each such start
/// is read alike.
#[test]
#[ignore = "extended: 192 FIGARCH fits of 500 to 2,000 rows, 24 of them at 1,000 lags"]
fn starts_at_phi_equal_to_beta_are_read_alike() {
    for (name, theta, n, fall, lags) in [
        ("ordinary", [0.1, 0.2, 0.45, 0.4], 2_000, 1.0, 100),
        ("ordinary", [0.1, 0.2, 0.45, 0.4], 500, 1.0, 100),
        ("pure", [0.1, 0.0, 0.45, 0.0], 2_000, 1.0, 100),
        ("pure", [0.1, 0.0, 0.45, 0.0], 500, 1.0, 100),
        ("equal", [0.1, 0.2, 0.45, 0.2], 2_000, 1.0, 100),
        ("no effect", [1.0, 0.0, 0.0, 0.0], 1_000, 1.0, 100),
        ("falling", [0.1, 0.2, 0.45, 0.4], 2_000, 1e-5, 100),
        ("falling", [0.1, 0.2, 0.45, 0.4], 2_000, 1e-5, 1_000),
    ] {
        let (mut meets, mut served, mut lost, mut under) = (0, 0, 0, 0);
        for seed in 0..24 {
            let mut rows = series(theta, n, 1 + seed);
            rows[n / 2..].iter_mut().for_each(|r| r[0] *= fall);
            let got = start(&rows, lags);
            let se = got.d_se.unwrap();
            let same = (got.theta[1] - got.theta[3]).abs() < 1e-6;
            meets += usize::from(same);
            served += usize::from(got.se_ok);
            lost += usize::from(same && !se.is_finite());
            // Over the floor the reading is the whole inverse's, to the bit.
            let h = figarch_likelihood(&rows, backcast(&rows), lags, &got.theta, true).h;
            under += usize::from(collinear(&h, 4, 4));
        }
        println!(
            "STARTS {name} {n} rows {lags} lags: {meets} at phi = beta, {served} pass, {lost} without an error, {under} with a pivot under the floor, of 24"
        );
        assert_eq!(lost, 0, "{name} {n} {lags}");
    }
}
