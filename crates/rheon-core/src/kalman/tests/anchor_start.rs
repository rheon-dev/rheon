//! PLAN 795: a slot whose posterior a re-map cannot carry is re-opened,
//! never pinned. A feature's first usable scale rests on two values; where
//! they nearly tie, that scale is a thousand times or more below the next
//! row's, and the re-map from it is past [`REMAP_LIMIT`]. Refused whole,
//! the slope's `P_ii`, collapsed by the row read at `z` of thousands, was
//! kept as a number of the new coordinates, about `1e-6` of the noise, and
//! with no process noise the slope stayed at its prior for good: -0.01
//! against a truth of 2 after 3,000 rows.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn near_tie(form: CovarianceForm, p0: f64) -> Kalman {
    let mut c = cfg(2, 1, vec![f64::INFINITY]);
    c.min_weight = 0.0;
    c.p0 = p0;
    Kalman::new(c).unwrap().with_covariance_form(form).unwrap()
}

/// `y = 0.5 + x0 + 2 x1 + e`, `x1`'s first two values `tie` apart (none:
/// ordinary draws), fed to `m`; `each` sees the model after every row.
fn feed(
    m: &mut Kalman,
    rows: usize,
    tie: Option<f64>,
    seed: u64,
    mut each: impl FnMut(usize, &Kalman),
) {
    let mut s = seed;
    for i in 0..rows {
        let mut x = [normal(&mut s), normal(&mut s)];
        if let Some(gap) = tie {
            if i == 0 {
                x[1] = -0.666;
            }
            if i == 1 {
                x[1] = -0.666 - gap;
            }
        }
        let y = 0.5 + x[0] + 2.0 * x[1] + normal(&mut s);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        each(i, m);
    }
}

/// The slot's variance, `P_ii` in the anchor's coordinates, in either form.
fn slot_var(m: &Kalman, i: usize) -> f64 {
    let k = m.cfg.k_total();
    m.cov(0)[i * k + i]
}

/// The repro: two first values of `x1` within `1e-3` (and `1e-6`) of each
/// other, a spread of 1. The slope on it learns as the control's does, in
/// both forms and at a prior of 1 and of `1e9`: within 0.1 of the truth of
/// 2 after 3,000 rows (the slope's standard error there is about 0.02),
/// where it read -0.01 with its variance at `1e-6` of the noise.
#[test]
fn a_near_tie_in_a_features_first_values_pins_no_slope() {
    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        for p0 in [1.0, 1e9] {
            for (seed, tie) in [(7u64, Some(1e-3)), (11, Some(1e-6)), (7, None)] {
                let mut m = near_tie(form, p0);
                feed(&mut m, 3000, tie, seed, |_, _| {});
                let coef = m.coefficients()[0].clone();
                let what = format!("{form:?}, p0 {p0}, tie {tie:?}: {coef:?}");
                assert!((coef[2] - 2.0).abs() < 0.1, "{what}");
                assert!((coef[1] - 1.0).abs() < 0.1, "{what}");
                // The slope's variance in the current coordinates is the
                // fit's, about `R / n`, not a pinned `1e-6`.
                let v = slot_var(&m, 2) * m.map_a[2] * m.map_a[2];
                assert!(v > 1e-4 && v < 1e-2, "{what}, P_22 {v}");
            }
        }
    }
}

/// On the row whose re-map is past [`REMAP_LIMIT`] for `x1`, that slot is
/// re-opened: its coefficient and its row and column of `P` (of `C` in the
/// square root) are 0, the slot holds nothing, and the intercept and the
/// other slope keep what they learned. The next row that observes the
/// target sizes it again, at `p0` times the prior's noise in the moments
/// as they stand, as a feature whose scale becomes usable late is sized.
#[test]
fn a_slot_the_re_map_cannot_carry_is_re_opened_and_sized_again() {
    for form in [CovarianceForm::Covariance, CovarianceForm::SquareRoot] {
        let mut m = near_tie(form, 1.0);
        let mut seen = [false; 2];
        feed(&mut m, 4, Some(1e-3), 7, |i, m| {
            let k = 3;
            let p = m.cov(0);
            if i == 2 {
                // Row 2 sized `x1` against the two tied values' scale,
                // about 5e-4, and moved it to about 1.
                assert_eq!(m.beta[0][2], 0.0, "{form:?}");
                assert!(
                    (0..k).all(|j| p[2 * k + j] == 0.0 && p[j * k + 2] == 0.0),
                    "{form:?}: {p:?}"
                );
                assert!(!m.sized::<true>(0, 2) || form == CovarianceForm::Covariance);
                assert!(p[0] > 0.0 && p[k + 1] > 0.0, "{form:?}: {p:?}");
                assert!(m.beta[0][1] != 0.0);
                assert_eq!((m.map_a[2], m.map_c[2]), (1.0, 0.0));
                seen[0] = true;
            }
            if i == 3 {
                assert!(p[2 * k + 2] > 0.0, "{form:?}: sized again: {p:?}");
                assert!(m.beta[0][2] != 0.0, "{form:?}: it learned row 3");
                seen[1] = true;
            }
        });
        assert_eq!(seen, [true; 2], "{form:?}");
    }
}

/// The re-open replaces the slot's posterior by its prior. Under a
/// `coef_prior` the prior is the offset `c_i x_i` on the raw feature, which
/// the seeding moved into the coordinates as `b_i = c_i s^a_i` and `b_0 +=
/// c_i m^a_i`; the re-open takes that shift out of `b_0` again, so a slot at
/// its prior mean re-opens with the coefficients in the caller's units as
/// they were, and the slope reads its prior.
#[test]
fn a_re_opened_slot_returns_to_its_coef_prior() {
    let mut c = cfg(1, 1, vec![f64::INFINITY]);
    c.min_weight = 0.0;
    c.decay = Decay::Lam(0.9);
    c.coef_prior = Some(vec![vec![0.25, 1.5]]);
    let mut m = Kalman::new(c).unwrap();
    let mut s = 5u64;
    for i in 0..12 {
        let x = [3.0 + normal(&mut s)];
        m.step(
            &x,
            &[Some(1.0 + x[0] + 0.1 * normal(&mut s))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    // The slope at its prior mean, in the anchor's coordinates.
    let (hi, lo) = (m.anchor_hi[1], m.anchor_lo[1]);
    let b1 = m.beta[0][1];
    m.beta[0][1] = 1.5 * m.anchor_scale[1];
    m.beta[0][0] += (1.5 * m.anchor_scale[1] - b1) / m.anchor_scale[1] * (hi + lo);
    let before = m.coefficients()[0].clone();
    assert!((before[1] - 1.5).abs() < 1e-12, "{before:?}");
    // A row with no target at the input's far end moves the mean by far
    // more than `REMAP_LIMIT` of the anchor's scale.
    m.step(&[1e9], &[None], 1.0, 1.0);
    assert!(!m.sized::<false>(0, 1), "re-opened: {:?}", m.p[0]);
    let after = m.coefficients()[0].clone();
    assert_eq!(after[1], 1.5, "the slope reads its prior");
    assert!(
        (after[0] - before[0]).abs() <= 1e-12 * before[0].abs().max(1.0),
        "{after:?} against {before:?}"
    );
}
