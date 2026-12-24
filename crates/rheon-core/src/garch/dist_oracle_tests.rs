//! `garch::dist` against mpmath's values of its definitions: the Fisher
//! information of the standardized t, and the skewed t's log density and
//! scores, near the middle and past the largest square.

use super::dist::{log_density, scores, student_t_fisher_block};

fn near(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{what}: {got} against {want}"
    );
}

/// `E[∇l ∇lᵀ]` in `(ln s, ν)` of the standardized t, `l` its log density at
/// `s = 1`, integrated by mpmath (`dps` 30, tanh-sinh over `[0, ∞)`, twice
/// by symmetry), the gradient the hand derivative checked against mpmath's
/// own differences.
#[test]
fn the_t_fisher_block_is_the_integral_of_the_score_products() {
    // (ν, I_ss, I_sν, I_νν)
    #[rustfmt::skip]
    const WANT: [(f64, f64, f64, f64); 5] = [
        (2.5, 0.22727272727272727, 0.31168831168831169, 0.44596915881565817),
        (3.0, 0.25, 0.125, 0.072467033424113218),
        (5.0, 0.3125, 0.020833333333333333, 0.0030225889796687738),
        (8.0, 0.36363636363636364, 0.0050505050505050505, 0.00035695475701782004),
        (30.0, 0.45454545454545455, 0.00010473397570171764, 1.757198874716096e-6),
    ];
    for (nu, ss, sn, nn) in WANT {
        let (i_ss, i_sn, i_nn) = student_t_fisher_block(nu);
        near(i_ss, ss, 1e-14, &format!("ss at {nu}"));
        near(i_sn, sn, 1e-12, &format!("s nu at {nu}"));
        // `I_νν` is a sum of terms about 3 times its size apart at ν = 30
        near(i_nn, nn, 1e-9, &format!("nu nu at {nu}"));
    }
}

/// mpmath's `(z, ν, λ, log f, w, ∂/∂ν, ∂/∂λ)`: the log density, and the
/// derivatives `mp.diff` takes of it, `w = −z ∂ log f/∂z − 1`, the side of
/// the branch at `z = −a/b` held at `z`'s. The rows past `10¹⁵⁴` are where
/// `z²`, or `m²`, is past the largest double.
#[rustfmt::skip]
const WANT: [(f64, f64, f64, f64, f64, f64, f64); 13] = [
    (0.7, 6.0, 0.0, -1.1621398939174696, -0.23608017817371938, 0.0028969601845369487, -0.87305122494432071),
    (-2.3, 4.5, 0.0, -3.8056802088626171, 2.7349165596919127, 0.10188552710998063, -1.3847854382675237),
    (1e155, 6.0, 0.0, -2494.2104813363175, 6.0, -355.36735608074375, 7.0),
    (-1e160, 4.5, 0.0, -2024.4352496789455, 4.5, -366.93229223393438, -5.5),
    (3e200, 30.0, 0.0, -14259.328161493714, 30.0, -459.39687005621057, 31.0),
    (0.7, 6.0, -0.2, -0.96594436409888063, -0.25195055159128188, -0.0081935901470117236, -1.075938114797245),
    (-1.4, 4.5, 0.5, -2.6101701775834627, 4.3876293564820721, 0.29271091160358302, -2.3367431129790705),
    (2.5, 8.0, 0.3, -3.6816140841595778, 2.6313913911266005, 0.016159136222112565, 0.64200920491051189),
    (-0.1, 3.0, -0.7, -0.80919551924455474, -0.86558213189790119, -0.18883649624625382, 0.20006605678347961),
    (1e155, 6.0, -0.3, -2496.9031643422505, 6.0, -355.7394062840944, 11.26463700234192),
    (-1e160, 4.5, 0.5, -2028.7067052815584, 4.5, -367.65549239178347, -12.661315231145969),
    (3e200, 30.0, 0.9, -14244.518971606058, 30.0, -458.91082741448317, 6.7266775483845607),
    (-2e154, 3.0, -0.6, -1420.3411574882022, 3.0, -353.10363931410291, -0.84137494864921403),
];

#[test]
fn the_log_density_and_its_scores_are_mpmaths() {
    for (z, nu, lam, lf, w, s_nu, s_lam) in WANT {
        let at = format!("z {z} nu {nu} lambda {lam}");
        near(log_density(z, nu, lam), lf, 1e-13, &at);
        if lam == 0.0 {
            // Student's t has no skew score
            let got = scores(z, nu, lam, false);
            near(got.0, w, 1e-13, &format!("w {at}"));
            near(got.1, s_nu, 1e-12, &format!("nu {at}"));
            assert_eq!(got.2, 0.0, "{at}");
        }
        let got = scores(z, nu, lam, true);
        near(got.0, w, 1e-13, &format!("w, skewed, {at}"));
        near(got.1, s_nu, 1e-12, &format!("nu, skewed, {at}"));
        near(got.2, s_lam, 1e-12, &format!("lambda, skewed, {at}"));
    }
}
