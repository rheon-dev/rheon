//! Temme's coefficients `c₀(η), …, c₃(η)` of the uniform expansion's Taylor
//! series in `η` (DLMF 8.12.8 and 8.12.10: `c₀ = 1/(λ − 1) − 1/η`, `c_k =
//! c′_{k−1}/η + (−1)ᵏ γ_k/(λ − 1)`, `γ` Stirling's `1/12, 1/288,
//! −139/51840`, with `η²/2 = λ − 1 − ln λ`), against the same series made
//! another way: power-series arithmetic over the rationals, by Newton's
//! method on `u − ln(1 + u) = η²/2` for `u = λ − 1 = η + …`, `1/u` by
//! series inversion, the derivative and the division by `η` term by term,
//! then each coefficient rounded once to the nearest double. A coefficient
//! with its sign changed, or its digits, moves the expansion by `2 |v_i|
//! |η|^i` at most `0.3^i` (the domain's edge): under a double's last place
//! of the result from the sixth power, and far under the expansion's own
//! rounding, `4 y` ulps at `y = a η²/2`, so no value of the distribution
//! tells the table from its copy; the coefficients are held here.

use super::TEMME;

const TEMME_EXACT: [[f64; 16]; 4] = [
    [
        -0.3333333333333333,
        0.08333333333333333,
        -0.014814814814814815,
        0.0011574074074074073,
        0.0003527336860670194,
        -0.0001787551440329218,
        3.919263178522438e-05,
        -2.185448510679992e-06,
        -1.85406221071516e-06,
        8.296711340953087e-07,
        -1.7665952736826078e-07,
        6.707853543401498e-09,
        1.0261809784240309e-08,
        -4.382036018453353e-09,
        9.14769958223679e-10,
        -2.5514193994946248e-11,
    ],
    [
        -0.001851851851851852,
        -0.003472222222222222,
        0.0026455026455026454,
        -0.0009902263374485596,
        0.00020576131687242798,
        -4.018775720164609e-07,
        -1.8098550334489977e-05,
        7.64916091608111e-06,
        -1.6120900894563446e-06,
        4.647127802807434e-09,
        1.378633446915721e-07,
        -5.752545603517705e-08,
        1.1951628599778148e-08,
        -1.7543241719747647e-11,
        -1.0091543710600413e-09,
        4.162792991842583e-10,
    ],
    [
        0.004133597883597883,
        -0.0026813271604938273,
        0.0007716049382716049,
        2.0093878600823047e-06,
        -0.0001073665322636516,
        5.2923448829120125e-05,
        -1.2760635188618728e-05,
        3.423578734096138e-08,
        1.3721957309062934e-06,
        -6.298992138380055e-07,
        1.4280614206064242e-07,
        -2.0477098421990866e-10,
        -1.409252991086752e-08,
        6.228974084922022e-09,
        -1.3670488396617114e-09,
        9.428356159014678e-13,
    ],
    [
        0.0006494341563786008,
        0.00022947209362139917,
        -0.0004691894943952557,
        0.00026772063206283885,
        -7.561801671883977e-05,
        -2.396505113867297e-07,
        1.1082654115347302e-05,
        -5.6749528269915965e-06,
        1.4230900732435883e-06,
        -2.7861080291528143e-11,
        -1.6958404091930278e-07,
        8.099464905388083e-08,
        -1.9111168485973655e-08,
        2.3928620439808118e-12,
        2.0620131815488797e-09,
        -9.460496661855133e-10,
    ],
];
#[test]
fn the_expansions_coefficients_are_the_series_of_its_definition() {
    for (k, (row, exact)) in TEMME.iter().zip(&TEMME_EXACT).enumerate() {
        for (i, (v, e)) in row.iter().zip(exact).enumerate() {
            assert_eq!(
                v.to_bits(),
                e.to_bits(),
                "c_{k}, η^{i}: {v:e} against {e:e}"
            );
        }
    }
}
