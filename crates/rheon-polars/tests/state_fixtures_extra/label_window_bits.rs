//! `bank_label_window`'s stream against the math library's last bits.

use super::*;

/// The outputs of `bank_label_window` do not hang on the math library's
/// last bits: a fixture saved on one OS is continued on another within
/// `TOL`, so its stream must be no more sensitive than that. A half-life
/// moved by `2⁻⁴⁹` of itself moves each decay factor `exp2(−d/h)` of this
/// frame's steps of 2 to 8 by 1 to 3 ulps, what one platform's `exp2` may
/// be off another's (Windows' `ucrtbase.dll` against Apple's and glibc's;
/// `oracle::LIBM`), so the stream run at both is held within `TOL`. A window holding fewer
/// rows than the fit has coefficients, its last direction pinned only by a
/// ridge of `1e-6`, magnified those bits about `10⁸` times (`sigma_y` 5e-9
/// apart on Windows, 2026-12-11).
#[test]
fn the_label_window_fixture_does_not_hang_on_the_math_librarys_last_bits() {
    let h = 30.0_f64;
    let moved = h * (1.0 + 8.0 * f64::EPSILON);
    assert!(
        (-(2.0 / h)).exp2() != (-(2.0 / moved)).exp2(),
        "the moved half-life moves no factor"
    );
    let run = |h: f64| {
        let df = label_frame();
        let mut bank = Bank::new(label_window_specs_at(h)).unwrap();
        let cols = bank.fit_predict(&df).unwrap();
        let out = DataFrame::new(df.height(), cols).unwrap();
        (out, bank.summary(0, None).unwrap())
    };
    let (out, summary) = run(h);
    let (out_moved, summary_moved) = run(moved);
    same("fit_predict", &out_moved, &out, TOL);
    same("summary", &summary_moved, &summary, TOL);
}
