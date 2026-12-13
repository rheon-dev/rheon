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
        let mut bank = crate::kept_bank(label_window_specs_at(h)).unwrap();
        let cols = bank.fit_predict(&df).unwrap();
        let out = DataFrame::new(df.height(), cols).unwrap();
        (out, bank.summary(0, None).unwrap())
    };
    let (out, summary) = run(h);
    let (out_moved, summary_moved) = run(moved);
    same("fit_predict", &out_moved, &out, TOL);
    same("summary", &summary_moved, &summary, TOL);
}

/// The label window's specs with each `ewridge` at `ridge`, the frame and
/// everything else as the fixture has them.
fn label_window_specs_ridge(h: f64, ridge: f64) -> Vec<Spec> {
    label_window_specs_at(h)
        .into_iter()
        .map(|spec| {
            let text = serde_json::to_string(&spec).unwrap();
            let text = text.replace("\"ridge\":1.0", &format!("\"ridge\":{ridge:?}"));
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
        })
        .collect()
}

/// The same at the default ridge, `1e-6`, and at none (PLAN 538 Q6), where
/// a window holding fewer rows than coefficients leaves a direction pinned
/// only by the ridge, or the solver's jitter: each row a direction left open
/// does not identify is withheld in both runs, by its own leverage, so what
/// is served is an estimable prediction and carries the last bits no more
/// than the fixture's own ridge of 1 does (it moved `sigma_y` by 7e-9 at
/// `1e-6` before the rule). `sigma_y` folds no residual of a withheld row.
#[test]
fn the_label_window_at_a_small_ridge_does_not_hang_on_the_last_bits() {
    let h = 30.0_f64;
    let moved = h * (1.0 + 8.0 * f64::EPSILON);
    for ridge in [1e-6, 0.0] {
        let specs = label_window_specs_ridge(h, ridge);
        assert!(
            serde_json::to_string(&specs[0])
                .unwrap()
                .contains(&format!("\"ridge\":{ridge:?}")),
            "the ridge was not set"
        );
        let run = |h: f64| {
            let df = label_frame();
            let mut bank = crate::kept_bank(label_window_specs_ridge(h, ridge)).unwrap();
            let cols = bank.fit_predict(&df).unwrap();
            let out = DataFrame::new(df.height(), cols).unwrap();
            (out, bank.summary(0, None).unwrap())
        };
        let (out, summary) = run(h);
        let (out_moved, summary_moved) = run(moved);
        // Every value within `TOL` and every null in both runs. The reason
        // a null names may part at `ridge = 0`: a window singular to the
        // rounding is withheld whole as `ill_conditioned` or its rows by
        // their leverage, a choice made at the rounding, and null either way.
        for (g, w) in out_moved.columns().iter().zip(out.columns()) {
            let (gs, ws) = (g.as_materialized_series(), w.as_materialized_series());
            let (gst, wst) = (gs.struct_().unwrap(), ws.struct_().unwrap());
            for (gf, wf) in gst.fields_as_series().iter().zip(wst.fields_as_series()) {
                let what = format!("fit_predict at {ridge}: {}.{}", w.name(), wf.name());
                if wf.name() == "withheld_reason" {
                    assert!(
                        gf.is_null().equal(&wf.is_null()).all(),
                        "{what}: {gf:?} against {wf:?}"
                    );
                } else {
                    same_series(&what, gf, &wf, TOL);
                }
            }
        }
        // So may the count of solves past the condition: the same choice.
        let tally = |s: &DataFrame| {
            if ridge == 0.0 {
                s.drop("solve_failures").unwrap()
            } else {
                s.clone()
            }
        };
        same(
            &format!("summary at {ridge}"),
            &tally(&summary_moved),
            &tally(&summary),
            TOL,
        );
    }
}
