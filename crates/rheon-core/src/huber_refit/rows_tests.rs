//! The refit's buffer read back, against the rows and decays it was handed.

use super::*;

/// One row handed to a buffer: features, target, one-pass residual, weight,
/// and the model's and scale's decays on it.
struct In {
    x: [f64; 2],
    y: f64,
    e: f64,
    w: f64,
    lam: f64,
    lam_s: f64,
}

/// Rows of distinct values, with runs of rows that only age the target
/// between them: `(after how many learned rows, lam, lam_s, how many)`.
#[allow(clippy::type_complexity)]
fn stream() -> (Vec<In>, Vec<(usize, f64, f64, usize)>) {
    let rows = (0..7)
        .map(|i| {
            let t = i as f64;
            In {
                x: [t, 10.0 - t],
                y: 100.0 + t,
                // Row 3 took no residual.
                e: if i == 3 { -1.0 } else { 0.5 + t },
                w: 1.0 + 0.25 * t,
                lam: 0.9 - 0.01 * t,
                lam_s: 0.8 - 0.01 * t,
            }
        })
        .collect();
    (
        rows,
        vec![(2, 0.7, 0.6, 3), (5, 0.95, 0.85, 1), (7, 0.5, 0.4, 2)],
    )
}

fn filled(mut buf: RefitBuf, rows: &[In], runs: &[(usize, f64, f64, usize)]) -> RefitBuf {
    for (i, r) in rows.iter().enumerate() {
        for &(at, lam, lam_s, count) in runs {
            if at == i {
                (0..count).for_each(|_| {
                    buf.age(lam, lam_s, 100);
                });
            }
        }
        buf.learn_scored(&r.x, r.y, r.e, r.w, r.lam, r.lam_s, 100);
    }
    for &(at, lam, lam_s, count) in runs {
        if at == rows.len() {
            (0..count).for_each(|_| {
                buf.age(lam, lam_s, 100);
            });
        }
    }
    buf
}

/// A row's raw weight decayed to the last learned row: every later row's
/// decay and every run of ageing rows after it, by the model's or the
/// scale's factors. A row's own decay came before its weight was added, so
/// it is not on it.
fn decayed(rows: &[In], runs: &[(usize, f64, f64, usize)], i: usize, scale: bool) -> f64 {
    let mut v = rows[i].w;
    for r in &rows[i + 1..] {
        v *= if scale { r.lam_s } else { r.lam };
    }
    for &(at, lam, lam_s, count) in runs {
        if at > i {
            v *= (if scale { lam_s } else { lam }).powi(count as i32);
        }
    }
    v
}

/// [`Rows::each_decayed`] gives each learned row from the last back, with its
/// features, target and decayed weight.
#[test]
fn each_row_is_given_from_the_last_back_at_its_decayed_weight() {
    let (rows, runs) = stream();
    let buf = filled(RefitBuf::keeping_resid(), &rows, &runs);
    let mut got = Vec::new();
    buf.rows(2)
        .each_decayed(|x, y, v| got.push((x.to_vec(), y, v)));
    assert_eq!(got.len(), rows.len());
    for (k, (x, y, v)) in got.iter().enumerate() {
        let i = rows.len() - 1 - k;
        assert_eq!((x.as_slice(), *y), (rows[i].x.as_slice(), rows[i].y), "{k}");
        let want = decayed(&rows, &runs, i, false);
        assert!((v - want).abs() <= 1e-14 * want, "{k}: {v} vs {want}");
    }
}

/// A buffer of sizes `|e|` given signs holds each `|e|` with the sign of its
/// row's residual at the fit handed in, a row with none still has none, and
/// its warm scale is the signed residuals' centred MAD. A buffer that is
/// signed already, or keeps no residual, is left as it was.
#[test]
fn sizes_take_the_sign_of_their_rows_residual_once() {
    let (rows, runs) = stream();
    let mut buf = filled(RefitBuf::keeping_resid(), &rows, &runs);
    // The fit `y = 103 + 0·x`: rows before the fourth lie below it.
    let residual = |x: &[f64], y: f64| {
        assert_eq!(x[0] + x[1], 10.0, "a row's own features");
        y - 103.0
    };
    buf.sign_sizes(residual, 2);
    assert!(buf.is_signed());
    let want: Vec<f64> = rows
        .iter()
        .map(|r| match (r.e >= 0.0, r.y >= 103.0) {
            (false, _) => SIGNED_NOT_TAKEN,
            (true, true) => r.e,
            (true, false) => -r.e,
        })
        .collect();
    assert_eq!(buf.resid.as_deref().unwrap(), want);
    // The centred MAD of the signed residuals at the scale's weights: the
    // weighted median of `|e - med(e)|`, over the normal's third quartile.
    let held: Vec<(f64, f64)> = (0..rows.len())
        .filter(|&i| want[i].is_finite())
        .map(|i| (want[i], decayed(&rows, &runs, i, true)))
        .collect();
    let median = |mut v: Vec<(f64, f64)>| {
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = v.iter().map(|p| p.1).sum::<f64>() / 2.0;
        let mut cum = 0.0;
        v.iter()
            .find(|p| {
                cum += p.1;
                cum >= half
            })
            .unwrap()
            .0
    };
    let m = median(held.clone());
    let mad = median(held.iter().map(|p| ((p.0 - m).abs(), p.1)).collect());
    let got = buf.warm_scale().unwrap().unwrap();
    assert!(
        (got - mad / NORMAL_Q3).abs() <= 1e-12 * got,
        "{got} vs {}",
        mad / NORMAL_Q3
    );
    // Signed already: another residual changes nothing.
    buf.sign_sizes(|_, _| -1.0, 2);
    assert_eq!(buf.resid.as_deref().unwrap(), want);
    let mut none = filled(RefitBuf::new(), &rows, &runs);
    none.sign_sizes(|_, _| 1.0, 2);
    assert!(!none.is_signed() && none.resid.is_none());
    // A signed buffer keeps what it took.
    let mut signed = filled(RefitBuf::keeping_signed_resid(), &rows, &runs);
    let before = signed.resid.clone();
    signed.sign_sizes(|_, _| -1.0, 2);
    assert_eq!(signed.resid, before);
}
