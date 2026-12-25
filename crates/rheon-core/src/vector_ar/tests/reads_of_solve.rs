//! The chosen order's coefficients, the variances' guard and the shape a
//! restored state has to have.

use super::*;

/// Under `select`, each target's coefficients are least squares at the
/// chosen order on the rows from the largest order on, zeros past it, with
/// an intercept and without.
#[test]
fn the_chosen_coefficients_are_that_orders_least_squares() {
    let (x, y) = series(300, 163);
    for intercept in [true, false] {
        let (k, pmax) = (3, 3);
        let mut m = VectorAr::new(VectorArCfg {
            select: Some(VectorArSelect::Bic),
            fit_intercept: intercept,
            ..cfg(k, pmax, 1, INF)
        })
        .unwrap();
        for t in 0..y.len() {
            m.step(&x[t..=t], &row(&y[t], k), 1.0, 1.0);
        }
        let q = m.order().unwrap();
        assert!(q >= 1, "{q}");
        let rows: Vec<usize> = (pmax..y.len()).collect();
        let lead = usize::from(intercept);
        let zs: Vec<Vec<f64>> = rows
            .iter()
            .map(|&t| design(&x, &y, t, k, q, 1)[1 - lead..].to_vec())
            .collect();
        let n = zs[0].len();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = oracle::sum(zs.iter().map(|z| z[i] * z[j]));
            }
        }
        let got = m.coefficients().unwrap();
        assert_eq!(got.len(), k);
        for s in 0..k {
            let b: Vec<f64> = (0..n)
                .map(|i| oracle::sum(zs.iter().zip(&rows).map(|(z, &t)| z[i] * y[t][s])))
                .collect();
            let want = oracle::solve(&a, &b);
            assert_eq!(got[s].len(), lead + 1 + k * pmax);
            for (g, w) in got[s].iter().zip(&want) {
                assert!((g - w).abs() < 1e-9, "{intercept} {s}: {g} vs {w}");
            }
            assert!(got[s][n..].iter().all(|&v| v == 0.0), "{:?}", got[s]);
        }
    }
}

/// The variances are reported only while asked for and read at a solve: not
/// for a model that has not been asked, one asked after its last solve, one
/// asked no longer, or one not identified.
#[test]
fn the_variances_are_read_only_when_asked_and_identified() {
    let (_, y) = series(20, 167);
    let mut m = plain_var();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    assert!(m.coef_variance().is_none(), "never asked");
    m.set_keep_factor(true);
    assert!(m.coef_variance().is_none(), "asked after the last solve");
    m.step(&[], &row(&y[0], 2), 1.0, 1.0);
    assert!(m.coef_variance().is_some());
    m.set_keep_factor(false);
    assert!(m.coef_variance().is_none(), "asked no longer");
}

fn plain_var() -> VectorAr {
    VectorAr::new(cfg(2, 1, 0, INF)).unwrap()
}

/// A saved state whose ring or last read has a shape the settings do not give
/// is damaged; each shape the settings do give loads and resumes.
#[test]
fn a_restored_state_has_the_shape_its_settings_give() {
    let (_, y) = series(40, 173);
    let mut m = VectorAr::new(VectorArCfg {
        select: Some(VectorArSelect::Aic),
        causality: vec![VectorArTest {
            caused: vec![0],
            causing: vec![1],
        }],
        ..cfg(2, 3, 0, INF)
    })
    .unwrap();
    m.set_keep_factor(true);
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    assert_eq!(m.ring.len(), 6);
    assert_eq!(m.last.chosen.len(), 14);
    assert_eq!(m.last.wald.len(), 1);
    assert_eq!(m.last.coef_var.len(), 14);
    let damaged = |f: &dyn Fn(&mut VectorAr)| {
        let mut bad = m.clone();
        f(&mut bad);
        VectorAr::restore(&bad.state()).is_err_and(|e| e.to_string().contains("damaged"))
    };
    assert!(damaged(&|b| {
        b.ring.pop_back();
    }));
    assert!(damaged(&|b| b.ring.extend([1.0, 1.0])));
    assert!(damaged(&|b| b.last.chosen = vec![0.0; 13]));
    assert!(damaged(&|b| b.last.wald = vec![Some(1.0); 2]));
    assert!(damaged(&|b| b.last.coef_var = vec![Some(1.0); 13]));
    assert!(damaged(&|b| b.last.order = Some(4)));
    let loads = |f: &dyn Fn(&mut VectorAr)| {
        let mut ok = m.clone();
        f(&mut ok);
        VectorAr::restore(&ok.state()).unwrap()
    };
    loads(&|b| b.last.order = Some(3));
    loads(&|b| b.last.chosen.clear());
    loads(&|b| b.last.wald.clear());
    loads(&|b| b.last.coef_var.clear());
    let partial = loads(&|b| {
        b.ring.truncate(2);
    });
    assert_eq!(partial.ring.len(), 2);
    assert_eq!(
        partial.ring.capacity(),
        6,
        "the ring is reserved to its depth"
    );
    let full = loads(&|_| {});
    assert_eq!(full.ring.capacity(), 6);
}

/// A select model whose two series are one has no order 1 to choose from: the
/// last read holds no order and no degrees of freedom.
#[test]
fn an_unidentified_select_keeps_no_order() {
    let (_, y) = series(30, 179);
    let mut m = VectorAr::new(VectorArCfg {
        select: Some(VectorArSelect::Aic),
        window: Some(15.0),
        ..cfg(2, 1, 0, INF)
    })
    .unwrap();
    for yt in &y {
        m.step(&[], &[Some(yt[0]), Some(2.0 * yt[0])], 1.0, 1.0);
        assert!(m.not_identified());
        assert_eq!((m.last.order, m.last.df), (None, None));
    }
}
