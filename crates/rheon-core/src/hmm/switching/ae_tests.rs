//! The regression state's restore checks, and its working space, which is no
//! state.

use super::*;

/// A state of two regimes over two terms with a lag, learning both, holding
/// one value in every place a restore checks.
fn good() -> Switching {
    let (k, m) = (2, 2);
    let d = SwitchingCfg::stat_len(m);
    Switching {
        coef: vec![0.5; k * m],
        var: vec![1.0; k],
        centre: vec![-0.5; k * m],
        psi: vec![2.0; k],
        rho_e: vec![-1.0; k * k * d],
        rho_t: vec![0.0; k * k * k],
        lags: vec![Some(1.0)],
        y0: Some(-3.0),
        work: SwWork::default(),
    }
}

fn valid(s: &Switching) -> bool {
    s.is_valid(2, 2, 1, true, true)
}

#[test]
fn a_regression_state_no_stream_writes_is_refused() {
    assert!(valid(&good()));
    let changes: [(&str, fn(&mut Switching)); 22] = [
        ("coefficients' length", |s| s.coef.push(0.0)),
        ("centre's length", |s| s.centre.push(0.0)),
        ("variances' length", |s| s.var.push(1.0)),
        ("priors' length", |s| s.psi.push(1.0)),
        ("emission statistics' length", |s| s.rho_e.push(0.0)),
        ("transition statistics' length", |s| s.rho_t.push(0.0)),
        ("more lags than the order", |s| s.lags.push(None)),
        ("a lag not finite", |s| s.lags[0] = Some(f64::NAN)),
        ("a coefficient not finite", |s| s.coef[1] = f64::INFINITY),
        ("a centre not finite", |s| s.centre[1] = f64::NAN),
        ("a variance of 0", |s| s.var[1] = 0.0),
        ("a variance below 0", |s| s.var[1] = -1.0),
        ("a variance not finite", |s| s.var[1] = f64::INFINITY),
        ("a prior of 0", |s| s.psi[1] = 0.0),
        ("a prior below 0", |s| s.psi[1] = -1.0),
        ("a prior not finite", |s| s.psi[1] = f64::NAN),
        ("a statistic not finite", |s| s.rho_e[3] = f64::NAN),
        ("a count not finite", |s| s.rho_t[3] = f64::INFINITY),
        ("a count below 0", |s| s.rho_t[3] = -1.0),
        ("a shift not finite", |s| s.y0 = Some(f64::INFINITY)),
        ("a shift of NaN", |s| s.y0 = Some(f64::NAN)),
        ("one lag of two not finite", |s| {
            s.lags = vec![Some(f64::INFINITY)]
        }),
    ];
    for (what, change) in changes {
        let mut s = good();
        change(&mut s);
        assert!(!valid(&s), "{what}");
    }
    // A missing lag, fewer lags than the order, and no shift are states a
    // stream writes; a learner that keeps no statistics holds none.
    let mut s = good();
    s.lags = vec![None];
    assert!(valid(&s));
    s.lags.clear();
    s.y0 = None;
    assert!(valid(&s));
    s.rho_e.clear();
    s.rho_t.clear();
    assert!(s.is_valid(2, 2, 1, false, false));
    assert!(!s.is_valid(2, 2, 1, true, false));
    assert!(!s.is_valid(2, 2, 1, false, true));
}

#[test]
fn the_working_space_is_shown_by_its_name_alone() {
    assert_eq!(format!("{:?}", SwWork::default()), "SwWork");
}

/// The factor `L` of a positive definite matrix gives it back as `L Lᵀ`; a
/// pivot of 0, below 0 or past the doubles gives none.
#[test]
fn a_factor_needs_every_pivot_above_0() {
    let n = 3;
    let a = [4.0, 2.0, 1.0, 2.0, 5.0, 3.0, 1.0, 3.0, 6.0];
    let mut l = a;
    assert!(cholesky(&mut l, n));
    for i in 0..n {
        for j in 0..=i {
            let v: f64 = (0..=j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            assert!((v - a[i * n + j]).abs() < 1e-12, "{i} {j}: {v}");
        }
    }
    for bad in [
        [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [f64::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ] {
        let mut l = bad;
        assert!(!cholesky(&mut l, n), "{bad:?}");
    }
}
