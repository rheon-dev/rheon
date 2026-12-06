//! `tied`'s shared covariance at wide separations: a factor that fails is
//! named (`ill_conditioned`) and the model starts again.

use super::*;
use crate::OnlineModel;

/// Two components of unit, uncorrelated noise in two dimensions, at the
/// origin and at `(sep, sep)`, 40 and 60 percent of the rows.
fn far_pair(n: usize, sep: f64, seed: u64) -> Vec<[f64; 2]> {
    let mut rng = SplitMix64::new(seed);
    let mut normal = || {
        let (u, v) = (rng.uniform().max(1e-300), rng.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    (0..n)
        .map(|t| {
            let at = if (t * 7919 % 100) >= 40 { sep } else { 0.0 };
            [at + normal(), at + normal()]
        })
        .collect()
}

/// Each row stepped as a stream steps it: the reason it reports, and
/// whether the model had started before it.
fn run(g: &mut Gmm, rows: &[[f64; 2]], weight: f64) -> Vec<(crate::Reason, bool, bool)> {
    rows.iter()
        .map(|x| {
            let started = g.started();
            let s = g.step(x, &[], 1.0, weight);
            (s.withheld, started, s.pred[0].is_nan())
        })
        .collect()
}

/// The tied mixture's shared covariance made not positive definite, past
/// `reg_covar`: no row can be scored against it.
fn break_shared_factor(g: &mut Gmm) {
    let Some(Comps::Tied { total, .. }) = g.comps.as_mut() else {
        panic!("a started tied mixture")
    };
    let m = total.means().to_vec();
    let k = m.len();
    let mut c = vec![0.0; k * k];
    (0..k).for_each(|i| c[i * k + i] = -1.0);
    **total = EwCov::at_moments(k, total.n_eff(), &m, &c).without_runs();
}

/// Both sides: a shared factor that holds scores every row from the start
/// with no reason; one that fails names `ill_conditioned` on the row, goes
/// back to the start on a row of weight, and is withheld for its warm-up
/// from there, then starts and scores again.
#[test]
fn a_shared_factor_that_fails_names_its_reason_and_starts_again() {
    let rows = far_pair(3000, 8.0, 1);
    let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Tied)).unwrap();
    let steps = run(&mut g, &rows[..1500], 1.0);
    let at = steps.iter().position(|s| s.1).expect("starts");
    assert!(
        steps[at..]
            .iter()
            .all(|s| s.0 == crate::Reason::None && !s.2),
        "every row after the start scored"
    );
    // A row of weight 0 against a broken factor is named and learns
    // nothing: the components stay (hard rule 9).
    break_shared_factor(&mut g);
    let n = g.n_eff();
    let zero = run(&mut g, &rows[1500..1501], 0.0);
    assert_eq!(zero[0].0, crate::Reason::IllConditioned);
    assert!(zero[0].2 && g.started() && g.n_eff() == n);
    // `predict` names it too.
    let p = g.predict(&rows[1501], 1.0);
    assert_eq!(p.withheld, crate::Reason::IllConditioned);
    assert!(p.pred[0].is_nan());
    // A row of weight goes back to the start, the first of a new buffer.
    let next = run(&mut g, &rows[1501..1502], 1.0);
    assert_eq!(next[0].0, crate::Reason::IllConditioned);
    assert!(!g.started() && g.n_eff() == 1.0 && g.buffer_bytes() > 0);
    let after = run(&mut g, &rows[1502..], 1.0);
    let again = after.iter().position(|s| s.1).expect("starts again");
    assert!(
        after[..again]
            .iter()
            .all(|s| s.2 && s.0 != crate::Reason::None && s.0 != crate::Reason::IllConditioned),
        "the warm-up names its own reasons"
    );
    assert!(
        after[again..]
            .iter()
            .all(|s| s.0 == crate::Reason::None && !s.2)
    );
}

/// Every null a tied mixture writes names its reason, at every separation:
/// past about `1e7` noise scales the shared covariance read as the total
/// less the between-component spread cancelled, and every row from there
/// was null with no reason, for good (review 2026-12-05, THY-23).
#[test]
fn every_null_names_its_reason_at_every_separation() {
    for sep in [10.0, 1e4, 1e7, 1e8, 3e9] {
        let rows = far_pair(4000, sep, 7);
        let mut g = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Tied)).unwrap();
        let steps = run(&mut g, &rows, 1.0);
        assert!(steps.iter().any(|s| s.1), "sep {sep}: starts");
        let silent = steps
            .iter()
            .filter(|s| s.2 && s.0 == crate::Reason::None)
            .count();
        assert_eq!(silent, 0, "sep {sep}: {silent} nulls with no reason");
    }
}
