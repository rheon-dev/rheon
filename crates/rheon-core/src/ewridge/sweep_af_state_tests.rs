//! What a fit keeps and hands on: its priors, its forgotten coefficients,
//! its merge guards, and the residual variance a late row adds to the
//! window's snapshots.

use super::sweep_af_support_tests::*;
use super::*;
use crate::OnlineModel;

fn prior_cfg(include_intercept: bool) -> EwRidgeCfg {
    let mut c = cfg(2, 2);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.prior_weight = Some(3.0);
    c.prior_include_intercept = include_intercept;
    c
}

/// A shard merge takes plain undecayed states, and refuses each of the
/// others on its own: a decay, a dynamic prior, and a step prior armed and
/// not yet cleared.
#[test]
fn a_merge_takes_plain_states_and_refuses_each_other_on_its_own() {
    let mut c = cfg(2, 1);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = EwRidge::new(c).unwrap();
    feed(&mut m, &rows(20, 2, 1, 1));
    assert!(m.merge_acc().is_ok());
    let mut decayed = EwRidge::new(cfg(2, 1)).unwrap();
    feed(&mut decayed, &rows(20, 2, 1, 1));
    assert!(decayed.merge_acc().unwrap_err().contains("decay"));

    let mut primed = EwRidge::new(prior_cfg(true)).unwrap();
    assert!(primed.merge_acc().is_ok());
    let flat = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    primed.set_step_priors_flat(Some(&flat), None);
    assert!(primed.merge_acc().unwrap_err().contains("prior"));
    primed.clear_step_priors();
    assert!(primed.merge_acc().is_ok());
    primed.set_dynamic_prior_flat(Some(&flat));
    assert!(primed.merge_acc().unwrap_err().contains("prior"));
}

/// A dynamic prior is `m` vectors of `k_total`, refused where either count
/// is off; the flat form is the same vectors in order.
#[test]
fn a_dynamic_prior_is_held_as_one_vector_a_target() {
    let mut m = EwRidge::new(prior_cfg(true)).unwrap();
    assert_eq!(m.dynamic_prior(), None);
    assert!(m.set_dynamic_prior(Some(vec![vec![1.0; 3]; 3])).is_err());
    assert!(m.set_dynamic_prior(Some(vec![vec![1.0; 2]; 2])).is_err());
    assert_eq!(m.dynamic_prior(), None);
    let want = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    m.set_dynamic_prior(Some(want.clone())).unwrap();
    assert_eq!(m.dynamic_prior(), Some(want.as_slice()));
    m.set_dynamic_prior(None).unwrap();
    m.set_dynamic_prior_flat(Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    assert_eq!(m.dynamic_prior(), Some(want.as_slice()));
    m.set_dynamic_prior_flat(None);
    assert_eq!(m.dynamic_prior(), None);
}

/// A cold-start prior is read only where the intercept is one the prior
/// covers: with `prior_weight` but the intercept left out of the prior, a
/// target with no row has none to predict from.
#[test]
fn a_cold_prior_needs_the_intercept_identified() {
    let flat = [0.5, 1.0, -1.0, 0.25, 2.0, -2.0];
    let m = EwRidge::new(prior_cfg(true)).unwrap();
    assert_eq!(m.cold_prior_for(Some(&flat), 1), Some(&flat[3..6]));
    let without = EwRidge::new(prior_cfg(false)).unwrap();
    assert_eq!(without.cold_prior_for(Some(&flat), 1), None);
    let mut plain = prior_cfg(true);
    plain.prior_weight = None;
    let plain = EwRidge::new(plain).unwrap();
    assert_eq!(plain.cold_prior_for(Some(&flat), 1), None);
}

/// Forgetting the coefficients leaves every slot NaN.
#[test]
fn forgetting_the_coefficients_leaves_every_slot_nan() {
    let mut m = EwRidge::new(cfg(2, 2)).unwrap();
    feed(&mut m, &rows(20, 2, 2, 2));
    assert!(
        m.coefficients()
            .unwrap()
            .iter()
            .flatten()
            .all(|v| v.is_finite())
    );
    m.forget_coefficients();
    assert!(
        m.coefficients()
            .unwrap()
            .iter()
            .flatten()
            .all(|v| v.is_nan())
    );
}

/// An adopted configuration is the one the model holds from then on: the
/// same allocation as the caller's, so that a spec's groups share one.
#[test]
fn an_adopted_config_is_shared() {
    let mut m = EwRidge::new(cfg(2, 1)).unwrap();
    let shared = Arc::new(cfg(2, 1));
    assert!(!Arc::ptr_eq(m.cfg_shared(), &shared));
    m.adopt_cfg(Arc::clone(&shared));
    assert!(Arc::ptr_eq(m.cfg_shared(), &shared));
}

/// Each target of two ridges reads its residual off its own first combo,
/// `y - pred`; a held row, a row of weight 0, a target absent or with no
/// prediction adds none. The late row is a block of its own, at its time.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_late_row_adds_each_targets_residual_at_its_own_time() {
    let mut c = cfg(2, 2);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.ridge = vec![0.1, 1.0];
    c.window = Some(1000.0);
    let mut base = EwRidge::new(c).unwrap();
    let data = rows(8, 2, 2, 4);
    for (i, r) in data.iter().enumerate() {
        base.stamp_next(crate::Stamp::from(i as f64));
        base.step(&r.x, &r.y, f64::from(u8::from(i > 0)), 1.0);
    }
    let snaps = |m: &EwRidge| -> Vec<(Vec<f64>, Vec<f64>)> {
        let ring = &m.win.as_ref().unwrap().snaps;
        ring.iter().map(|(s, _)| s.residuals()).collect()
    };
    let x = [0.4, -0.2];
    let nan = f64::NAN;
    // (held, weight, y, pred, residual per target)
    type Case = (bool, f64, [Option<f64>; 2], [f64; 4], [Option<f64>; 2]);
    let cases: [Case; 6] = [
        (
            false,
            2.0,
            [Some(3.0), Some(-1.0)],
            [1.0, 7.0, 0.5, 9.0],
            [Some(2.0), Some(-1.5)],
        ),
        (
            true,
            2.0,
            [Some(3.0), Some(-1.0)],
            [1.0, 7.0, 0.5, 9.0],
            [None, None],
        ),
        (
            false,
            0.0,
            [Some(3.0), Some(-1.0)],
            [1.0, 7.0, 0.5, 9.0],
            [None, None],
        ),
        (
            false,
            2.0,
            [Some(3.0), None],
            [1.0, 7.0, 0.5, 9.0],
            [Some(2.0), None],
        ),
        (
            false,
            2.0,
            [Some(3.0), Some(-1.0)],
            [1.0, 7.0, nan, 9.0],
            [Some(2.0), None],
        ),
        // Each target reads its own first slot's prediction.
        (
            false,
            2.0,
            [Some(3.0), Some(-1.0)],
            [nan, 7.0, 0.5, 9.0],
            [None, Some(-1.5)],
        ),
    ];
    for (case, (held, w, y, pred, want)) in cases.into_iter().enumerate() {
        let mut m = base.clone();
        // Older than the newest row (7), between snapshots 3 and 4.
        m.stamp_next(crate::Stamp::from(3.5));
        assert!(m.win.as_ref().unwrap().snaps.next_is_late());
        let before = snaps(&m);
        // As the step hands it, with the intercept's 1.
        let resid = |j: usize| match y[j] {
            Some(yj) if !held && w > 0.0 && pred[j * 2].is_finite() => Some(yj - pred[j * 2]),
            _ => None,
        };
        m.window_step((&[1.0, x[0], x[1]], &y), (w, None), resid, (0.0, 1.0));
        let after = snaps(&m);
        // Its block stands between those of rows 3 and 4, and holds nothing
        // where the row teaches nothing.
        assert_eq!(after.len(), before.len() + 1);
        assert_eq!((&after[..4], &after[5..]), (&before[..4], &before[4..]));
        let of = |r: &Option<f64>| r.map_or((0.0, 0.0), |r| (w, r * r));
        let block = [of(&want[0]), of(&want[1])];
        assert_eq!(after[4].0, block.map(|b| b.0), "case {case}");
        assert_eq!(after[4].1, block.map(|b| b.1), "case {case}");
        // The model's own sums hold every block, no block having left.
        let (b, a) = ((&base.wsig, &base.sig2), (&m.wsig, &m.sig2));
        for j in 0..2 {
            let (ws, s2) = (b.0[j], b.1[j]);
            match want[j] {
                Some(r) => {
                    assert_close(a.0[j], ws + w, 1e-15, "weight");
                    let next = (ws * s2 + w * r * r) / (ws + w);
                    assert_close(a.1[j], next, 1e-14, &format!("case {case} target {j}"));
                }
                None => {
                    assert_eq!(a.0[j].to_bits(), ws.to_bits(), "case {case} target {j}");
                    assert_eq!(a.1[j].to_bits(), s2.to_bits(), "case {case} target {j}");
                }
            }
        }
    }
}
