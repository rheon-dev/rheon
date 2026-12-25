//! The span form's own state: equality to the bit, the shape a restored one
//! must have, an observation's bytes, and closing on the clock.

use super::*;
use crate::clock::ClockValue;
use crate::kalman::{Decay, KalmanCfg, KalmanObs};
use crate::model::OnlineModel;

fn cfg(share_p: bool) -> KalmanCfg {
    KalmanCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: vec![40.0],
        q: None,
        obs_var: Some(1.0),
        p0: 4.0,
        share_p,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

/// Rows at clocks 1, 2, ..., `n`, under a span of 100: nothing closes.
fn run(share_p: bool, se: bool, n: usize) -> Kalman {
    let mut m = Kalman::new(cfg(share_p))
        .unwrap()
        .with_span_smoother(100.0, se)
        .unwrap();
    for i in 0..n {
        let x = [(i % 5) as f64 - 2.0, ((i * 7) % 11) as f64 / 3.0];
        m.step(&x, &[Some(x[0] + 1.0), Some(-x[1])], 1.0, 1.0);
    }
    m
}

fn row(target: usize, at: f64, coef: f64) -> SmoothedRow {
    SmoothedRow {
        target,
        label: ClockValue::F64(at),
        held: 0,
        coef: vec![coef, f64::NAN, 2.0],
        var: vec![1.0, 2.0, f64::NAN],
    }
}

/// Two values are the same where every part is the same to the bit, NaN
/// included.
#[test]
fn smoothed_rows_compare_to_the_bit() {
    let a = row(0, 1.0, 0.5);
    assert!(same_row(&a, &a.clone()));
    let mut others = vec![row(1, 1.0, 0.5), row(0, 2.0, 0.5), row(0, 1.0, 0.25)];
    let mut held = a.clone();
    held.held = 1;
    let mut var = a.clone();
    var.var[0] = 3.0;
    others.extend([held, var]);
    for b in others {
        assert!(!same_row(&a, &b), "{b:?}");
    }
}

/// Two span forms are equal where their length, place, stamps, cap state and
/// values waiting are.
#[test]
fn span_forms_compare_by_their_state() {
    let mut base = Span::new(5.0, 2);
    base.stamps[0].push_back(Stamp::from(1.0));
    base.closed = vec![row(0, 1.0, 0.5), row(1, 1.0, f64::NAN)];
    assert!(base == base.clone());
    let differs = |edit: &dyn Fn(&mut Span)| {
        let mut o = base.clone();
        edit(&mut o);
        assert!(base != o && o != base);
    };
    differs(&|s| s.span = 6.0);
    differs(&|s| {
        s.place.step(1.0);
    });
    differs(&|s| s.stamps[1].push_back(Stamp::from(2.0)));
    differs(&|s| s.over = Some(1));
    differs(&|s| s.warned = true);
    differs(&|s| s.closed.truncate(1));
    differs(&|s| s.closed[1] = row(1, 1.0, 0.0));
    // The cap and the row's stamp are the caller's, not state.
    let mut o = base.clone();
    o.cap = Some(1);
    o.row = Some(Stamp::from(9.0));
    assert!(base == o);
}

/// A restored span form fits its smoother: a finite span above 0, a stamp for
/// every open observation, and waiting values of the filter's size.
#[test]
fn a_restored_span_form_has_its_smoothers_shape() {
    for se in [false, true] {
        let m = run(false, se, 4);
        let s = m.smoother.as_deref().unwrap();
        let mut good = (*s.span.clone().unwrap()).clone();
        let var = if se { 3 } else { 0 };
        let waiting = |coef: usize, v: usize| SmoothedRow {
            coef: vec![0.0; coef],
            var: vec![0.0; v],
            ..row(0, 1.0, 0.0)
        };
        good.closed = vec![waiting(3, var)];
        assert!(good.fits(s, 3), "{se}");
        let refused = |what: &str, edit: &dyn Fn(&mut Span)| {
            let mut sp = good.clone();
            edit(&mut sp);
            assert!(!sp.fits(s, 3), "{what} {se}");
        };
        refused("a span of 0", &|sp| sp.span = 0.0);
        refused("a negative span", &|sp| sp.span = -1.0);
        refused("an infinite span", &|sp| sp.span = f64::INFINITY);
        refused("a ring without stamps", &|sp| {
            sp.stamps.pop();
        });
        refused("a stamp too few", &|sp| {
            sp.stamps[0].pop_back();
        });
        refused("a stamp that is not finite", &|sp| {
            sp.stamps[0][0] = Stamp::from(f64::NAN);
        });
        refused("waiting coefficients of another size", &|sp| {
            sp.closed = vec![waiting(2, var)];
        });
        refused("waiting variances of another size", &|sp| {
            sp.closed = vec![waiting(3, var + 1)];
        });
    }
}

/// One observation of a covariance: the rows form's slot at a lag of 1, its
/// share of the rings, and 24 bytes for its stamp.
#[test]
fn an_observations_bytes_are_its_slot_and_stamp() {
    for share_p in [false, true] {
        for se in [false, true] {
            let m = run(share_p, se, 1);
            let rings: u64 = if share_p { 1 } else { 2 };
            let (per, k) = (if share_p { 2 } else { 1 }, 3u64);
            let numbers = per * k + k * k + if se { k * (k + 1) / 2 } else { 0 } + 3 * k;
            let slot = 9 * numbers + k + per + 128;
            assert_eq!(m.span_obs_bytes(), slot + 24, "{share_p} {se}");
            assert_eq!(m.span_row_bytes(), Some(rings * (slot + 24)));
        }
    }
}

/// The closing calls set what they say: the exact nanoseconds and the warning.
#[test]
fn the_span_settings_are_held() {
    let mut m = run(false, true, 2);
    m.span_set_ns(Some(7));
    assert_eq!(m.span_parts().unwrap().span_ns, Some(7));
    assert!(!m.span_warned());
    m.span_mark_warned();
    assert!(m.span_warned());
}

fn closed(m: &mut Kalman) -> Vec<(usize, ClockValue)> {
    let mut out = Vec::new();
    assert!(m.take_span_smoothed(&mut out));
    out.iter().map(|r| (r.target, r.label)).collect()
}

/// Before a release under a delay, every observation at least `span − delay`
/// past closes, oldest first; later ones wait.
#[test]
fn a_close_before_a_release_takes_the_observations_past_the_span_less_the_delay() {
    for share_p in [false, true] {
        let mut m = run(share_p, true, 6);
        // Stamps 1..=6, now 7: a span of 100 less a delay of 96 is 4.
        m.span_close_at(Stamp::from(7.0), 96.0);
        let got = closed(&mut m);
        let want: Vec<(usize, ClockValue)> = if share_p {
            [1.0, 2.0, 3.0]
                .iter()
                .flat_map(|&t| [(0, ClockValue::F64(t)), (1, ClockValue::F64(t))])
                .collect()
        } else {
            [0, 1]
                .iter()
                .flat_map(|&j| [1.0, 2.0, 3.0].map(|t| (j, ClockValue::F64(t))))
                .collect()
        };
        assert_eq!(got, want, "share {share_p}");
        // The same call again finds nothing.
        m.span_close_at(Stamp::from(7.0), 96.0);
        assert!(closed(&mut m).is_empty());
    }
}

/// A row that closes nothing leaves the pass's working space as it was.
#[test]
fn a_close_that_finds_nothing_runs_no_pass() {
    let mut m = run(false, true, 6);
    m.smoother.as_deref_mut().unwrap().row.m = vec![-7.0];
    m.span_close_at(Stamp::from(7.0), 0.0);
    assert!(closed(&mut m).is_empty());
    assert_eq!(m.smoother.as_deref().unwrap().row.m, [-7.0]);
}

/// Closing every open observation reads the newest one's pair: a ring without
/// it, as after an observation the cap refused, is left as it is.
#[test]
fn a_ring_without_its_newest_pair_is_not_closed() {
    let mut m = run(false, true, 4);
    let s = m.smoother.as_deref_mut().unwrap();
    s.rings[0].pending = None;
    s.span.as_deref_mut().unwrap().stamps[0].pop_back();
    let kept = s.rings[0].clone();
    m.span_close_all();
    let got = closed(&mut m);
    assert!(got.iter().all(|&(j, _)| j == 1), "{got:?}");
    assert_eq!(got.len(), 4);
    assert_eq!(m.smoother.as_deref().unwrap().rings[0], kept);
}
