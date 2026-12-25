//! Tests of the smoother's ring: its backward pass against the definition,
//! what a restored one must hold, and what tells two apart.

use super::HmmSmoother;
use crate::{ClockValue, Smoothed, SmoothedRow, Stamp};

/// Row `t`'s transition matrix, row-major, its rows summing to 1.
fn pi(k: usize, t: usize) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 0..k {
        let row: Vec<f64> = (0..k)
            .map(|j| 1.0 + ((t + 2 * i + 3 * j) % 5) as f64)
            .collect();
        let sum: f64 = row.iter().sum();
        out.extend(row.iter().map(|v| v / sum));
    }
    out
}

/// Row `t`'s likelihoods under each state, all of one scale.
fn f(k: usize, t: usize, scale: f64) -> Vec<f64> {
    (0..k)
        .map(|i| scale * (1.0 + ((3 * t + 5 * i) % 7) as f64))
        .collect()
}

/// Row `t`'s filtered posterior.
fn post(k: usize, t: usize) -> Vec<f64> {
    let v: Vec<f64> = (0..k).map(|i| 1.0 + ((t + 3 * i) % 4) as f64).collect();
    let sum: f64 = v.iter().sum();
    v.iter().map(|x| x / sum).collect()
}

fn normalized(v: Vec<f64>) -> Vec<f64> {
    let sum: f64 = v.iter().sum();
    v.iter().map(|x| x / sum).collect()
}

/// Each row's posterior given every row after it, by the backward recursion
/// `β_t ∝ Π_{t+1} (f_{t+1} ∘ β_{t+1})`, `γ_t ∝ post_t ∘ β_t`, `β` of the
/// last row 1. `rows` holds each row's `(Π, f, post)`.
fn backward(rows: &[(Vec<f64>, Vec<f64>, Vec<f64>)]) -> Vec<Vec<f64>> {
    let k = rows[0].1.len();
    let mut beta = vec![1.0; k];
    let mut out = vec![Vec::new(); rows.len()];
    for t in (0..rows.len()).rev() {
        out[t] = normalized((0..k).map(|i| rows[t].2[i] * beta[i]).collect());
        let (pi, f, _) = &rows[t];
        let top = f.iter().copied().fold(0.0, f64::max);
        beta = normalized(
            (0..k)
                .map(|i| (0..k).map(|j| pi[i * k + j] * (f[j] / top) * beta[j]).sum())
                .collect(),
        );
    }
    out
}

fn assert_close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "{what}: {got:?} against {want:?}");
    }
}

fn row(k: usize, t: usize, tvtp: bool, scale: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (pi(k, if tvtp { t } else { 0 }), f(k, t, scale), post(k, t))
}

fn push(sm: &mut HmmSmoother, r: &(Vec<f64>, Vec<f64>, Vec<f64>), t: usize) {
    sm.advance(&r.0, &r.1, &r.2, true, Some(Stamp::from(t as f64)));
}

fn closed(sm: &mut HmmSmoother) -> Vec<SmoothedRow> {
    let mut out = Vec::new();
    assert!(sm.take_closed(&mut out));
    out
}

/// A lagged read is the oldest row's posterior given every row up to the one
/// being read, at likelihoods of any scale.
#[test]
fn a_lagged_read_is_the_oldest_rows_posterior_given_the_rows_after_it() {
    let k = 3;
    for tvtp in [false, true] {
        for scale in [0.1, 1e-200] {
            let lag = 4;
            let rows: Vec<_> = (0..9).map(|t| row(k, t, tvtp, scale)).collect();
            let mut sm = HmmSmoother::new(lag, tvtp);
            for t in 0..rows.len() {
                let mut got = vec![0.0; k];
                let read = sm.read(&rows[t].0, &rows[t].1, &mut got);
                assert_eq!(read, t >= lag, "row {t}");
                if read {
                    let want = backward(&rows[t - lag..=t]);
                    assert_close(&got, &want[0], &format!("row {t} {tvtp} {scale}"));
                } else {
                    assert!(got.iter().all(|v| v.is_nan()));
                }
                push(&mut sm, &rows[t], t);
            }
        }
    }
}

/// A span closes each row with its posterior given every row the ring holds,
/// and leaves the rest open.
#[test]
fn a_closed_rows_value_is_its_posterior_given_every_row_held() {
    let k = 3;
    for tvtp in [false, true] {
        for scale in [0.1, 1e-200] {
            let rows: Vec<_> = (0..6).map(|t| row(k, t, tvtp, scale)).collect();
            let mut sm = HmmSmoother::new_span(10.0, tvtp);
            for (t, r) in rows.iter().enumerate() {
                push(&mut sm, r, t);
            }
            let want = backward(&rows);
            // Rows 0 to 2 are 10 old at 12.
            sm.close(Stamp::from(12.0), 10.0, None);
            let got = closed(&mut sm);
            assert_eq!(got.len(), 3);
            for (t, g) in got.iter().enumerate() {
                assert_close(&g.coef, &want[t], &format!("row {t} {tvtp} {scale}"));
            }
            sm.close_all();
            let got = closed(&mut sm);
            assert_eq!(got.len(), 3);
            for (t, g) in got.iter().enumerate() {
                assert_close(&g.coef, &want[3 + t], &format!("row {} {tvtp}", 3 + t));
            }
        }
    }
}

/// A row no state gives any likelihood leaves every row before it with no
/// posterior, and the rows from it on as they were.
#[test]
fn a_row_of_no_likelihood_withholds_the_rows_before_it() {
    let k = 2;
    for tvtp in [false, true] {
        for at in [2, 4] {
            let mut rows: Vec<_> = (0..5).map(|t| row(k, t, tvtp, 0.1)).collect();
            rows[at].1 = vec![0.0; k];
            let mut sm = HmmSmoother::new_span(10.0, tvtp);
            for (t, r) in rows.iter().enumerate() {
                push(&mut sm, r, t);
            }
            sm.close_all();
            let got = closed(&mut sm);
            let after = backward(&rows[at..]);
            for (t, g) in got.iter().enumerate() {
                if t < at {
                    assert!(g.coef.iter().all(|v| v.is_nan()), "row {t}: {:?}", g.coef);
                } else {
                    assert_close(&g.coef, &after[t - at], &format!("row {t} {tvtp}"));
                }
            }
            // The same where the rows past the closed ones hold it.
            let mut sm = HmmSmoother::new_span(10.0, tvtp);
            for (t, r) in rows.iter().enumerate() {
                push(&mut sm, r, t);
            }
            sm.close(Stamp::from(11.0), 10.0, None);
            for (t, g) in closed(&mut sm).iter().enumerate() {
                assert!(g.coef.iter().all(|v| v.is_nan()), "row {t}: {:?}", g.coef);
            }
        }
    }
}

/// Rows handed no label are labelled by their number, and a row is emitted
/// only where its own read gave a posterior.
#[test]
fn an_unlabelled_row_is_emitted_under_its_number() {
    let k = 2;
    let mut sm = HmmSmoother::new(1, false);
    let mut out = Smoothed::default();
    let emitted = |sm: &HmmSmoother, out: &mut Smoothed| {
        sm.fill_smoothed(out);
        (out.emitted[0], out.label[0])
    };
    for t in 0..5 {
        push(&mut sm, &row(k, t, false, 0.1), t);
        let want = (t > 0).then(|| ClockValue::F64((t - 1) as f64));
        assert_eq!(emitted(&sm, &mut out), (t > 0, want), "row {t}");
    }
    for ok in [false, true] {
        let mut m = sm.clone();
        m.zero_weight(ok);
        assert_eq!(emitted(&m, &mut out).0, ok);
        let mut m = sm.clone();
        m.discard_row();
        assert_eq!(emitted(&m, &mut out), (false, None));
    }
}

/// Two smoothers are equal when every field a state holds is, and each of
/// them tells two apart.
#[test]
fn two_smoothers_are_told_apart_by_every_field_they_hold() {
    let k = 2;
    let base = row(k, 0, false, 0.1);
    let held = |sm: HmmSmoother, r: &(Vec<f64>, Vec<f64>, Vec<f64>), stamp: usize| {
        let mut sm = sm;
        push(&mut sm, r, stamp);
        sm
    };
    let lagged = |tvtp| held(HmmSmoother::new(2, tvtp), &base, 0);
    let spanned = || held(HmmSmoother::new_span(9.0, false), &base, 0);
    let changed = |at: usize| {
        let mut r = base.clone();
        [&mut r.0, &mut r.1, &mut r.2][at][0] += 0.25;
        r
    };
    assert_eq!(lagged(false), lagged(false));
    assert_eq!(spanned(), spanned());
    let pairs: [(&str, HmmSmoother, HmmSmoother); 12] = [
        (
            "lag",
            HmmSmoother::new(1, false),
            HmmSmoother::new(2, false),
        ),
        (
            "tvtp",
            HmmSmoother::new(2, false),
            HmmSmoother::new(2, true),
        ),
        (
            "likelihoods",
            lagged(false),
            held(HmmSmoother::new(2, false), &changed(1), 0),
        ),
        (
            "posteriors",
            lagged(false),
            held(HmmSmoother::new(2, false), &changed(2), 0),
        ),
        (
            "matrices",
            lagged(true),
            held(HmmSmoother::new(2, true), &changed(0), 0),
        ),
        ("labels", lagged(false), {
            let mut sm = HmmSmoother::new(2, false);
            sm.label_next(ClockValue::F64(7.0));
            held(sm, &base, 0)
        }),
        ("next label", lagged(false), {
            let mut sm = lagged(false);
            sm.label_next(ClockValue::F64(7.0));
            sm
        }),
        ("row number", HmmSmoother::new(2, false), {
            let mut sm = lagged(false);
            sm.clear();
            sm
        }),
        (
            "span",
            spanned(),
            held(HmmSmoother::new_span(8.0, false), &base, 0),
        ),
        (
            "stamps",
            spanned(),
            held(HmmSmoother::new_span(9.0, false), &base, 1),
        ),
        (
            "newest matrix",
            spanned(),
            held(HmmSmoother::new_span(9.0, false), &changed(0), 0),
        ),
        (
            "closed rows",
            {
                let mut sm = spanned();
                sm.close_all();
                sm
            },
            {
                let mut sm = spanned();
                sm.close_all();
                closed(&mut sm);
                sm
            },
        ),
    ];
    for (what, a, b) in &pairs {
        assert!(a != b, "{what}");
        assert!(a == a, "{what}");
        assert!(b == &b.clone(), "{what}");
    }
    let text = format!("{:?}", lagged(false));
    assert!(text.contains("lag: 2") && text.contains("fring"), "{text}");
}

/// The span form's bytes: a row's likelihoods and posterior (`16 k`), stamp
/// and label (40) and matrix under `tvtp` (`8 k²`), then the newest matrix
/// and the pass's two vectors; and the rows it holds.
#[test]
fn the_span_forms_bytes_and_rows_are_counted() {
    let (k, rows) = (3, 5);
    assert_eq!(HmmSmoother::span_bytes(k, rows, false), 5 * 88 + 72 + 48);
    assert_eq!(HmmSmoother::span_bytes(k, rows, true), 5 * 160 + 72 + 48);
    let mut sm = HmmSmoother::new_span(9.0, false);
    assert_eq!(sm.span_rows(), Some(0));
    for t in 0..3 {
        push(&mut sm, &row(2, t, false, 0.1), t);
        assert_eq!(sm.span_rows(), Some(t + 1));
    }
    assert_eq!(HmmSmoother::new(2, false).span_rows(), None);
}

/// A restored smoother holds a ring of the model's shape: each field that
/// does not is refused.
#[test]
fn a_smoother_of_another_shape_is_not_valid() {
    let k = 3;
    let filled = |mut sm: HmmSmoother, tvtp: bool| {
        for t in 0..2 {
            push(&mut sm, &row(k, t, tvtp, 0.1), t);
        }
        sm
    };
    type Edit = (&'static str, fn(&mut HmmSmoother));
    let shared: &[Edit] = &[
        ("a label short", |s| {
            s.labels.pop_back();
        }),
        ("a posterior short", |s| {
            s.posts.pop_back();
        }),
        ("short likelihoods", |s| {
            s.fring[0].pop();
        }),
        ("a likelihood below 0", |s| s.fring[0][0] = -1.0),
        ("an infinite likelihood", |s| s.fring[0][0] = f64::INFINITY),
        ("a likelihood that is no number", |s| {
            s.fring[0][0] = f64::NAN
        }),
        ("a short posterior", |s| {
            s.posts[0].pop();
        }),
        ("a posterior below 0", |s| s.posts[0] = vec![-1.0, 1.0, 1.0]),
        ("a posterior of nothing", |s| s.posts[0] = vec![0.0; 3]),
    ];
    for tvtp in [false, true] {
        let lagged = filled(HmmSmoother::new(2, tvtp), tvtp);
        let spanned = filled(HmmSmoother::new_span(9.0, tvtp), tvtp);
        for (form, valid, lag) in [("lag", &lagged, 2), ("span", &spanned, 0)] {
            assert!(valid.is_valid(k, lag, tvtp), "{form} {tvtp}");
            assert!(!valid.is_valid(k, lag + 1, tvtp), "{form} {tvtp}: lag");
            assert!(!valid.is_valid(k, lag, !tvtp), "{form} {tvtp}: tvtp");
            for (what, edit) in shared {
                let mut s = valid.clone();
                edit(&mut s);
                assert!(!s.is_valid(k, lag, tvtp), "{form} {tvtp}: {what}");
            }
            let mut s = valid.clone();
            s.pis.push_back(pi(k, 0));
            assert!(
                !s.is_valid(k, lag, tvtp),
                "{form} {tvtp}: a matrix too many"
            );
            if tvtp {
                let mut s = valid.clone();
                s.pis[0].pop();
                assert!(!s.is_valid(k, lag, tvtp), "{form}: a short matrix");
                let mut s = valid.clone();
                s.pis[0][0] = -1.0;
                assert!(!s.is_valid(k, lag, tvtp), "{form}: a matrix below 0");
            }
        }
        // More rows than the lag.
        let mut s = lagged.clone();
        s.fring.push_back(f(k, 2, 0.1));
        s.posts.push_back(post(k, 2));
        s.labels.push_back(None);
        if tvtp {
            s.pis.push_back(pi(k, 2));
        }
        assert!(!s.is_valid(k, 2, tvtp), "{tvtp}: a row past the lag");
        assert!(
            !HmmSmoother::new(0, tvtp).is_valid(k, 0, tvtp),
            "a lag of 0"
        );

        let edits: &[Edit] = &[
            ("a lag beside the span", |s| s.lag = 3),
            ("a span of 0", |s| s.span.as_mut().unwrap().span = 0.0),
            ("a span below 0", |s| s.span.as_mut().unwrap().span = -1.0),
            ("an endless span", |s| {
                s.span.as_mut().unwrap().span = f64::INFINITY;
            }),
            ("a stamp short", |s| {
                s.span.as_mut().unwrap().stamps.pop_back();
            }),
            ("a stamp that is no number", |s| {
                s.span.as_mut().unwrap().stamps[0] = Stamp::from(f64::NAN);
            }),
            ("a short newest matrix", |s| {
                s.span.as_mut().unwrap().last_pi.pop();
            }),
            ("a newest matrix of 2k cells", |s| {
                s.span.as_mut().unwrap().last_pi.truncate(6);
            }),
            ("no newest matrix beside rows", |s| {
                s.span.as_mut().unwrap().last_pi.clear();
            }),
            ("a closed row of another width", |s| {
                s.close_all();
                s.span.as_mut().unwrap().closed[0].coef.pop();
            }),
        ];
        for (what, edit) in edits {
            let mut s = spanned.clone();
            edit(&mut s);
            let lag = s.lag;
            assert!(!s.is_valid(k, lag, tvtp), "{tvtp}: {what}");
        }
        // With no row yet there is no newest matrix, or one of the shape.
        let mut s = HmmSmoother::new_span(9.0, tvtp);
        assert!(s.is_valid(k, 0, tvtp));
        s.span.as_mut().unwrap().last_pi = vec![1.0];
        assert!(!s.is_valid(k, 0, tvtp));
        let mut s = spanned.clone();
        s.close_all();
        assert!(s.is_valid(k, 0, tvtp), "closed rows of the shape");
    }
}
