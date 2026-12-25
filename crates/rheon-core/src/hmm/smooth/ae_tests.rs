//! The smoother's equality, its span state and bytes, its backward passes
//! against the recursion written out, and the states a restore refuses.

use super::*;

/// A named change to a state.
type Change<T> = (&'static str, fn(&mut T));

const PI: [f64; 4] = [0.8, 0.2, 0.3, 0.7];

/// A span smoother, or a lag smoother of `lag` rows, of two states fed
/// `rows` rows.
fn fed(span: Option<f64>, lag: usize, tvtp: bool, rows: usize) -> HmmSmoother {
    let mut s = match span {
        Some(d) => HmmSmoother::new_span(d, tvtp),
        None => HmmSmoother::new(lag, tvtp),
    };
    for i in 0..rows {
        let (f, post) = likelihoods(i);
        s.advance(&matrix(i), &f, &post, true, Some(Stamp::from(i as f64)));
    }
    s
}

fn likelihoods(i: usize) -> ([f64; 2], [f64; 2]) {
    let a = 0.2 + 0.15 * (i % 5) as f64;
    ([1.0, a], [a, 1.0 - a])
}

/// Row `i`'s own matrix, as `tvtp` gives one a row.
fn matrix(i: usize) -> [f64; 4] {
    let p = 0.55 + 0.1 * (i % 4) as f64;
    [p, 1.0 - p, 1.0 - p, p]
}

/// `β_{s-1} ∝ Π (f_s ⊙ β_s)`.
fn back(pi: &[f64], f: &[f64], beta: [f64; 2]) -> [f64; 2] {
    let mut out: [f64; 2] =
        std::array::from_fn(|i| (0..2).map(|j| pi[i * 2 + j] * f[j] * beta[j]).sum());
    let sum: f64 = out.iter().sum();
    out.iter_mut().for_each(|v| *v /= sum);
    out
}

fn normed(v: [f64; 2]) -> [f64; 2] {
    let s = v[0] + v[1];
    [v[0] / s, v[1] / s]
}

#[test]
fn smoothers_differing_in_any_one_field_are_not_equal() {
    let base = fed(None, 3, true, 5);
    assert_eq!(base.clone(), base);
    let changes: [fn(&mut HmmSmoother); 9] = [
        |s| s.lag += 1,
        |s| s.fring[0][0] = 9.0,
        |s| s.posts[0][0] = 9.0,
        |s| s.pis[0][0] = 9.0,
        |s| s.tvtp = false,
        |s| s.labels[0] = None,
        |s| s.next_label = Some(ClockValue::F64(1.0)),
        |s| s.row_index += 1,
        |s| s.span = HmmSmoother::new_span(1.0, true).span,
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut other = base.clone();
        change(&mut other);
        assert!(other != base, "field {i}");
    }
    let base = fed(Some(9.0), 0, false, 5);
    assert_eq!(base.clone(), base);
    let changes: [fn(&mut HmmSpan); 4] = [
        |s| s.span = 8.0,
        |s| s.stamps[0] = Stamp::from(-1.0),
        |s| s.last_pi[0] = 9.0,
        |s| {
            s.closed.push(SmoothedRow {
                target: 0,
                label: ClockValue::F64(0.0),
                held: SMOOTH_STOOD,
                coef: vec![0.5, 0.5],
                var: Vec::new(),
            })
        },
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut other = base.clone();
        change(other.span.as_mut().unwrap());
        assert!(other != base, "span field {i}");
        assert!(other.span.as_deref() != base.span.as_deref(), "{i}");
    }
}

#[test]
fn a_smoother_shows_its_fields() {
    let shown = format!("{:?}", fed(None, 3, false, 2));
    for field in ["lag: 3", "fring", "posts", "labels", "row_index: 2"] {
        assert!(shown.contains(field), "{field}: {shown}");
    }
}

#[test]
fn only_a_span_smoother_holds_an_exact_span() {
    let mut span = fed(Some(9.0), 0, false, 1);
    assert_eq!(span.span_ns(), None);
    span.set_span_ns(Some(9_000_000_000));
    assert_eq!(span.span_ns(), Some(9_000_000_000));
    let mut lag = fed(None, 3, false, 1);
    lag.set_span_ns(Some(5));
    assert_eq!(lag.span_ns(), None);
}

/// Each row's likelihoods, posterior, label and stamp, its matrix under
/// `tvtp`, the newest matrix and the pass's two vectors.
#[test]
fn a_span_ring_s_bytes_are_its_rows_and_scratch() {
    let k = 3u64;
    let row = 16 * k + 40;
    let fixed = 8 * k * k + 16 * k;
    assert_eq!(HmmSmoother::span_bytes(3, 5, false), 5 * row + fixed);
    assert_eq!(
        HmmSmoother::span_bytes(3, 5, true),
        5 * (row + 8 * k * k) + fixed
    );
}

/// The rows a span closes take `γ ∝ α ⊙ β` from the newest row's backward
/// pass, each row's matrix its own under `tvtp` and the newest one's
/// otherwise.
#[test]
fn closed_rows_are_the_backward_pass_from_the_newest() {
    for tvtp in [true, false] {
        let (rows, closed) = (6, 3);
        let mut s = fed(Some(100.0), 0, tvtp, rows);
        s.close_first(closed);
        let mut got = Vec::new();
        assert!(s.take_closed(&mut got));
        assert_eq!(got.len(), closed);
        assert_eq!(s.fring.len(), rows - closed);
        let newest = matrix(rows - 1);
        let mut beta = [1.0, 1.0];
        let mut betas = vec![beta; rows];
        for t in (0..rows).rev() {
            betas[t] = beta;
            let pi = if tvtp { matrix(t) } else { newest };
            beta = back(&pi, &likelihoods(t).0, beta);
        }
        for (n, row) in got.iter().enumerate() {
            let alpha = likelihoods(n).1;
            let want = normed([alpha[0] * betas[n][0], alpha[1] * betas[n][1]]);
            assert_eq!(row.label, ClockValue::F64(n as f64), "{tvtp}");
            for (g, w) in row.coef.iter().zip(want) {
                assert!((g - w).abs() < 1e-12, "tvtp {tvtp}, row {n}: {g} {w}");
            }
        }
    }
}

/// A pass that fails, or meets a filtered probability of nothing there, gives
/// no number.
#[test]
fn a_closed_row_with_no_posterior_reads_nothing() {
    // Likelihoods of 0 in the newest row: the pass back from it fails.
    for tvtp in [true, false] {
        let mut s = fed(Some(100.0), 0, tvtp, 3);
        s.fring[2] = vec![0.0, 0.0];
        s.close_first(2);
        let mut got = Vec::new();
        s.take_closed(&mut got);
        assert!(
            got.iter().all(|r| r.coef.iter().all(|v| v.is_nan())),
            "{got:?}"
        );
    }
    // α and β disjoint.
    let mut s = HmmSmoother::new_span(100.0, false);
    let identity = [1.0, 0.0, 0.0, 1.0];
    s.advance(&identity, &[1.0, 1.0], &[1.0, 0.0], true, None);
    s.advance(&identity, &[0.0, 1.0], &[0.0, 1.0], true, None);
    s.close_first(1);
    let mut got = Vec::new();
    s.take_closed(&mut got);
    assert!(got[0].coef.iter().all(|v| v.is_nan()), "{got:?}");
}

/// A lag smoother reads `γ_{t-L|t}` from the row it holds oldest, and says
/// whether there is one.
#[test]
fn a_lag_read_is_the_pass_back_to_the_oldest_row() {
    for tvtp in [true, false] {
        let s = fed(None, 3, tvtp, 5);
        let (f_cur, _) = likelihoods(5);
        let mut out = [0.0; 2];
        assert!(s.read(&PI, &f_cur, &mut out));
        let mut beta = back(&PI, &f_cur, [1.0, 1.0]);
        for t in [4, 3] {
            let pi = if tvtp { matrix(t) } else { PI };
            beta = back(&pi, &likelihoods(t).0, beta);
        }
        let alpha = likelihoods(2).1;
        let want = normed([alpha[0] * beta[0], alpha[1] * beta[1]]);
        for (g, w) in out.iter().zip(want) {
            assert!((g - w).abs() < 1e-12, "tvtp {tvtp}: {g} {w}");
        }
    }
    // α and β disjoint: no posterior.
    let mut s = HmmSmoother::new(1, false);
    let identity = [1.0, 0.0, 0.0, 1.0];
    s.advance(&identity, &[1.0, 1.0], &[1.0, 0.0], true, None);
    let mut out = [0.0; 2];
    assert!(!s.read(&identity, &[0.0, 1.0], &mut out));
    assert!(out.iter().all(|v| v.is_nan()));
}

/// Each thing a restore holds, broken alone.
#[test]
fn a_smoother_no_stream_writes_is_refused() {
    let lag = fed(None, 3, true, 5);
    assert!(lag.is_valid(2, 3, true));
    let mut zeros = lag.clone();
    zeros.fring[0][0] = 0.0;
    zeros.posts[0][0] = 0.0;
    zeros.pis[0][0] = 0.0;
    assert!(zeros.is_valid(2, 3, true), "0 is a probability");
    assert!(
        fed(None, 3, false, 2).is_valid(2, 3, false),
        "a ring part full"
    );
    let changes: [Change<HmmSmoother>; 15] = [
        ("lag", |s| s.lag = 4),
        ("more rows than the lag", |s| {
            let extra = s.fring[0].clone();
            s.fring.push_back(extra.clone());
            s.posts.push_back(extra);
            s.labels.push_back(None);
            s.pis.push_back(vec![0.5; 4]);
        }),
        ("labels", |s| s.labels.push_back(None)),
        ("posts", |s| s.posts.push_back(vec![0.5; 2])),
        ("matrices", |s| s.pis.push_back(vec![0.5; 4])),
        ("likelihood width", |s| s.fring[1].push(0.5)),
        ("likelihood below 0", |s| s.fring[1][0] = -1.0),
        ("likelihood not finite", |s| s.fring[1][0] = f64::INFINITY),
        ("posterior width", |s| s.posts[1].push(0.5)),
        ("posterior below 0", |s| s.posts[1] = vec![-0.5, 1.5]),
        ("posterior of nothing", |s| s.posts[1] = vec![0.0, 0.0]),
        ("posterior not finite", |s| s.posts[1][0] = f64::NAN),
        ("matrix width", |s| s.pis[1].push(0.5)),
        ("matrix below 0", |s| s.pis[1][0] = -1.0),
        ("matrix not finite", |s| s.pis[1][0] = f64::INFINITY),
    ];
    for (what, change) in changes {
        let mut s = lag.clone();
        change(&mut s);
        assert!(!s.is_valid(2, 3, true), "{what}");
    }
    assert!(!lag.is_valid(2, 3, false), "tvtp");
    assert!(
        !HmmSmoother::new(0, false).is_valid(2, 0, false),
        "a lag of 0"
    );

    let span = fed(Some(9.0), 0, false, 4);
    assert!(span.is_valid(2, 0, false));
    assert!(fed(Some(9.0), 0, false, 0).is_valid(2, 0, false), "empty");
    let changes: [Change<HmmSpan>; 8] = [
        ("span 0", |s| s.span = 0.0),
        ("span below 0", |s| s.span = -1.0),
        ("span not finite", |s| s.span = f64::INFINITY),
        ("stamps", |s| s.stamps.push_back(Stamp::from(9.0))),
        ("a stamp not finite", |s| {
            s.stamps[0] = Stamp::from(f64::NAN)
        }),
        ("matrix", |s| s.last_pi.truncate(3)),
        ("no matrix beside rows", |s| s.last_pi.clear()),
        ("a closed row's width", |s| {
            s.closed.push(SmoothedRow {
                target: 0,
                label: ClockValue::F64(0.0),
                held: SMOOTH_STOOD,
                coef: vec![1.0],
                var: Vec::new(),
            })
        }),
    ];
    for (what, change) in changes {
        let mut s = span.clone();
        change(s.span.as_mut().unwrap());
        assert!(!s.is_valid(2, 0, false), "{what}");
    }
    let mut lagged = span.clone();
    lagged.lag = 1;
    assert!(!lagged.is_valid(2, 1, false), "a span has no lag");
}
