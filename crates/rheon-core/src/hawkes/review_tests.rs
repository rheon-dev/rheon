//! The 2026-11-23 review's `hawkes` findings (PLAN 578f), each test first:
//! it failed on the build before the fix for the review's reason.

use super::*;
use crate::oracle;

fn cfg(n: usize, betas: &[f64]) -> HawkesCfg {
    HawkesCfg {
        n_targets: n,
        kernel_decays: betas.to_vec(),
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        window_events: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    }
}

/// `max |a − b| / max |b|`.
fn rel(a: &[f64], b: &[f64]) -> f64 {
    let scale = b
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

/// HAWKES-2: a window of clock units that every event has left holds
/// nothing, so its sums are 0 exactly, not what the subtractions of its
/// rows rounded to. Marks of `1e8` and 1 in the older block left `Q =
/// 1e16 + 1 − 1e16 − 1 = −1` (the sum had rounded the 1 away), and the
/// burst after it fitted from `Q = 9` where its ten events make 10. The
/// fit after the window empties is the definition's on the events in the
/// window, as everywhere else ([`oracle::hawkes_system`]).
#[test]
fn a_clock_window_that_empties_keeps_nothing_of_the_rows_that_left() {
    let (span, betas) = (2.0, [2.0]);
    let mut c = cfg(1, &betas);
    c.window_clock = Some(span);
    let mut m = Hawkes::new(c).unwrap();
    // One row to leave first, so the older block is formed of the two
    // after it; a row with no event that forms it; a quiet stretch that
    // drops both; and a burst of ten events.
    let mut rows: Vec<(f64, f64)> = vec![(0.0, 1.0), (0.1, 1e8), (0.1, 1.0), (1.95, 0.0)];
    rows.push((10.0, 0.0));
    rows.extend(std::iter::repeat_n((0.15, 1.0), 10));
    let mut line: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut t = 0.0;
    let mut checked = 0;
    for (i, &(d, mark)) in rows.iter().enumerate() {
        t += d;
        line.push((t, vec![mark]));
        m.step(&[], &[Some(mark)], d, 1.0);
        if i == 4 {
            assert_eq!(m.window_rows(), 0);
            assert!(
                m.r.iter().chain(&m.b).chain(&m.q).all(|v| *v == 0.0),
                "an empty window holds R {:?}, b {:?}, Q {:?}",
                m.r,
                m.b,
                m.q
            );
        }
        if i < 6 {
            continue;
        }
        let window: Vec<(f64, Vec<f64>)> = line
            .iter()
            .filter(|(at, mk)| t - at < span && mk[0] > 0.0)
            .cloned()
            .collect();
        assert_eq!(m.window_rows(), window.len(), "row {i}");
        let (g_want, b_want) = oracle::hawkes_system(&window, &betas, 0.0, t - span, t);
        let (g, b) = m.system();
        let err = rel(&g, &g_want).max(rel(&b, &b_want));
        assert!(err < 1e-12, "row {i}: G/b off the definition by {err:e}");
        checked += 1;
    }
    assert_eq!(checked, 9);
}

/// HAWKES-2's second part: the clock since the newer block's start runs
/// on only while the window holds a row. A window emptied by the older
/// block's last rows leaving kept its clock, and a quiet stretch of `1e16`
/// after it put the next rows at `1e16 + 0.25` and `1e16 + 0.5`, both
/// `1e16`: their gaps were rounded away.
#[test]
fn an_empty_clock_window_counts_no_clock() {
    let mut c = cfg(1, &[1.0]);
    c.window_clock = Some(3.0);
    let mut m = Hawkes::new(c).unwrap();
    for (d, mark) in [(0.0, 1.0), (1.0, 1.0), (0.5, 1.0), (1.7, 0.0), (1.4, 0.0)] {
        m.step(&[], &[Some(mark)], d, 1.0);
    }
    assert_eq!(m.window_rows(), 0);
    m.step(&[], &[Some(0.0)], 1e16, 1.0);
    for _ in 0..4 {
        m.step(&[], &[Some(1.0)], 0.25, 1.0);
    }
    let w = m.window.as_ref().unwrap();
    // The newer block holds the first row at the block's start and each
    // later row by its gap to the row before it (HAWKES-7), so the stretch
    // of `1e16` is in no gap: the three after the first are 0.25 each.
    let time: Vec<f64> = w.time.iter().copied().collect();
    assert_eq!(time, [0.0, 0.25, 0.25, 0.25], "times {time:?}");
}

/// HAWKES-3 (1) and (2): `max_state_bytes` is the user's to raise past
/// the 64 MiB a group was once held to (the bank's total bounds it, PLAN
/// 700), and the default cap of 256 KB is checked against a window of
/// events as a given cap is.
#[test]
fn the_state_cap_is_raisable_and_the_default_is_checked() {
    let mut c = cfg(2, &[1.0, 5.0]);
    c.max_state_bytes = Some(64 << 20);
    assert!(Hawkes::new(c.clone()).is_ok());
    c.max_state_bytes = Some((64 << 20) + 1);
    assert!(Hawkes::new(c.clone()).is_ok());
    c.max_state_bytes = Some(u64::MAX);
    assert!(Hawkes::new(c.clone()).is_ok());
    c.max_state_bytes = Some(0);
    assert!(Hawkes::new(c.clone()).is_err());
    // The default: 2 nodes and 2 decays keep 64 bytes a row.
    c.max_state_bytes = None;
    let fits = ((MAX_STATE_BYTES - Hawkes::state_bytes(2, 2, Some(0))) / 64) as usize;
    c.window_events = Some(fits);
    assert!(Hawkes::new(c.clone()).is_ok());
    c.window_events = Some(fits + 1);
    let e = Hawkes::new(c).unwrap_err();
    assert!(e.contains("max_state_bytes of 262144"), "{e}");
}

/// HAWKES-3 (3): a saved window of clock units holding more rows than its
/// cap takes is a damaged state, refused on load; the same state at a cap
/// that takes it loads.
#[test]
fn a_restored_clock_window_past_its_cap_is_refused() {
    let mut c = cfg(1, &[1.0]);
    c.window_clock = Some(100.0);
    let mut m = Hawkes::new(c).unwrap();
    for i in 0..40 {
        m.step(&[], &[Some(1.0)], if i == 0 { 0.0 } else { 0.5 }, 1.0);
    }
    assert_eq!(m.window_rows(), 40);
    let held = m.clock_bytes_with(0);
    for (cap, loads) in [(held, true), (held - 1, false)] {
        let mut s = m.state();
        let ModelState::Hawkes(inner) = &mut s.model else {
            unreachable!()
        };
        inner.cfg.max_state_bytes = Some(cap);
        match Hawkes::restore(&s) {
            Ok(_) => assert!(loads, "cap {cap}: loaded"),
            Err(StateError::Invalid(e)) => {
                assert!(!loads, "cap {cap}: {e}");
                assert!(e.contains("max_state_bytes"), "{e}");
            }
            Err(e) => panic!("{e:?}"),
        }
    }
}

/// HAWKES-4: a forgetting rate or a kernel's arithmetic that leaves the
/// doubles is refused: a half-life of `1e-310` gave `γ = ∞`, and `G₀₀`'s
/// first step `(1 − e^(−∞·0)) / ∞` was NaN, which no later row washes
/// out; decays of `1e308` and `9e307` sum past the largest double, and
/// `G`'s entries divide by that sum.
#[test]
fn a_rate_or_a_kernel_past_the_doubles_is_refused() {
    let mut c = cfg(1, &[1.0]);
    c.decay = Decay::Halflife(1e-310);
    let e = Hawkes::new(c.clone()).unwrap_err();
    assert!(e.contains("half_life"), "{e}");
    // Both sides: a rate that stays finite is taken.
    c.decay = Decay::Halflife(1e-300);
    assert!(Hawkes::new(c).is_ok());
    for betas in [vec![1e308, 9e307], vec![1e160, 1e150]] {
        let e = Hawkes::new(cfg(1, &betas)).unwrap_err();
        assert!(e.contains("kernel_decays"), "{betas:?}: {e}");
    }
    assert!(Hawkes::new(cfg(1, &[1e150, 1e140])).is_ok());
}

/// HAWKES-5: a row only scored reads a window of clock units at its own
/// stamp, as its step would be handed it ([`Hawkes::predict_at`]), not at
/// the last stamp moved on by the step: on a number clock in tenths `0.2 +
/// 0.7` is not `0.9`, so a row exactly a span old was read on the other
/// side of the edge.
#[test]
fn a_scored_row_reads_the_window_at_its_own_stamp() {
    let tenths: Vec<i64> = vec![1, 2, 9, 10, 12, 17, 20, 21, 29, 30, 33, 38, 41, 49];
    let mut mismatched = 0;
    for span10 in 1..=29i64 {
        let span = span10 as f64 / 10.0;
        let mut c = cfg(1, &[1.0, 3.0]);
        c.window_clock = Some(span);
        let mut m = Hawkes::new(c).unwrap();
        let mut last: Option<f64> = None;
        for (i, &t10) in tenths.iter().enumerate() {
            let t = t10 as f64 / 10.0;
            let d = last.map_or(0.0, |l| t - l);
            let stamp = Stamp::Raw(t, 0.0);
            if i % 3 == 2 {
                let mut stepped = m.clone();
                stepped.stamp_next(stamp);
                let want = stepped.step(&[], &[None], d, 0.0);
                let got = m.predict_at(&[], d, stamp);
                let bits = |s: &Step| s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "span {span}, row {i}");
                assert_eq!(got.n_eff.to_bits(), want.n_eff.to_bits());
                mismatched += usize::from(bits(&m.predict(&[], d)) != bits(&want));
            } else {
                m.stamp_next(stamp);
                m.step(&[], &[Some(1.0)], d, 1.0);
                last = Some(t);
            }
        }
    }
    // The read ahead from the last stamp parts from the step at some edge.
    assert!(mismatched > 0, "no row sat on an edge");
}

/// PLAN 584 M16-8: the noise gate's statistic is `sqrt(1 + p / n)` per
/// node, `p` the node's parameters and `n` its events' count, read from
/// `b_i[0]` and `Q_ii`. Two nodes, one decay, unit marks, nothing decays:
/// `n` is each node's count of events, exactly, and `p = 1 + 2`. Before
/// the second node's first event it is struck (`p = 1 + 1` for the node
/// that fired) and its own statistic is infinite: no event, no rate.
#[test]
fn the_noise_gate_reads_each_nodes_parameters_over_its_events() {
    let mut m = Hawkes::new(cfg(2, &[1.5])).unwrap();
    let mut out = Vec::new();
    assert!(m.error_inflation_into(&mut out));
    assert!(out.iter().all(|v| v.is_infinite()), "{out:?}");
    let rows = [
        (Some(1.0), None),
        (Some(1.0), None),
        (None, None),
        (Some(1.0), Some(1.0)),
        (None, Some(1.0)),
        (Some(1.0), None),
    ];
    let mut counts = [0.0f64; 2];
    for (y0, y1) in rows {
        m.step(&[], &[y0, y1], 0.5, 1.0);
        let before = counts;
        counts[0] += f64::from(u8::from(y0.is_some()));
        counts[1] += f64::from(u8::from(y1.is_some()));
        assert_eq!(m.events_kish(), counts.to_vec());
        assert!(m.error_inflation_into(&mut out));
        let _ = before;
        let present = counts.iter().filter(|&&c| c > 0.0).count();
        let p = (1 + present) as f64;
        for (v, c) in out.iter().zip(counts) {
            if c > 0.0 {
                assert_eq!(*v, (1.0 + p / c).sqrt());
            } else {
                assert!(v.is_infinite());
            }
        }
    }
}

/// With marks and a decay, `n = (Σ w m)² / Σ w m²`, which is at most Kish's
/// size of the mark-weighted events `(Σ w m)² / Σ w² m²`: the gate never
/// opens before Kish's would. Each written out from the events.
#[test]
fn the_noise_gates_count_is_at_most_kishs_size_under_a_decay() {
    let mut c = cfg(1, &[2.0]);
    c.decay = Decay::Halflife(3.0);
    let gamma = std::f64::consts::LN_2 / 3.0;
    let mut m = Hawkes::new(c).unwrap();
    let rows = [
        (0.0, 1.0),
        (0.7, 3.0),
        (1.1, 0.0),
        (0.4, 0.5),
        (2.5, 2.0),
        (0.3, 1.0),
    ];
    let mut t = 0.0;
    let mut events: Vec<(f64, f64)> = Vec::new();
    for (d, mark) in rows {
        t += d;
        m.step(&[], &[Some(mark)], d, 1.0);
        if mark > 0.0 {
            events.push((t, mark));
        }
        let w = |s: f64| (-gamma * (t - s)).exp();
        let s1: f64 = events.iter().map(|&(s, mk)| w(s) * mk).sum();
        let s_wm2: f64 = events.iter().map(|&(s, mk)| w(s) * mk * mk).sum();
        let s_w2m2: f64 = events.iter().map(|&(s, mk)| (w(s) * mk).powi(2)).sum();
        let n = m.events_kish()[0];
        let want = s1 * s1 / s_wm2;
        assert!((n - want).abs() <= 1e-12 * want, "{n} vs {want}");
        assert!(n <= s1 * s1 / s_w2m2 * (1.0 + 1e-12));
    }
}

/// Under `InflationForm::Bound` with decay `γ > 0`, `events_kish` reads
/// `min(b_i[0]² / Q_{2,i}, (2 / (2 - γ G₀₀)) · b_i[0]² / Q_ii)`, held to
/// the exact direct sums at every step (with uneven marks and quiet gaps),
/// and `error_inflation_into` reads `bound_ratio(p, n_i)`.
#[test]
fn bound_events_kish_matches_direct_min_of_kish_and_t12() {
    let mut c = cfg(2, &[1.5, 4.0]);
    c.decay = Decay::Halflife(5.0);
    let gamma = std::f64::consts::LN_2 / 5.0;
    let mut m = Hawkes::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let rows = [
        (0.0, 1.0, 0.0),
        (0.6, 2.5, 1.0),
        (1.2, 0.0, 3.0),
        (0.4, 1.5, 0.5),
        (2.8, 0.0, 0.0),
        (0.5, 2.0, 1.0),
        (0.9, 1.0, 2.0),
        (3.5, 0.5, 0.0),
        (0.2, 1.0, 1.0),
    ];
    let mut t = 0.0;
    let mut ev: [Vec<(f64, f64)>; 2] = [Vec::new(), Vec::new()];
    let mut infl = Vec::new();
    for (d, m0, m1) in rows {
        t += d;
        m.step(&[], &[Some(m0), Some(m1)], d, 1.0);
        if m0 > 0.0 {
            ev[0].push((t, m0));
        }
        if m1 > 0.0 {
            ev[1].push((t, m1));
        }
        let g0 = (1.0 - (-gamma * t).exp()) / gamma;
        let scale = 2.0 / (2.0 - gamma * g0).max(1.0);
        let got = m.events_kish();
        assert!(m.error_inflation_into(&mut infl));
        let present = ev.iter().filter(|e| !e.is_empty()).count();
        let p = (1 + present * 2) as f64;
        for i in 0..2 {
            let s1: f64 = ev[i]
                .iter()
                .map(|&(s, mk)| (-gamma * (t - s)).exp() * mk)
                .sum();
            let q1: f64 = ev[i]
                .iter()
                .map(|&(s, mk)| (-gamma * (t - s)).exp() * mk * mk)
                .sum();
            let q2: f64 = ev[i]
                .iter()
                .map(|&(s, mk)| (-2.0 * gamma * (t - s)).exp() * mk * mk)
                .sum();
            let want = if s1 > 0.0 {
                (s1 * s1 / q2).min(scale * (s1 * s1 / q1))
            } else {
                0.0
            };
            assert!(
                (got[i] - want).abs() <= 1e-12 * want.max(1.0),
                "t={t} node {i}: got {} vs want {want}",
                got[i]
            );
            let want_infl = crate::InflationForm::Bound
                .ratio(p, want)
                .unwrap_or(f64::INFINITY);
            if want_infl.is_infinite() {
                assert!(infl[i].is_infinite(), "t={t} node {i}: {}", infl[i]);
            } else {
                assert!(
                    (infl[i] - want_infl).abs() <= 1e-12 * want_infl,
                    "t={t} node {i}: {} vs {want_infl}",
                    infl[i]
                );
            }
        }
    }
}

/// Silence burst & silence decay under `InflationForm::Bound`:
/// 1. After a long quiet stretch (`γ G₀₀ → 1`, so `2/(2 - γ G₀₀) → 2`), a
///    sudden burst of `k` unit-mark events reads `n = k` (clamped by
///    `b₀² / Q₂`), never `2k`.
/// 2. After enough events to open the gate, a long quiet stretch decays
///    `n` toward zero (clamped by `(2/(2 - γ G₀₀)) · b₀² / Q`, since
///    `b₀² / Q₂` alone is silence-invariant) and re-closes the gate.
#[test]
fn bound_events_kish_guards_silence_burst_and_silence_decay() {
    let mut c = cfg(1, &[2.0]);
    c.decay = Decay::Halflife(2.0);
    // (1) Silence burst: 40 clock units (20 half-lives) of silence, then 3 events.
    let mut burst = Hawkes::new(c.clone()).unwrap();
    burst.set_inflation_form(crate::InflationForm::Bound);
    burst.step(&[], &[Some(0.0)], 40.0, 1.0);
    for _ in 0..3 {
        burst.step(&[], &[Some(1.0)], 0.0, 1.0);
    }
    let n_burst = burst.events_kish()[0];
    assert!(
        (n_burst - 3.0).abs() < 1e-12,
        "burst of 3 after silence must read 3, not 6: got {n_burst}"
    );
    let mut infl = Vec::new();
    burst.error_inflation_into(&mut infl);
    // p = 2, n = 3 = p + 1 -> bound ratio is infinite (gate held shut).
    assert!(
        infl[0].is_infinite(),
        "expected infinite at n=3, p=2: {infl:?}"
    );

    // (2) Silence decay: 30 steady events open the gate, then 20 half-lives of silence.
    let mut quiet = Hawkes::new(c).unwrap();
    quiet.set_inflation_form(crate::InflationForm::Bound);
    for i in 0..30 {
        quiet.step(&[], &[Some(1.0)], if i == 0 { 0.0 } else { 0.1 }, 1.0);
    }
    let n_active = quiet.events_kish()[0];
    assert!(
        n_active > 15.0,
        "expected active count > 15, got {n_active}"
    );
    quiet.error_inflation_into(&mut infl);
    assert!(infl[0] < 2f64.sqrt(), "gate should be open: {}", infl[0]);

    quiet.step(&[], &[Some(0.0)], 40.0, 1.0);
    let n_decayed = quiet.events_kish()[0];
    assert!(
        n_decayed < 1e-4,
        "after 20 half-lives of silence, count must decay toward 0: got {n_decayed}"
    );
    quiet.error_inflation_into(&mut infl);
    assert!(
        infl[0].is_infinite(),
        "gate must re-close after silence: {}",
        infl[0]
    );
}

/// Without decay (`γ = 0`) and under windows (`window_events`, `window_clock`),
/// `InflationForm::Bound` omits `q2` (0 bytes in state), reads exact
/// `(Σ m)² / Σ m²`, and applies `bound_ratio`.
#[test]
fn bound_without_decay_or_windowed_omits_q2_and_is_exact() {
    let cases = [
        cfg(1, &[2.0]),
        HawkesCfg {
            window_events: Some(5),
            ..cfg(1, &[2.0])
        },
        HawkesCfg {
            window_clock: Some(3.0),
            ..cfg(1, &[2.0])
        },
    ];
    let marks = [1.0, 2.0, 0.5, 3.0, 1.0, 1.5, 2.0];
    for c in cases {
        let mut m = Hawkes::new(c.clone()).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        for (i, &mk) in marks.iter().enumerate() {
            m.step(&[], &[Some(mk)], if i == 0 { 0.0 } else { 0.4 }, 1.0);
        }
        assert!(m.q2.is_empty(), "q2 must stay empty when gamma == 0");
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        assert!(
            !bytes.windows(2).any(|w| w == b"q2"),
            "q2 must be omitted from serialized state when empty"
        );
        let back = Hawkes::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(back, m);
        // Active slice of marks in the observation:
        let active: &[f64] = if c.window_events.is_some() {
            &marks[marks.len() - 5..]
        } else {
            // Total span is 6 * 0.4 = 2.4 < 3.0, so all marks remain in clock window.
            &marks
        };
        let s1: f64 = active.iter().sum();
        let s2: f64 = active.iter().map(|v| v * v).sum();
        let want = s1 * s1 / s2;
        assert!(
            (m.events_kish()[0] - want).abs() <= 1e-12 * want,
            "{} vs {want}",
            m.events_kish()[0]
        );
        let mut infl = Vec::new();
        m.error_inflation_into(&mut infl);
        let want_infl = crate::InflationForm::Bound
            .ratio(2.0, want)
            .unwrap_or(f64::INFINITY);
        assert!((infl[0] - want_infl).abs() <= 1e-12 * want_infl);
    }
}

/// Schema-73 / `InSample` states omit `q2`, keep `b₀² / Q_ii` to the bit, and
/// `restore` rejects mismatched `q2` shapes.
#[test]
fn in_sample_keeps_raw_ratio_to_the_bit_and_restore_checks_q2_shape() {
    let mut c = cfg(2, &[1.5]);
    c.decay = Decay::Halflife(4.0);
    let mut ins = Hawkes::new(c.clone()).unwrap();
    let mut bnd = Hawkes::new(c).unwrap();
    bnd.set_inflation_form(crate::InflationForm::Bound);
    for (d, m0, m1) in [(0.0, 1.0, 2.0), (0.8, 0.5, 1.0), (1.3, 2.0, 0.5)] {
        ins.step(&[], &[Some(m0), Some(m1)], d, 1.0);
        bnd.step(&[], &[Some(m0), Some(m1)], d, 1.0);
    }
    assert!(ins.q2.is_empty());
    assert_eq!(bnd.q2.len(), 2);
    // InSample matches b_i[0]^2 / Q_ii bit-for-bit.
    let stride = 1 + 2;
    let mut ins_infl = Vec::new();
    ins.error_inflation_into(&mut ins_infl);
    assert_eq!(ins_infl.len(), 2);
    for (i, &got) in ins_infl.iter().enumerate() {
        let s = ins.b[i * stride];
        let q = ins.q[tri(i, i)];
        let ne = s * s / q;
        assert_eq!(ins.events_kish()[i].to_bits(), ne.to_bits());
        assert_eq!(got.to_bits(), (1.0 + 3.0 / ne).sqrt().to_bits());
    }
    // Bound state round-trips through named and positional msgpack.
    let named = rmp_serde::to_vec_named(&bnd.state()).unwrap();
    assert!(named.windows(2).any(|w| w == b"q2"));
    assert_eq!(
        Hawkes::restore(&rmp_serde::from_slice(&named).unwrap()).unwrap(),
        bnd
    );
    let pos = rmp_serde::to_vec(&bnd.state()).unwrap();
    assert_eq!(
        Hawkes::restore(&rmp_serde::from_slice(&pos).unwrap()).unwrap(),
        bnd
    );
    // Damaged q2 shapes are refused by restore.
    let mut bad_bound = bnd.clone();
    bad_bound.q2.clear();
    assert!(Hawkes::restore(&bad_bound.state()).is_err());
    let mut bad_ins = ins.clone();
    bad_ins.q2 = vec![1.0, 1.0];
    assert!(Hawkes::restore(&bad_ins.state()).is_err());
}
