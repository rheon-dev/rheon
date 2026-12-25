//! What a row leaves behind besides the fit: its weight and counts, the
//! buffer a refit waits with, the reads a bank takes and the state's bytes.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::OnlineModel;

fn fed(cfg: GlmCfg, rows: usize, weight: f64) -> Glm {
    let family = cfg.family;
    let mut m = Glm::new(cfg).unwrap();
    for (x, y) in stream_of(family, 2, rows, 3) {
        m.step(&x, &[Some(y)], 1.0, weight);
    }
    m
}

/// The stream-average inflation reads each row's size against the weights'
/// own, so a factor on every weight does not move it.
#[test]
fn a_factor_on_the_weights_leaves_the_stream_average_inflation() {
    let cfg = || GlmCfg {
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let read = |w: f64| {
        let mut out = Vec::new();
        assert!(fed(cfg(), 100, w).error_inflation_into(&mut out));
        out[0]
    };
    let one = read(1.0);
    assert!(one > 1.0 && one < 2.0, "{one}");
    for w in [0.25, 4.0, 1024.0] {
        assert!((read(w) / one - 1.0).abs() < 1e-12, "{w}: {}", read(w));
    }
}

/// A step reports the weight held before its row.
#[test]
fn a_step_reports_the_weight_held_before_its_row() {
    let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 1, 0)).unwrap();
    for i in 0..4 {
        let out = m.step(&[0.5], &[Some(1.0)], 1.0, 2.0);
        assert_eq!(out.n_eff, 2.0 * f64::from(i));
    }
}

/// The step that returns each target's `se_eta` writes it into the buffer the
/// caller's last step holds, allocating none.
#[test]
fn a_rows_se_eta_is_written_into_the_callers_buffer() {
    let cfg = GlmCfg {
        emit_se_eta: true,
        standardize: Some(true),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = fed(cfg, 30, 1.0);
    let mut out = crate::Step {
        extra: Some(crate::Extra::Glm {
            se_eta: Vec::with_capacity(64),
        }),
        ..Default::default()
    };
    m.step_row_into(&[0.5], &[Some(1.0)], 1.0, 1.0, &mut out);
    let Some(crate::Extra::Glm { se_eta }) = &out.extra else {
        panic!("{:?}", out.extra)
    };
    assert!(se_eta[0] > 0.0 && se_eta.capacity() >= 64, "{se_eta:?}");
}

/// A pending refit's buffer keeps its weights scaled by the decay since they
/// entered; where that decay would pass under `1e-150`, the stored weights take
/// it and it starts again at 1, the rows' values left as they are. Here a gap
/// of 1000 half-lives.
#[test]
fn a_buffer_brought_back_to_scale_moves_only_the_weights() {
    let cfg = GlmCfg {
        decay: Decay::Halflife(1.0),
        ..cfg_of(GlmFamily::Poisson, 1, 100)
    };
    let mut m = Glm::new(cfg).unwrap();
    m.step(&[0.25], &[Some(3.0)], 1.0, 1.0);
    m.step(&[0.5], &[Some(1.0)], 1000.0, 1.0);
    assert_eq!(m.refit[0].decay, 1.0);
    assert_eq!(
        m.refit[0].rows,
        [0.25, 3.0, 2f64.powi(-1000), 0.5, 1.0, 1.0]
    );
}

/// The room of an adaptive refit's buffer counts its frozen sums as the rows
/// they take: with two features the sums are `p (p + 3) / 2 = 9` numbers, three
/// rows of four, so the row that fills the buffer to three short of its cap
/// is the one that brings a check.
#[test]
fn the_frozen_sums_take_their_rows_of_the_room() {
    let cfg = GlmCfg {
        adaptive_refit: true,
        max_state_bytes: Some(2000),
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    };
    let cap = cfg.adaptive_cap_rows() as usize;
    assert!(cap > 12, "{cap}");
    for (held, room) in [(cap - 4, true), (cap - 5, false)] {
        let mut m = Glm::new(cfg.clone()).unwrap();
        for (x, y) in stream_of(GlmFamily::Poisson, 3, held, 5) {
            m.refit[0].rows.extend_from_slice(&[x[0], x[1], y, 1.0]);
        }
        let frozen = 7;
        m.refit[0].frozen = frozen;
        m.refit[0].frozen_gram = vec![0.0; 6];
        m.refit[0].frozen_score = vec![0.0; 3];
        m.refit[0].learned = held as u32 + frozen;
        m.refit[0].tried = 1 << 30;
        m.step(&[0.5, -0.5], &[Some(1.0)], 1.0, 1.0);
        // A try at the room slides the buffer or commits it.
        let tried = m.refit[0].frozen != frozen || m.refit[0].done;
        assert_eq!(tried, room, "{held} held of {cap}");
    }
}

/// A refit given up or failed is no batch fit, whatever it had tried: its rows
/// pull nothing toward its mean.
#[test]
fn a_failed_refit_is_no_batch_fit_whatever_it_tried() {
    let step = |tried: u32| {
        let cfg = GlmCfg {
            link: GlmLink::Inverse,
            ..cfg_of(GlmFamily::Gamma, 1, 30)
        };
        let mut m = fed(cfg, 60, 1.0);
        assert!(m.refit[0].done);
        m.refit[0].failed = true;
        m.refit[0].tried = tried;
        m.step(&[0.5], &[Some(9.0)], 1.0, 1.0);
        m.beta[0].clone()
    };
    assert_eq!(step(0), step(5));
}

/// The Tweedie's counts of rows and of positive targets, decayed: a row of
/// weight 0 joins neither, and a target of 0 is a row and no positive one.
#[test]
fn the_tweedie_counts_take_rows_that_teach() {
    let cfg = GlmCfg {
        standardize: Some(true),
        var_power: 1.5,
        ..cfg_of(GlmFamily::Tweedie, 1, 0)
    };
    let mut m = Glm::new(cfg).unwrap();
    assert_eq!(m.tweedie_pos, [0.0, 0.0]);
    m.step(&[0.5], &[Some(2.0)], 1.0, 1.0);
    assert_eq!(m.tweedie_pos, [1.0, 1.0]);
    m.step(&[0.5], &[Some(3.0)], 0.0, 0.0);
    assert_eq!(m.tweedie_pos, [1.0, 1.0]);
    m.step(&[0.5], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.tweedie_pos, [1.0, 2.0]);
}

/// A row of weight 0 solves nothing on a cadence, though its clock has come.
#[test]
fn a_row_of_weight_zero_brings_no_solve() {
    let cfg = GlmCfg {
        solve_every: Some(10.0),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = fed(cfg, 25, 1.0);
    let beta = m.beta[0].clone();
    for _ in 0..3 {
        m.step(&[0.5], &[Some(9.0)], 100.0, 0.0);
    }
    assert_eq!(m.beta[0], beta);
}

/// A stamp handed on a row clock is the stamp a span's refit starts from.
#[test]
fn a_row_clock_stamp_starts_the_refits_span() {
    let cfg = GlmCfg {
        refit_clock: Some(10.0),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = Glm::new(cfg).unwrap();
    m.stamp_next_on_rows(Stamp::from(100.0));
    m.step(&[0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.refit[0].first, Some(Stamp::from(100.0)));
}

/// What a bank reads of the state's room: a refit over a span of the clock
/// holds its rows, and says how many bytes, under which cap, and how many one
/// more row adds; a model with none says neither. A warning marked stays.
#[test]
fn a_spans_buffer_reports_its_bytes_and_its_cap() {
    let fixed = Glm::new(cfg_of(GlmFamily::Poisson, 1, 0)).unwrap();
    assert_eq!(fixed.held_state(), None);
    assert_eq!(fixed.state_row_bytes(), None);
    let cfg = GlmCfg {
        refit_clock: Some(1e9),
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = Glm::new(cfg).unwrap();
    m.set_state_cap(Some(123_456));
    let (empty, cap) = m.held_state().unwrap();
    assert_eq!(cap, 123_456);
    let row = m.state_row_bytes().unwrap();
    assert!(row > 0);
    m.step(&[0.5], &[Some(1.0)], 1.0, 1.0);
    let held = m.held_state().unwrap().0;
    assert!(held > empty && held - empty <= row, "{empty} {held} {row}");
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
}

/// A saved state loads where the Tweedie's positive count is at most its row
/// count, within their sums' rounding (`1e-12` of the rows), and not past it:
/// the two decayed sums are formed by the same steps, and may differ by it.
#[test]
fn a_state_loads_with_its_counts_at_their_rounding() {
    let cfg = GlmCfg {
        standardize: Some(true),
        var_power: 1.5,
        ..cfg_of(GlmFamily::Tweedie, 1, 0)
    };
    let mut m = Glm::new(cfg).unwrap();
    for i in 0..20 {
        m.step(&[0.5], &[Some(f64::from(i % 3))], 1.0, 1.0);
    }
    for (positive, loads) in [
        (100.0, true),
        (100.0 * (1.0 + 5e-13), true),
        (100.0 * (1.0 + 1e-9), false),
    ] {
        m.tweedie_pos = vec![positive, 100.0];
        assert_eq!(Glm::restore(&m.state()).is_ok(), loads, "{positive}");
    }
}

/// A saved state may hold any decay in `(0, 1]`. Where a new row's weight over
/// it would pass `1e300`, the stored weights take the decay, which starts again
/// at 1, and the rows' values are left as they are. `Decay::Lam(1.0)` ages
/// nothing first.
#[test]
fn a_loaded_buffers_tiny_decay_is_taken_by_its_weights() {
    let mut m = Glm::new(cfg_of(GlmFamily::Poisson, 1, 100)).unwrap();
    m.step(&[0.25], &[Some(3.0)], 1.0, 1.0);
    m.refit[0].decay = 1e-301;
    let mut m = Glm::restore(&m.state()).unwrap();
    m.step(&[0.5], &[Some(1.0)], 1.0, 2.0);
    assert_eq!(m.refit[0].decay, 1.0);
    assert_eq!(m.refit[0].rows, [0.25, 3.0, 1e-301, 0.5, 1.0, 2.0]);
}
