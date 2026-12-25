//! `corrchange`'s `window` kind on a clock draws its critical value again on
//! a cadence. A draw can yield no value: a window under two rows after a gap
//! has no correlation, nor has a column that does not vary. It is still the
//! draw for its cadence, and the counts it was taken over are kept, since
//! windows far from them are drawn over again as they fill. A state saved
//! while such a draw is in force loads and goes on to the bit.

use rheon_core::{
    ChangeNorm, CorrChange, CorrChangeCfg, CorrChangeKind, Decay, OnlineModel, Stamp,
};

fn cfg() -> CorrChangeCfg {
    CorrChangeCfg {
        n_features: 2,
        kind: CorrChangeKind::Window,
        span_rows: 0,
        alpha: 0.05,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: Decay::Halflife(f64::INFINITY),
        crit: None,
        n_perm: 20,
        permute_every_rows: usize::MAX,
        perm_block: 1,
        norm: ChangeNorm::L1,
        seed: 5,
        reset: false,
        monitor_rows: 0,
        boundary_gamma: 0.0,
        permute_every: Some(5.0),
        span_clock: Some(10.0),
        monitor_clock: None,
        max_state_bytes: None,
        emit_n_flagged: false,
    }
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn saved(m: &CorrChange) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

/// Whether a saved state holds `key` with a value, wherever it sits.
fn holds(v: &rmpv::Value, key: &str) -> bool {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .any(|(k, v)| (k.as_str() == Some(key) && !v.is_nil()) || holds(v, key)),
        rmpv::Value::Array(a) => a.iter().any(|v| holds(v, key)),
        _ => false,
    }
}

/// The rows' columns and clock: a gap of 15 at row 40, or the first column
/// flat over rows 20 to 59.
fn row(flat: bool, i: usize, s: &mut u64) -> ([f64; 2], f64) {
    let x = [lcg(s), lcg(s)];
    if flat {
        let flat = (20..60).contains(&i);
        return ([if flat { 1.0 } else { x[0] }, x[1]], i as f64);
    }
    (x, i as f64 + if i >= 40 { 15.0 } else { 0.0 })
}

#[test]
fn a_state_saved_after_a_draw_that_yields_no_value_goes_on_to_the_bit() {
    for flat in [false, true] {
        let mut m = CorrChange::new(cfg()).unwrap();
        let (mut s, mut last) = (977_u64, 0.0);
        let mut copies: Vec<CorrChange> = Vec::new();
        let (mut valueless, mut valued) = (0, 0);
        for i in 0..90 {
            let (x, at) = row(flat, i, &mut s);
            let d = at - last;
            let go = |m: &mut CorrChange| {
                m.stamp_next(Stamp::from(at));
                let out = m.step(&x, &[], d, 1.0);
                out.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let out = go(&mut m);
            last = at;
            let bytes = saved(&m);
            for (c, copy) in copies.iter_mut().enumerate() {
                assert_eq!(go(copy), out, "flat {flat}: saved after {c}, row {i}");
                assert!(
                    saved(copy) == bytes,
                    "flat {flat}: saved after {c}, row {i}"
                );
            }
            let file = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
            if holds(&file, "perm_counts") {
                let kept = holds(&file, "perm_crit");
                *if kept { &mut valued } else { &mut valueless } += 1;
            }
            let state = rheon_testkit::decode_state(&bytes).unwrap();
            let copy = CorrChange::restore(&state)
                .unwrap_or_else(|e| panic!("flat {flat}: the state after row {i}: {e}"));
            assert!(saved(&copy) == bytes, "flat {flat}: row {i} saves back");
            copies.push(copy);
        }
        assert!(valueless > 0 && valued > 0, "{valueless} and {valued}");
    }
}

/// Counts with no draw behind them are no state a model saves: refused.
#[test]
fn counts_without_a_draw_are_refused() {
    let mut m = CorrChange::new(cfg()).unwrap();
    let (mut s, mut last) = (977_u64, 0.0);
    for i in 0..=40 {
        let (x, at) = row(false, i, &mut s);
        m.stamp_next(Stamp::from(at));
        m.step(&x, &[], at - last, 1.0);
        last = at;
    }
    let bytes = saved(&m);
    let file = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    assert!(holds(&file, "perm_counts") && !holds(&file, "perm_crit"));
    CorrChange::restore(&rheon_testkit::decode_state(&bytes).unwrap()).unwrap();

    fn undrawn(v: &mut rmpv::Value) {
        match v {
            rmpv::Value::Map(m) => {
                m.retain(|(k, _)| k.as_str() != Some("perm_drawn"));
                m.iter_mut().for_each(|(_, v)| undrawn(v));
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(undrawn),
            _ => {}
        }
    }
    let mut file = file;
    undrawn(&mut file);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &file).unwrap();
    assert!(CorrChange::restore(&rheon_testkit::decode_state(&out).unwrap()).is_err());
}
