//! Tests for review 2026-12-11 `VOL-03` (FABLE-B F6): bipower variation
//! scaled by `NW / PW` in both the BNS jump statistic and the emitted `bv`,
//! leaving tri-power variation and quarticity unchanged.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(state: &mut u64) -> f64 {
    let (u, v) = (lcg(state), lcg(state));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn base_cfg() -> RealizedCfg {
    RealizedCfg {
        n_targets: 1,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        lm_window_rows: None,
        lm_alpha: DEFAULT_LM_ALPHA,
        max_state_bytes: None,
    }
}

/// Under iid normal returns with no jumps, the BNS jump statistic mean must
/// sit within `±0.02` of `0` at `W = 20, 78, 390` (FABLE-B F6), and the
/// emitted `bv` must be unbiased for `rv`.
#[test]
fn vol03_bns_null_mean_is_unbiased_across_windows() {
    for &(w, n_windows, seed) in &[
        (20usize, 15_000usize, 11u64),
        (78, 8_000, 22),
        (390, 4_000, 33),
    ] {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut cfg = base_cfg();
        cfg.window_rows = Some(w);
        let mut m = Realized::new(cfg).unwrap();
        let mut sum_z = 0.0;
        let mut sum_rv = 0.0;
        let mut sum_bv = 0.0;
        let mut count = 0usize;
        // Independent non-overlapping windows: feed `w` returns, then read on the
        // first row of the next block (out-of-sample pred is the exact `w` returns).
        for win in 0..=n_windows {
            for j in 0..w {
                let r = normal(&mut rng);
                let step = m.step(&[], &[Some(r)], 1.0, 1.0);
                if win > 0 && j == 0 {
                    sum_rv += step.pred[0];
                    sum_bv += step.pred[1];
                    sum_z += step.pred[4];
                    count += 1;
                }
            }
        }
        let mean_z = sum_z / count as f64;
        let bv_over_rv = sum_bv / sum_rv;
        assert!(
            mean_z.abs() <= 0.02,
            "W={w}: mean BNS Z = {mean_z:+.4}, outside ±0.02 (bv/rv = {bv_over_rv:.4})"
        );
        assert!(
            (bv_over_rv - 1.0).abs() <= 0.015,
            "W={w}: mean(bv)/mean(rv) = {bv_over_rv:.4}, expected ~1.0"
        );
    }
}

/// Emitted `bv` and `bns` match Huang & Tauchen's `BV * W/(W-1)` formula
/// directly by hand, while `tv` and `tq` remain unchanged (no `W/(W-2)`).
#[test]
fn vol03_emitted_bv_and_bns_match_weight_ratio_formula() {
    let r = [0.012, -0.008, 0.019, -0.015, 0.007, -0.021, 0.011, 0.009];
    let mut cfg = base_cfg();
    cfg.window_rows = Some(5);
    let mut m = Realized::new(cfg).unwrap();
    let mut last = Step::default();
    for &x in &r {
        last = m.step(&[], &[Some(x)], 1.0, 1.0);
    }
    // `last` reads the 5 returns before the final row: `r[2..7]`.
    let win = &r[2..7];
    let w = win.len() as f64;
    let rv: f64 = win.iter().map(|x| x * x).sum();
    let s_bv: f64 = win.windows(2).map(|p| p[0].abs() * p[1].abs()).sum();
    let bv_want = BV_SCALE * s_bv * (w / (w - 1.0));
    let tv_want = TV_SCALE
        * win
            .windows(3)
            .map(|t| (t[0].abs() * t[1].abs() * t[2].abs()).powf(2.0 / 3.0))
            .sum::<f64>();
    let tq_want = w
        * TQ_SCALE
        * win
            .windows(3)
            .map(|t| (t[0].abs() * t[1].abs() * t[2].abs()).powf(4.0 / 3.0))
            .sum::<f64>();
    let z_want = w.sqrt() * (1.0 - bv_want / rv)
        / (BNS_THETA * (tq_want / (bv_want * bv_want)).max(1.0)).sqrt();

    assert!(
        (last.pred[0] - rv).abs() <= 1e-15 * rv,
        "rv: {} vs {rv}",
        last.pred[0]
    );
    assert!(
        (last.pred[1] - bv_want).abs() <= 1e-14 * bv_want,
        "bv: {} vs {bv_want}",
        last.pred[1]
    );
    assert!(
        (last.pred[2] - tv_want).abs() <= 1e-14 * tv_want,
        "tv: {} vs {tv_want}",
        last.pred[2]
    );
    assert!(
        (last.pred[3] - tq_want).abs() <= 1e-14 * tq_want,
        "tq: {} vs {tq_want}",
        last.pred[3]
    );
    assert!(
        (last.pred[4] - z_want).abs() <= 1e-12 * z_want.abs().max(1.0),
        "bns: {} vs {z_want}",
        last.pred[4]
    );
}

/// FABLE-B F6 settled-decay bound: after 60 half-lives, `bv` and `bns` match
/// the unscaled-BV (`NW/PW = 1`) definition to `<= 1e-12` relative (not to
/// the bit, since `NW/PW` approaches 1 asymptotically).
#[test]
fn vol03_settled_decay_matches_unscaled_within_1e12_after_60_half_lives() {
    for &(hl, seed) in &[(10.0f64, 71u64), (20.0, 72)] {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let rows = (62.0 * hl) as usize;
        let mut cfg = base_cfg();
        cfg.decay = Decay::Halflife(hl);
        let mut m = Realized::new(cfg).unwrap();

        let f = (-std::f64::consts::LN_2 / hl).exp();
        let (mut nw, mut w2, mut s_rv, mut s_bv, mut s_tq) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut a1, mut c1, mut c2, mut seen) = (0.0, 0.0, 0.0, 0u8);

        let check_from = (60.0 * hl) as usize;
        let mut max_bv_rel = 0.0f64;
        let mut max_z_rel = 0.0f64;
        for i in 0..rows {
            let r = 0.01 * normal(&mut rng);
            let step = m.step(&[], &[Some(r)], 1.0, 1.0);
            if i >= check_from {
                let n = nw * nw / w2;
                let bv_unscaled = BV_SCALE * s_bv;
                let tq_raw = nw * (TQ_SCALE * s_tq);
                let z_unscaled = n.sqrt() * (1.0 - bv_unscaled / s_rv)
                    / (BNS_THETA * (tq_raw / (bv_unscaled * bv_unscaled)).max(1.0)).sqrt();
                let bv_rel = (step.pred[1] - bv_unscaled).abs() / bv_unscaled.abs().max(1e-30);
                let z_rel = (step.pred[4] - z_unscaled).abs() / z_unscaled.abs().max(1.0);
                max_bv_rel = max_bv_rel.max(bv_rel);
                max_z_rel = max_z_rel.max(z_rel);
            }
            let a = r.abs();
            let c = libm::cbrt(a);
            nw = f * nw + 1.0;
            w2 = f * f * w2 + 1.0;
            s_rv = f * s_rv + r * r;
            s_bv = f * s_bv + if seen >= 1 { a * a1 } else { 0.0 };
            let t = c * c1 * c2;
            s_tq = f * s_tq + if seen >= 2 { (t * t) * (t * t) } else { 0.0 };
            c2 = c1;
            c1 = c;
            a1 = a;
            seen = (seen + 1).min(2);
        }
        assert!(
            max_bv_rel <= 1e-12,
            "hl={hl}: settled bv relative diff {max_bv_rel:.3e} > 1e-12"
        );
        assert!(
            max_z_rel <= 1e-12,
            "hl={hl}: settled bns relative diff {max_z_rel:.3e} > 1e-12"
        );
    }
}

/// Edge cases: 0 or 1 returns (`pw == 0`) emit `bv = 0.0` (not `NaN`), zero
/// returns emit `bv = 0.0` and `bns = NaN`, return/weight scaling holds, and
/// a schema-73 saved state pins `unscaled_bv = true` and continues to the bit.
#[test]
fn vol03_edge_cases_scaling_and_v73_continuation_pin() {
    // 0 returns and 1 return: pw == 0 -> bv == 0.0, bns == NaN
    let mut m = Realized::new(base_cfg()).unwrap();
    let s0 = m.step(&[], &[Some(0.02)], 1.0, 1.0);
    assert_eq!(s0.pred[1], 0.0);
    assert!(s0.pred[4].is_nan());
    let s1 = m.step(&[], &[Some(-0.03)], 1.0, 1.0);
    assert_eq!(s1.pred[1], 0.0);
    assert!(s1.pred[4].is_nan());
    // 2 returns: nw = 2, pw = 1 -> bv = (pi/2) * 2 * |0.02 * -0.03|
    let s2 = m.step(&[], &[Some(0.01)], 1.0, 1.0);
    let want_bv2 = (BV_SCALE * (0.02 * 0.03)) * 2.0;
    assert!((s2.pred[1] - want_bv2).abs() <= 1e-15 * want_bv2);

    // Zero returns (pw > 0, s_bv == 0): bv == 0.0, bns == NaN
    let mut mz = Realized::new(base_cfg()).unwrap();
    for _ in 0..5 {
        let st = mz.step(&[], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(st.pred[1], 0.0);
        assert!(st.pred[4].is_nan());
    }

    // Scaling: weights * c scales bv by c, leaves bns invariant;
    // returns * c scales bv by c^2, leaves bns invariant.
    let rets = [0.01, -0.02, 0.015, -0.008, 0.025, -0.012];
    let mut cfg = base_cfg();
    cfg.window_rows = Some(5);
    let mut m_unit = Realized::new(cfg.clone()).unwrap();
    let mut m_w = Realized::new(cfg.clone()).unwrap();
    let mut m_r = Realized::new(cfg).unwrap();
    for &r in &rets {
        let a = m_unit.step(&[], &[Some(r)], 1.0, 1.0);
        let b = m_w.step(&[], &[Some(r)], 1.0, 3.5);
        let c = m_r.step(&[], &[Some(4.0 * r)], 1.0, 1.0);
        if a.pred[4].is_finite() {
            assert!((b.pred[1] / a.pred[1] - 3.5).abs() <= 1e-14);
            assert!((b.pred[4] - a.pred[4]).abs() <= 1e-13 * a.pred[4].abs().max(1.0));
            assert!((c.pred[1] / a.pred[1] - 16.0).abs() <= 1e-14);
            assert!((c.pred[4] - a.pred[4]).abs() <= 1e-13 * a.pred[4].abs().max(1.0));
        }
    }

    // Schema <= 73 pin: a restored state of 72 (2.1.0's, the last released
    // before 74) emits unscaled BV = (pi/2) * s_bv.
    let mut st = m_unit.state();
    st.schema_version = 72;
    let mut v73 = Realized::restore(&st).unwrap();
    let out_new = m_unit.predict(&[], 1.0);
    let out_v73 = v73.predict(&[], 1.0);
    // Window of 5 returns: new BV is (5/4) * v73 BV.
    assert!((out_new.pred[1] / out_v73.pred[1] - 1.25).abs() <= 1e-14);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // Round-trip of restored v73 state keeps the pin!
    let mut v73_again = Realized::restore(&v73.state()).unwrap();
    assert_eq!(bits(&v73_again.predict(&[], 1.0).pred), bits(&out_v73.pred));
    // Stepping continues under the pin.
    let step_v73 = v73.step(&[], &[Some(0.01)], 1.0, 1.0);
    let step_again = v73_again.step(&[], &[Some(0.01)], 1.0, 1.0);
    assert_eq!(bits(&step_v73.pred), bits(&step_again.pred));
}
