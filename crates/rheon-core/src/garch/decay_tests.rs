//! A decaying `garch` (PLAN 768): the decayed weights against their closed
//! forms and the explicit weighted sums, the start at forward weights, the
//! running gate against the start's cuts read by another solve, and the
//! return to the start on both sides of its condition; no half-life is the
//! undecayed model to the bit.

use super::decay::{MAX_N, TEST_CEILING, kish, split};
use super::filter::Filter;
use super::fit::{
    FEEDBACK_REL_SE_CUT, MEAN_REV_REL_SE_CUT, OMEGA_FLOOR_FRAC, OMEGA_REL_SE_CUT, PARAM_SE_CUT,
    backcast,
};
use super::linalg::unpack;
use super::*;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A GJR series at `(ω, α, γ, β)` (`γ = 0` a GARCH), innovations normal or
/// a standardized t of 6 degrees of freedom, after 500 discarded rows.
fn series(th: [f64; 4], t: bool, n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let (w, a, g, b) = (th[0], th[1], th[2], th[3]);
    let mut v = w / (1.0 - a - 0.5 * g - b);
    let mut e: f64 = 0.0;
    let mut out = Vec::with_capacity(n);
    for k in 0..n + 500 {
        v = w + (a + if e < 0.0 { g } else { 0.0 }) * e * e + b * v;
        let z = if t {
            let chi: f64 = (0..6).map(|_| normal(&mut s).powi(2)).sum();
            normal(&mut s) / (chi / 6.0).sqrt() * (4.0f64 / 6.0).sqrt()
        } else {
            normal(&mut s)
        };
        e = v.sqrt() * z;
        if k >= 500 {
            out.push(e);
        }
    }
    out
}

const GARCH: [f64; 4] = [0.05, 0.08, 0.0, 0.90];
const GJR: [f64; 4] = [0.03, 0.05, 0.10, 0.87];

fn cfg(vol: GarchVol, dist: GarchDist, half_life: f64) -> GarchCfg {
    GarchCfg {
        n_inputs: 0,
        n_targets: 1,
        vol,
        dist,
        truncation: (vol == GarchVol::Figarch).then_some(100),
        variance_targeting: false,
        warm_rows: if vol == GarchVol::Figarch { 2000 } else { 1000 },
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: if vol == GarchVol::Figarch {
            Some(40_000)
        } else {
            None
        },
        adaptive_start: false,
        decay: Decay::Halflife(half_life),
    }
}

fn targeted(half_life: f64) -> GarchCfg {
    GarchCfg {
        variance_targeting: true,
        ..cfg(GarchVol::Garch, GarchDist::Normal, half_life)
    }
}

fn state_bits(m: &Garch) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

/// Each row's step: unit weights on a row clock.
fn run(m: &mut Garch, ys: &[f64]) -> Vec<Step> {
    ys.iter()
        .map(|y| m.step(&[], &[Some(*y)], 1.0, 1.0))
        .collect()
}

fn bits(v: &[Step]) -> Vec<Vec<u64>> {
    v.iter()
        .map(|r| r.pred.iter().map(|x| x.to_bits()).collect())
        .collect()
}

/// Relative distance, 0 at equality.
fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

/// No half-life (`inf`, or `lam` of 1) is the undecayed model: the same
/// outputs and the same state bytes, on every form, none of the decay's
/// fields written. (The undecayed model against the build before the decay
/// is held by the golden outputs and the frozen state fixtures.)
#[test]
fn no_half_life_is_the_undecayed_model_to_the_bit() {
    let mut forms: Vec<GarchCfg> = [
        (GarchVol::Garch, GarchDist::Normal),
        (GarchVol::Gjr, GarchDist::T),
        (GarchVol::Egarch, GarchDist::Normal),
        (GarchVol::Garch, GarchDist::Skewt),
    ]
    .iter()
    .map(|&(v, d)| cfg(v, d, f64::INFINITY))
    .collect();
    forms.push(targeted(f64::INFINITY));
    for c in forms {
        let ys = series(GARCH, c.dist != GarchDist::Normal, 2500, 5);
        let lam1 = GarchCfg {
            decay: Decay::Lam(1.0),
            ..c.clone()
        };
        let (mut a, mut b) = (Garch::new(c.clone()).unwrap(), Garch::new(lam1).unwrap());
        let (ra, rb) = (run(&mut a, &ys), run(&mut b, &ys));
        assert_eq!(bits(&ra), bits(&rb), "{c:?}");
        assert!(ra.iter().any(|r| r.pred[0].is_finite()), "{c:?} started");
        assert_eq!(state_bits(&a), state_bits(&b));
        let text = String::from_utf8_lossy(&state_bits(&a)).into_owned();
        for key in ["decay", "w2_sum", "mean_z4", "forward"] {
            assert!(!text.contains(key), "{key} written undecayed");
        }
    }
}

/// `W`, `V` and the model's `n_eff` are the decayed sums of the weights,
/// against their explicit sums over irregular weights and clock steps (and
/// at unit weights on a row clock, the geometric series' closed form):
/// `n_eff` before each row and its own decay, the series' `W` and `V`
/// after the start replayed its forward weights and every row since.
#[test]
fn the_decayed_weights_are_their_sums() {
    let h = 1000.0;
    let ys = series(GARCH, false, 3000, 11);
    let mut s = 7u64;
    let ws: Vec<f64> = (0..ys.len()).map(|_| 0.5 + 1.5 * lcg(&mut s)).collect();
    let dts: Vec<f64> = (0..ys.len())
        .map(|_| [0.5, 1.0, 3.0][(3.0 * lcg(&mut s)) as usize])
        .collect();
    let decay = Decay::Halflife(h);
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, h)).unwrap();
    let (mut w, mut v) = (Vec::<f64>::new(), Vec::<f64>::new());
    let mut ages: Vec<f64> = Vec::new();
    for t in 0..ys.len() {
        let out = m.step(&[], &[Some(ys[t])], dts[t], ws[t]);
        // before the row and its own decay: the rows before, each decayed
        // by the steps after it
        let before: f64 = w
            .iter()
            .zip(&ages)
            .map(|(wi, a)| wi * decay.portable_factor(*a))
            .sum();
        assert!(
            rel(out.n_eff, before) < 1e-12,
            "row {t}: {} {before}",
            out.n_eff
        );
        for a in &mut ages {
            *a += dts[t];
        }
        w.push(ws[t]);
        v.push(ws[t] * ws[t]);
        ages.push(0.0);
        if m.series[0].started {
            let f = |x: &[f64], sq: bool| -> f64 {
                x.iter()
                    .zip(&ages)
                    .map(|(xi, a)| {
                        let d = decay.portable_factor(*a);
                        xi * if sq { d * d } else { d }
                    })
                    .sum()
            };
            let s = &m.series[0];
            assert!(rel(s.w_sum, f(&w, false)) < 1e-11, "row {t}");
            assert!(rel(s.w2_sum, f(&v, true)) < 1e-11, "row {t}");
        }
    }
    assert!(m.series[0].started);
    // unit weights on a row clock: the geometric series
    let lam = libm::exp2(-1.0 / h);
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, h)).unwrap();
    run(&mut m, &ys);
    let n = ys.len() as f64;
    let w_closed = (1.0 - lam.powf(n)) / (1.0 - lam);
    let v_closed = (1.0 - lam.powf(2.0 * n)) / (1.0 - lam * lam);
    let s = &m.series[0];
    assert!(rel(s.w_sum, w_closed) < 1e-11 && rel(m.n_eff(), w_closed) < 1e-11);
    assert!(rel(s.w2_sum, v_closed) < 1e-11);
    // Kish's count, `(1 + λ)/(1 − λ)` in the limit
    assert!(rel(kish(s.w_sum, s.w2_sum), w_closed * w_closed / v_closed) < 1e-10);
}

/// The start fits its rows at their decayed weights and replays them at
/// the fit: its `H` and running mean square are the explicit
/// decay-weighted means of each row's information and squared residual at
/// the fitted `θ`, its filter run from the backcast, over irregular
/// weights and clock steps.
#[test]
fn the_start_replays_its_rows_at_their_decayed_weights() {
    let h = 400.0;
    let ys = series(GARCH, false, 1000, 13);
    let mut s = 3u64;
    let ws: Vec<f64> = (0..ys.len()).map(|_| 0.25 + 2.0 * lcg(&mut s)).collect();
    let dts: Vec<f64> = (0..ys.len()).map(|_| 0.5 + 2.0 * lcg(&mut s)).collect();
    let c = cfg(GarchVol::Garch, GarchDist::Normal, h);
    let mut m = Garch::new(c.clone()).unwrap();
    for t in 0..ys.len() {
        m.step(&[], &[Some(ys[t])], dts[t], ws[t]);
    }
    let sr = &m.series[0];
    assert!(sr.started && sr.unit == 0, "a start of 1,000 rows");
    // each row's decayed weight at the start's row
    let decay = Decay::Halflife(h);
    let dw: Vec<f64> = (0..ys.len())
        .map(|t| ws[t] * decay.portable_factor(dts[t + 1..].iter().sum::<f64>()))
        .collect();
    let total: f64 = dw.iter().sum();
    let rows: Vec<[f64; 2]> = ys.iter().map(|y| [*y, 1.0]).collect();
    let mut f = Filter::new(GarchVol::Garch, 3, 0, backcast(&rows));
    let mut dl = [0.0; 3];
    let (mut h_sum, mut e2) = ([0.0; 9], 0.0);
    for (t, y) in ys.iter().enumerate() {
        let v = f.predict(GarchVol::Garch, &sr.theta[..3], &[], &mut dl, 0.0);
        for i in 0..3 {
            for j in 0..3 {
                h_sum[i * 3 + j] += dw[t] * 0.5 * dl[i] * dl[j];
            }
        }
        e2 += dw[t] * y * y;
        f.push(GarchVol::Garch, *y, v, &dl);
    }
    let held = unpack(&sr.h, 3);
    for i in 0..9 {
        assert!(
            rel(held[i], h_sum[i] / total) < 1e-9,
            "H[{i}] {} {}",
            held[i],
            h_sum[i] / total
        );
    }
    assert!(rel(sr.mean_e2, e2 / total) < 1e-12);
    // the start's weight is the decayed weights' sum, and `g` is gone
    assert!(rel(sr.w_sum, total) < 1e-12 && sr.forward == 1.0);
}

/// Scaling every weight by a power of two moves no output but the weight:
/// the gain, Kish's count, the start's fit and its tests read only ratios.
#[test]
fn scaled_weights_move_nothing_but_the_weight() {
    for c in [
        cfg(GarchVol::Garch, GarchDist::Normal, 250.0),
        cfg(GarchVol::Gjr, GarchDist::T, 500.0),
        targeted(400.0),
    ] {
        let ys = series(GJR, c.dist == GarchDist::T, 4000, 21);
        let (mut a, mut b) = (
            Garch::new(c.clone()).unwrap(),
            Garch::new(c.clone()).unwrap(),
        );
        let mut started = false;
        for y in &ys {
            let ra = a.step(&[], &[Some(*y)], 1.0, 1.0);
            let rb = b.step(&[], &[Some(*y)], 1.0, 32.0);
            let (pa, pb): (Vec<u64>, Vec<u64>) = (
                ra.pred.iter().map(|x| x.to_bits()).collect(),
                rb.pred.iter().map(|x| x.to_bits()).collect(),
            );
            assert_eq!(pa, pb, "{c:?}");
            assert_eq!(ra.withheld, rb.withheld);
            assert_eq!((32.0 * ra.n_eff).to_bits(), rb.n_eff.to_bits());
            started |= ra.pred[0].is_finite();
        }
        assert!(started, "{c:?}");
    }
}

/// A row of weight 0, and a row without the target's residual, decays the
/// weight by its step and learns nothing: the parameters, the information,
/// the means and the filter's lags as they were.
#[test]
fn a_row_that_is_not_learned_only_decays() {
    let h = 250.0;
    let ys = series(GARCH, false, 2000, 2);
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, h)).unwrap();
    run(&mut m, &ys);
    for (y, w) in [(Some(3.0), 0.0), (None, 1.0)] {
        let before = m.series[0].clone();
        let n_eff = m.n_eff();
        m.step(&[], &[y], 2.0, w);
        let d = Decay::Halflife(h).portable_factor(2.0);
        let after = &m.series[0];
        assert_eq!(after.theta, before.theta);
        assert_eq!(after.h, before.h);
        assert_eq!(after.filter, before.filter);
        assert_eq!(after.mean_e2.to_bits(), before.mean_e2.to_bits());
        assert_eq!(after.w_sum.to_bits(), (before.w_sum * d).to_bits());
        assert_eq!(after.w2_sum.to_bits(), (before.w2_sum * (d * d)).to_bits());
        assert_eq!(m.n_eff().to_bits(), (n_eff * d + w).to_bits());
    }
}

/// The weight a started series holds after a row, `d W + w`, against
/// `n_free` rows like it: a hair under, the series goes back to its start
/// with the row its first; a hair over, it steps. A factor of 0 leaves no
/// weight, and the series starts again. Never without a decay.
#[test]
fn a_fit_the_weight_no_longer_determines_goes_back_to_its_start() {
    let h = 250.0;
    let c = cfg(GarchVol::Garch, GarchDist::Normal, h);
    let decay = c.decay;
    let ys = series(GARCH, false, 3000, 4);
    let mut base = Garch::new(c.clone()).unwrap();
    run(&mut base, &ys);
    assert!(base.series[0].started);
    let w = base.series[0].w_sum;
    let nf = c.n_free() as f64;
    let mut seen = [false; 2];
    for side in [1.0 - 1e-6, 1.0 + 1e-6] {
        // `d W + 1 = n_free` at the cut
        let d_cut = (nf - 1.0) / w * side;
        let d_clock = -h * d_cut.log2();
        let d = decay.portable_factor(d_clock);
        let restarts = w * d + 1.0 < nf;
        seen[usize::from(restarts)] = true;
        let mut m = base.clone();
        let out = m.step(&[], &[Some(0.3)], d_clock, 1.0);
        // the row reports from the fit before it either way
        assert!(out.pred[0].is_finite() || out.withheld == crate::Reason::NotIdentified);
        let s = &m.series[0];
        if restarts {
            assert!(!s.started && s.buffer == vec![[0.3, 1.0]] && s.refits == 0);
            assert_eq!(s.w_sum, 1.0);
            assert_eq!(m.own_reason(), crate::Reason::WarmRows);
        } else {
            assert!(s.started && s.buffer.is_empty());
            assert_eq!(s.w_sum.to_bits(), (w * d + 1.0).to_bits());
        }
    }
    assert_eq!(seen, [true, true], "both sides of the cut");
    // a factor of 0: the evidence is gone
    let mut m = base.clone();
    m.step(&[], &[Some(0.3)], 1e6, 1.0);
    assert!(!m.series[0].started && m.series[0].buffer.len() == 1);
    // undecayed, a row a thousand times the weight held steps
    let mut u = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, f64::INFINITY)).unwrap();
    run(&mut u, &ys);
    u.step(&[], &[Some(0.3)], 1.0, 1e3 * u.series[0].w_sum);
    assert!(u.series[0].started);
}

/// The running gate, by another route: the start's explicit cuts read at
/// `c_z H⁻¹ / n` with `H⁻¹` faer's LU inverse and each linear combination's
/// variance its quadratic form, over every row of streams at a half-life
/// whose gate flickers, both outcomes met.
fn gate_by_the_oracle(c: &GarchCfg, s: &series::Series) -> bool {
    let n = kish(s.w_sum, s.w2_sum);
    let nf = c.n_free();
    let hm = unpack(&s.h, nf);
    let c_z = if c.dist == GarchDist::Normal {
        (0.5 * (s.mean_z4 - 1.0)).max(1.0)
    } else {
        1.0
    };
    if oracle::sym_eigen(&hm).0.iter().any(|l| *l <= 0.0) {
        return false;
    }
    let se = |u: &[f64]| (c_z * oracle::quad_form(&hm, u) / n).sqrt();
    let e = |i: usize| {
        let mut u = vec![0.0; nf];
        u[i] = 1.0;
        u
    };
    let th = &s.theta;
    if c.variance_targeting {
        let (a, b) = (th[1], th[2]);
        let mr = 1.0 - a - b;
        return a > 0.0
            && mr > 0.0
            && se(&e(0)) <= PARAM_SE_CUT
            && se(&e(1)) <= PARAM_SE_CUT
            && se(&e(0)) <= FEEDBACK_REL_SE_CUT * a
            && (mr <= 1e-4 * (1.0 + 1e-9) || se(&[1.0, 1.0]) <= OMEGA_REL_SE_CUT * mr);
    }
    let gjr = c.vol == GarchVol::Gjr;
    let (fb, pers) = if gjr {
        (th[1] + 0.5 * th[2], th[1] + 0.5 * th[2] + th[3])
    } else {
        (th[1], th[1] + th[2])
    };
    let mut cf = vec![0.0; nf];
    let mut cp = vec![0.0; nf];
    cf[1] = 1.0;
    cp[1] = 1.0;
    if gjr {
        cf[2] = 0.5;
        cp[2] = 0.5;
        cp[3] = 1.0;
    } else {
        cp[2] = 1.0;
    }
    let dynamics = (1..c.vol.k()).all(|i| se(&e(i)) <= PARAM_SE_CUT);
    let floor = OMEGA_FLOOR_FRAC * s.mean_e2;
    let omega = th[0] <= floor * (1.0 + 1e-9) || se(&e(0)) <= OMEGA_REL_SE_CUT * th[0];
    let mr = 1.0 - pers;
    let shape = match c.dist {
        GarchDist::Normal => true,
        _ => {
            let k = c.k();
            let nu = th[k];
            2.0 / (nu * nu) * (nu - 2.0) * se(&e(k)) <= PARAM_SE_CUT
        }
    };
    fb > 0.0
        && dynamics
        && omega
        && se(&cf) <= FEEDBACK_REL_SE_CUT * fb
        && mr > 0.0
        && (mr <= 1e-4 * (1.0 + 1e-9) || se(&cp) <= MEAN_REV_REL_SE_CUT * mr)
        && shape
}

#[test]
fn the_running_gate_is_the_starts_cuts_at_the_held_information() {
    for (c, th) in [
        (cfg(GarchVol::Garch, GarchDist::Normal, 250.0), GARCH),
        (cfg(GarchVol::Gjr, GarchDist::T, 400.0), GJR),
        (targeted(300.0), GARCH),
    ] {
        let ys = series(th, c.dist == GarchDist::T, 8000, 9);
        let mut m = Garch::new(c.clone()).unwrap();
        let mut met = [0usize; 2];
        for y in &ys {
            let started = m.series[0].started;
            let want = started && gate_by_the_oracle(&c, &m.series[0]);
            let out = m.step(&[], &[Some(*y)], 1.0, 1.0);
            if !started {
                continue;
            }
            met[usize::from(want)] += 1;
            assert_eq!(out.pred[0].is_finite(), want, "{c:?}");
            if !want {
                assert_eq!(out.withheld, crate::Reason::NotIdentified);
            }
        }
        eprintln!(
            "{:?} {:?}: withheld {} reported {}",
            c.vol, c.dist, met[0], met[1]
        );
        assert!(met[0] > 0 && met[1] > 0, "{c:?}: {met:?}");
    }
}

/// After a gap of six half-lives the fit keeps its steps, but the weight it
/// holds is that of a few rows: the gate withholds the rows after it, the
/// parameters moving on, until the evidence builds again.
#[test]
fn the_gate_withholds_after_a_gap_while_the_steps_go_on() {
    let h = 500.0;
    let ys = series(GARCH, false, 8000, 6);
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, h)).unwrap();
    let out = run(&mut m, &ys[..5000]);
    assert!(out[4000..].iter().all(|r| r.pred[0].is_finite()));
    let theta = m.series[0].theta.clone();
    // the gap: one row six half-lives on
    let r = m.step(&[], &[Some(ys[5000])], 6.0 * h, 1.0);
    assert!(
        r.pred[0].is_finite(),
        "read before the row: Kish's count is the gap's own"
    );
    assert!(
        m.series[0].started,
        "d W + w is past n_free w: the steps go on"
    );
    let after = run(&mut m, &ys[5001..5050]);
    assert!(
        after
            .iter()
            .all(|r| r.pred[0].is_nan() && r.withheld == crate::Reason::NotIdentified)
    );
    assert_ne!(m.series[0].theta, theta);
    // back to the steady share at this half-life (about 2% withheld)
    let late = run(&mut m, &ys[5050..]);
    let tail = &late[late.len() - 1000..];
    assert!(tail.iter().filter(|r| r.pred[0].is_finite()).count() > 900);
}

/// A half-life of 25 rows never identifies the process: every try's fit,
/// at Kish's count near 72, is withheld, and so is every row.
#[test]
fn a_short_half_life_withholds_for_good() {
    let c = GarchCfg {
        warm_rows: 256,
        ..cfg(GarchVol::Garch, GarchDist::Normal, 25.0)
    };
    let ys = series(GARCH, false, 4096, 8);
    let mut m = Garch::new(c).unwrap();
    let out = run(&mut m, &ys);
    assert!(out.iter().all(|r| r.pred[0].is_nan()));
    assert_eq!(m.own_reason(), crate::Reason::NotIdentified);
}

/// Under a decay the default start is held to the one-level cuts: it
/// starts where the explicit start of the same rows does.
#[test]
fn a_decayed_default_start_takes_the_one_level_cuts() {
    let ys = series(GARCH, false, 6000, 12);
    let explicit = GarchCfg {
        warm_rows: 64,
        ..cfg(GarchVol::Garch, GarchDist::Normal, 500.0)
    };
    let default = GarchCfg {
        adaptive_start: true,
        ..explicit.clone()
    };
    let (mut a, mut b) = (Garch::new(explicit).unwrap(), Garch::new(default).unwrap());
    assert_eq!(bits(&run(&mut a, &ys)), bits(&run(&mut b, &ys)));
}

/// The forward scale's power-of-two rescaling is exact: a start buffered
/// across 70 half-lives, its weights scaled down six times on the way,
/// waits and fits as the same start with no ceiling does, to the bit.
#[test]
fn the_forward_scale_rescales_exactly() {
    let c = GarchCfg {
        warm_rows: 7000,
        max_state_bytes: Some(1 << 20),
        ..cfg(GarchVol::Garch, GarchDist::Normal, 100.0)
    };
    let ys = series(GARCH, false, 7000, 14);
    let mut scaled = Garch::new(c.clone()).unwrap();
    let a = run(&mut scaled, &ys[..6999]);
    let held = scaled.series[0].clone();
    let rest = run(&mut scaled, &ys[6999..]);
    TEST_CEILING.with(|t| t.set(f64::MAX));
    let mut plain = Garch::new(c).unwrap();
    let b = run(&mut plain, &ys[..6999]);
    let unscaled = plain.series[0].clone();
    let rest_b = run(&mut plain, &ys[6999..]);
    TEST_CEILING.with(|t| t.set(super::decay::FORWARD_CEILING));
    assert!(
        unscaled.forward > 1e20 && held.forward < 1e5,
        "{} {}",
        unscaled.forward,
        held.forward
    );
    // every buffered weight the unscaled one's times one power of two
    let k = (unscaled.forward / held.forward).log2();
    assert_eq!(k.fract(), 0.0);
    for (x, y) in held.buffer.iter().zip(&unscaled.buffer) {
        assert_eq!(x[1], y[1] * libm::exp2(-k));
    }
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&rest), bits(&rest_b));
    assert_eq!(scaled.series[0].theta, plain.series[0].theta);
}

/// A decayed state saved while starting and once started loads and goes
/// on to the bit, and its fields are checked at the load.
#[test]
fn a_decayed_state_goes_on_to_the_bit() {
    let ys = series(GJR, false, 3000, 15);
    for c in [
        cfg(GarchVol::Gjr, GarchDist::Normal, 300.0),
        cfg(GarchVol::Egarch, GarchDist::Normal, 600.0),
    ] {
        for at in [500, 2000] {
            let mut m = Garch::new(c.clone()).unwrap();
            run(&mut m, &ys[..at]);
            let mut back = Garch::restore(&m.state()).unwrap();
            assert_eq!(state_bits(&back), state_bits(&m));
            assert_eq!(
                bits(&run(&mut m, &ys[at..])),
                bits(&run(&mut back, &ys[at..]))
            );
        }
    }
    // a forward scale on a started series, or `V` on an undecayed one, is
    // no state this build writes
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 300.0)).unwrap();
    run(&mut m, &ys[..2000]);
    let mut bad = m.clone();
    bad.series[0].forward = 2.0;
    assert!(Garch::restore(&bad.state()).is_err());
    let mut u = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, f64::INFINITY)).unwrap();
    run(&mut u, &ys[..2000]);
    u.series[0].w2_sum = 1.0;
    assert!(Garch::restore(&u.state()).is_err());
}

/// Sixteen bytes a target more under a decay: 184 for `garch`.
#[test]
fn a_decay_adds_two_numbers_a_target() {
    let c = cfg(GarchVol::Garch, GarchDist::Normal, 100.0);
    let u = cfg(GarchVol::Garch, GarchDist::Normal, f64::INFINITY);
    assert_eq!(Garch::series_bytes(&u, 0), 168);
    assert_eq!(Garch::series_bytes(&c, 0), 184);
}

/// The decayed fit finds the process at a half-life of 1,000 rows: each
/// parameter within a few of its standard errors at Kish's count of the
/// truth.
#[test]
fn the_decayed_fit_finds_the_process() {
    let ys = series(GARCH, false, 20_000, 17);
    let mut m = Garch::new(cfg(GarchVol::Garch, GarchDist::Normal, 1000.0)).unwrap();
    let out = run(&mut m, &ys);
    assert!(out[5000..].iter().all(|r| r.pred[0].is_finite()));
    let th = &m.coefficients()[0];
    assert!(
        (th[1] - 0.08).abs() < 0.03 && (th[2] - 0.90).abs() < 0.05,
        "{th:?}"
    );
}

/// `split` reads `x = m 2^e` with `m` in [1, 2) from the bits, a subnormal
/// one scaled up by `2^64` first and its exponent taken back: the smallest
/// normal number, the subnormals about it and the largest normal number
/// each read exactly (PLAN 799).
#[test]
fn split_reads_every_range_of_a_double_exactly() {
    let p = |e: i32| libm::exp2(f64::from(e));
    assert_eq!(split(1.0), (1.0, 0));
    assert_eq!(split(0.75), (1.5, -1));
    // the smallest normal number, and each side of it
    assert_eq!(split(f64::MIN_POSITIVE), (1.0, -1022));
    assert_eq!(
        split(f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1)).1,
        -1022
    );
    assert_eq!(
        split(f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1)).1,
        -1023
    );
    // subnormals: a power of two, a mantissa of 1.5, the smallest
    assert_eq!(split(f64::MIN_POSITIVE / 2.0), (1.0, -1023));
    assert_eq!(split(p(-1030)), (1.0, -1030));
    assert_eq!(split(f64::from_bits(3)), (1.5, -1073));
    assert_eq!(split(f64::from_bits(1)), (1.0, -1074));
    // the largest normal number, which no scaling by `2^64` may touch
    let (m, e) = split(f64::MAX);
    assert_eq!(e, 1023);
    assert_eq!(m, f64::MAX / p(1023));
    assert_eq!(split(p(1000)), (1.0, 1000));
}

/// A factor that is itself subnormal sends the forward scale past its
/// ceiling at once, and the buffered weights are scaled by the exact power
/// of two that keeps `weight / g` at the decayed weight's ratio, `2^-1030`
/// for a factor of `2^-1030`.
#[test]
fn a_subnormal_factor_scales_the_buffer_by_its_exact_exponent() {
    let c = cfg(GarchVol::Garch, GarchDist::Normal, 100.0);
    for forward in [1.0, 1.5] {
        let mut s = series::Series::new(&c);
        s.buffer = vec![[0.3, 1.0], [-0.2, 2.0]];
        s.w_sum = 3.0;
        s.forward = forward;
        let d = libm::exp2(-1030.0);
        assert!(d > 0.0 && d < f64::MIN_POSITIVE);
        s.decay_by(&c, d);
        // `forward / 2^-1030` taken to its mantissa: the weights lose
        // `2^-(e_g + 1030)`, `e_g` the exponent of `forward`
        assert_eq!(s.forward, forward);
        let (_, e_g) = split(forward);
        let f = libm::exp2(f64::from(-(e_g + 1030)));
        assert_eq!(s.buffer[0][1], f);
        assert_eq!(s.buffer[1][1], 2.0 * f);
        assert_eq!(s.w_sum, 3.0 * d);
    }
}

/// A started EGARCH bin that falls below the smallest normal number is
/// emptied, one that lands on it is not: the cut is the subnormal range.
#[test]
fn a_bin_is_emptied_only_below_the_smallest_normal_number() {
    let c = cfg(GarchVol::Egarch, GarchDist::Normal, 100.0);
    let mp = f64::MIN_POSITIVE;
    let mut s = series::Series::new(&c);
    s.started = true;
    s.w_sum = 1.0;
    s.w2_sum = 1.0;
    // after `d = 1/2`: exactly the smallest normal number, the largest
    // subnormal one (two ulps below `2 mp` halve to it exactly), one ulp
    // above it, and a count of ordinary size
    let just_below = f64::from_bits((2.0 * mp).to_bits() - 2);
    let just_above = f64::from_bits((2.0 * mp).to_bits() + 1);
    s.zbins[..4].copy_from_slice(&[2.0 * mp, just_below, just_above, 0.5]);
    s.decay_by(&c, 0.5);
    assert_eq!(s.zbins[0], mp, "on the smallest normal number it stays");
    assert_eq!(s.zbins[1], 0.0, "below it, emptied");
    assert!(just_below * 0.5 < mp && just_below * 0.5 > 0.0);
    assert_eq!(s.zbins[2], just_above * 0.5);
    assert_eq!(s.zbins[3], 0.25);
    assert!(s.zbins[4..].iter().all(|b| *b == 0.0));
}

/// The return to the start is for a weight worth strictly fewer rows like
/// the one coming than the fit has free parameters: `d W + w < n_free w`,
/// at the tie it steps. (`n_free` is 3 for a plain GARCH.)
#[test]
fn restarts_is_strict_at_n_free_rows_of_weight() {
    let c = cfg(GarchVol::Garch, GarchDist::Normal, 100.0);
    assert_eq!(c.n_free(), 3);
    let mut s = series::Series::new(&c);
    s.started = true;
    // `d W + w = 3 = n_free w`: exactly n_free rows of weight, no fewer
    s.w_sum = 4.0;
    assert!(!s.restarts(&c, 0.5, 1.0));
    s.w_sum = 4.0 - 1e-9;
    assert!(s.restarts(&c, 0.5, 1.0));
    s.w_sum = 4.0 + 1e-9;
    assert!(!s.restarts(&c, 0.5, 1.0));
    // the same tie at a weight other than 1
    s.w_sum = 8.0;
    assert!(!s.restarts(&c, 0.5, 2.0));
    // not started, or undecayed: never
    s.w_sum = 1.0;
    assert!(s.restarts(&c, 0.5, 1.0));
    s.started = false;
    assert!(!s.restarts(&c, 0.5, 1.0));
    s.started = true;
    let u = cfg(GarchVol::Garch, GarchDist::Normal, f64::INFINITY);
    assert!(!s.restarts(&u, 0.5, 1.0));
}

/// A start of a clock span's cap check reads the row as the first of a
/// series the decay takes back to its start: a factor of 0 on a series
/// still buffering (which `restarts` does not see), and a started series
/// whose weight no longer determines the fit.
#[test]
fn the_span_cap_check_counts_a_restarted_series_as_a_one_row_start() {
    let c = GarchCfg {
        warm_span: Some(100.0),
        ..cfg(GarchVol::Garch, GarchDist::Normal, 100.0)
    };
    let one = Garch::series_bytes(&c, 1);
    // buffering three rows: a factor of 0 leaves it one
    let mut g = Garch::new(c.clone()).unwrap();
    g.series[0].buffer = vec![[0.1, 1.0]; 3];
    g.series[0].w_sum = 3.0;
    let base = g.bytes();
    let three = Garch::series_bytes(&c, 3);
    assert_eq!(
        g.span_cap_check(&[], &[Some(0.2)], 1.0, 0.0),
        Some(base - (three - one))
    );
    // a factor that is not 0 reads the fourth row, as the first try's
    assert_eq!(
        g.span_cap_check(&[], &[Some(0.2)], 1.0, 0.5),
        Some(base + (Garch::series_bytes(&c, 4) - three))
    );
    // started, its weight fewer than `n_free` rows after the row: one row;
    // at weight enough, no start at all
    let mut g = Garch::new(c.clone()).unwrap();
    g.series[0].started = true;
    g.series[0].w_sum = 1.0;
    let base = g.bytes();
    let none = Garch::series_bytes(&c, 0);
    assert_eq!(
        g.span_cap_check(&[], &[Some(0.2)], 1.0, 0.5),
        Some(base + (one - none))
    );
    g.series[0].w_sum = 100.0;
    assert_eq!(g.span_cap_check(&[], &[Some(0.2)], 1.0, 0.5), None);
}

/// The running gate's stack arrays are `MAX_N` coordinates wide, the most a
/// step moves: the widest model, every input and a skewed t's two shape
/// numbers, has exactly that many, and none has more.
#[test]
fn the_gates_stack_width_is_the_widest_models_coordinates() {
    let mut widest = 0;
    for vol in [
        GarchVol::Garch,
        GarchVol::Gjr,
        GarchVol::Egarch,
        GarchVol::Figarch,
    ] {
        for dist in [GarchDist::Normal, GarchDist::T, GarchDist::Skewt] {
            for n_inputs in 0..=MAX_INPUTS {
                let c = GarchCfg {
                    n_inputs,
                    ..cfg(vol, dist, 100.0)
                };
                widest = widest.max(c.n_free());
            }
        }
    }
    assert_eq!(widest, MAX_N);
}
