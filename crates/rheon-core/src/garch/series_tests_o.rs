//! A series' shape check, its metric projection and its online step, each
//! against its definition (the survivors of a mutation sweep, 2026-12-24).

use super::super::fit::{garch_set, set_of};
use super::*;

fn cfg(vol: GarchVol, dist: GarchDist) -> GarchCfg {
    GarchCfg {
        n_targets: 1,
        vol,
        dist,
        truncation: (vol == GarchVol::Figarch).then_some(100),
        variance_targeting: false,
        warm_rows: 8,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    }
}

/// A series before its start: no lags, its counts in step, a buffer under
/// the start's rows before a try and under four times them after a refit.
#[test]
fn a_waiting_series_of_another_shape_is_refused() {
    let c = cfg(GarchVol::Garch, GarchDist::Normal);
    let base = Series::new(&c);
    assert!(base.has_shape(&c));
    let refused = |what: &str, edit: &dyn Fn(&mut Series)| {
        let mut s = base.clone();
        edit(&mut s);
        assert!(!s.has_shape(&c), "{what}");
    };
    refused("lags before a start", &|s| s.filter.sens = vec![0.0; 3]);
    refused("a buffer at the start's rows", &|s| {
        s.buffer = vec![[0.1, 1.0]; 8];
    });
    refused("rows since a try it never made", &|s| s.since = 1);
    refused("as many rows since a try as at it", &|s| {
        (s.tried, s.since) = (4, 4);
    });
    let c2 = c.clone();
    refused("a buffer past its bound", &|s| {
        (s.tried, s.since) = (4, 0);
        s.buffer = vec![[0.1, 1.0]; bound(&c2) as usize + 1];
    });
    // A refit holds up to four times the start's rows.
    let mut s = base.clone();
    s.refits = 1;
    s.buffer = vec![[0.1, 1.0]; 31];
    assert!(s.has_shape(&c));
    s.buffer.push([0.1, 1.0]);
    assert!(!s.has_shape(&c));
}

/// A started FIGARCH series holds one squared residual a lag, its ring's
/// head inside it.
#[test]
fn a_started_figarchs_ring_is_its_truncation() {
    let c = cfg(GarchVol::Figarch, GarchDist::Normal);
    let mut base = Series::new(&c);
    base.started = true;
    base.filter.ring = vec![0.0; 100];
    base.filter.head = 99;
    assert!(base.has_shape(&c));
    let mut s = base.clone();
    s.filter.head = 100;
    assert!(!s.has_shape(&c), "a head past the ring");
    let mut s = base.clone();
    s.filter.ring.pop();
    s.filter.head = 0;
    assert!(!s.has_shape(&c), "a ring short of its truncation");
}

/// A symmetric positive definite `n × n` metric, the shape's block tied to
/// the constrained one.
fn metric(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let a: Vec<f64> = (0..n * n).map(|_| next()).collect();
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = (0..n).map(|k| a[i * n + k] * a[j * n + k]).sum::<f64>()
                + if i == j { 0.3 } else { 0.0 };
        }
    }
    m
}

/// The metric projection by its definition: `y` the point of the set nearest
/// the first `kc` of `prop` under the Schur complement `S = H11 − H12 H22⁻¹
/// H21`, and the rest moved by `−H22⁻¹ H21 (y − prop)` (both by faer's LU and
/// the KKT solve, `crate::oracle`).
fn by_definition(set: &HalfSpaces, prop: &[f64], h: &[f64], kc: usize) -> (Vec<f64>, Vec<f64>) {
    let n = (h.len() as f64).sqrt().round() as usize;
    let m = n - kc;
    let h22: Vec<f64> = (0..m * m)
        .map(|q| h[(kc + q / m.max(1)) * n + kc + q % m.max(1)])
        .collect();
    // `W = H22⁻¹ H21`, `m × kc`.
    let mut w = vec![0.0; m * kc];
    for c in 0..kc {
        if m > 0 {
            let col: Vec<f64> = (0..m).map(|i| h[(kc + i) * n + c]).collect();
            for (i, v) in crate::oracle::solve(&h22, &col).into_iter().enumerate() {
                w[i * kc + c] = v;
            }
        }
    }
    let s: Vec<f64> = (0..kc * kc)
        .map(|q| {
            let (i, j) = (q / kc, q % kc);
            h[i * n + j]
                - (0..m)
                    .map(|r| h[i * n + kc + r] * w[r * kc + j])
                    .sum::<f64>()
        })
        .collect();
    let y = crate::oracle::project_qp(&s, &prop[..kc], &set.a, &set.b, 1e-12).expect("a point");
    let shift = (0..m)
        .map(|i| {
            -(0..kc)
                .map(|c| w[i * kc + c] * (y[c] - prop[c]))
                .sum::<f64>()
        })
        .collect();
    (y, shift)
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() < 1e-8 * w.abs().max(1.0),
            "{what}: {got:?} {want:?}"
        );
    }
}

/// The projection onto the process's set in the step's metric, with a t's
/// shape (one and two numbers) or none, is its definition's.
#[test]
fn a_projection_in_the_steps_metric_is_its_definitions() {
    let set = garch_set(0.01);
    for (m, seed) in [(0, 1), (1, 2), (2, 3), (2, 4), (1, 5), (0, 6)] {
        let n = 3 + m;
        let h = metric(n, seed);
        let mut prop = vec![-0.2, 0.7, 0.6];
        prop.extend(std::iter::repeat_n(0.0, m));
        let (y, shift) = project(&set, &prop, &h, 3);
        let (wy, wshift) = by_definition(&set, &prop, &h, 3);
        close(&y, &wy, &format!("point, m {m} seed {seed}"));
        close(&shift, &wshift, &format!("shift, m {m} seed {seed}"));
    }
}

/// An online step `θ ← Proj(θ + a H⁻¹ g)` with the t's shape moved by the
/// projection's shift, `ν − 2 ← (ν − 2) e^{Δs}` and `λ` added.
#[test]
fn a_step_moves_a_t_by_its_projection() {
    for (dist, seed) in [
        (GarchDist::T, 7),
        (GarchDist::Skewt, 8),
        (GarchDist::Skewt, 9),
    ] {
        let c = cfg(GarchVol::Garch, dist);
        let (k, nf) = (c.k(), c.n_free());
        let h = metric(nf, seed);
        let mut s = Series::new(&c);
        s.started = true;
        s.mean_e2 = 2.0;
        s.theta = vec![0.1, 0.55, 0.4, 8.0];
        if nf > k + 1 {
            s.theta.push(0.1);
        }
        s.h = (0..nf)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| h[i * nf + j])
            .collect();
        // A score pushing `α + β` past 1 and `ω` under its floor.
        let mut sc = vec![-3.0, 2.0, 2.5, 0.4];
        if nf > k + 1 {
            sc.push(0.05);
        }
        let a = 0.5;
        let mut hm = unpack(&s.h, nf);
        for i in 0..nf {
            hm[i * nf + i] += STEP_RIDGE * hm[i * nf + i].abs();
        }
        let mv: Vec<f64> = crate::oracle::solve(&hm, &sc)
            .iter()
            .map(|d| a * d)
            .collect();
        let prop: Vec<f64> = s.theta.iter().zip(&mv).map(|(t, m)| t + m).collect();
        let floor = OMEGA_FLOOR_FRAC * s.mean_e2;
        let set = set_of(GarchVol::Garch, 0, floor);
        assert!(!set.holds(&prop[..k], 1e-12), "the step leaves the set");
        let (y, shift) = by_definition(&set, &prop, &hm, k);
        let mut want = y.clone();
        want.push(2.0 + (s.theta[k] - 2.0) * (mv[k] + shift[0]).exp());
        if nf > k + 1 {
            want.push(s.theta[k + 1] + mv[k + 1] + shift[1]);
        }
        let want_nu_in = want[k] > 2.05 && want[k] < 300.0;
        assert!(want_nu_in, "the shape inside its range: {want:?}");
        s.step(&c, a, &sc);
        close(&s.theta, &want, &format!("{dist:?}"));
    }
}
