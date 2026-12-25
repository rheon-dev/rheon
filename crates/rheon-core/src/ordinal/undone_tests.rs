//! SCRATCH: the search for streams that reach a failed factor and an undone step.
use super::*;

fn rnd(s: &mut u64) -> f64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn scratch_fuzz() {
    let t0 = std::time::Instant::now();
    let (mut n, mut started) = (0u64, 0u64);
    let mut hits = [[0u64; 4]; 2];
    let mut shown = [[0u64; 4]; 2];
    while t0.elapsed().as_secs() < 300 {
        n += 1;
        let mut s = 0x9E3779B97F4A7C15u64.wrapping_mul(n) | 1;
        let mut pick = |v: &[f64]| v[(rnd(&mut s) * v.len() as f64) as usize];
        let k = pick(&[1.0, 2.0]) as usize;
        let ridge = pick(&[1.0, 1.0, 1e-3, 1e-14, 1e-100]);
        let hl = pick(&[2.0, 20.0]);
        let ws = pick(&[1.0, 1e50, 1e100, 1e-50, 1e-100]);
        let link = [
            OrdinalLink::Logit,
            OrdinalLink::Probit,
            OrdinalLink::Cloglog,
        ][pick(&[0.0, 1.0, 2.0]) as usize];
        let sc: Vec<f64> = (0..k)
            .map(|_| 10f64.powf(pick(&[0.0, 0.0, 100.0, -100.0, 50.0, -50.0])))
            .collect();
        let odd = pick(&[0.0, 0.02]);
        let same = pick(&[0.0, 0.0, 1.0]) > 0.0;
        let cfg = OrdinalCfg {
            n_features: k,
            n_classes: 3,
            ridge,
            link,
            decay: Decay::Halflife(hl),
            ..OrdinalCfg::default()
        };
        let Ok(mut m) = Ordinal::new(cfg) else {
            continue;
        };
        let mut hist = String::new();
        for i in 0..250 {
            let mut x: Vec<f64> = sc.iter().map(|c| c * (rnd(&mut s) * 2.0 - 1.0)).collect();
            if same && k == 2 {
                x[1] = x[0];
            }
            let z = x[0] / sc[0] + rnd(&mut s) - 0.5;
            let mut c = if z > 0.4 {
                2
            } else if z < -0.4 {
                0
            } else {
                1
            };
            let mut w = ws;
            if rnd(&mut s) < odd {
                match (rnd(&mut s) * 4.0) as usize {
                    0 => x[k - 1] = 1e100,
                    1 => {
                        let f = 10f64.powf(rnd(&mut s) * 200.0 - 100.0);
                        x.iter_mut()
                            .for_each(|v| *v = (*v * f).clamp(-1e100, 1e100));
                    }
                    2 => c = (rnd(&mut s) * 3.0) as usize,
                    _ => w = 10f64.powf(rnd(&mut s) * 200.0 - 100.0),
                }
                hist += &format!(" [{i}: x {x:?} c {c} w {w:e}]");
            }
            let (f0, ins) = (m.solve_failures, m.start.installed);
            m.step(&x, &[Some(c as f64)], 1.0, w);
            if ins && m.start.installed && m.solve_failures > f0 {
                // Read from a committed start or a waiting one; from ordinary
                // settings or not.
                let undone = usize::from(m.work.read_ok);
                let kind = 2 * usize::from(m.start.done) + usize::from(ridge == 1.0);
                hits[undone][kind] += 1;
                if shown[undone][kind] < 6 && hits[undone][kind] % 7 == 1 {
                    shown[undone][kind] += 1;
                    println!(
                        "HIT undone {undone} kind {kind} n {n} row {i} k {k} same {same} ridge {ridge:e} hl {hl} ws {ws:e} link {link:?} sc {sc:?} x {x:?} c {c} w {w:e} pull {} odd{hist}",
                        m.pull
                    );
                }
            }
        }
        started += u64::from(m.start.done);
    }
    println!("FUZZ streams {n} started {started} factor/undone by kind {hits:?}");
}
