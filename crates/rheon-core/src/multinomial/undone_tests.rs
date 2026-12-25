//! SCRATCH
use super::*;
pub(super) static UNDONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn rnd(s: &mut u64) -> f64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn scratch_fuzz() {
    use std::sync::atomic::Ordering::Relaxed;
    let mut hits = 0;
    let t0 = std::time::Instant::now();
    let mut n = 0u64;
    let (mut fails, mut started) = (0, 0);
    while t0.elapsed().as_secs() < 240 {
        n += 1;
        let mut s = 0x9E3779B97F4A7C15u64.wrapping_mul(n) | 1;
        let k = 1 + (rnd(&mut s) * 2.0) as usize;
        let ridge = [1.0, 1e-3, 1e-20, 1e-100, 1e-200, 1e-300, 5e-324][(rnd(&mut s) * 7.0) as usize];
        let hl = [2.0, 20.0, f64::INFINITY][(rnd(&mut s) * 3.0) as usize];
        let ws = [1.0, 1e-100, 1e100, 1e50, 1e-50][(rnd(&mut s) * 5.0) as usize];
        let sc: Vec<f64> = (0..k).map(|_| 10f64.powf([0.0, 100.0, -100.0, 50.0, -50.0, -75.0][(rnd(&mut s) * 6.0) as usize])).collect();
        let slope = [0.0, 1.0, 5.0, 1e3][(rnd(&mut s) * 4.0) as usize];
        let odd = [0.0, 0.01, 0.1][(rnd(&mut s) * 3.0) as usize];
        let mut cfg = MultinomialCfg { n_features: k, n_classes: 3, ridge, ..MultinomialCfg::default() };
        if hl.is_finite() { cfg.decay = Decay::Halflife(hl); }
        let Ok(mut m) = Multinomial::new(cfg) else { continue };
        for i in 0..300 {
            let mut x: Vec<f64> = sc.iter().map(|c| c * (rnd(&mut s) * 2.0 - 1.0)).collect();
            let z = slope * x[0] / sc[0];
            let mut c = if z + rnd(&mut s) - 0.5 > 0.3 { 2 } else if z + rnd(&mut s) - 0.5 < -0.3 { 0 } else { 1 };
            let mut w = ws;
            let mut d = 1.0;
            if rnd(&mut s) < odd {
                match (rnd(&mut s) * 5.0) as usize {
                    0 => x[k - 1] = 1e100,
                    1 => { let f = 10f64.powf(rnd(&mut s) * 200.0 - 100.0); x.iter_mut().for_each(|v| *v = (*v * f).clamp(-1e100, 1e100)) }
                    2 => c = (rnd(&mut s) * 3.0) as usize,
                    3 => w = 10f64.powf(rnd(&mut s) * 200.0 - 100.0),
                    _ => d = 10f64.powf(rnd(&mut s) * 5.0),
                }
            }
            let b = UNDONE.load(Relaxed);
            m.step(&x, &[Some(c as f64)], d, w);
            if UNDONE.load(Relaxed) != b {
                hits += 1;
                if hits < 40 { println!("HIT n {n} row {i} k {k} ridge {ridge:e} hl {hl} ws {ws:e} sc {sc:?} slope {slope} odd {odd} x {x:?} c {c} w {w:e} d {d} done {} pull {} class_w {:?}", m.start.done, m.pull, m.class_w); }
            }
        }
        fails += m.solve_failures;
        started += u64::from(m.start.done);
    }
    println!("FUZZ streams {n} started {started} failures {fails} undone {hits}");
}
