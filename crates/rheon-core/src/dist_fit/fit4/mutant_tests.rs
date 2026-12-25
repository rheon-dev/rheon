//! The score test of the normal under a fixed location, and a row's maximum
//! past a full step that overshoots.

use super::super::nig::NigFree;
use super::*;

/// Under a fixed location the test reads the means of the Hermite polynomials
/// `He₃(z) = z³ − 3z` and `He₄(z) = z⁴ − 6z² + 3` of `z = x / √(mean x²)`,
/// `x` the values less `floc`: 0 for a normal about `floc`.
#[test]
fn a_fixed_locations_statistic_is_of_the_hermite_means_about_it() {
    let xs = [1.5, -0.5, 2.0, 0.25, 3.5, -1.0, 0.75, 6.0];
    let n = xs.len() as f64;
    let mut m = EwDiag::new(1);
    for &x in &xs {
        m.update_one(x, 1.0, 1.0);
    }
    let mean = xs.iter().sum::<f64>() / n;
    let central = |k: i32| xs.iter().map(|x| (x - mean).powi(k)).sum::<f64>() / n;
    let (s3, s4) = (
        central(3) / central(2).powf(1.5),
        central(4) / (central(2) * central(2)),
    );
    let rms = (xs.iter().map(|x| x * x).sum::<f64>() / n).sqrt();
    let average = |f: fn(f64) -> f64| xs.iter().map(|x| f(x / rms)).sum::<f64>() / n;
    let skew = average(|z| z * z * z - 3.0 * z);
    let kurt = average(|z| z * z * z * z - 6.0 * z * z + 3.0).max(0.0);
    assert!(kurt > 0.0 && skew != 0.0, "{skew} {kurt}");
    let kappa = 0.125;
    let want = (skew * skew / 6.0 + kurt * kurt / 24.0) / kappa;
    let got = lm_statistic(&m, s3, s4, kappa, true);
    assert!((got / want - 1.0).abs() < 1e-12, "{got} {want}");
}

/// A fit held at `theta` with its expected information there.
fn held(theta: Theta) -> Fit4 {
    let mut f = Fit4::new();
    f.kappa = 0.5;
    f.fit = Some(State4 {
        theta,
        info: NigFree::info(&theta).unwrap(),
        anchor: theta,
        g_t: [0.0; 4],
        c_t: [0.0; 10],
        w_t: 0.0,
    });
    f
}

/// A row moves the fit to the maximum of its objective, `log f(y; θ) − ½
/// (θ − θ₀)' λW I(θ₀) (θ − θ₀)`: after a row far in the tail, which no single
/// full step reaches, the gradient is at the solve's tolerance, or a
/// coordinate stands at a bound the gradient pushes on. Halving that never
/// ends fails here after 30 s rather than hanging the run.
#[test]
fn a_far_row_moves_the_fit_to_its_objectives_maximum() {
    let theta = [0.0, 0.0, 0.2, 0.5];
    for (y, lw) in [(30.0, 3.0), (-12.0, 30.0), (8.0, 1.0)] {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut f = held(theta);
            f.learn::<NigFree>(y, 1.0, lw, false);
            tx.send(f.fit.unwrap().theta).ok();
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the row's solve did not end");
        let info = full(&NigFree::info(&theta).unwrap());
        let gradient = |c: &Theta| {
            let d = [0, 1, 2, 3].map(|k| c[k] - theta[k]);
            let pull = mat_vec(&info, &d);
            let g = NigFree::eval(y, c).unwrap().1;
            [0, 1, 2, 3].map(|k| g[k] - lw * pull[k])
        };
        let (start, end) = (gradient(&theta), gradient(&got));
        let size = start.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        let free = free_at::<NigFree>(&got, &end, false);
        for k in (0..4).filter(|&k| free[k]) {
            assert!(
                end[k].abs() < 1e-5 * size,
                "{y} {lw} slot {k}: {end:?} from {start:?} at {got:?}"
            );
        }
    }
}
