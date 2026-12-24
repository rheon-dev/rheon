//! A row's maximum in the two-parameter box: at a bound, past a solve whose
//! full step overshoots, and where the observed information is not positive
//! definite.

use super::super::weibull::{WeibullCont, C_MAX, C_MIN};
use super::*;

const FAMILY: WeibullCont = WeibullCont { floc: 0.0 };

/// A fit held at `theta` with its expected information there.
fn held(theta: Theta2) -> Fit2 {
    let mut f = Fit2::new();
    f.kappa = 0.5;
    f.fit = Some(State2 {
        theta,
        info: FAMILY.info(&theta).unwrap(),
        anchor: theta,
        g_t: [0.0; 2],
        c_t: [0.0; 3],
        w_t: 0.0,
    });
    f
}

/// Where one row of weight 1 takes the fit at `theta` past `lw` rows before
/// it, failing where the solve has not ended in 30 s: its first steps may
/// overshoot and are halved, and halving that never ends fails here rather
/// than hanging the run.
fn learned(theta: Theta2, y: f64, lw: f64) -> Theta2 {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut f = held(theta);
        f.learn(&FAMILY, y, 1.0, lw, None);
        tx.send(f.fit.unwrap().theta).ok();
    });
    rx.recv_timeout(std::time::Duration::from_secs(30))
        .expect("the row's solve did not end")
}

/// The gradient of the row's objective, `log f(y; θ) − ½ (θ − θ₀)' λW I(θ₀)
/// (θ − θ₀)`, at `θ`.
fn gradient(y: f64, theta: &Theta2, prev: &Theta2, lw: f64) -> Theta2 {
    let score = FAMILY.eval(y, theta).unwrap().1;
    let info = full::<2, 3>(&FAMILY.info(prev).unwrap());
    std::array::from_fn(|i| {
        let pull: f64 = (0..2).map(|j| info[i][j] * (theta[j] - prev[j])).sum();
        score[i] - lw * pull
    })
}

/// A row moves the fit to the maximum of its objective over the box of the
/// shape, `c` in `[C_MIN, C_MAX]`: the gradient is at the solve's tolerance,
/// or a coordinate stands at a bound the gradient pushes on. From inside the
/// box, from either bound, and far enough out that the first steps overshoot
/// and the observed information is not positive definite.
#[test]
fn a_row_moves_the_fit_to_the_maximum_in_its_box() {
    let (lo, hi) = (libm::log(C_MIN), libm::log(C_MAX));
    let cases = [
        ([0.0, 0.2], 9.0, 1.0),
        ([0.0, 1.0], 1e-4, 0.5),
        ([0.0, 1.5], 30.0, 4.0),
        ([1.0, 0.0], 1e-3, 2.0),
        ([0.0, 2.0], 3.0, 0.1),
        ([0.0, hi], 0.999, 2.0),
        ([0.0, hi], 1.0003, 1e-9),
        ([0.0, lo], 1.0, 1.0),
        ([0.0, lo], 1.0, 1e-3),
    ];
    for (theta, y, lw) in cases {
        let got = learned(theta, y, lw);
        let start = gradient(y, &theta, &theta, lw);
        let end = gradient(y, &got, &theta, lw);
        // Each slot in its own units: over the square root of its
        // information at the point reached.
        let info = FAMILY.info(&got).unwrap();
        let unit = [libm::sqrt(info[0]), libm::sqrt(info[2])];
        for k in 0..2 {
            let held =
                k == 1 && ((got[1] <= lo && end[1] <= 0.0) || (got[1] >= hi && end[1] >= 0.0));
            assert!(
                held || end[k].abs() < 1e-6 * unit[k] * (1.0 + lw),
                "{theta:?} {y} {lw} slot {k}: {end:?} from {start:?} at {got:?}"
            );
        }
    }
}
