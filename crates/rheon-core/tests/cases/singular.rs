//! A singular system's fits (PLAN 1166): a part of `mod.rs`, kept apart to hold
//! that file under the repository's size cap for a source file.
//!
//! Each kind twice: `_withheld`, saved while the fit is withheld for its
//! condition, and `_raised`, saved while a fit of a raised system is served.
//! `a_withheld_fits_mark_is_written_and_read` holds the forms.
//!
//! A raised solve carries one last bit of its sums to the seventh digit of a
//! coefficient, and these files are held to `1e-12` where another platform
//! wrote them. So nothing here takes a number from the math library, the one
//! thing whose last bits differ between platforms: there is no decay, the
//! residual scale is the root mean square, and a band is as wide as its floor.

use super::*;

/// A model fed the pair `x0`, `x0 + gap·x1`, a case's two features being `x0`
/// and `x1`: its target needs `x1`, which a `NEAR` pair, `1e-7` apart, holds
/// past the condition and a copy does not hold. Reports the coefficients its
/// state holds beside each row's numbers: a withheld row's predictions are
/// null, and the model goes on learning by them.
struct Paired<M, const NEAR: bool> {
    model: M,
    variant: &'static str,
}

impl<M: OnlineModel, const NEAR: bool> Run for Paired<M, NEAR> {
    fn step(&mut self, r: &Row) -> Out {
        let gap = if NEAR { 1e-7 } else { 0.0 };
        let x = [r.x[0], r.x[0] + gap * r.x[1]];
        let mut out = out_of(self.model.step(&x, &r.y, r.d, r.w));
        out.extra = held(&self.state(), self.variant);
        out
    }

    fn state(&self) -> State {
        self.model.state()
    }
}

/// The coefficients in a state, every target's.
fn held(s: &State, variant: &str) -> Vec<f64> {
    fn numbers(v: &rmpv::Value, out: &mut Vec<f64>) {
        match v {
            rmpv::Value::Array(a) => a.iter().for_each(|v| numbers(v, out)),
            rmpv::Value::F64(x) => out.push(*x),
            _ => {}
        }
    }
    let v = rmpv::decode::read_value(&mut named(s).as_slice()).unwrap();
    let mut out = Vec::new();
    numbers(&v["model"][variant]["beta"], &mut out);
    out
}

fn restore_paired<M: OnlineModel + 'static, const NEAR: bool>(
    s: &State,
    variant: &'static str,
) -> Result<Box<dyn Run>, String> {
    let model = M::restore(s).map_err(|e| e.to_string())?;
    Ok(Box::new(Paired::<M, NEAR> { model, variant }))
}

fn robust(loss: RobustLoss) -> Robust {
    Robust::new(RobustCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 0.0,
        min_weight_holds_learning: false,
        // As wide as a band is drawn: the same at any count of rows.
        quantile_eps: 1.0,
        ..robust_cfg(loss)
    })
    .unwrap()
}

fn expectile(window_rows: Option<usize>) -> Expectile {
    Expectile::new(ExpectileCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ridge: 0.0,
        window_rows,
        ..expectile_cfg(0)
    })
    .unwrap()
}

macro_rules! paired {
    ($name:literal, $variant:literal, $ty:ty, $near:literal, $build:expr) => {
        Case {
            name: $name,
            variant: $variant,
            build: || {
                Box::new(Paired::<$ty, $near> {
                    model: $build,
                    variant: $variant,
                })
            },
            restore: |s| restore_paired::<$ty, $near>(s, $variant),
            n_features: K,
            targets: Targets::Linear(2),
            before: 40,
        }
    };
}

const HUBER: RobustLoss = RobustLoss::Huber { delta: 1.5 };
/// The median, whose level over a band is its own, with no normal density.
const MEDIAN: RobustLoss = RobustLoss::Quantile { tau: 0.5 };

pub(super) fn cases() -> Vec<Case> {
    vec![
        paired!("huber_withheld", "Robust", Robust, true, robust(HUBER)),
        paired!("huber_raised", "Robust", Robust, false, robust(HUBER)),
        paired!("quantile_withheld", "Robust", Robust, true, robust(MEDIAN)),
        paired!("quantile_raised", "Robust", Robust, false, robust(MEDIAN)),
        paired!(
            "expectile_withheld",
            "Expectile",
            Expectile,
            true,
            expectile(None)
        ),
        paired!(
            "expectile_raised",
            "Expectile",
            Expectile,
            false,
            expectile(None)
        ),
        paired!(
            "expectile_window_withheld",
            "Expectile",
            Expectile,
            true,
            expectile(Some(30))
        ),
        paired!(
            "expectile_window_raised",
            "Expectile",
            Expectile,
            false,
            expectile(Some(30))
        ),
    ]
}
