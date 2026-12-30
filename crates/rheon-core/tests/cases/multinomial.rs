//! Core state fixture cases for softmax logistic regression (`multinomial`,
//! PLAN 807), one for each form its layout takes: the start's buffer before
//! any try (every prediction withheld), the buffer with a try's fit
//! installed and not committed, a start committed at its room, a start
//! sliding (its frozen rows' sums beside the buffer), a start committed on
//! its rules (no decay, past a thousand rows), one committed at the decay's
//! plateau with its ridge aged since, the fit without an intercept with the
//! default floor's Kish sums, the offsets' means, and a committed fit and a
//! sliding start far from 0, about references (PLAN 1173).
//! Every case runs on the cases' uneven weights, so the weights' own size is
//! written. The label is the case's linear target plus a uniform draw formed
//! from the row's features in arithmetic alone, cut into three classes.
//! Kept apart from `cases/mod.rs` to hold that file under the repository's
//! source-size cap.

use super::*;

/// A model fed the class of each row's first target, the row's first feature
/// moved up by the second number.
struct Classes<M>(M, f64);

/// How far a case far from 0 moves the first feature: a whole power of 2, so
/// the features keep their digits.
const FAR: f64 = 65_536.0;

/// The class of a latent `v`: `v` plus a draw in `[−1.5, 1.5)` from the
/// row's features (exact arithmetic, the same bits on every platform), cut
/// at `−0.3` and `0.9`.
fn class(v: f64, x: &[f64]) -> f64 {
    let u = (x[0] * 9973.0 + x[1] * 7919.0).abs().fract();
    let latent = v + 3.0 * (u - 0.5);
    f64::from(u8::from(latent > -0.3) + u8::from(latent > 0.9))
}

impl<M: OnlineModel> Run for Classes<M> {
    fn step(&mut self, r: &Row) -> Out {
        let y: Vec<Option<f64>> = r.y.iter().map(|v| v.map(|v| class(v, &r.x))).collect();
        let mut x = r.x.clone();
        x[0] += self.1;
        out_of(self.0.step(&x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn restore_classes(s: &State) -> Result<Box<dyn Run>, String> {
    restored(s, 0.0)
}

fn restore_far(s: &State) -> Result<Box<dyn Run>, String> {
    restored(s, FAR)
}

fn restored(s: &State, far: f64) -> Result<Box<dyn Run>, String> {
    Multinomial::restore(s)
        .map(|m| Box::new(Classes(m, far)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

fn multinomial_cfg() -> MultinomialCfg {
    MultinomialCfg {
        n_features: K,
        n_classes: 3,
        decay: decay(),
        ..MultinomialCfg::default()
    }
}

/// A half-life of 200 rows: at the cases' own, 10, the rows' Kish count
/// never reaches what places a level to a quarter of a standard error.
fn identified_cfg() -> MultinomialCfg {
    MultinomialCfg {
        decay: Decay::Halflife(200.0),
        ..multinomial_cfg()
    }
}

/// A start's room of 20 rows, reached within the cases' 40: too small to
/// hold a slide's frozen sums beside a first try's 18 rows, so the room
/// commits the try's fit.
fn at_room_cfg() -> MultinomialCfg {
    MultinomialCfg {
        max_state_bytes: Some(8 * (K as u64 + 3) * 20),
        ..multinomial_cfg()
    }
}

/// A start's room of 24 rows, which holds the frozen sums (6 rows' worth)
/// beside a first try's 18: the room slides the buffer.
fn sliding_cfg() -> MultinomialCfg {
    MultinomialCfg {
        max_state_bytes: Some(8 * (K as u64 + 3) * 24),
        ..multinomial_cfg()
    }
}

/// A case far from 0, its first feature [`FAR`] further on.
fn far(name: &'static str, build: fn() -> Box<dyn Run>, before: usize) -> Case {
    Case {
        restore: restore_far,
        ..case(name, build, K, before)
    }
}

/// No decay: the rules commit the start.
fn ruled_cfg() -> MultinomialCfg {
    MultinomialCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ..multinomial_cfg()
    }
}

/// No intercept, a floor on the weight, and a room of 24 rows.
fn no_intercept_cfg() -> MultinomialCfg {
    MultinomialCfg {
        fit_intercept: false,
        min_weight: 3.0,
        max_state_bytes: Some(8 * (K as u64 + 3) * 24),
        ..multinomial_cfg()
    }
}

/// One feature and an offset a class, the row's three values after it.
fn offset_cfg() -> MultinomialCfg {
    MultinomialCfg {
        n_features: K - 1,
        offset: true,
        ..identified_cfg()
    }
}

fn case(name: &'static str, build: fn() -> Box<dyn Run>, width: usize, before: usize) -> Case {
    Case {
        name,
        variant: "Multinomial",
        build,
        restore: restore_classes,
        n_features: width,
        targets: Targets::Linear(1),
        before,
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Saved before the first try: the buffer alone, nothing installed.
        case(
            "multinomial_waiting",
            || Box::new(Classes(Multinomial::new(identified_cfg()).unwrap(), 0.0)),
            K,
            10,
        ),
        // Saved past a try whose rows place the three levels at this
        // half-life, and before one commits.
        case(
            "multinomial",
            || Box::new(Classes(Multinomial::new(identified_cfg()).unwrap(), 0.0)),
            K,
            200,
        ),
        case(
            "multinomial_at_room",
            || Box::new(Classes(Multinomial::new(at_room_cfg()).unwrap(), 0.0)),
            K,
            40,
        ),
        // Sliding: the frozen rows' sums beside the buffer.
        case(
            "multinomial_sliding",
            || Box::new(Classes(Multinomial::new(sliding_cfg()).unwrap(), 0.0)),
            K,
            30,
        ),
        // Committed on its rules (no decay, past a thousand rows).
        case(
            "multinomial_ruled",
            || Box::new(Classes(Multinomial::new(ruled_cfg()).unwrap(), 0.0)),
            K,
            1_500,
        ),
        // Committed at the decay's plateau, the ridge aged since.
        case(
            "multinomial_aged",
            || Box::new(Classes(Multinomial::new(multinomial_cfg()).unwrap(), 0.0)),
            K,
            400,
        ),
        case(
            "multinomial_no_intercept_kish",
            || {
                let mut m = Multinomial::new(no_intercept_cfg()).unwrap();
                m.set_min_weight_kish(true);
                Box::new(Classes(m, 0.0))
            },
            K,
            40,
        ),
        case(
            "multinomial_offset",
            || Box::new(Classes(Multinomial::new(offset_cfg()).unwrap(), 0.0)),
            K + 2,
            200,
        ),
        // Committed far from 0: its sums and fit about a reference.
        far(
            "multinomial_far",
            || Box::new(Classes(Multinomial::new(multinomial_cfg()).unwrap(), FAR)),
            400,
        ),
        // Sliding there: the frozen rows' sums about the reference, the rows
        // of the buffer as they came.
        far(
            "multinomial_far_sliding",
            || Box::new(Classes(Multinomial::new(sliding_cfg()).unwrap(), FAR)),
            30,
        ),
    ]
}
