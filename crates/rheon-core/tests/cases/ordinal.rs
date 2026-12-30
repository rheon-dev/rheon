//! Core state fixture cases for the cumulative-link model (`ordinal`, PLAN
//! 809), one for each form its layout takes: the start's buffer with a
//! try's fit installed, and not committed; a start sliding at its
//! room, its frozen sums written; a start committed after it slid, the
//! room's latch set; a start committed on its rules (no decay, a few
//! hundred rows, the complementary log-log); the probit with an offset
//! and the default floor's Kish sums; and a committed fit and a sliding start
//! far from 0, about references (PLAN 1173). Every case runs on the cases' uneven weights, so the
//! weights' own size is written. The label is the case's linear target
//! plus a uniform draw formed from the row's features in arithmetic alone,
//! cut at two thresholds into three ordered classes. Kept apart from
//! `cases/mod.rs` to hold that file under the repository's source-size cap.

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
    Ordinal::restore(s)
        .map(|m| Box::new(Classes(m, far)) as Box<dyn Run>)
        .map_err(|e| e.to_string())
}

fn ordinal_cfg() -> OrdinalCfg {
    OrdinalCfg {
        n_features: K,
        n_classes: 3,
        decay: decay(),
        ..OrdinalCfg::default()
    }
}

/// No decay, and a fourth class the label never takes: each try installs
/// its fit, while the empty class is never placed, so the start does not
/// commit (and the level rule withholds every prediction).
fn served_cfg() -> OrdinalCfg {
    OrdinalCfg {
        n_classes: 4,
        decay: Decay::Halflife(f64::INFINITY),
        ..ordinal_cfg()
    }
}

/// A start's room of 24 rows: the first try, at 16 rows, reads no replay,
/// so the room slides the buffer at 24.
fn at_room_cfg() -> OrdinalCfg {
    OrdinalCfg {
        max_state_bytes: Some(8 * (K as u64 + 3) * 24),
        ..ordinal_cfg()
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
fn ruled_cfg() -> OrdinalCfg {
    OrdinalCfg {
        link: OrdinalLink::Cloglog,
        decay: Decay::Halflife(f64::INFINITY),
        ..ordinal_cfg()
    }
}

/// The probit, an offset after the features, and a floor on the weight.
fn offset_cfg() -> OrdinalCfg {
    OrdinalCfg {
        link: OrdinalLink::Probit,
        offset: true,
        min_weight: 3.0,
        max_state_bytes: Some(8 * (K as u64 + 4) * 24),
        ..ordinal_cfg()
    }
}

fn case(name: &'static str, build: fn() -> Box<dyn Run>, k: usize, before: usize) -> Case {
    Case {
        name,
        variant: "Ordinal",
        build,
        restore: restore_classes,
        n_features: k,
        targets: Targets::Linear(1),
        before,
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Saved past the try at 512 learned rows, whose rows determine the
        // fit, and before the next.
        case(
            "ordinal",
            || Box::new(Classes(Ordinal::new(served_cfg()).unwrap(), 0.0)),
            K,
            700,
        ),
        // Saved after the room's first slides, before the try at 32 rows.
        case(
            "ordinal_sliding",
            || Box::new(Classes(Ordinal::new(at_room_cfg()).unwrap(), 0.0)),
            K,
            33,
        ),
        // Saved after the sliding buffer committed.
        case(
            "ordinal_at_room",
            || Box::new(Classes(Ordinal::new(at_room_cfg()).unwrap(), 0.0)),
            K,
            80,
        ),
        case(
            "ordinal_ruled",
            || Box::new(Classes(Ordinal::new(ruled_cfg()).unwrap(), 0.0)),
            K,
            700,
        ),
        case(
            "ordinal_probit_offset_kish",
            || {
                let mut m = Ordinal::new(offset_cfg()).unwrap();
                m.set_min_weight_kish(true);
                Box::new(Classes(m, 0.0))
            },
            K + 1,
            40,
        ),
        // Committed far from 0: its sums and fit about a reference.
        far(
            "ordinal_far",
            || Box::new(Classes(Ordinal::new(ordinal_cfg()).unwrap(), FAR)),
            400,
        ),
        // Sliding there: the frozen rows' sums about the reference, the rows
        // of the buffer as they came.
        far(
            "ordinal_far_sliding",
            || Box::new(Classes(Ordinal::new(at_room_cfg()).unwrap(), FAR)),
            33,
        ),
    ]
}
