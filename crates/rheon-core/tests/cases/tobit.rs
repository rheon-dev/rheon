//! Core state fixture cases for censored regression (`tobit`, PLAN 812):
//! a start committed on a realistic stream left censored at 1 (about a
//! third of the rows) with two targets, with no decay and the
//! cases' uneven weights, so each target's own size is written; its start on the
//! first rows, before its first try, and while it buffers with a fit
//! taken; limits and an offset read from columns, Kish's floor on; a start
//! withheld as not identified (a constant feature), as not converged
//! (exact rows on a line, whose likelihood has no maximum), and at its
//! room with rows dropped; a fit across a clock gap of sixty half-lives,
//! whose next rows find no factor; and a start that slides at its room,
//! its oldest rows frozen into sums; and a second target recorded as a
//! bracket (PLAN 853), its rows between two ends, exact, open above, and
//! clamped to the limit, buffered with a fit taken; and a committed fit and
//! a sliding start far from 0, their sums about references (PLAN 1170). Kept apart from `cases/mod.rs` to hold that file
//! under the repository's source-size cap.

use super::*;

/// How a case reshapes the harness's rows before the model sees them.
#[derive(Clone, Copy)]
enum Shape {
    /// The rows as they are.
    Plain,
    /// The limits and an offset as columns after the features: the lower
    /// limit 1 and the upper 4, each shifted by the offset `0.5 x0`, and
    /// the targets shifted by it too.
    Columns,
    /// Every feature 1: no slope is told from the intercept.
    Constant,
    /// Each target exactly `3 + 0.5 x0`: a likelihood with no maximum.
    Line,
    /// The rows as they are, each of the harness's clock gaps (a step of 9)
    /// made 600, sixty of the cases' half-lives: the sums fade below the
    /// next rows' and `G̃` has no factor until they number the fit's.
    Gap,
    /// The second target recorded as a bracket: its slot empty, its ends
    /// after the targets, the band `[⌊y⌋, ⌊y⌋ + 1]` that holds it, the value
    /// itself where its fraction is under 0.2, and open above from 5.
    Brackets,
    /// Far from 0: the first feature `2^16` further on, the targets `2^20`.
    Far,
}

/// How far [`Shape::Far`] moves the first feature and the targets.
const FAR: (f64, f64) = (65_536.0, 1_048_576.0);

struct Shaped(Tobit, Shape);

fn reshape(shape: Shape, r: &Row) -> (Vec<f64>, Vec<Option<f64>>) {
    match shape {
        Shape::Plain | Shape::Gap => (r.x.clone(), r.y.clone()),
        Shape::Brackets => {
            let ends = match r.y[1] {
                None => [None, None],
                Some(v) if v - v.floor() < 0.2 => [Some(v), Some(v)],
                Some(v) if v >= 5.0 => [Some(v.floor()), None],
                Some(v) => [Some(v.floor()), Some(v.floor() + 1.0)],
            };
            (r.x.clone(), vec![r.y[0], None, ends[0], ends[1]])
        }
        Shape::Columns => {
            let o = 0.5 * r.x[0];
            let mut x = r.x.clone();
            x.extend([o, 1.0 + o, 4.0 + o]);
            (x, r.y.iter().map(|v| v.map(|v| v + o)).collect())
        }
        Shape::Far => {
            let mut x = r.x.clone();
            x[0] += FAR.0;
            (x, r.y.iter().map(|v| v.map(|v| v + FAR.1)).collect())
        }
        Shape::Constant => (vec![1.0; r.x.len()], r.y.clone()),
        Shape::Line => (
            r.x.clone(),
            r.y.iter().map(|v| v.map(|_| 3.0 + 0.5 * r.x[0])).collect(),
        ),
    }
}

impl Run for Shaped {
    fn step(&mut self, r: &Row) -> Out {
        let (x, y) = reshape(self.1, r);
        let d = if matches!(self.1, Shape::Gap) && r.d == 9.0 {
            600.0
        } else {
            r.d
        };
        out_of(self.0.step(&x, &y, d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

fn cfg() -> TobitCfg {
    TobitCfg {
        n_features: K,
        n_targets: 2,
        decay: decay(),
        left: Some(1.0),
        ..TobitCfg::default()
    }
}

/// The cap whose room holds 24 rows of two features, the start's first
/// check (16 rows) and some.
fn tight() -> TobitCfg {
    let c = cfg();
    TobitCfg {
        max_state_bytes: Some(c.fixed_bytes().unwrap() + 2 * 24 * 5 * 8),
        ..c
    }
}

macro_rules! shaped {
    ($name:literal, $cfg:expr, $shape:expr, $kish:expr, $targets:expr, $before:expr) => {
        Case {
            name: $name,
            variant: "Tobit",
            build: || {
                let mut m = Tobit::new($cfg).unwrap();
                if $kish {
                    m.set_min_weight_kish(true);
                }
                Box::new(Shaped(m, $shape))
            },
            restore: |s| {
                Tobit::restore(s)
                    .map(|m| Box::new(Shaped(m, $shape)) as Box<dyn Run>)
                    .map_err(|e| e.to_string())
            },
            n_features: K,
            targets: $targets,
            before: $before,
        }
    };
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Committed: the start's buffer gone, the one-pass fit running.
        // Under the cases' half-life of 10 the rows are never 16 a degree
        // of freedom, and the start holds its buffer to its room; without
        // a decay the leverages settle by 512 learned rows.
        shaped!(
            "tobit",
            TobitCfg {
                decay: Decay::Lam(1.0),
                ..cfg()
            },
            Shape::Plain,
            false,
            Targets::Linear(2),
            800
        ),
        // Saved on the first rows, before the start's first try.
        shaped!(
            "tobit_first_rows",
            cfg(),
            Shape::Plain,
            false,
            Targets::Linear(2),
            2
        ),
        // A fit taken, the buffer still held until its replay passes.
        shaped!(
            "tobit_buffering",
            cfg(),
            Shape::Plain,
            false,
            Targets::Linear(2),
            24
        ),
        // Limits and an offset read from columns, Kish's floor on.
        shaped!(
            "tobit_columns",
            TobitCfg {
                left: None,
                left_column: true,
                right_column: true,
                offset: true,
                n_targets: 1,
                ..cfg()
            },
            Shape::Columns,
            true,
            Targets::Linear(1),
            60
        ),
        // A constant feature: held `not_identified`.
        shaped!(
            "tobit_not_identified",
            cfg(),
            Shape::Constant,
            false,
            Targets::Linear(2),
            30
        ),
        // Exact rows on a line: held `not_converged`.
        shaped!(
            "tobit_not_converged",
            TobitCfg {
                left: Some(-100.0),
                ..cfg()
            },
            Shape::Line,
            false,
            Targets::Linear(2),
            30
        ),
        // The same past its room: its oldest rows dropped, keeping
        // `not_converged`.
        shaped!(
            "tobit_above_room",
            TobitCfg {
                left: Some(-100.0),
                ..tight()
            },
            Shape::Line,
            false,
            Targets::Linear(2),
            80
        ),
        // A fit taken, then a clock gap of sixty half-lives: the rows after
        // it find no factor of the faded sums (`solve_failures`).
        shaped!(
            "tobit_gap",
            cfg(),
            Shape::Gap,
            false,
            Targets::Linear(2),
            40
        ),
        // A realistic stream at its room before its leverages settle: the
        // buffer slides (exact rows frozen first, then censored ones once
        // exact rows in the slide block are exhausted), freezing both exact
        // weight and non-zero `frozen_score`.
        shaped!(
            "tobit_sliding",
            TobitCfg {
                left: Some(3.0),
                ..tight()
            },
            Shape::Plain,
            false,
            Targets::HeavyTailed(2),
            32
        ),
        // Committed far from 0: levels for the feature and the targets, and
        // the line of targets their features nearly fix.
        shaped!(
            "tobit_far",
            TobitCfg {
                decay: Decay::Lam(1.0),
                left: Some(FAR.1 + 1.0),
                ..cfg()
            },
            Shape::Far,
            false,
            Targets::Linear(2),
            800
        ),
        // Sliding there: rows frozen into sums about the same references.
        shaped!(
            "tobit_far_sliding",
            TobitCfg {
                left: Some(FAR.1 + 3.0),
                ..tight()
            },
            Shape::Far,
            false,
            Targets::HeavyTailed(2),
            32
        ),
        // A plain target beside a bracket: rows of every kind, a fit taken,
        // the buffer (its rows a second end wider) still held.
        shaped!(
            "tobit_brackets",
            TobitCfg {
                brackets: vec![false, true],
                ..cfg()
            },
            Shape::Brackets,
            false,
            Targets::Linear(2),
            24
        ),
    ]
}
