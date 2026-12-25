//! Which step the discount takes on one covariance (`discount_factors`): under
//! a finite `coef_half_life` every sized slot's variance grows by `f² =
//! 2^(d/h)`, held at the cap, and under reversion by `phi²`; the shortcut
//! that answers without reading the current diagonal answers only where the
//! exact reading would agree.

use super::*;

/// A plan in comparable form: the factors to the bit.
#[derive(Debug, PartialEq)]
enum Step {
    Left,
    Uniform(u64),
    PerSlot(Vec<u64>),
    /// Handed to the eigen-direction cap: two or more sized slots forget.
    Eigen,
}

fn uniform(s: f64) -> Step {
    Step::Uniform(s.to_bits())
}

/// One covariance's step, its numbers set by hand: `p` the diagonal in the
/// anchor's coordinates, `a` the current scales over the anchor's, `c` the
/// shifts, `phi` the reversion factors.
struct Case {
    intercept: bool,
    standardize: bool,
    half_life: Vec<f64>,
    revert: Vec<f64>,
    p: Vec<f64>,
    a: Vec<f64>,
    c: Vec<f64>,
    phi: Vec<f64>,
    d: f64,
    cap: f64,
}

/// The half-life every forgetting case uses, so `d = 6 h` is `f = 8`.
const H: f64 = 10.0;
const F: f64 = 8.0;

/// Three slots, an intercept first, standardized, forgetting at `H` over a
/// step with `f = 8`, within the cap: a slot may hold `cap / f² = 50`.
fn case() -> Case {
    Case {
        intercept: true,
        standardize: true,
        half_life: vec![H],
        revert: vec![f64::INFINITY],
        p: vec![1.0, 2.0, 2.0],
        a: vec![1.0; 3],
        c: vec![0.0; 3],
        phi: vec![1.0; 3],
        d: 6.0 * H,
        cap: F * F * 50.0,
    }
}

impl Case {
    fn model(&self) -> Kalman {
        let k = self.p.len();
        let mut m = Kalman::new(cfg(2, 1, vec![H])).unwrap();
        m.cfg.fit_intercept = self.intercept;
        m.cfg.n_features = k - usize::from(self.intercept);
        m.cfg.standardize = self.standardize;
        m.cfg.half_life = self.half_life.clone();
        m.cfg.revert_half_life = self.revert.clone();
        m
    }

    fn step(&self) -> Step {
        self.run::<false>().0
    }

    /// The step, and how often the current diagonal was read for it.
    fn run<const FACTOR: bool>(&self) -> (Step, usize) {
        let k = self.p.len();
        let mut p = vec![0.0; k * k];
        for (i, &v) in self.p.iter().enumerate() {
            p[i * k + i] = if FACTOR { v.sqrt() } else { v };
        }
        let (mut diag, mut scale, mut g) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        let before = DIAGONAL_READS.with(std::cell::Cell::get);
        let plan = self.model().discount_factors::<FACTOR>(
            &p, self.d, self.cap, &self.a, &self.c, &self.phi, &mut diag, &mut scale, &mut g,
        );
        let step = match plan {
            DiscountPlan::Noop => Step::Left,
            DiscountPlan::Uniform(s) => uniform(s),
            DiscountPlan::General { .. } => {
                Step::PerSlot(scale.iter().map(|s| s.to_bits()).collect())
            }
            DiscountPlan::Eigen => Step::Eigen,
        };
        (step, DIAGONAL_READS.with(std::cell::Cell::get) - before)
    }
}

/// Where no slot can reach the cap, several forgetting slots take `f` alike,
/// whether or not there is an intercept, sized or not, and whether or not
/// the slots are standardized; and the diagonal is not read for it.
#[test]
fn within_the_cap_every_slot_forgets_alike_without_a_reading() {
    let mut cases = Vec::new();
    for standardize in [true, false] {
        cases.push(Case {
            standardize,
            ..case()
        });
        // The intercept not yet sized.
        cases.push(Case {
            standardize,
            p: vec![0.0, 2.0, 2.0],
            ..case()
        });
        // No intercept: two slots at 0.4 of what a slot may hold.
        cases.push(Case {
            standardize,
            intercept: false,
            p: vec![20.0, 20.0],
            a: vec![1.0; 2],
            c: vec![0.0; 2],
            phi: vec![1.0; 2],
            ..case()
        });
    }
    // Twice `p0 + b` is under the cap where `p0 + b` alone is under 1.
    cases.push(Case {
        p: vec![0.1, 0.1, 0.1],
        cap: F * F * 1.5,
        ..case()
    });
    for c in cases {
        assert_eq!(
            c.run::<false>(),
            (uniform(F), 0),
            "{:?} {}",
            c.p,
            c.standardize
        );
    }
    // The square-root form reads its diagonal: its entries are no variances.
    let one = Case {
        intercept: false,
        p: vec![20.0],
        a: vec![1.0],
        c: vec![0.0],
        phi: vec![1.0],
        ..case()
    };
    assert_eq!(one.run::<true>().1, 1);
    // A step of no clock leaves the covariance alone.
    assert_eq!(Case { d: 0.0, ..case() }.step(), Step::Left);
}

/// A slot whose current variance would pass the cap is held at it: the
/// scale's growth and the intercept's shift count, so the step is not `f` on
/// every slot.
#[test]
fn a_slot_that_would_pass_the_cap_is_not_aged_by_f() {
    let cases = [
        // `a² P = 72` past 50, where `P = 8` itself is well under.
        (
            "a grown scale",
            Case {
                p: vec![1.0, 8.0, 1.0],
                a: vec![1.0, 3.0, 1.0],
                ..case()
            },
        ),
        // The intercept's variance in current coordinates is bounded by
        // `2 (p0 + (Σ c²)(Σ P_ii))`, 74 here, past 50.
        (
            "a shift",
            Case {
                p: vec![1.0, 1.0, 1.0],
                c: vec![0.0, 3.0, 3.0],
                ..case()
            },
        ),
        (
            "a large shift",
            Case {
                p: vec![1.0, 1.0, 1.0],
                c: vec![0.0, 10.0, 10.0],
                ..case()
            },
        ),
        // Unstandardized the intercept's own variance is what counts.
        (
            "the intercept's own",
            Case {
                standardize: false,
                p: vec![60.0, 2.0, 2.0],
                ..case()
            },
        ),
        // A slot with no current scale has no current variance to age.
        (
            "a scale of 0",
            Case {
                a: vec![1.0, 0.0, 1.0],
                ..case()
            },
        ),
    ];
    for (what, c) in cases {
        assert_eq!(c.step(), Step::Eigen, "{what}");
    }
}

/// A single sized slot just past what it may hold is held at the cap,
/// `sqrt(cap / P)`, a hair under `f`; a hair under it takes `f`.
#[test]
fn a_slot_a_hair_past_the_cap_is_held_at_it() {
    let one = |p: f64| Case {
        intercept: false,
        standardize: false,
        p: vec![p],
        a: vec![1.0],
        c: vec![0.0],
        phi: vec![1.0],
        ..case()
    };
    let past = 50.0 * (1.0 + 1e-12);
    let held = (F * F * 50.0 / past).sqrt();
    assert!(held < F);
    assert_eq!(one(past).step(), uniform(held));
    assert_eq!(one(49.0).step(), uniform(F));
}

/// With no noise yet the cap is infinite, and a variance that has overflowed
/// is at it: that slot is not scaled, the others forget as they would.
#[test]
fn an_overflowed_variance_is_not_scaled() {
    for standardize in [true, false] {
        let c = Case {
            standardize,
            p: vec![f64::INFINITY, 2.0, 2.0],
            cap: f64::INFINITY,
            ..case()
        };
        let want = [1.0, F, F].map(f64::to_bits).to_vec();
        assert_eq!(c.step(), Step::PerSlot(want), "standardize {standardize}");
    }
}

/// With no forgetting a reverting filter scales by `phi`: alike where every
/// slot reverts alike, without a reading unless the intercept's shift
/// couples the slots, and each by its own where they differ.
#[test]
fn a_reverting_filter_with_no_forgetting_scales_by_phi() {
    let reverting = || Case {
        half_life: vec![],
        revert: vec![5.0],
        phi: vec![0.5; 3],
        d: 5.0,
        ..case()
    };
    let flat = Case {
        standardize: false,
        ..reverting()
    };
    assert_eq!(flat.run::<false>(), (uniform(0.5), 0));
    for standardize in [true, false] {
        let c = Case {
            standardize,
            intercept: false,
            p: vec![2.0, 2.0],
            a: vec![1.0; 2],
            c: vec![0.0; 2],
            phi: vec![0.5; 2],
            ..reverting()
        };
        assert_eq!(
            c.run::<false>(),
            (uniform(0.5), 0),
            "standardize {standardize}"
        );
    }
    // A standardized intercept moves with the slopes' scales: the exact
    // reading, which finds them alike.
    assert_eq!(reverting().run::<false>(), (uniform(0.5), 1));
    // A first slot not yet sized, the others sized: still without a reading.
    let later = Case {
        standardize: false,
        intercept: false,
        p: vec![0.0, 0.0, 1.0, 1.0],
        a: vec![1.0; 4],
        c: vec![0.0; 4],
        phi: vec![0.5; 4],
        ..reverting()
    };
    assert_eq!(later.run::<false>(), (uniform(0.5), 0));
    let gap = Case {
        p: vec![0.0, 0.0, 0.0, 1.0],
        ..later
    };
    assert_eq!(gap.run::<false>(), (uniform(0.5), 0));
    // Two slots of one covariance, the first sized.
    let two = Case {
        standardize: false,
        intercept: false,
        p: vec![2.0, 2.0],
        a: vec![1.0; 2],
        c: vec![0.0; 2],
        phi: vec![0.5; 2],
        ..reverting()
    };
    assert_eq!(two.step(), uniform(0.5));
    // Each slot its own reversion.
    let phi = vec![0.5, 0.25, 0.125];
    let each = Case {
        revert: vec![5.0, 2.5, 5.0 / 3.0],
        phi: phi.clone(),
        ..reverting()
    };
    let want = phi.iter().map(|v: &f64| v.to_bits()).collect();
    assert_eq!(each.step(), Step::PerSlot(want));
    // Nothing sized, or nothing that reverts or forgets: left alone.
    for standardize in [true, false] {
        let c = Case {
            standardize,
            p: vec![0.0; 3],
            ..reverting()
        };
        assert_eq!(c.step(), Step::Left, "standardize {standardize}");
    }
    let fixed = Case {
        half_life: vec![],
        ..case()
    };
    assert_eq!(fixed.step(), Step::Left);
}
