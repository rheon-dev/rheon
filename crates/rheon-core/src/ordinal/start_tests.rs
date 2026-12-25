use super::*;

/// The first try of a one-feature, three-class model is at 16 learned rows:
/// `max(2m, 16)` for `m = 3`.
const FIRST: usize = 16;

/// Sixteen rows with the classes at `1/2, 1/4, 1/4` and the feature balanced
/// within each: the batch fit is near the initial thresholds `0` and `1` and
/// slope 0.
fn near_the_initial_fit(i: usize) -> ([f64; 1], f64) {
    let y = [0.0, 0.0, 1.0, 2.0][(i / 2) % 4];
    ([if i.is_multiple_of(2) { 1.0 } else { -1.0 }], y)
}

fn stepped(m: &mut Ordinal, rows: usize) {
    for i in 0..rows {
        let (x, y) = near_the_initial_fit(i);
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
}

/// A batch fit that does not converge is counted as a failed solve.
#[test]
fn a_try_that_does_not_converge_is_counted() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    m.work.hook.unconverged = true;
    stepped(&mut m, FIRST - 1);
    assert_eq!((m.start.tried, m.solve_failures()), (0, 0));
    stepped(&mut m, 1);
    assert_eq!((m.start.tried, m.solve_failures()), (16, 1));
}

/// The replay compares the recursion's fit with a try's batch fit, so the
/// first try, with no recursion's fit to compare, passes none, however near
/// the initial parameters its batch fit lies.
#[test]
fn the_first_try_passes_no_replay() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    stepped(&mut m, FIRST);
    assert!(m.start.installed && !m.start.done);
    assert_eq!(m.start.tried, 16);
    assert!(!m.start.replayed);
}

/// A Newton step that is not finite is not taken and is counted: here a slope
/// at the doubles' end under a huge ridge makes the prior's gradient on it
/// infinite, while the information stays finite.
#[test]
fn a_step_that_is_not_finite_is_counted() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    stepped(&mut m, 40);
    assert_eq!(m.solve_failures(), 0);
    m.cfg.ridge = 1e100;
    m.spread[0] = 1e100;
    m.mean[0] = 0.0;
    m.params[2] = f64::MAX;
    let before = m.params.clone();
    m.step(&[0.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!((m.solve_failures(), m.params), (1, before));
}

/// A seeded stream of one feature uniform on `[-2, 2]` (times `scale`) with
/// class 2 a share `rare` of the rows and classes 0 and 1 a logistic reading
/// of the feature; row 5's feature is `outlier` where given.
struct Stream {
    state: u64,
    row: usize,
    rare: f64,
    scale: f64,
    outlier: Option<f64>,
}

impl Stream {
    fn new(seed: u64, rare: f64) -> Self {
        Self {
            state: seed,
            row: 0,
            rare,
            scale: 1.0,
            outlier: None,
        }
    }

    fn uniform(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Step `m` over the stream's next rows until its try at `learned`
    /// learned rows has run or its start has committed.
    fn run_to(&mut self, m: &mut Ordinal, learned: u32) {
        while !(m.start.done || m.start.tried >= learned) {
            self.row_of(m);
        }
    }

    /// Step `m` over the stream's next row.
    fn row_of(&mut self, m: &mut Ordinal) {
        let draw = 4.0 * self.uniform() - 2.0;
        let x = match self.outlier {
            Some(o) if self.row == 5 => o,
            _ => draw * self.scale,
        };
        let e = self.uniform();
        let latent = 1.2 * x + (e / (1.0 - e)).ln();
        let y = if self.uniform() < self.rare {
            2.0
        } else if latent > 0.0 {
            1.0
        } else {
            0.0
        };
        m.step(&[x], &[Some(y)], 1.0, 1.0);
        self.row += 1;
        assert!(self.row < 100_000, "the start never gets there");
    }
}

fn roomy(ridge: f64, cap: u64) -> Ordinal {
    Ordinal::new(OrdinalCfg {
        max_state_bytes: Some(cap),
        ridge,
        ..OrdinalCfg::default()
    })
    .unwrap()
}

fn placed(m: &Ordinal) -> bool {
    levels_placed(&m.class_w, m.class_w2, LEVEL_SE_CUT)
}

/// The passes a batch fit from the cold start takes on the rows `m` holds,
/// under the moments and class weights it holds: what a try at this row would
/// take without the recursion's fit.
fn cold_passes(m: &Ordinal) -> u32 {
    let (q, k) = (m.cfg.n_thresholds(), m.cfg.n_features);
    let (v, unit) = (m.buffer_weights(), m.unit());
    let (mut ridge, mut kappa) = (Vec::new(), Vec::new());
    Ordinal::ridge_into(&m.cfg, unit, &m.mean, &m.spread, &mut ridge);
    Ordinal::kappa_into(&m.cfg, unit, &m.class_w, 1.0, &mut kappa);
    let prob = Problem {
        link: m.cfg.link,
        q,
        k,
        offset: m.cfg.offset,
        rows: &m.start.rows,
        width: m.cfg.buffer_width(),
        v: &v,
        prior: Prior {
            kappa: &kappa,
            rows: Ordinal::prior_rows(&m.cfg, unit),
            mean: &m.mean[..k],
            offset: m.mean[k],
            ridge: &ridge,
            age: 1.0,
        },
        frozen: None,
    };
    prob.fit(&m.cold_start(&v, unit)).passes
}

/// A try starts from the recursion's fit where it is the better start on its
/// rows, and so takes fewer passes than the cold start would on them.
#[test]
fn a_try_starts_from_the_better_of_the_two_starts() {
    let mut m = roomy(DEFAULT_ORDINAL_RIDGE, 1_000_000);
    let mut s = Stream::new(1, 1.0 / 3.0);
    for learned in [32, 64] {
        s.run_to(&mut m, learned);
        let cold = cold_passes(&m);
        assert!(
            m.start.passes < cold,
            "{learned}: {} {cold}",
            m.start.passes
        );
    }
}

/// Rows so far apart that the decay product since before the first try
/// underflows to nothing: a share of 0 kept since no try is not a plateau, and
/// the first try commits nothing.
#[test]
fn a_share_underflowed_before_the_first_try_is_no_plateau() {
    let mut m = Ordinal::new(OrdinalCfg {
        decay: Decay::Halflife(1.0),
        ..OrdinalCfg::default()
    })
    .unwrap();
    for i in 0..FIRST {
        let (x, y) = near_the_initial_fit(i);
        m.step(&x, &[Some(y)], 80.0, 1.0);
    }
    assert_eq!(m.start.tried, 16);
    assert!(m.start.installed && !m.start.done);
}

/// A try whose replay passes is marked so, though the rows do not yet place
/// every level and it commits nothing.
#[test]
fn a_try_whose_replay_passes_is_marked() {
    let mut m = roomy(DEFAULT_ORDINAL_RIDGE, 1_000_000);
    let mut s = Stream::new(1, 1.0 / 3.0);
    s.run_to(&mut m, 32);
    assert!(m.start.replayed && !m.start.done && !placed(&m));
}

/// A rare class holds the start open while its level is not placed, though
/// the replay passes; it commits once it is.
#[test]
fn the_start_waits_for_every_level() {
    let mut m = roomy(DEFAULT_ORDINAL_RIDGE, 1_000_000);
    let mut s = Stream::new(1, 0.04);
    s.run_to(&mut m, 128);
    assert!(m.start.replayed && !placed(&m));
    assert!(!m.start.done);
    s.run_to(&mut m, 2048);
    assert!(m.start.done && placed(&m));
}

/// Where the prior holds more than a sixteenth of a coordinate the rows
/// touch, the start stays open, though the levels are placed and the replay
/// passes.
#[test]
fn the_start_waits_for_the_priors_share() {
    let mut m = roomy(10.0, 1_000_000);
    let mut s = Stream::new(1, 1.0 / 3.0);
    s.run_to(&mut m, 128);
    assert!(m.start.replayed && placed(&m));
    assert!(!m.start.done);
}

/// A slope no row moves (its feature 0 throughout) is not held to the
/// prior's share, and the start commits without it.
#[test]
fn a_slope_no_row_touches_does_not_hold_the_start() {
    let mut m = roomy(DEFAULT_ORDINAL_RIDGE, 1_000_000);
    let mut s = Stream {
        scale: 0.0,
        ..Stream::new(1, 1.0 / 3.0)
    };
    s.run_to(&mut m, 128);
    assert!(m.start.done);
    assert_eq!(m.params[2], 0.0);
}

/// The rules are the leverages' settling and each touched coordinate's prior
/// share `(H⁻¹ P)_ee` at most `H_CUT`, `H = G + P`, computed here by an LU
/// inverse, over priors with couplings (a top-up at large ridges) and
/// information of many sizes.
#[test]
fn the_rules_hold_each_coordinates_prior_share() {
    let n = 200;
    let rows: Vec<f64> = (0..n)
        .flat_map(|i| {
            let x = ((i * 37) % 101) as f64 / 50.0 - 1.0;
            [x, (i % 3) as f64, 1.0, 1.0]
        })
        .collect();
    let v = vec![1.0; n];
    let params = [-0.7, 0.2_f64.ln_1p(), 0.3];
    let (mut yes, mut no) = (0, 0);
    for kappa in [
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 9.0],
        [0.0, 40.0, 0.0],
        [20.0, 20.0, 20.0],
    ] {
        for step in 0..60 {
            let scale = 0.5 * 1.15_f64.powi(step);
            let prob = Problem {
                link: OrdinalLink::Logit,
                q: 2,
                k: 1,
                offset: false,
                rows: &rows,
                width: 4,
                v: &v,
                prior: Prior {
                    kappa: &kappa,
                    rows: 3.0,
                    mean: &[0.1],
                    offset: 0.0,
                    ridge: &[0.8],
                    age: 1.0,
                },
                frozen: None,
            };
            let gram = [2.0, 0.6, 1.5, -0.4, 0.3, 1.0].map(|g| g * scale);
            let fitted = fit::Fitted {
                params: params.to_vec(),
                gram: gram.to_vec(),
                passes: 1,
                converged: true,
            };
            let (h, p) = Ordinal::info_at(&prob, &fitted);
            let mut l = Vec::new();
            assert!(fit::factor(&h, 3, &mut l));
            let lev = leverage(&prob, &fitted.params, &l).unwrap();
            if !lev.settled(n) {
                continue;
            }
            let full = |a: &[f64]| -> Vec<f64> {
                (0..9)
                    .map(|e| a[at((e / 3).max(e % 3), (e / 3).min(e % 3))])
                    .collect()
            };
            let (inv, prior) = (crate::oracle::inverse(&full(&h)), full(&p));
            let want = (0..3).all(|e| {
                (0..3)
                    .map(|j| inv[3 * e + j] * prior[3 * j + e])
                    .sum::<f64>()
                    <= refit_rule::H_CUT
            });
            let m = Ordinal::new(OrdinalCfg::default()).unwrap();
            assert_eq!(m.settled_rules(&prob, &fitted), want, "{kappa:?} {scale}");
            if want {
                yes += 1;
            } else {
                no += 1;
            }
        }
    }
    assert!(yes > 30 && no > 30, "{yes} {no}");
}

/// At its room, between doublings, a try whose last replay passed commits the
/// batch fit on its rows: the recursion takes it over, whatever the other
/// rules read.
#[test]
fn the_room_commits_the_batch_fit_to_the_recursion() {
    // Room for 100 rows of 4 numbers: the start commits there, between its
    // tries at 64 and 128.
    let mut m = roomy(DEFAULT_ORDINAL_RIDGE, 8 * 4 * 100);
    let mut s = Stream::new(3, 1.0 / 3.0);
    s.run_to(&mut m, 64);
    assert!(!m.start.done && m.start.replayed, "open at 64");
    while !m.start.done {
        s.row_of(&mut m);
    }
    assert_eq!((m.start.learned, m.start.tried), (100, 64));
    // The batch fit installed: the recursion reads its prior at that fit.
    assert_eq!(m.step_at, m.params);
}
