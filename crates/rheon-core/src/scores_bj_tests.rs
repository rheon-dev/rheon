//! Batch BJ: the streaming scores against their definitions.
//!
//! Every expected value here is computed from the definition written out in
//! the test (the check function, the log loss, the Winkler score, and the
//! decayed weighted mean `Σ d_i w_i s_i / Σ d_i w_i`, `d_i` the product of
//! the decay factors of the later rows), never by calling the code under test.

use super::*;

/// `m = Σ d_i w_i s_i / Σ d_i w_i` and `Σ d_i w_i` over the rows so far. A row
/// of weight 0 is not there; a row with no score (`None`) decays both sums and
/// adds nothing.
#[derive(Default, Clone)]
struct Mean {
    num: f64,
    den: f64,
}

impl Mean {
    fn row(&mut self, lam: f64, w: f64, s: Option<f64>) {
        if w == 0.0 {
            return;
        }
        self.num *= lam;
        self.den *= lam;
        if let Some(s) = s {
            self.num += w * s;
            self.den += w;
        }
    }

    fn mean(&self) -> f64 {
        self.num / self.den
    }
}

fn close(got: Option<f64>, want: f64) {
    let got = got.expect("a score after a scored row");
    assert!(
        (got - want).abs() <= 1e-13 * want.abs().max(1.0),
        "got {got}, want {want}"
    );
}

/// The check function: `q (y − p)` where the forecast is under the value,
/// `(1 − q) (p − y)` where it is over, and 0 at an exact forecast.
#[test]
fn pinball_loss_charges_q_below_the_value_and_one_less_q_above_it() {
    for (y, p, q, want) in [
        (3.0, 1.0, 0.1, 0.2),
        (1.0, 3.0, 0.1, 1.8),
        (3.0, 1.0, 0.75, 1.5),
        (1.0, 3.0, 0.75, 0.5),
        (-2.0, 2.0, 0.25, 3.0),
        (5.0, 5.0, 0.3, 0.0),
    ] {
        let got = pinball_loss(y, p, q);
        assert!(
            (got - want).abs() < 1e-15,
            "y {y} p {p} q {q}: {got} != {want}"
        );
    }
}

/// `−(y ln p + (1 − y) ln(1 − p))`, a fractional target included, `p` held
/// inside `[ε, 1 − ε]`.
#[test]
fn log_loss_is_the_negative_log_likelihood_of_the_clipped_probability() {
    let eps = f64::EPSILON;
    for (y, p, pc) in [
        (1.0, 0.25, 0.25),
        (0.0, 0.25, 0.25),
        (0.3, 0.6, 0.6),
        (0.7, 0.9, 0.9),
        (1.0, -3.0, eps),
        (0.0, 7.0, 1.0 - eps),
        (1.0, 1.0, 1.0 - eps),
        (0.0, 0.0, eps),
    ] {
        let want: f64 = -(y * f64::ln(pc) + (1.0 - y) * f64::ln(1.0 - pc));
        let got = binary_log_loss(y, p);
        assert!(
            (got - want).abs() <= 1e-15 * want.abs().max(1.0),
            "y {y} p {p}: {got} != {want}"
        );
    }
}

/// Width `u − l` of the un-crossed bounds, and the Winkler score that adds
/// `2/α` times the distance by which the value misses them.
#[test]
fn winkler_adds_two_over_alpha_per_unit_missed() {
    // (y, lo, hi, alpha, width, winkler)
    for (y, lo, hi, a, width, winkler) in [
        (2.0, 1.0, 4.0, 0.25, 3.0, 3.0),
        (0.0, 1.0, 4.0, 0.25, 3.0, 11.0),
        (6.0, 1.0, 4.0, 0.25, 3.0, 19.0),
        (6.0, 4.0, 1.0, 0.25, 3.0, 19.0),
        (4.0, 1.0, 4.0, 0.25, 3.0, 3.0),
        (1.0, 1.0, 4.0, 0.25, 3.0, 3.0),
        (3.0, 2.0, 2.0, 0.5, 0.0, 4.0),
    ] {
        assert_eq!(
            interval_width_winkler(y, lo, hi, a),
            (width, winkler),
            "y {y} [{lo}, {hi}] at {a}"
        );
    }
}

/// `(pred, y, lam, w)`: probabilities and 0/1 targets, so all three scores
/// are defined on every row.
const ROWS: [(f64, f64, f64, f64); 9] = [
    (0.2, 0.0, 1.0, 1.0),
    (0.8, 1.0, 0.9, 2.0),
    (0.4, 0.0, 0.8, 0.5),
    (0.9, 1.0, 0.95, 0.0),
    (0.55, 1.0, 0.85, 1.5),
    (0.3, 1.0, 0.7, 1.0),
    (0.65, 0.0, 1.0, 3.0),
    (0.1, 0.0, 0.0, 1.0),
    (0.7, 1.0, 0.6, 2.5),
];

const LEVELS: [f64; 3] = [0.1, 0.5, 0.8];

fn check(q: f64, y: f64, p: f64) -> f64 {
    if y >= p {
        q * (y - p)
    } else {
        (1.0 - q) * (p - y)
    }
}

/// Every score is the decayed weighted mean of its row loss, before the first
/// row, after each row and through a decay of 0 (which forgets all).
#[test]
fn each_score_is_the_decayed_weighted_mean_of_its_row_loss() {
    let mut s = SlotScores::new(true, &LEVELS, true);
    assert_eq!(s.pinball_levels(), LEVELS);
    assert_eq!(s.weight(), 0.0);
    assert_eq!(s.mae(), None);
    assert_eq!(s.log_loss(), None);
    for i in 0..LEVELS.len() {
        assert_eq!(s.pinball(i), None);
    }
    let (mut mae, mut ll) = (Mean::default(), Mean::default());
    let mut pin = [Mean::default(), Mean::default(), Mean::default()];
    for (k, &(p, y, lam, w)) in ROWS.iter().enumerate() {
        s.update(p, y, lam, w);
        mae.row(lam, w, Some((y - p).abs()));
        ll.row(lam, w, Some(-(y * p.ln() + (1.0 - y) * (1.0 - p).ln())));
        for (m, &q) in pin.iter_mut().zip(&LEVELS) {
            m.row(lam, w, Some(check(q, y, p)));
        }
        assert!((s.weight() - mae.den).abs() < 1e-14, "row {k}");
        close(s.mae(), mae.mean());
        close(s.log_loss(), ll.mean());
        for (i, m) in pin.iter().enumerate() {
            close(s.pinball(i), m.mean());
        }
        assert_eq!(s.pinball(LEVELS.len()), None, "no such level");
    }
}

/// A score that stays at one value reads exactly that value: the mean form
/// does not round a constant.
#[test]
fn a_constant_loss_reads_back_exactly() {
    let mut s = SlotScores::new(true, &[0.5], true);
    let mut iv = SlotIntervalScores::new(&[0.8], true, true);
    let weights = [1.0, 1.0 / 3.0, 0.7, 2.9, 0.1, 1.0 / 7.0];
    for (i, &w) in weights.iter().cycle().take(60).enumerate() {
        let lam = if i % 2 == 0 { 0.99 } else { 0.9 };
        s.update(0.3, 1.0, lam, w);
        iv.update_level(0, 0.5, 0.1, 0.4, lam, w);
        assert_eq!(s.mae(), Some(1.0 - 0.3), "row {i}");
        assert_eq!(s.pinball(0), Some(0.5 * (1.0 - 0.3)));
        assert_eq!(s.log_loss(), Some(-libm::log(0.3)));
        assert_eq!(iv.width(0), Some(0.4 - 0.1));
    }
}

/// An accumulator that asks for one score holds that one alone.
#[test]
fn a_score_not_asked_for_is_never_read() {
    let mut mae = SlotScores::new(true, &[], false);
    let mut ll = SlotScores::new(false, &[], true);
    let mut pin = SlotScores::new(false, &[0.5], false);
    for s in [&mut mae, &mut ll, &mut pin] {
        s.update(0.25, 1.0, 1.0, 2.0);
        assert_eq!(s.weight(), 2.0);
    }
    assert_eq!(
        (mae.mae(), mae.log_loss(), mae.pinball(0)),
        (Some(0.75), None, None)
    );
    assert_eq!(
        (ll.mae(), ll.log_loss(), ll.pinball(0)),
        (None, Some(-libm::log(0.25)), None)
    );
    assert_eq!(
        (pin.mae(), pin.log_loss(), pin.pinball(0)),
        (None, None, Some(0.375))
    );
}

/// A reset forgets every mean and the weight, and keeps what is scored: the
/// accumulator then equals a fresh one and scores as it does.
#[test]
fn a_reset_accumulator_is_a_fresh_one() {
    let mut s = SlotScores::new(true, &LEVELS, true);
    for &(p, y, lam, w) in &ROWS {
        s.update(p, y, lam, w);
    }
    s.reset();
    assert_eq!(s, SlotScores::new(true, &LEVELS, true));
    assert_eq!((s.weight(), s.mae(), s.log_loss()), (0.0, None, None));

    let mut iv = SlotIntervalScores::new(&[0.8, 0.9], true, true);
    iv.update_level(0, 3.0, 0.0, 1.0, 1.0, 1.0);
    iv.update_level(1, 3.0, 0.0, 1.0, 1.0, 1.0);
    iv.reset();
    assert_eq!(iv, SlotIntervalScores::new(&[0.8, 0.9], true, true));
    for li in 0..2 {
        assert_eq!((iv.width(li), iv.winkler(li)), (None, None));
    }
}

/// A weight of 0, and one that is not a positive finite number, is no row: the
/// weight does not decay and no mean moves, on a fresh accumulator and on one
/// with rows.
#[test]
fn a_row_of_no_weight_changes_nothing() {
    let mut used = SlotScores::new(true, &[0.5], true);
    used.update(0.4, 1.0, 1.0, 3.0);
    let fresh = SlotScores::new(true, &[0.5], true);
    let mut iused = SlotIntervalScores::new(&[0.8], true, true);
    iused.update_level(0, 2.0, 0.0, 1.0, 1.0, 3.0);
    let ifresh = SlotIntervalScores::new(&[0.8], true, true);
    for w in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for base in [&used, &fresh] {
            let mut s = base.clone();
            s.update(0.9, 0.0, 0.5, w);
            assert_eq!(&s, base, "weight {w}");
        }
        for base in [&iused, &ifresh] {
            let mut s = base.clone();
            s.update_level(0, 9.0, 0.0, 5.0, 0.5, w);
            assert_eq!(&s, base, "weight {w}");
        }
    }
}

/// An accumulator with weight 3 and every score set.
fn three(mae: bool, pin: &[f64], ll: bool) -> SlotScores {
    let mut s = SlotScores::new(mae, pin, ll);
    s.update(0.4, 1.0, 1.0, 3.0);
    s
}

/// The row decays the weight by `lam` and moves no mean.
fn assert_aged(mut s: SlotScores, pred: f64, y: f64) {
    let before = s.clone();
    s.update(pred, y, 0.5, 1.0);
    let mut want = before;
    want.w = 1.5;
    assert_eq!(s, want, "pred {pred}, y {y}");
}

/// A row with no forecast or no target, or one whose loss is past the doubles,
/// ages the weight and scores nothing, whichever score it breaks.
#[test]
fn a_row_with_no_finite_loss_ages_the_weight_alone() {
    let all = || three(true, &[0.5], true);
    for (pred, y) in [
        (f64::NAN, 1.0),
        (0.5, f64::NAN),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, 0.0),
        (0.5, f64::INFINITY),
        (-1e308, 1e308),
    ] {
        assert_aged(all(), pred, y);
    }
    // The log loss clips an infinite forecast to a finite probability, so only
    // the forecast's own check keeps it out.
    assert_aged(three(false, &[], true), f64::INFINITY, 1.0);
    // Each score's own overflow, with that score alone.
    assert_aged(three(true, &[], false), -1e308, 1e308);
    assert_aged(three(false, &[0.5], false), -1e308, 1e308);
    // The log loss alone breaks at no finite target: a label is scored as the
    // end of [0, 1] it is learned as.
    let (mut huge, mut one) = (three(false, &[], true), three(false, &[], true));
    huge.update(0.9, 1e308, 0.5, 1.0);
    one.update(0.9, 1.0, 0.5, 1.0);
    assert_eq!(huge, one);
}

/// A residual that is finite is scored however large the forecast and the
/// target are, and whatever their ratio.
#[test]
fn a_finite_residual_is_scored_at_any_size() {
    let mut s = SlotScores::new(false, &[0.5], false);
    s.update(1e308, 1e308, 1.0, 1.0);
    assert_eq!((s.weight(), s.pinball(0)), (1.0, Some(0.0)));
    let mut s = SlotScores::new(false, &[0.5], false);
    s.update(0.0, 1.0, 1.0, 1.0);
    assert_eq!((s.weight(), s.pinball(0)), (1.0, Some(0.5)));
}

/// A weight sum past the doubles is refused: the weight decays and no mean
/// moves.
#[test]
fn a_weight_sum_past_the_doubles_is_refused() {
    let big = 1.7e308;
    let mut s = SlotScores::new(true, &[0.5], true);
    s.update(0.4, 1.0, 1.0, big);
    let mut want = s.clone();
    want.w = 0.9 * big;
    s.update(0.9, 0.0, 0.9, big);
    assert_eq!(s, want);

    let mut iv = SlotIntervalScores::new(&[0.8], true, true);
    iv.update_level(0, 2.0, 0.0, 1.0, 1.0, big);
    let mut want = iv.clone();
    want.w[0] = 0.9 * big;
    iv.update_level(0, 9.0, 0.0, 5.0, 0.9, big);
    assert_eq!(iv, want);
}

/// Each level's width and Winkler score are the decayed weighted means of the
/// row values at that level's own `α = 1 − coverage`, each level with its own
/// weight.
#[test]
fn each_level_means_its_own_width_and_winkler_score() {
    let cov = [0.8, 0.9];
    let mut iv = SlotIntervalScores::new(&cov, true, true);
    assert_eq!(iv.n_levels(), 2);
    assert_eq!(SlotIntervalScores::new(&[0.5], true, true).n_levels(), 1);
    assert_eq!(SlotIntervalScores::new(&[], true, true).n_levels(), 0);
    for li in 0..3 {
        assert_eq!((iv.width(li), iv.winkler(li)), (None, None), "no row yet");
    }
    // (level, y, lo, hi, lam, w)
    let rows = [
        (0, 2.0, 1.0, 3.0, 1.0, 1.0),
        (0, 5.0, 1.0, 3.0, 0.9, 2.0),
        (1, -1.0, 0.0, 4.0, 0.8, 1.0),
        (1, 6.0, 5.0, 2.0, 0.7, 0.5),
        (0, 0.0, 2.0, 2.5, 0.6, 1.5),
        (1, 1.0, 0.0, 9.0, 0.0, 1.0),
        (1, 8.0, 0.0, 9.5, 0.5, 2.0),
    ];
    let mut width = [Mean::default(), Mean::default()];
    let mut wink = [Mean::default(), Mean::default()];
    for (li, y, lo, hi, lam, w) in rows {
        iv.update_level(li, y, lo, hi, lam, w);
        let (l, u) = (f64::min(lo, hi), f64::max(lo, hi));
        let miss = f64::max(l - y, 0.0) + f64::max(y - u, 0.0);
        width[li].row(lam, w, Some(u - l));
        wink[li].row(lam, w, Some(u - l + 2.0 / (1.0 - cov[li]) * miss));
        close(iv.width(li), width[li].mean());
        close(iv.winkler(li), wink[li].mean());
        assert_eq!((iv.width(2), iv.winkler(2)), (None, None), "no such level");
    }
}

/// An interval accumulator with weight 3 at its one level.
fn iv3(width: bool, winkler: bool) -> SlotIntervalScores {
    let mut s = SlotIntervalScores::new(&[0.8], width, winkler);
    s.update_level(0, 2.0, 0.0, 1.0, 1.0, 3.0);
    s
}

fn assert_level_aged(mut s: SlotIntervalScores, y: f64, lo: f64, hi: f64) {
    let mut want = s.clone();
    want.w[0] = 1.5;
    s.update_level(0, y, lo, hi, 0.5, 1.0);
    assert_eq!(s, want, "y {y}, [{lo}, {hi}]");
}

/// A row with no target or no shown interval ages the level's weight and
/// scores nothing, as does a width past the doubles, or a Winkler score past
/// them where one is kept.
#[test]
fn a_row_with_no_finite_interval_score_ages_the_level_alone() {
    for (w, k) in [(true, false), (false, true), (true, true)] {
        // A target that is not finite, which the width alone does not read.
        assert_level_aged(iv3(w, k), f64::NAN, 0.0, 1.0);
        assert_level_aged(iv3(w, k), f64::INFINITY, 0.0, 1.0);
        assert_level_aged(iv3(w, k), 0.5, f64::NAN, 1.0);
        assert_level_aged(iv3(w, k), 0.5, 0.0, f64::NAN);
        assert_level_aged(iv3(w, k), 0.5, f64::NEG_INFINITY, 1.0);
        assert_level_aged(iv3(w, k), 0.5, 0.0, f64::INFINITY);
        // A width past the doubles.
        assert_level_aged(iv3(w, k), 0.0, -1e308, 1e308);
    }
    // A Winkler score past them, its width finite: refused where it is kept.
    assert_level_aged(iv3(false, true), 1e308, 0.0, 1.0);
    assert_level_aged(iv3(true, true), 1e308, 0.0, 1.0);
    // Where only the width is kept, the row has a width to score.
    let mut s = iv3(true, false);
    s.update_level(0, 1e308, 0.0, 4.0, 1.0, 1.0);
    assert_eq!(s.w[0], 4.0);
    assert_eq!(s.width(0), Some((3.0 * 1.0 + 4.0) / 4.0));
}

/// A saved accumulator is taken back only as the spec's own: the same scores,
/// levels and lengths, with a finite weight of 0 or more and finite means of 0
/// or more.
#[test]
fn a_score_state_of_another_shape_or_a_broken_value_is_refused() {
    let fresh = || SlotScores::new(true, &[0.5, 0.9], true);
    let used = {
        let mut s = fresh();
        s.update(0.4, 1.0, 1.0, 1.0);
        s
    };
    assert!(fresh().matches_shape(&fresh()), "zeros are a state");
    assert!(used.matches_shape(&fresh()));
    let without = |mae: bool, pin: &[f64], ll: bool| SlotScores::new(mae, pin, ll);
    for other in [
        without(false, &[0.5, 0.9], true),
        without(true, &[0.5, 0.9], false),
        without(true, &[0.5], true),
        without(true, &[0.5, 0.8], true),
    ] {
        assert!(!other.matches_shape(&fresh()), "{other:?}");
        assert!(!fresh().matches_shape(&other), "{other:?}");
    }
    let broken = |edit: &dyn Fn(&mut SlotScores)| {
        let mut s = used.clone();
        edit(&mut s);
        assert!(!s.matches_shape(&fresh()), "{s:?}");
    };
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        broken(&|s| s.w = bad);
        broken(&|s| s.mae = Some(bad));
        broken(&|s| s.pinball[0] = bad);
        broken(&|s| s.pinball[1] = bad);
    }
    // A log loss below 0 is a label past 1 that an earlier release scored.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        broken(&|s| s.log_loss = Some(bad));
    }
    // Fewer or more means than levels.
    broken(&|s| {
        s.pinball.pop();
    });
    broken(&|s| s.pinball.push(0.0));
}

/// As above, for the interval scores, level by level.
#[test]
fn an_interval_state_of_another_shape_or_a_broken_value_is_refused() {
    let new = |cov: &[f64], w: bool, k: bool| SlotIntervalScores::new(cov, w, k);
    let fresh = || new(&[0.8, 0.9], true, true);
    let used = {
        let mut s = fresh();
        s.update_level(0, 2.0, 0.0, 1.0, 1.0, 1.0);
        s.update_level(1, 2.0, 0.0, 1.0, 1.0, 1.0);
        s
    };
    assert!(fresh().matches_shape(&fresh()), "zeros are a state");
    assert!(used.matches_shape(&fresh()));
    for other in [
        new(&[0.8], true, true),
        new(&[0.8, 0.95], true, true),
        new(&[0.8, 0.9], false, true),
        new(&[0.8, 0.9], true, false),
    ] {
        assert!(!other.matches_shape(&fresh()), "{other:?}");
        assert!(!fresh().matches_shape(&other), "{other:?}");
    }
    let broken = |edit: &dyn Fn(&mut SlotIntervalScores)| {
        let mut s = used.clone();
        edit(&mut s);
        assert!(!s.matches_shape(&fresh()), "{s:?}");
    };
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        broken(&|s| s.w[1] = bad);
        broken(&|s| s.width[1] = bad);
        broken(&|s| s.winkler[1] = bad);
    }
    for extend in [false, true] {
        let resize = |v: &mut Vec<f64>| {
            if extend {
                v.push(0.0);
            } else {
                v.pop();
            }
        };
        broken(&|s| resize(&mut s.w));
        broken(&|s| resize(&mut s.width));
        broken(&|s| resize(&mut s.winkler));
    }
}
