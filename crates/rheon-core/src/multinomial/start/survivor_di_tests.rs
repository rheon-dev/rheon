//! Tests that hold behaviour a mutation run found no other test holding:
//! the trait's small answers, the level rule, a damaged state, the start's
//! schedule, its batch try, its slide, its renormalization, and the
//! leverages it reads.

use super::super::fit::{Fitted, Problem};
use super::super::*;
use super::*;
use crate::model::OnlineModel;
use crate::{ModelState, oracle};

fn model(k: usize, nc: usize, decay: Decay, cap_rows: Option<u64>) -> Multinomial {
    let wd = k as u64 + 3;
    Multinomial::new(MultinomialCfg {
        n_features: k,
        n_classes: nc,
        decay,
        max_state_bytes: cap_rows.map(|r| 8 * wd * r),
        ..MultinomialCfg::default()
    })
    .unwrap()
}

/// A stream of one feature with a strong signal between two classes, told
/// apart from the batch fit's cold start by Newton's method.
fn signal(i: usize) -> (f64, f64) {
    let x = ((i * 37) % 23) as f64 / 4.0 - 2.75;
    let y = f64::from(u8::from(x > 0.4) ^ u8::from((i * 11).is_multiple_of(7)));
    (x, y)
}

fn feed(m: &mut Multinomial, from: usize, to: usize) {
    for i in from..to {
        let (x, y) = signal(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
}

/// The counts a model reports of itself: one label column, its own features
/// and an output for the class and one a probability.
#[test]
fn a_model_counts_its_targets_features_and_outputs() {
    let mut m = model(3, 4, Decay::Halflife(f64::INFINITY), None);
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_features(), 3);
    assert_eq!(m.n_outputs(), 5, "the class and four probabilities");
    let step = m.step(&[0.1, 0.2, 0.3], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(step.pred.len(), m.n_outputs());
}

/// The label's weight is the one target's `n_eff`: the rows that carried a
/// class, decayed, apart from the weight of every row.
#[test]
fn the_one_targets_weight_is_the_labelled_rows() {
    let mut m = model(1, 2, Decay::Lam(0.5), None);
    m.step(&[1.0], &[Some(1.0)], 1.0, 2.0);
    m.step(&[1.0], &[None], 1.0, 3.0);
    // Two rows of age 1 apart: the first halves once; the second carries no
    // class.
    let mut out = vec![9.0, 9.0];
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, vec![1.0]);
    assert_eq!(m.n_eff(), 4.0);
}

/// The default floor's Kish size of the labelled rows is off until asked for,
/// and then is `(Σw)²/Σw²` of those rows.
#[test]
fn the_kish_size_is_kept_only_where_asked_for_and_reads_the_labelled_rows() {
    let mut m = model(1, 2, Decay::Halflife(f64::INFINITY), None);
    let mut out = vec![7.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out));
    assert!(out.is_empty());

    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    for w in [2.0, 1.0, 1.0] {
        m.step(&[0.5], &[Some(1.0)], 1.0, w);
    }
    m.step(&[0.5], &[None], 1.0, 5.0);
    let mut out = Vec::new();
    assert!(m.target_kish_into(&mut out));
    // (2 + 1 + 1)^2 / (4 + 1 + 1).
    assert_eq!(out.len(), 1);
    assert!((out[0] - 16.0 / 6.0).abs() < 1e-12, "{out:?}");

    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out));
}

/// The grown state is the start's buffer, `k + 3` numbers a row, and, once a
/// batch fit is installed, the factor the gate keeps: none for a fresh model,
/// the rows alone before the first try, both while the start runs, the factor
/// alone once it has committed.
#[test]
fn the_grown_bytes_are_the_buffer_and_the_kept_factor() {
    let mut m = model(1, 2, Decay::Halflife(f64::INFINITY), None);
    assert_eq!(m.grown_bytes(), Some(0));
    feed(&mut m, 0, 10);
    assert!(!m.start.installed);
    assert_eq!(m.grown_bytes(), Some(8 * 4 * 10));
    m.work.hook.replay_refused = true;
    feed(&mut m, 10, 20);
    assert!(m.start.installed && !m.start.done);
    // At `f = 2`, `C = 2`: the factor's `f²` and `f`, three `f × 1` buffers
    // and 14 numbers of second-order scratch, 26 numbers of 8 bytes, and no
    // Cholesky scratch below order 80.
    let factor = m.factor_bytes();
    assert_eq!(factor, 208);
    assert_eq!(m.grown_bytes(), Some(8 * 4 * 20 + factor));
    m.work.hook.replay_refused = false;
    for i in 20..2000 {
        feed(&mut m, i, i + 1);
        if m.start.done {
            break;
        }
    }
    assert!(m.start.done, "the start never committed");
    assert_eq!(m.buffered(), 0);
    assert_eq!(m.grown_bytes(), Some(factor));
}

/// The cap a bank sets is the cap the buffer's room is read from.
#[test]
fn the_state_cap_set_is_the_cap_the_room_is_read_from() {
    let mut m = model(1, 2, Decay::Halflife(f64::INFINITY), None);
    m.set_state_cap(Some(8 * 4 * 50));
    assert_eq!(m.cfg().max_state_bytes, Some(1600));
    assert_eq!(m.cfg().room_rows(), 50);
    m.set_state_cap(None);
    assert_eq!(m.cfg().max_state_bytes, None);
}

/// The level rule, `1/(n − ½) + 1/(N − n − ½) ≤ cut²` on each class's
/// effective count `n` of `N`, at the boundary in closed form: two even
/// classes of `n` meet `1/4` exactly at `n = 32.5`, where `2/32 = 1/16`,
/// and no factor on every weight moves `n`.
#[test]
fn the_level_rule_holds_each_class_to_its_cut_at_the_boundary() {
    // Weights of 1: `Σw² = 2n`.
    for (n, placed) in [(33.0, true), (32.5, true), (32.25, false), (32.0, false)] {
        assert_eq!(levels_placed(&[n, n], 2.0 * n, 0.25), placed, "{n}");
        // Weights of 4: `class_w` and `Σw²` scale, `n` does not.
        let (w, w2) = (4.0 * n, 16.0 * 2.0 * n);
        assert_eq!(levels_placed(&[w, w], w2, 0.25), placed, "4 {n}");
    }
    // A minority class of 17 rows of 520: `1/16.5 + 1/502.5` is past `1/16`.
    assert!(!levels_placed(&[17.0, 503.0], 520.0, 0.25));
    assert!(!levels_placed(&[503.0, 17.0], 520.0, 0.25));
    // `1/1.5 + 1/1.5` against a cut of 1 and of 2.
    assert!(!levels_placed(&[2.0, 2.0], 4.0, 1.0));
    assert!(levels_placed(&[2.0, 2.0], 4.0, 2.0));
}

/// A class of half a row (`n = ½`, where `1/(n − ½)` has no value) is never
/// placed, not even under a limit of no size (`max_se = inf`).
#[test]
fn a_class_of_half_a_row_is_never_placed_even_with_no_limit() {
    // `N = 21 · 21/42 = 10.5` rows, the first class half a row of them.
    assert!(!levels_placed(&[1.0, 10.0, 10.0], 42.0, f64::INFINITY));
    // Just over half a row, the same stream is placed under no limit.
    assert!(levels_placed(&[1.25, 10.0, 10.0], 42.0, f64::INFINITY));
}

/// Every running sum of a state is held to the range a stream writes, one at
/// a time: a state in which any one of them is out of it is refused.
#[test]
fn each_running_sum_is_held_to_its_range_on_its_own() {
    let mut base = model(1, 2, Decay::Halflife(100.0), None);
    base.work.hook.replay_refused = true;
    feed(&mut base, 0, 20);
    assert!(!base.step_at.is_empty());
    base.start.frozen = 1;
    base.start.frozen_info = vec![1.0; 3];
    base.start.frozen_score = vec![1.0; 2];
    assert!(base.check_restored().is_ok());
    type Damage = fn(&mut Multinomial);
    let damages: [(&str, Damage); 19] = [
        ("params", |m| m.params[0] = f64::NAN),
        ("info", |m| m.info[0] = f64::INFINITY),
        ("step_at", |m| m.step_at[0] = f64::NAN),
        ("mean", |m| m.mean[0] = f64::NAN),
        ("spread", |m| m.spread[0] = -1.0),
        ("class_w", |m| m.class_w[0] = -1.0),
        ("class_w2", |m| m.class_w2 = -1.0),
        ("w_d2", |m| m.w_d2 = -1.0),
        ("w_sum", |m| m.w_sum = -1.0),
        ("w_label", |m| m.w_label = -1.0),
        ("pull", |m| m.pull = 1.5),
        ("ridge_age", |m| m.ridge_age = 1.5),
        ("decay below 0", |m| m.start.decay = -1.0),
        ("decay infinite", |m| m.start.decay = f64::INFINITY),
        ("decay_tried", |m| m.start.decay_tried = 0.0),
        ("decay_mid", |m| m.start.decay_mid = f64::NAN),
        ("frozen_info", |m| m.start.frozen_info[0] = f64::NAN),
        ("frozen_score", |m| {
            m.start.frozen_score[0] = f64::INFINITY;
        }),
        ("rows", |m| m.start.rows[0] = f64::NAN),
    ];
    for (name, damage) in damages {
        let mut m = base.clone();
        damage(&mut m);
        let state = State::new(ModelState::Multinomial(Box::new(m.clone())));
        assert!(m.check_restored().is_err(), "{name}");
        assert!(Multinomial::restore(&state).is_err(), "{name} restored");
    }
}

/// The start tries at `max(2 f, 16)` learned rows and at each doubling from
/// there, and only there: the buffer holds every row, the room is not reached,
/// and the plateau's midway product is the decay at the row midway from the
/// last try to the next, 1 before the first try.
#[test]
fn the_start_tries_at_each_doubling_and_keeps_the_midway_decay() {
    let half_life = 1000.0;
    let mut m = model(1, 2, Decay::Halflife(half_life), None);
    m.work.hook.replay_refused = true;
    let lam = |rows: f64| 0.5f64.powf(rows / half_life);
    for i in 0..70 {
        feed(&mut m, i, i + 1);
        let n = i + 1;
        let tried = match n {
            0..=15 => 0,
            16..=31 => 16,
            32..=63 => 32,
            _ => 64,
        };
        assert_eq!(m.start.tried, tried, "after {n} rows");
        // The row midway from a try at `t` to the next is row `t + t / 2`,
        // counted from 0, at whose arrival the product is `lam^(t + t/2 + 1)`.
        let mid = match i {
            0..=23 => 1.0,
            24..=47 => lam(25.0),
            _ => lam(49.0),
        };
        assert!(
            (m.start.decay_mid - mid).abs() < 1e-12,
            "after {n} rows: {} against {mid}",
            m.start.decay_mid
        );
        assert!(!m.start.at_room, "after {n} rows");
        assert_eq!(m.buffered() as usize, n);
        assert_eq!(m.start.frozen, 0);
    }
}

/// The plateau needs a last try to keep a share of: the first try never reads
/// it, whatever the decay's products, here the ones a renormalization leaves
/// after a fall to near `1e-299`.
#[test]
fn the_first_try_reads_no_plateau() {
    let mut m = model(1, 2, Decay::Halflife(1.0), None);
    m.work.hook.replay_refused = true;
    feed(&mut m, 0, 15);
    assert_eq!(m.start.tried, 0);
    // Every row's product at arrival the product now, so each weighs its own
    // weight; the older products are what a renormalization left.
    for r in m.start.rows.chunks_exact_mut(4) {
        r[3] = 1e-30;
    }
    m.start.decay = 1e-30;
    m.start.decay_tried = 1e299;
    m.start.decay_mid = 1e299;
    m.try_start(true, false);
    assert!(m.start.installed);
    assert!(!m.start.done);
}

/// The first try has no last try to replay against: it reads as not passed.
#[test]
fn the_first_try_replays_nothing() {
    let mut m = model(1, 2, Decay::Halflife(f64::INFINITY), None);
    feed(&mut m, 0, 16);
    assert_eq!(m.work.hook.tries.len(), 1);
    assert_eq!(m.work.hook.tries[0].0, f64::INFINITY);
    assert!(!m.start.replayed);
}

/// A try starts from the recursion's fit where that is the better start on
/// the buffered rows: started at the batch optimum it stops on its first
/// pass, where the cold start takes Newton's passes.
#[test]
fn a_try_starts_from_the_recursions_fit_where_it_is_better() {
    let mut m = model(1, 2, Decay::Halflife(f64::INFINITY), None);
    m.work.hook.replay_refused = true;
    feed(&mut m, 0, 16);
    let cold_passes = m.start.passes;
    assert!(cold_passes > 1, "{cold_passes}");
    // The same rows at the same fit again.
    m.try_start(true, false);
    assert!(m.start.installed && !m.start.done);
    assert_eq!(m.start.passes, 1);
}

/// A fit whose coefficients are not finite is not installed, whatever its
/// information reads: the model withholds and keeps its rows.
#[test]
fn a_batch_fit_that_is_not_finite_is_not_installed() {
    let mut m = model(1, 2, Decay::Halflife(f64::INFINITY), None);
    m.work.hook.nonfinite = true;
    feed(&mut m, 0, 40);
    assert!(!m.start.installed);
    assert!(m.params.iter().all(|p| *p == 0.0));
    assert_eq!(m.buffered(), 40);
    assert!(!m.predict(&[0.5], 0.0).pred.iter().any(|p| p.is_finite()));
}

/// With nothing converged to commit or freeze at, the room frees the oldest
/// quarter of its rows and holds the rest.
#[test]
fn an_unconverged_room_drops_the_oldest_quarter() {
    let mut m = model(1, 2, Decay::Halflife(f64::INFINITY), Some(40));
    assert_eq!(m.cfg.room_rows(), 40);
    m.work.hook.unconverged = true;
    feed(&mut m, 0, 40);
    assert_eq!(m.buffered(), 30);
    assert_eq!(m.start.rows.len(), 30 * 4);
    for (i, r) in m.start.rows.chunks_exact(4).enumerate() {
        let (x, y) = signal(10 + i);
        assert_eq!(&r[..3], &[x, y, 1.0], "row {i}");
    }
}

/// Every row of a decayed start weighs its weight times `lam` for each row
/// that has followed it, the frozen sums age by `lam` on every row with them.
#[test]
fn the_buffer_and_the_frozen_sums_age_by_the_rows_decay() {
    let half_life = 10.0;
    let lam = 0.5f64.powf(1.0 / half_life);
    let mut m = model(1, 2, Decay::Halflife(half_life), None);
    for i in 0..5 {
        m.step(
            &[0.3],
            &[Some(f64::from(u8::from(i % 2 == 0)))],
            1.0,
            (i + 1) as f64,
        );
    }
    for (i, v) in m.buffer_weights().iter().enumerate() {
        let want = (i + 1) as f64 * lam.powi(4 - i as i32);
        assert!((v - want).abs() < 1e-12 * want, "row {i}: {v} {want}");
    }
    m.start.frozen = 1;
    m.start.frozen_info = vec![1.0, 2.0, 3.0];
    m.start.frozen_score = vec![4.0, -5.0];
    m.step(&[0.3], &[None], 1.0, 1.0);
    for (have, was) in m.start.frozen_info.iter().zip([1.0, 2.0, 3.0]) {
        assert!((have - lam * was).abs() < 1e-12, "{have} {was}");
    }
    for (have, was) in m.start.frozen_score.iter().zip([4.0, -5.0]) {
        assert!((have - lam * was).abs() < 1e-12, "{have} {was}");
    }
}

/// The cold start: no slopes, and the intercepts at the classes' log shares,
/// each class's weight held at its floor `R m / C`, centred; no start at all
/// without intercepts.
#[test]
fn the_cold_start_is_the_log_shares_at_their_floors() {
    let cfg = MultinomialCfg {
        n_features: 2,
        n_classes: 3,
        ridge: 6.0,
        ..MultinomialCfg::default()
    };
    let mut m = Multinomial::new(cfg.clone()).unwrap();
    // Classes 0, 1, 2 hold weights 0.5, 5 and 12; the rows' own weights in
    // the buffer are not what a try weighs them by.
    let rows: [(usize, f64); 4] = [(0, 0.5), (1, 5.0), (2, 4.0), (2, 8.0)];
    let mut v = Vec::new();
    for &(c, w) in &rows {
        m.start
            .rows
            .extend_from_slice(&[1.0, -1.0, c as f64, 100.0, 1.0]);
        v.push(w);
    }
    // `R m = 6 · 1.5 = 9`, a floor of 3 a class.
    let got = m.cold_start(&v, 1.5);
    let logs = [3f64.ln(), 5f64.ln(), 12f64.ln()];
    let mean = logs.iter().sum::<f64>() / 3.0;
    for c in 0..3 {
        assert!((got[3 * c] - (logs[c] - mean)).abs() < 1e-12, "{got:?}");
        assert_eq!(&got[3 * c + 1..3 * c + 3], &[0.0, 0.0], "{got:?}");
    }
    let mut none = Multinomial::new(MultinomialCfg {
        fit_intercept: false,
        ..cfg
    })
    .unwrap();
    none.start.rows.clone_from(&m.start.rows);
    assert_eq!(none.cold_start(&v, 1.5), vec![0.0; 6]);
}

/// The slide adds each row it frees, at the fit `params`, to the frozen
/// sums in the first class's frame, `G_f += v I` and `h_f += v (I θ_z + s)`,
/// `I = (diag p₋ − p₋p₋') ⊗ x̃x̃'` and `s = (1{y} − p₋) ⊗ x̃`, and drops those
/// rows, keeping the others and the earlier sums.
#[test]
fn the_slide_adds_each_row_it_frees_to_the_frozen_sums_in_the_frame() {
    let (k, nc, kt, f) = (2usize, 3usize, 3usize, 6usize);
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: k,
        n_classes: nc,
        offset: true,
        max_state_bytes: Some(8 * 8 * 20),
        ..MultinomialCfg::default()
    })
    .unwrap();
    assert_eq!(m.cfg.buffer_width(), 8);
    assert_eq!(m.cfg.room_rows(), 20);
    let row = |i: usize| -> [f64; 8] {
        let t = i as f64;
        [
            (t * 0.7).sin(),
            (t * 0.31).cos() * 1.5,
            0.1 * t.sin(),
            -0.2 * (t * 0.5).cos(),
            0.05 * t,
            (i % 3) as f64,
            1.0,
            1.0,
        ]
    };
    let made: Vec<[f64; 8]> = (0..16).map(row).collect();
    for r in &made {
        m.start.rows.extend_from_slice(r);
    }
    let v: Vec<f64> = (0..16)
        .map(|i| if i == 1 { 0.0 } else { 0.5 + 0.25 * i as f64 })
        .collect();
    let params = [0.1, -0.4, 0.2, 0.5, 0.3, -0.1, -0.6, 0.1, -0.1];
    let start_info: Vec<f64> = (0..21).map(|i| 0.01 * i as f64).collect();
    let start_score: Vec<f64> = (0..f).map(|i| 1.0 - 0.3 * i as f64).collect();
    m.start.frozen = 2;
    m.start.frozen_info.clone_from(&start_info);
    m.start.frozen_score.clone_from(&start_score);

    let beta = |c: usize, e: usize| params[c * kt + e];
    let theta: Vec<f64> = (0..f)
        .map(|i| beta(i / kt + 1, i % kt) - beta(0, i % kt))
        .collect();
    let mut info = vec![0.0; f * f];
    let mut score = vec![0.0; f];
    // 16 held of a room of 20 with a block of 4: 4 rows go.
    for i in [0, 2, 3] {
        let r = made[i];
        let xt = [1.0, r[0], r[1]];
        let z: Vec<f64> = (0..nc)
            .map(|c| (0..kt).map(|e| beta(c, e) * xt[e]).sum::<f64>() + r[k + c])
            .collect();
        let total: f64 = z.iter().map(|z| z.exp()).sum();
        let p: Vec<f64> = z.iter().map(|z| z.exp() / total).collect();
        let y = r[k + nc] as usize;
        let mut block = vec![0.0; f * f];
        for a in 0..f {
            for b in 0..f {
                let (ca, cb) = (a / kt + 1, b / kt + 1);
                let d = f64::from(u8::from(ca == cb));
                block[a * f + b] = v[i] * p[ca] * (d - p[cb]) * xt[a % kt] * xt[b % kt];
            }
        }
        for a in 0..f {
            let c = a / kt + 1;
            score[a] += v[i] * (f64::from(u8::from(c == y)) - p[c]) * xt[a % kt];
            for b in 0..f {
                info[a * f + b] += block[a * f + b];
                score[a] += block[a * f + b] * theta[b];
            }
        }
    }
    m.slide(&params, &v);
    assert_eq!(m.start.frozen, 6);
    assert_eq!(m.buffered(), 12);
    assert_eq!(&m.start.rows[..8], &made[4]);
    for a in 0..f {
        let want = start_score[a] + score[a];
        let have = m.start.frozen_score[a];
        assert!((have - want).abs() < 1e-12, "score {a}: {have} {want}");
        for b in 0..=a {
            let at = a * (a + 1) / 2 + b;
            let want = start_info[at] + info[a * f + b];
            let have = m.start.frozen_info[at];
            assert!((have - want).abs() < 1e-12, "info {a} {b}: {have} {want}");
        }
    }
}

/// A buffer whose decay product falls below `1e-150` is rescaled, every
/// arrival's product and the tries' with it; a row whose product is past
/// `1e300` of the present one is forgotten, the oldest first.
#[test]
fn a_renormalized_buffer_forgets_what_the_rescale_cannot_hold() {
    let now = 2f64.powi(-500);
    assert!(now < 1e-150);
    let above = f64::from_bits(1e300f64.to_bits() + 1);
    let held = |m: &Multinomial| -> Vec<f64> { m.start.rows.clone() };
    let mut m = model(1, 2, Decay::Halflife(1.0), None);
    for (x, r) in [(1.0, 1e301), (2.0, above), (3.0, 1e300), (4.0, 1.0)] {
        m.start.rows.extend_from_slice(&[x, 0.0, 1.0, r * now]);
    }
    m.start.decay = now;
    m.start.decay_tried = 4.0 * now;
    m.start.decay_mid = 2.0 * now;
    m.renormalize();
    assert_eq!(
        held(&m),
        vec![3.0, 0.0, 1.0, 1e300, 4.0, 0.0, 1.0, 1.0],
        "two rows go, the rest are rescaled"
    );
    assert_eq!(m.start.decay, 1.0);
    assert_eq!(m.start.decay_tried, 4.0);
    assert_eq!(m.start.decay_mid, 2.0);

    // At `1e-150` and above, nothing moves.
    for decay in [1e-150, 1.0] {
        let mut m = model(1, 2, Decay::Halflife(1.0), None);
        m.start.rows.extend_from_slice(&[1.0, 0.0, 1.0, decay]);
        m.start.decay = decay;
        m.renormalize();
        assert_eq!(m.start.decay, decay);
        assert_eq!(held(&m), vec![1.0, 0.0, 1.0, decay]);
    }
}

/// A two-class problem of one feature and no intercept, at `params = 0`, where
/// each row's `p = 1/2`, so `H = Σ v x² / 4 + ridge / 2` is exact.
struct Plain {
    rows: Vec<f64>,
    v: Vec<f64>,
    ridge: [f64; 1],
    kappa: [f64; 2],
}

impl Plain {
    fn new(n: usize, v: f64, ridge: f64) -> Self {
        Self {
            rows: [1.0, 0.0, 1.0, 1.0].repeat(n),
            v: vec![v; n],
            ridge: [ridge],
            kappa: [0.0, 0.0],
        }
    }

    fn problem(&self) -> Problem<'_> {
        Problem {
            icpt: false,
            k: 1,
            nc: 2,
            n_off: 0,
            rows: &self.rows,
            width: 4,
            v: &self.v,
            prior: Prior {
                weight: 0.0,
                kappa: &self.kappa,
                age: 1.0,
                mean: &[1.0],
                off: &[],
                ridge: &self.ridge,
            },
            s_cut: 0.5,
            frozen: None,
        }
    }

    fn fitted(&self) -> Fitted {
        Fitted {
            params: vec![0.0, 0.0],
            grams: Vec::new(),
            info: vec![self.v.iter().sum::<f64>() / 4.0],
            passes: 1,
            converged: true,
        }
    }

    fn settled(&self) -> bool {
        settled_rules(&self.problem(), &self.fitted())
    }
}

/// The prior's share of a coefficient, `P / (G + P)`, may be at most `1/16`:
/// with `P = 1` (a ridge of 2 on two classes) and `G = n/4`, `n = 60` rows
/// is exactly at it, `59` past it and `61` under it, though every leverage is
/// far under its own cut.
#[test]
fn the_priors_share_of_a_coefficient_is_held_to_its_cut() {
    assert!(!Plain::new(59, 1.0, 2.0).settled());
    assert!(Plain::new(60, 1.0, 2.0).settled());
    assert!(Plain::new(61, 1.0, 2.0).settled());
    // Far past it, where the leverages are lower still.
    assert!(!Plain::new(200, 1.0, 100.0).settled());
    // And a leverage past its cut settles nothing: two rows.
    assert!(!Plain::new(2, 1.0, 0.001).settled());
}

/// A coefficient no row moves has no information to share with the prior,
/// and is not held to the share: the rows that determine the others settle.
#[test]
fn a_coefficient_no_row_touches_is_not_held_to_the_priors_share() {
    // Two features, the second always 0: `[H^-1 P]` is 1 on it.
    let n = 61;
    let rows = [1.0, 0.0, 0.0, 1.0, 1.0].repeat(n);
    let v = vec![1.0; n];
    let (ridge, kappa) = ([2.0, 2.0], [0.0, 0.0]);
    let prob = Problem {
        icpt: false,
        k: 2,
        nc: 2,
        n_off: 0,
        rows: &rows,
        width: 5,
        v: &v,
        prior: Prior {
            weight: 0.0,
            kappa: &kappa,
            age: 1.0,
            mean: &[1.0, 0.0],
            off: &[],
            ridge: &ridge,
        },
        s_cut: 0.5,
        frozen: None,
    };
    let fitted = Fitted {
        params: vec![0.0; 4],
        grams: Vec::new(),
        info: vec![n as f64 / 4.0, 0.0, 0.0],
        passes: 1,
        converged: true,
    };
    assert!(settled_rules(&prob, &fitted));
}

/// Each row's leverage is `min(1, v tr((M ⊗ x̃x̃') H⁻¹))` in the first class's
/// frame, `M = diag p₋ − p₋p₋'`; the rules read the largest, their sum, those
/// above half the cut, and `(Σv)²/Σv²`.
#[test]
fn the_leverages_are_the_rows_traces_against_the_inverse() {
    let (kt, nc, f) = (3usize, 3usize, 6usize);
    // A symmetric positive definite `H`, strong enough that no leverage
    // reaches 1.
    let h_dense: Vec<f64> = (0..f * f)
        .map(|i| {
            let (a, b) = (i / f, i % f);
            let near = 1.0 / (1.0 + (a as f64 - b as f64).abs());
            if a == b { 6.0 + a as f64 } else { 0.5 * near }
        })
        .collect();
    let packed_h: Vec<f64> = (0..f)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .map(|(a, b)| h_dense[a * f + b])
        .collect();
    let mut l = Vec::new();
    assert!(fit::factor(&packed_h, f, &mut l));
    let inv = oracle::inverse(&h_dense);
    let params = [0.2, -0.5, 0.1, 0.6, 0.4, -0.3, -0.8, 0.1, 0.2];
    let n = 12;
    let mut rows = Vec::new();
    let mut v = Vec::new();
    for i in 0..n {
        let t = i as f64;
        rows.extend_from_slice(&[(t * 0.9).sin() * 3.0, (t * 0.4).cos(), 0.0, 1.0, 1.0]);
        v.push(if i == 3 { 0.0 } else { 0.25 * (i + 1) as f64 });
    }
    let (ridge, kappa) = ([1.0, 1.0], [0.0, 0.0, 0.0]);
    let prob = Problem {
        icpt: true,
        k: 2,
        nc,
        n_off: 0,
        rows: &rows,
        width: 5,
        v: &v,
        prior: Prior {
            weight: 0.0,
            kappa: &kappa,
            age: 1.0,
            mean: &[0.0, 0.0],
            off: &[],
            ridge: &ridge,
        },
        s_cut: 2.0 / 3.0,
        frozen: None,
    };
    let (mut h_max, mut edf, mut hi) = (0.0f64, 0.0, 0usize);
    for i in 0..n {
        let xt = [1.0, rows[5 * i], rows[5 * i + 1]];
        let z: Vec<f64> = (0..nc)
            .map(|c| (0..kt).map(|e| params[c * kt + e] * xt[e]).sum())
            .collect();
        let total: f64 = z.iter().map(|z: &f64| z.exp()).sum();
        let p: Vec<f64> = z.iter().map(|z| z.exp() / total).collect();
        let mut trace = 0.0;
        for a in 0..f {
            for b in 0..f {
                let (ca, cb) = (a / kt + 1, b / kt + 1);
                let m = p[ca] * (f64::from(u8::from(ca == cb)) - p[cb]);
                trace += m * xt[a % kt] * xt[b % kt] * inv[b * f + a];
            }
        }
        let h = (v[i] * trace).min(1.0);
        h_max = h_max.max(h);
        edf += h;
        hi += usize::from(h > 0.5 / 16.0);
    }
    assert!(hi > 0 && hi < n, "{hi}: some on each side");
    let s1: f64 = v.iter().sum();
    let s2: f64 = v.iter().map(|v| v * v).sum();
    let got = leverage(&prob, &params, &l).unwrap();
    assert!((got.h_max - h_max).abs() < 1e-12, "{} {h_max}", got.h_max);
    assert!((got.edf - edf).abs() < 1e-12, "{} {edf}", got.edf);
    assert_eq!(got.hi_count, hi);
    assert!((got.n_kish - s1 * s1 / s2).abs() < 1e-12, "{}", got.n_kish);
}

/// A leverage of exactly half the cut is not above it, and the next greater
/// is: with `H = 16` and `x̃ = 1` at two classes and `p = 1/2`, `h = v / 64`,
/// so `v = 2` sits at `1/32`.
#[test]
fn a_leverage_at_half_the_cut_is_not_counted_above_it() {
    for (v, above) in [(2.0, 0), (2.000_001, 30)] {
        let plain = Plain::new(30, v, 2.0);
        // `H = 30 v/4 + 1`, about 16 where `v = 2`: given, not formed.
        let l = [4.0];
        let got = leverage(&plain.problem(), &[0.0, 0.0], &l).unwrap();
        assert_eq!(got.hi_count, above, "{v}");
    }
}

/// The replay reads infinite where it cannot be read: where the weights' own
/// size `Σv²/Σv` is not finite (a weight of `1e200`, whose square overflows;
/// `v / inf` would else read 0, a pass), and where the recursion's fit has
/// another length than the try's.
#[test]
fn a_replay_that_cannot_be_read_is_infinite() {
    let rec = [0.5, -0.5];
    // Four rows of weight 1: `Δ'HΔ` is 1 from the rows and 1 from the ridge,
    // and `u = 1`.
    let plain = Plain::new(4, 1.0, 2.0);
    let read = replay(&plain.problem(), &rec, &plain.fitted());
    assert!((read - 2f64.sqrt()).abs() < 1e-12, "{read}");
    // A longer fit and a shorter one.
    let prob = plain.problem();
    for other in [&[0.5, -0.5, 9.0][..], &[0.5]] {
        assert_eq!(replay(&prob, other, &plain.fitted()), f64::INFINITY);
    }
    let heavy = Plain::new(1, 1e200, 2.0);
    let read = replay(&heavy.problem(), &rec, &heavy.fitted());
    assert_eq!(read, f64::INFINITY);
}

/// Rows that weigh nothing determine nothing: no leverages are read.
#[test]
fn rows_of_no_weight_have_no_leverages() {
    let plain = Plain::new(5, 0.0, 2.0);
    assert!(leverage(&plain.problem(), &[0.0, 0.0], &[1.0]).is_none());
}
