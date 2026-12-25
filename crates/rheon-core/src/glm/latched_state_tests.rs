//! The test for a fit left past the link's clip, against its definition on
//! hand-set moments; the reset it takes; and the cadence's state shape.

use super::cadence::{Held, Schedule};
use super::*;

fn poisson(link: GlmLink, standardize: bool, targets: usize) -> Glm {
    Glm::new(GlmCfg {
        n_targets: targets,
        link,
        standardize: Some(standardize),
        adaptive_refit: true,
        ..super::tests::cfg_of(GlmFamily::Poisson, 2, 0)
    })
    .unwrap()
}

/// With `c` the fit's `η` at the features' means, `d` how far it lies past the
/// clip and `S = Σ |β_i| √s_i`, a target starts again where `d > 0` and
/// `W/(1 + (d/S)²) < m`.
#[test]
fn a_fit_past_the_clip_starts_again_where_less_than_one_row_is_inside() {
    let (lo, hi) = (-30.0, 30.0);
    let mut seen = [0u32; 2];
    for link in [GlmLink::Log, GlmLink::CLogLog] {
        let (lo, hi) = match link {
            GlmLink::Log => (lo, hi),
            _ => (-30.0, 3.4),
        };
        let mut m = poisson(GlmLink::Log, true, 1);
        m.cfg.link = link;
        for b0 in [-45.0, -31.0, -30.0, 0.0, 3.4, 4.4, 30.0, 31.0, 32.0, 1e6] {
            for (b1, b2) in [(0.0, 0.0), (1.0, 0.0), (-2.0, 0.5), (0.0, 1.0)] {
                for x_mean in [[0.0, 0.0], [1.0, -1.0]] {
                    for x_square in [[0.0, 0.0], [4.0, 9.0], [1.0, 0.25]] {
                        for w_target in [0.0, 0.5, 1.0, 2.0, 5.0, 100.0] {
                            for one in [1.0, 2.0] {
                                m.beta[0] = vec![b0, b1, b2];
                                m.x_mean = x_mean.to_vec();
                                m.x_square = x_square.to_vec();
                                m.w_target = vec![w_target];
                                m.own_size = if one == 1.0 { Vec::new() } else { vec![one] };
                                let c = b0 + b1 * x_mean[0] + b2 * x_mean[1];
                                let d = (c - hi).max(lo - c);
                                let s: f64 = b1.abs() * f64::sqrt(x_square[0])
                                    + b2.abs() * f64::sqrt(x_square[1]);
                                let z = d / s;
                                let want = d > 0.0 && w_target / (1.0 + z * z) < one;
                                seen[usize::from(want)] += 1;
                                assert_eq!(
                                    m.past_the_clip(0),
                                    want,
                                    "{link:?} b {b0} {b1} {b2} mean {x_mean:?} square \
                                     {x_square:?} W {w_target} m {one}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
}

/// The test is not read where the features' means are not kept or the link
/// has no value at 0.
#[test]
fn a_fit_without_means_or_a_clip_is_never_past_it() {
    for (link, standardize) in [(GlmLink::Log, false), (GlmLink::Identity, true)] {
        let mut m = poisson(GlmLink::Log, standardize, 1);
        m.cfg.link = link;
        m.beta[0] = vec![1e6, 0.0, 0.0];
        m.x_mean = vec![0.0; 2];
        m.x_square = vec![0.0; 2];
        m.w_target = vec![5.0];
        assert!(!m.past_the_clip(0), "{link:?} {standardize}");
    }
}

/// Starting a target again leaves it as a new model has it, with the refit of
/// its first rows given up; the other targets are as they were.
#[test]
fn a_target_started_again_is_as_new_and_the_others_are_left() {
    let mut m = poisson(GlmLink::Log, true, 3);
    for i in 0..60 {
        let x = [f64::from(i % 7) - 3.0, f64::from(i % 5) - 2.0];
        let y = [Some(f64::from(i % 3)), Some(f64::from(i % 4)), Some(1.0)];
        m.step(&x, &y, 1.0, 1.0);
    }
    m.own_size = vec![2.0; 3];
    m.rows_share = vec![0.5; 3];
    m.dispersion = vec![1.0; DISPERSION_SUMS * 3];
    m.risk_sums = vec![1.0; risk::RISK_SUMS * 3];
    m.tweedie_pos = vec![1.0; 2 * 3];
    m.obs_events = vec![1.0; 3];
    let before = m.clone();
    let fresh = poisson(GlmLink::Log, true, 3);
    // Target 1 has a history to lose.
    assert!(before.w_target[1] > 0.0 && before.beta[1] != fresh.beta[1]);
    m.start_again(1);
    let nf = 2;
    for j in 0..3 {
        let was = if j == 1 { &fresh } else { &before };
        assert_eq!(m.w_target[j], was.w_target[j], "w {j}");
        assert_eq!(m.w_target_d2[j], was.w_target_d2[j], "d2 {j}");
        assert_eq!(m.gram[j], was.gram[j], "gram {j}");
        assert_eq!(m.beta[j], was.beta[j], "beta {j}");
        assert_eq!(m.x_weight[j], was.x_weight[j], "x weight {j}");
        let range = j * nf..(j + 1) * nf;
        assert_eq!(
            m.x_square[range.clone()],
            was.x_square[range.clone()],
            "s {j}"
        );
        assert_eq!(m.x_mean[range.clone()], was.x_mean[range], "m {j}");
    }
    assert_eq!(m.own_size, [2.0, 1.0, 2.0]);
    assert_eq!(m.rows_share, [0.5, 1.0, 0.5]);
    for (got, n) in [
        (&m.dispersion, DISPERSION_SUMS),
        (&m.risk_sums, risk::RISK_SUMS),
        (&m.tweedie_pos, 2),
        (&m.obs_events, 1),
    ] {
        let want: Vec<f64> = (0..3 * n)
            .map(|i| if i / n == 1 { 0.0 } else { 1.0 })
            .collect();
        assert_eq!(got, &want);
    }
    assert!(m.refit[1].done && m.refit[1].over_budget);
    assert_eq!(m.refit[0], before.refit[0]);
    assert_eq!(m.refit[2], before.refit[2]);
    assert!(m.level[1].is_some());
}

/// The cadence's state is sound where it holds a block a target, each of the
/// model's size with a finite factor, penalty and score and an `info` of at
/// least 0 (infinite allowed), with a finite weight of at least 0.
#[test]
fn a_cadence_state_of_the_wrong_shape_or_numbers_is_unsound() {
    let k = 3;
    let good = || {
        let mut s = Schedule::new(2);
        s.held[0] = Some(Held {
            factor: vec![1.0; 6],
            pen: vec![1.0; k],
            score: vec![1.0; k],
            info: 0.0,
            ..Held::default()
        });
        s
    };
    assert!(good().sound(2, k));
    assert!(!good().sound(3, k));
    let mut inf_info = good();
    inf_info.held[0].as_mut().unwrap().info = f64::INFINITY;
    assert!(inf_info.sound(2, k));
    let damaged: [fn(&mut Schedule); 11] = [
        |s| s.weight = f64::INFINITY,
        |s| s.weight = -1.0,
        |s| s.held[0].as_mut().unwrap().factor.pop().map_or((), |_| ()),
        |s| s.held[0].as_mut().unwrap().factor.push(1.0),
        |s| s.held[0].as_mut().unwrap().pen.push(1.0),
        |s| s.held[0].as_mut().unwrap().score.push(1.0),
        |s| s.held[0].as_mut().unwrap().factor[0] = f64::NAN,
        |s| s.held[0].as_mut().unwrap().score[0] = f64::INFINITY,
        |s| s.held[0].as_mut().unwrap().info = -1.0,
        |s| s.held[0].as_mut().unwrap().pen[0] = f64::INFINITY,
        |s| s.held[0].as_mut().unwrap().info = f64::NAN,
    ];
    for (i, damage) in damaged.into_iter().enumerate() {
        let mut s = good();
        damage(&mut s);
        assert!(!s.sound(2, k), "case {i}");
    }
}

/// Each target is judged on its own means and spreads.
#[test]
fn each_target_is_judged_on_its_own_moments() {
    let mut m = poisson(GlmLink::Log, true, 3);
    // Targets 0 and 2 stand past the clip at their own means with no spread
    // of their own, so hold none of their rows inside it; target 1's mean is
    // within it, however its spread or the others' means lie.
    m.beta = vec![vec![25.0, 10.0, 1.0]; 3];
    m.x_mean = vec![1.0, 0.0, -1.0, 0.0, 2.0, 0.0];
    m.x_square = vec![0.0, 0.0, 100.0, 0.0, 0.0, 0.0];
    m.w_target = vec![100.0; 3];
    for (j, want) in [(0, true), (1, false), (2, true)] {
        assert_eq!(m.past_the_clip(j), want, "target {j}");
    }
}
