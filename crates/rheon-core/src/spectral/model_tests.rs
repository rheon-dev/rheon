//! The model's window through [`crate::OnlineModel`], its state's shape, and
//! thinned blocks against the same window left whole.

use super::tests::{normal, signal};
use super::*;
use crate::OnlineModel;

fn windowed_ls(width: f64) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(width),
        ..super::tests::cfg(vec![0.1, 0.27], Decay::Halflife(5.0))
    })
    .unwrap()
}

/// Nine rows, and the same nine with the budget merging their blocks into
/// fewer: no block is dropped where the closed ones pair off, so the power
/// is the same.
#[test]
fn merged_blocks_read_as_the_blocks_they_were() {
    let mut seed = 71u64;
    let x: Vec<f64> = (0..9).map(|_| normal(&mut seed)).collect();
    let mut whole = windowed_ls(1000.0);
    for (i, &v) in x.iter().enumerate() {
        whole.step(
            &[],
            &[Some(v)],
            if i == 0 { 0.0 } else { 1.0 + (i % 3) as f64 },
            1.0,
        );
    }
    // A budget of five blocks leaves five, one far under a block leaves two.
    for (budget_blocks, blocks) in [(5.0, 5), (1e-3, 2)] {
        let mut thinned = windowed_ls(1000.0);
        for (i, &v) in x.iter().enumerate() {
            thinned.step(
                &[],
                &[Some(v)],
                if i == 0 { 0.0 } else { 1.0 + (i % 3) as f64 },
                1.0,
            );
        }
        let mib = budget_blocks * block_bytes(&thinned.cfg) as f64 / (1024.0 * 1024.0);
        thinned.set_window_budget(Some(crate::WindowBudget::Thin(mib)));
        assert_eq!(thinned.win.as_ref().unwrap().blocks.len(), blocks);
        let (a, b) = (whole.powers(), thinned.powers());
        for (p, q) in a[0].iter().zip(&b[0]) {
            assert!(p.is_finite() && (p - q).abs() <= 1e-9 * p.abs(), "{p} {q}");
        }
    }
}

/// A read that teaches nothing cuts the window in a copy, and a step cuts it
/// in the model: rows a clock unit apart, then a read and a step a hundred
/// units on.
#[test]
fn a_window_is_cut_where_it_is_read() {
    let mut m = windowed_ls(5.0);
    for (i, &v) in signal(8, 3).iter().enumerate() {
        m.step(&[], &[Some(v)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let held = m.n_eff();
    let near = m.next_stamp(0.0).unwrap();
    let far = m.next_stamp(100.0).unwrap();
    assert!(!m.window_emptied());
    assert!(m.read_key_at(near).is_none());
    assert!(m.read_copy_at(near).is_none());
    let key = m.read_key_at(far).expect("a cut");
    assert!(m.read_key_holds(far, &key));
    assert!(!m.read_key_holds(near, &key));
    let copy = m.read_copy_at(far).expect("a cut");
    assert!(copy.window_emptied() && copy.n_eff() == 0.0);
    assert!(m.n_eff() == held && !m.window_emptied());
    let mut out = Step::default();
    // At a step of 0 nothing has moved, and the settled read is the read.
    m.predict_settled_into(&[], &[], 0.0, &mut out);
    assert_eq!(out, m.predict(&[], 0.0));
    assert_eq!(out.pred.len(), 2);
    assert!(out.pred.iter().all(|p| p.is_finite()), "{:?}", out.pred);
    let mut settled = m.clone();
    settled.settle(far);
    assert!(settled.window_emptied() && settled.n_eff() == 0.0);
    let mut stepped = m.clone();
    stepped.settle_step(100.0);
    assert!(stepped.window_emptied() && stepped.n_eff() == 0.0);
    // A step held to the model as it stands reads it uncut.
    let want = m.powers().concat();
    let mut kept = m.clone();
    kept.hold_settle();
    let got = kept.step(&[], &[Some(1.0)], 100.0, 1.0).pred;
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-12 * w, "{g} {w}");
    }
    let cut = m.step(&[], &[Some(1.0)], 100.0, 1.0).pred;
    assert!(cut.iter().all(|p| p.is_nan()), "{cut:?}");
}

/// A window's ring is what its shadow and its bytes are read from, and a
/// refusing budget is what can refuse rows; without a window there is
/// neither.
#[test]
fn a_windows_ring_is_read_by_the_bank() {
    let mut m = windowed_ls(1000.0);
    for i in 0..6 {
        m.step(
            &[],
            &[Some(f64::from(i))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    assert!(m.window_shadow().is_some());
    assert_eq!(m.window_bytes(), 6 * block_bytes(&m.cfg) as u64);
    assert!(!m.window_could_refuse(1_000_000), "no budget, no refusal");
    m.set_window_budget(Some(crate::WindowBudget::Refuse(0.01)));
    assert!(m.window_could_refuse(1_000_000));
    let plain = Spectral::new(super::tests::cfg(vec![0.2], Decay::Halflife(5.0))).unwrap();
    assert!(plain.window_shadow().is_none());
    assert_eq!(plain.window_bytes(), 0);
    assert!(!plain.window_could_refuse(1_000_000));
}

/// A withheld read is named: its warm-up before any row, then a period the
/// rows do not identify.
#[test]
fn a_withheld_read_is_named_for_its_weight() {
    let m = windowed_ls(10.0);
    for (n_eff, want) in [
        (0.0, crate::Reason::WarmRows),
        (1.0, crate::Reason::NotIdentified),
    ] {
        let mut out = Step {
            pred: vec![f64::NAN],
            n_eff,
            ..Step::default()
        };
        m.name_nulls(&mut out);
        assert_eq!(out.withheld, want, "{n_eff}");
    }
}

/// A model's counts are its own: two targets, no features, a power a period
/// a target.
#[test]
fn the_counts_are_the_shapes() {
    let m = Spectral::new(SpectralCfg {
        n_targets: 2,
        ..super::tests::cfg(vec![0.1, 0.2, 0.3], Decay::Halflife(5.0))
    })
    .unwrap();
    assert_eq!((m.n_targets(), m.n_features(), m.n_outputs()), (2, 0, 6));
}

/// Each part of a saved state's shape is checked alone: a state with any one
/// broken is refused.
#[test]
fn a_state_with_any_one_part_misshapen_is_refused() {
    let saved = |window: Option<f64>| {
        let mut m = Spectral::new(SpectralCfg {
            n_targets: 2,
            method: SpectralMethod::LombScargle,
            detrend: true,
            window,
            ..super::tests::cfg(vec![0.1, 0.27], Decay::Halflife(5.0))
        })
        .unwrap();
        for i in 0..6 {
            m.step(
                &[],
                &[Some(f64::from(i)), Some(1.0)],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        m
    };
    let refused = |m: &Spectral| Spectral::restore(&m.state()).is_err();
    for window in [None, Some(4.0)] {
        assert!(!refused(&saved(window)), "{window:?}: a whole state loads");
    }
    type Edit<'a> = (&'a str, Option<f64>, &'a dyn Fn(&mut Spectral));
    let broken: [Edit; 18] = [
        ("a target too many", None, &|m| {
            let s = m.sums[0].clone();
            m.sums.push(s);
        }),
        ("x", None, &|m| {
            m.sums[0].x.pop();
        }),
        ("u", None, &|m| {
            m.sums[0].u.pop();
        }),
        ("v", None, &|m| {
            m.sums[0].v.pop();
        }),
        ("a window the settings lack", None, &|m| {
            m.win = saved(Some(4.0)).win;
        }),
        ("no window where the settings have one", Some(4.0), &|m| {
            m.win = None
        }),
        ("a total too many", Some(4.0), &|m| {
            let w = m.win.as_mut().unwrap();
            let s = w.total[0].clone();
            w.total.push(s);
        }),
        ("a total's x, u swapped about", Some(4.0), &|m| {
            let t = &mut m.win.as_mut().unwrap().total[0];
            let z = t.u.pop().unwrap();
            t.x.push(z);
        }),
        ("a total's u, v swapped about", Some(4.0), &|m| {
            let t = &mut m.win.as_mut().unwrap().total[0];
            let z = t.v.pop().unwrap();
            t.u.push(z);
        }),
        ("a block's u, v swapped about", Some(4.0), &|m| {
            let t = &mut m.win.as_mut().unwrap().blocks[0].sums[0];
            let z = t.v.pop().unwrap();
            t.u.push(z);
        }),
        ("a total's x", Some(4.0), &|m| {
            m.win.as_mut().unwrap().total[0].x.pop();
        }),
        ("a total's u", Some(4.0), &|m| {
            m.win.as_mut().unwrap().total[1].u.pop();
        }),
        ("a total's v", Some(4.0), &|m| {
            m.win.as_mut().unwrap().total[1].v.pop();
        }),
        ("a block's targets", Some(4.0), &|m| {
            let b = m.win.as_mut().unwrap().blocks.back_mut().unwrap();
            b.sums.pop();
        }),
        ("a block's x, u swapped about", Some(4.0), &|m| {
            let t = &mut m.win.as_mut().unwrap().blocks[0].sums[0];
            let z = t.u.pop().unwrap();
            t.x.push(z);
        }),
        ("a block's x", Some(4.0), &|m| {
            m.win.as_mut().unwrap().blocks[0].sums[1].x.pop();
        }),
        ("a block's u", Some(4.0), &|m| {
            m.win.as_mut().unwrap().blocks[0].sums[0].u.pop();
        }),
        ("a block's v", Some(4.0), &|m| {
            m.win.as_mut().unwrap().blocks[0].sums[0].v.pop();
        }),
    ];
    for (what, window, edit) in broken {
        let mut m = saved(window);
        edit(&mut m);
        assert!(refused(&m), "{what}");
    }
}

/// A key holds for the reads that cut the window where its own did: not one
/// that cuts it further.
#[test]
fn a_cut_key_does_not_hold_for_a_longer_cut() {
    let mut m = windowed_ls(5.0);
    for i in 0..8 {
        m.step(
            &[],
            &[Some(f64::from(i))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let one = m.next_stamp(1.0).unwrap();
    let three = m.next_stamp(3.0).unwrap();
    let key = m.read_key_at(one).expect("a cut");
    assert!(m.read_key_holds(one, &key));
    assert!(m.read_key_at(three).is_some());
    assert!(!m.read_key_holds(three, &key));
}

/// Blocks without stamps (a state saved before them) leave at a read by the
/// summed clock too: here a clock moved two units past the newest row drops
/// the blocks five units old or more.
#[test]
fn a_read_cuts_blocks_without_stamps_by_the_summed_clock() {
    let mut m = windowed_ls(5.0);
    for i in 0..30 {
        m.step(
            &[],
            &[Some(f64::from(i % 4))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    assert_eq!(m.win.as_ref().unwrap().blocks.len(), 5);
    let stamp = m.next_stamp(2.0).unwrap();
    let win = m.win.as_mut().unwrap();
    for b in &mut win.blocks {
        b.stamp = None;
    }
    // The newest row is at 29: at 31, the rows at 25 and 26 are 5 old or more.
    win.clock += 2.0;
    m.settle(stamp);
    let origins: Vec<f64> = m
        .win
        .as_ref()
        .unwrap()
        .blocks
        .iter()
        .map(|b| b.origin)
        .collect();
    assert_eq!(origins, vec![27.0, 28.0, 29.0]);
}
