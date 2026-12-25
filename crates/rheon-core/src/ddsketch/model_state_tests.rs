//! What a [`DdSketchModel`] holds, charges and refuses: the bytes of its
//! state and the edges of its cap, its sums under a decay and a window, the
//! parts it gives a shard merge, and the shape a restored state must have.

use super::*;

fn cfg(n_targets: usize, levels: &[f64]) -> DdSketchModelCfg {
    DdSketchModelCfg {
        n_targets,
        relative_accuracy: crate::EW_QUANTILE_ALPHA,
        levels: levels.to_vec(),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    }
}

fn rows_cfg(n_targets: usize, levels: &[f64], n: usize) -> DdSketchModelCfg {
    DdSketchModelCfg {
        window_rows: Some(n),
        ..cfg(n_targets, levels)
    }
}

fn clock_cfg(levels: &[f64], span: f64) -> DdSketchModelCfg {
    DdSketchModelCfg {
        window_clock: Some(span),
        ..cfg(1, levels)
    }
}

fn model(c: DdSketchModelCfg) -> DdSketchModel {
    DdSketchModel::new(c).unwrap()
}

fn feed(m: &mut DdSketchModel, v: f64, d_clock: f64, w: f64) -> Step {
    m.step(&[], &[Some(v)], d_clock, w)
}

/// A ring row of a clock window over one target: its weight, a slot, a stamp.
fn clock_row_bytes() -> u64 {
    8 + 4 + std::mem::size_of::<Stamp>() as u64
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs()
}

// ---- bytes ----

/// A state holds its fixed bytes, 20 a bucket (24 where a window counts the
/// rows in each), and under a clock window a ring row for every row held: its
/// weight, a 32-bit slot a target and a stamp.
#[test]
fn the_bytes_are_the_fixed_bytes_the_buckets_and_the_clock_ring() {
    let mut plain = model(cfg(1, &[0.5]));
    let mut rows = model(rows_cfg(1, &[0.5], 10));
    let mut clock = model(clock_cfg(&[0.5], 100.0));
    for m in [&mut plain, &mut rows, &mut clock] {
        for v in [1.0, 2.0, 3.0] {
            feed(m, v, 1.0, 1.0);
        }
        assert_eq!(m.sketch(0).buckets_len(), 3);
    }
    assert_eq!(plain.bytes(), plain.cfg.fixed_bytes() + 3 * 20);
    assert_eq!(rows.bytes(), rows.cfg.fixed_bytes() + 3 * 24);
    assert_eq!(
        clock.bytes(),
        clock.cfg.fixed_bytes() + 3 * 24 + 3 * clock_row_bytes()
    );
}

/// A row window's ring is charged at its fullest, `8 + 4 m` bytes a row for
/// `m` targets, and a target costs its sketch and its three numbers.
#[test]
fn the_fixed_bytes_hold_the_row_ring_and_each_target() {
    let ring = rows_cfg(2, &[0.5], 100).fixed_bytes() - cfg(2, &[0.5]).fixed_bytes();
    assert_eq!(ring, 100 * (8 + 4 * 2));
    let target = cfg(2, &[0.5]).fixed_bytes() - cfg(1, &[0.5]).fixed_bytes();
    assert!(
        target >= std::mem::size_of::<DdSketch>() as u64 + 3 * 8,
        "{target}"
    );
}

/// The state the model reports held is its bytes and its cap, a refusal is
/// reported with the bytes that would have passed it, and a cap set on the
/// model is the one it holds to from then on.
#[test]
fn the_cap_set_on_a_model_is_the_one_it_reports() {
    let mut m = model(cfg(1, &[0.5]));
    feed(&mut m, 1.0, 1.0, 1.0);
    assert_eq!(m.held_state(), Some((m.bytes(), DEFAULT_STATE_BYTES)));
    assert_eq!(m.state_over_cap(), None);
    // Too small for one bucket in each sketch: the row is refused.
    let cap = m.cfg.fixed_bytes();
    m.set_state_cap(Some(cap));
    assert_eq!(m.held_state(), Some((m.bytes(), cap)));
    let bytes = m.bytes();
    feed(&mut m, 2.0, 1.0, 1.0);
    assert_eq!(m.state_over_cap(), Some((bytes + 20, cap)));
    assert_eq!(m.n_eff(), 1.0);
}

// ---- the edges of the cap ----

/// A row that takes the state exactly to the cap is learned as it is: no
/// bucket collapses, and a row in a bucket already held collapses none. The
/// first row past the cap collapses the sketch until it fits.
#[test]
fn a_sketch_collapses_only_past_the_cap() {
    let mut m = model(cfg(1, &[0.5]));
    let cap = m.cfg.fixed_bytes() + 4 * 20;
    m.set_state_cap(Some(cap));
    for v in [1.0, 2.0, 3.0, 4.0] {
        feed(&mut m, v, 1.0, 1.0);
    }
    assert_eq!((m.bytes(), m.sketch(0).collapsed()), (cap, false));
    feed(&mut m, 4.0, 1.0, 1.0);
    assert_eq!((m.bytes(), m.sketch(0).collapsed()), (cap, false));
    feed(&mut m, 5.0, 1.0, 1.0);
    assert_eq!((m.bytes(), m.sketch(0).collapsed()), (cap, true));
    assert_eq!(m.n_eff(), 6.0);
}

/// The fewest bytes a row can leave a clock window at: every store collapsed
/// to one bucket, and one more where the row's own bucket is above it, with
/// the row's own ring entry.
#[test]
fn the_fewest_bytes_are_one_bucket_a_store_and_the_ring() {
    let mut m = model(clock_cfg(&[0.5], 100.0));
    for v in [1.0, 2.0, 3.0] {
        feed(&mut m, v, 1.0, 1.0);
    }
    let base = m.cfg.fixed_bytes() + 4 * clock_row_bytes();
    let map = m.mapping().clone();
    let of = |v: f64| [Some(Slot::of(&map, v))];
    assert_eq!(m.least_bytes_with(&[None]), base + 24);
    assert_eq!(m.least_bytes_with(&of(2.0)), base + 24);
    assert_eq!(m.least_bytes_with(&of(10.0)), base + 2 * 24);
    assert_eq!(m.least_bytes_with(&of(-1.0)), base + 2 * 24);
}

/// A clock window's row is learned where the collapsed sketch fits the cap,
/// and refused, with every later row, where it cannot.
#[test]
fn a_clock_row_is_refused_only_where_no_collapse_fits_it() {
    let mut start = model(clock_cfg(&[0.5], 100.0));
    for v in [1.0, 2.0] {
        feed(&mut start, v, 1.0, 1.0);
    }
    let least = start.cfg.fixed_bytes() + 3 * clock_row_bytes() + 24;

    let mut fits = start.clone();
    fits.set_state_cap(Some(least));
    feed(&mut fits, 1.0, 1.0, 1.0);
    assert_eq!(fits.state_over_cap(), None);
    assert_eq!((fits.n_eff(), fits.bytes()), (3.0, least));

    let mut over = start.clone();
    over.set_state_cap(Some(least - 1));
    feed(&mut over, 1.0, 1.0, 1.0);
    assert_eq!(over.state_over_cap(), Some((least + 24, least - 1)));
    assert_eq!((over.n_eff(), over.window_len()), (2.0, 2));
    over.set_state_cap(None);
    feed(&mut over, 1.0, 1.0, 1.0);
    assert_eq!((over.n_eff(), over.window_len()), (2.0, 2));
}

/// As above where rows leave the window on the row that is checked: the fit
/// is judged on the rows that stay.
#[test]
fn a_clock_row_is_judged_on_the_rows_that_stay() {
    let mut start = model(clock_cfg(&[0.5], 9.5));
    feed(&mut start, 1.0, 0.0, 1.0);
    feed(&mut start, 2.0, 1.0, 1.0);
    feed(&mut start, 3.0, 1.0, 1.0);
    // At t = 10 the row at t = 0 has left: two rows and the new one.
    let least = start.cfg.fixed_bytes() + 3 * clock_row_bytes() + 24;

    let mut fits = start.clone();
    fits.set_state_cap(Some(least));
    feed(&mut fits, 2.0, 8.0, 1.0);
    assert_eq!(fits.state_over_cap(), None);
    assert_eq!((fits.window_len(), fits.bytes()), (3, least));

    let mut over = start.clone();
    over.set_state_cap(Some(least - 1));
    let step = feed(&mut over, 2.0, 8.0, 1.0);
    assert_eq!(over.state_over_cap(), Some((least + 24, least - 1)));
    assert_eq!((step.n_eff, over.window_len()), (2.0, 3));
}

/// A level whose quantile is read above the collapsed bucket and whose tail
/// takes in its weight reports the quantile, withholds the tail mean and
/// gives the collapse as the reason.
#[test]
fn a_tail_over_collapsed_weight_is_withheld_with_its_reason() {
    let mut m = model(cfg(1, &[0.45]));
    m.set_state_cap(Some(m.cfg.fixed_bytes() + 2 * 20));
    for v in [1.0, 2.0] {
        feed(&mut m, v, 1.0, 1.0);
    }
    for _ in 0..10 {
        feed(&mut m, 3.0, 1.0, 1.0);
    }
    assert!(m.sketch(0).collapsed());
    let step = m.predict(&[], 1.0);
    assert!(
        step.pred[0].is_finite() && step.pred[1].is_nan(),
        "{:?}",
        step.pred
    );
    assert_eq!(step.withheld, crate::Reason::LevelCollapsed);
}

// ---- the sums ----

/// Under a decay each target's weight and Kish size are of the decayed
/// weights `w_i f^age`, over the rows that had the target.
#[test]
fn a_decayed_targets_weight_and_size_are_the_decayed_sums() {
    let mut m = model(DdSketchModelCfg {
        decay: Decay::Halflife(1.0),
        ..cfg(2, &[0.5])
    });
    m.step(&[], &[Some(1.0), Some(1.0)], 1.0, 1.0);
    m.step(&[], &[Some(2.0), None], 1.0, 2.0);
    m.step(&[], &[Some(3.0), Some(3.0)], 1.0, 4.0);
    let weights = [vec![0.25, 1.0, 4.0], vec![0.25, 4.0]];
    let mut held = Vec::new();
    assert!(m.target_n_eff_into(&mut held));
    for (j, w) in weights.iter().enumerate() {
        let sum: f64 = w.iter().sum();
        let squares: f64 = w.iter().map(|w| w * w).sum();
        assert!(close(held[j], sum), "{j}: {} {sum}", held[j]);
        assert!(close(m.effective_rows(j), sum * sum / squares), "{j}");
    }
}

/// A target that no row has had has a Kish size of 0, and a level its rows
/// identify is not beyond the sample.
#[test]
fn a_size_is_zero_before_any_row() {
    let m = model(cfg(1, &[0.5]));
    assert_eq!(m.effective_rows(0), 0.0);
    let mut c = model(clock_cfg(&[0.5], 100.0));
    for v in [1.0, 2.0, 3.0] {
        feed(&mut c, v, 1.0, 1.0);
    }
    assert!(!c.beyond_sample_at(Stamp::from(3.0)));
}

/// Where a row leaving a window outweighs what stays of its bucket, the
/// bucket is taken again from the rows left, to the bit, and so are the
/// target's weight and Kish size.
#[test]
fn a_bucket_a_heavy_row_leaves_is_taken_again_from_the_rows() {
    let mut m = model(rows_cfg(1, &[0.5], 3));
    feed(&mut m, 1.0, 1.0, 1e20);
    feed(&mut m, 1.0, 1.0, 0.1);
    feed(&mut m, 2.0, 1.0, 1e11);
    // The heavy row leaves: its bucket keeps the 0.1 alone. Subtracting it
    // would leave nothing of the sum of squares, since 1e40 absorbs 1e22.
    feed(&mut m, 3.0, 1.0, 1.0);
    let sum = 0.1 + 1e11 + 1.0;
    let squares = 0.1 * 0.1 + 1e22 + 1.0;
    let size = m.effective_rows(0);
    assert!(close(size, sum * sum / squares), "Kish size {size}");
    let mut held = Vec::new();
    assert!(m.target_n_eff_into(&mut held));
    assert_eq!(held, [sum], "target weight");
    let at = |v: f64| m.sketch(0).weight_at(Slot::of(m.mapping(), v));
    assert_eq!(at(1.0), 0.1, "bucket");
}

/// Rows of like weight leave a window by subtraction: no sum is taken again
/// from the ring, whether a bucket keeps rows or is emptied.
#[test]
fn rows_of_like_weight_leave_without_a_resum() {
    let mut m = model(rows_cfg(1, &[0.5], 4));
    let before = RESUMS.with(std::cell::Cell::get);
    for i in 0..60 {
        // Buckets shared by several rows of the window, then each alone.
        let v = if i < 30 {
            f64::from(i % 2)
        } else {
            f64::from(i)
        };
        feed(&mut m, v + 1.0, 1.0, 1.0);
    }
    assert_eq!(RESUMS.with(std::cell::Cell::get), before);
}

// ---- the shard merge ----

fn fitted(c: DdSketchModelCfg, rows: &[(f64, f64)]) -> DdSketchModel {
    let mut m = model(c);
    for &(v, w) in rows {
        m.step(&[], &[Some(v), Some(2.0 * v)], 1.0, w);
    }
    m
}

/// The parts a merge takes are the sketches, the shared weight and each
/// target's weight and squared weights, and the merge of two shards reads as
/// one model fitted to all their rows.
#[test]
fn a_merge_takes_each_shards_sketches_and_sums() {
    let c = cfg(2, &[0.25, 0.75]);
    let (one, two) = ([(1.0, 1.0), (5.0, 2.0)], [(3.0, 3.0), (2.0, 4.0)]);
    let (a, b) = (fitted(c.clone(), &one), fitted(c.clone(), &two));
    let (sketches, w_sum, tw, tw2) = a.merge_parts().unwrap();
    assert_eq!(sketches, [a.sketch(0).clone(), a.sketch(1).clone()]);
    assert_eq!((w_sum, tw, tw2), (3.0, &[3.0, 3.0][..], &[5.0, 5.0][..]));

    let merged = crate::shard_merge::merge_ddsketch_models(&[&a, &b]).unwrap();
    let all = fitted(c, &[one, two].concat());
    assert_eq!(merged.n_eff(), all.n_eff());
    for j in 0..2 {
        assert_eq!(merged.effective_rows(j), all.effective_rows(j));
    }
    let (m, w) = (merged.predict(&[], 1.0), all.predict(&[], 1.0));
    assert_eq!(m.pred, w.pred);
}

/// A decayed, windowed or over-cap state gives no parts to merge.
#[test]
fn a_decayed_windowed_or_over_cap_state_is_not_merged() {
    let err = |m: &DdSketchModel| m.merge_parts().map(|_| ()).unwrap_err();
    let decayed = model(DdSketchModelCfg {
        decay: Decay::Halflife(10.0),
        ..cfg(1, &[0.5])
    });
    assert!(err(&decayed).contains("decay"));
    assert!(err(&model(rows_cfg(1, &[0.5], 5))).contains("windowed"));
    assert!(err(&model(clock_cfg(&[0.5], 5.0))).contains("windowed"));
    let mut over = model(cfg(1, &[0.5]));
    over.set_state_cap(Some(over.cfg.fixed_bytes()));
    feed(&mut over, 1.0, 1.0, 1.0);
    assert!(err(&over).contains("over its state cap"));
}

/// A merged state is held to the cap: taken at exactly its bytes, refused a
/// byte under.
#[test]
fn a_merged_state_is_held_to_the_cap() {
    let mut m = model(cfg(1, &[0.5]));
    for v in [1.0, 2.0, 3.0] {
        feed(&mut m, v, 1.0, 1.0);
    }
    let bytes = m.cfg.fixed_bytes() + 3 * 20;
    let from = |cap: u64| {
        let mut template = m.clone();
        template.cfg.max_state_bytes = Some(cap);
        let (sketches, w_sum, tw, tw2) = m.merge_parts().unwrap();
        DdSketchModel::from_merged(
            &template,
            sketches.to_vec(),
            w_sum,
            tw.to_vec(),
            tw2.to_vec(),
        )
    };
    assert_eq!(from(bytes).unwrap().bytes(), bytes);
    assert!(
        from(bytes - 1)
            .unwrap_err()
            .contains("past max_state_bytes")
    );
}

// ---- the shape of a restored state ----

fn refused(m: &DdSketchModel) {
    let err = DdSketchModel::restore(&m.state()).unwrap_err().to_string();
    assert!(err.contains("ddsketch") && err.contains("damaged"), "{err}");
}

/// A restored ring holds a code a target a row, a stamp a row under a clock
/// window and none otherwise, no more rows than a row window keeps, weights
/// above 0 and finite, and canonical slot codes. Each is checked alone: the
/// rows still agree with the sketches' counts.
#[test]
fn a_restored_ring_is_held_to_each_of_its_bounds() {
    let mut m = model(rows_cfg(1, &[0.5], 5));
    for v in [0.0, 2.0, 3.0] {
        feed(&mut m, v, 1.0, 1.0);
    }
    assert!(DdSketchModel::restore(&m.state()).is_ok());
    let ring = |m: &mut DdSketchModel, f: &dyn Fn(&mut Ring)| {
        f(m.ring.as_mut().unwrap());
    };
    let mut extra_code = m.clone();
    ring(&mut extra_code, &|r| r.codes.push_back(Slot::ABSENT));
    refused(&extra_code);
    let mut stamped = m.clone();
    ring(&mut stamped, &|r| r.stamp.push_back(Stamp::from(1.0)));
    refused(&stamped);
    let mut too_many = m.clone();
    too_many.cfg.window_rows = Some(2);
    refused(&too_many);
    for w in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut weight = m.clone();
        ring(&mut weight, &|r| r.w[0] = w);
        refused(&weight);
    }
    // The zero slot is coded 2: 6 names it too and is no code of a slot.
    let mut code = m.clone();
    ring(&mut code, &|r| {
        assert_eq!(r.codes[0], Slot::Zero.code());
        r.codes[0] = 6;
    });
    refused(&code);

    let mut clock = model(clock_cfg(&[0.5], 100.0));
    for v in [1.0, 2.0] {
        feed(&mut clock, v, 1.0, 1.0);
    }
    assert!(DdSketchModel::restore(&clock.state()).is_ok());
    let mut short = clock.clone();
    ring(&mut short, &|r| {
        r.stamp.pop_back();
    });
    refused(&short);
}

// ---- the shape of the outputs ----

/// A target reads one quantile and one tail mean a level, and no features.
#[test]
fn a_target_has_two_outputs_a_level() {
    let m = model(cfg(3, &[0.4, 0.6]));
    assert_eq!((m.n_targets(), m.n_features(), m.n_outputs()), (3, 0, 12));
}
