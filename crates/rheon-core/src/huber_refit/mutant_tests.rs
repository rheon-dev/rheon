use super::*;

/// The released default: 500 rows, or ten a feature past 50, and none past
/// 100 features.
#[test]
fn the_released_refit_count() {
    for (features, rows) in [
        (0, 500),
        (49, 500),
        (50, 500),
        (51, 510),
        (100, 1000),
        (101, 0),
    ] {
        assert_eq!(released_refit_rows(features), rows, "{features}");
    }
}

/// The room holds as many rows as fit every target's reservation, at most
/// [`MAX_REFIT_ROWS`].
#[test]
fn the_adaptive_cap_is_the_room_over_the_rows_bytes() {
    // 2 features, no MAD: 8 (2 + 4 + 16) = 176 bytes a row and target.
    assert_eq!(adaptive_refit_cap_rows(2, 3, false, 528 * 7 + 100), 7);
    // Under the MAD, six numbers more.
    assert_eq!(adaptive_refit_cap_rows(2, 1, true, 224 * 5 + 1), 5);
    assert_eq!(adaptive_refit_cap_rows(2, 0, false, 176 * 3), 3);
    assert_eq!(
        adaptive_refit_cap_rows(2, 1, false, u64::MAX),
        MAX_REFIT_ROWS
    );
}

/// The default refit is on where the room holds two rows a coefficient,
/// the intercept counted.
#[test]
fn the_default_refit_waits_for_two_rows_a_coefficient() {
    // 3 features and an intercept: 4 coefficients, 184 bytes a row.
    assert!(default_adaptive_refit(3, 1, true, false, 184 * 8));
    assert!(!default_adaptive_refit(3, 1, true, false, 184 * 8 - 1));
    // Without the intercept, 3 coefficients.
    assert!(default_adaptive_refit(3, 1, false, false, 184 * 6));
    assert!(!default_adaptive_refit(3, 1, false, false, 184 * 6 - 1));
}

/// A refit ran to its cap at the last of its passes and not before.
#[test]
fn ran_to_cap_is_the_last_pass() {
    assert!(!status_ran_to_cap(REFIT_PASSES as u32 - 1));
    assert!(status_ran_to_cap(REFIT_PASSES as u32));
    assert!(!status_ran_to_cap(0));
}

/// `κ = (Σ v ψ² / Σ v) / (s Σ v ψ' / Σ v)²`, 1 without a scale, infinite
/// where no row has a slope.
#[test]
fn the_variance_per_row_of_information() {
    let clip = |r: f64| (r.clamp(-1.0, 1.0), if r.abs() <= 1.0 { 1.0 } else { 0.0 });
    let (r, v) = ([1.0, -2.0, 0.5, 3.0], [1.0, 2.0, 3.0, 4.0]);
    // Σ v = 10, Σ v ψ² = 1 + 2 + 3/4 + 4 = 7.75, Σ v ψ' = 1 + 3 = 4.
    let want = 0.775 / (2.0 * 0.4_f64).powi(2);
    assert!((m_rho(&r, &v, Some(2.0), clip) - want).abs() < 1e-14);
    assert_eq!(m_rho(&r, &v, None, clip), 1.0);
    // A redescending ψ that is 0 past the cut leaves no information.
    let gone = |_: f64| (0.0, 0.0);
    assert_eq!(m_rho(&r, &v, Some(2.0), gone), f64::INFINITY);
    let nan = |_: f64| (1.0, f64::NAN);
    assert_eq!(m_rho(&r, &v, Some(2.0), nan), f64::INFINITY);
}

/// A buffer of `n` rows of `nf` features whose weights decayed to the last
/// row are `w(i) g(i)`, `g` non-decreasing to 1.
fn rows_of(nf: usize, g: &[f64], w: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut buf = Vec::new();
    for i in 0..g.len() {
        for f in 0..nf {
            buf.push(((i * (7 + 6 * f) + f) % 17) as f64 - 8.0);
        }
        let lam = if i == 0 { 1.0 } else { g[i - 1] / g[i] };
        buf.extend([(i % 5) as f64, w(i), lam, lam]);
    }
    buf
}

fn agreeing(k: usize) -> impl Fn(&Rows<'_>, &[f64], &[f64]) -> Option<crate::refit_agree::HalfFit> {
    move |_, _, _| {
        Some(crate::refit_agree::HalfFit {
            b: vec![0.0; k],
            s: 1.0,
            rho: 1.0,
        })
    }
}

/// A try is settled where its rows' leverages say so and its halves agree,
/// and never for a variance that is not a positive finite number, nor for
/// no rows.
#[test]
fn a_try_settles_on_leverages_and_agreeing_halves() {
    for nf in [1, 2] {
        let buf = rows_of(nf, &[1.0; 100], |_| 1.0);
        let rows = Rows::new(&buf, &[], nf);
        let pen = vec![0.0; nf];
        let settled = |rho: f64| try_settled(&rows, rho, true, None, &pen, 16, agreeing(nf + 1));
        assert!(settled(1.0), "{nf}");
        for rho in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(!settled(rho), "{nf} {rho}");
        }
        // A rho so large that no leverage is small: not settled.
        assert!(!settled(1e9), "{nf}");
        // Halves that do not agree keep it open.
        let apart = |r: &Rows<'_>, _: &[f64], _: &[f64]| {
            let first = r.y(0);
            let mut b = vec![0.0; nf + 1];
            b[0] = if std::ptr::eq(r.x(0).as_ptr(), rows.x(0).as_ptr()) {
                first
            } else {
                1e6
            };
            Some(crate::refit_agree::HalfFit {
                b,
                s: 1.0,
                rho: 1.0,
            })
        };
        assert!(!try_settled(&rows, 1.0, true, None, &pen, 16, apart));
    }
    let empty = Rows::new(&[], &[], 1);
    assert!(!try_settled(
        &empty,
        1.0,
        true,
        None,
        &[0.0],
        16,
        agreeing(2)
    ));
}

/// A try whose oldest half keeps at most 7.5% of its weight, the fade spread
/// over the rows since (the row midway through them keeping at least that
/// share to the power 0.65), is settled whatever the leverages say: rows
/// `n/2 − 1` and `3n/4` are the two it reads.
#[test]
fn a_try_past_its_decay_plateau_is_settled() {
    let profile = |mid: f64| {
        let mut g = vec![0.001; 40];
        g[19] = 0.06;
        g[20] = 0.1;
        g[21] = 0.1;
        for v in &mut g[22..30] {
            *v = 0.1;
        }
        g[30] = mid;
        for v in &mut g[31..40] {
            *v = 1.0;
        }
        g
    };
    let open = |mid: f64, w: &dyn Fn(usize) -> f64, first: u32| {
        let buf = rows_of(1, &profile(mid), w);
        let rows = Rows::new(&buf, &[], 1);
        try_settled(&rows, 1e9, true, None, &[0.0], first, agreeing(2))
    };
    let two = |_: usize| 2.0;
    let uneven = |i: usize| if i == 20 || i == 21 { 0.5 } else { 2.0 };
    // kept = g(19) = 0.06, and 0.06^0.65 is 0.161, under g(30) = 0.17.
    assert!(open(0.17, &two, 16));
    assert!(open(0.17, &uneven, 16));
    // g(30) = 0.15 falls under it: the rows midway have faded too much.
    assert!(!open(0.15, &two, 16));
    // The first try reads no plateau.
    assert!(!open(0.17, &two, 40));
}

fn learn(b: &mut RefitBuf, cap: u32) -> bool {
    b.learn_scored(&[2.0], 3.0, 0.5, 1.0, 0.9, 0.8, cap)
}

/// A buffer is full at its count, and, under the adaptive refit, ready at
/// each try's rows too; its room is that of its next try.
#[test]
fn a_buffer_is_ready_at_its_count_and_its_tries() {
    let mut b = RefitBuf::new();
    let ready: Vec<bool> = (0..5).map(|_| learn(&mut b, 5)).collect();
    assert_eq!(ready, [false, false, false, false, true]);

    let mut b = RefitBuf::new();
    b.adapt(2, 5);
    let ready: Vec<bool> = (0..5).map(|_| learn(&mut b, 5)).collect();
    assert_eq!(ready, [false, true, false, false, true]);

    // Held at the full size from the first row: the count's, or the next
    // try's.
    let mut b = RefitBuf::new();
    learn(&mut b, 64);
    assert_eq!(b.rows.capacity(), 64 * 5);
    let mut b = RefitBuf::new();
    b.adapt(8, 64);
    learn(&mut b, 64);
    assert_eq!(b.rows.capacity(), 8 * 5);
}

/// The tries are set on a buffer that has learned nothing, short of its
/// count, and end with it.
#[test]
fn the_tries_are_set_on_an_empty_buffer_short_of_its_count() {
    let tries = |first, cap| {
        let mut b = RefitBuf::new();
        b.adapt(first, cap);
        (b.next_try, b.retrying())
    };
    assert_eq!(tries(2, 5), (2, true));
    assert_eq!(tries(5, 5), (0, false));
    assert_eq!(tries(6, 5), (0, false));
    let mut learned = RefitBuf::new();
    learn(&mut learned, 5);
    learned.adapt(2, 5);
    assert_eq!(learned.next_try, 0);
    let mut over = RefitBuf::new();
    over.give_up_over_budget();
    over.adapt(2, 5);
    assert_eq!(over.next_try, 0);
    let mut taken = RefitBuf::new();
    taken.adapt(2, 5);
    taken.take();
    assert!(!taken.retrying());
    let mut b = RefitBuf::new();
    b.abandon();
    assert!(b.status().abandoned);
}

/// Reopened, a span's buffer tries again at twice its rows, short of its
/// count.
#[test]
fn a_reopened_buffer_tries_again_at_twice_its_rows() {
    for (cap, next) in [(5, 0), (6, 0), (7, 6), (100, 6)] {
        let mut b = RefitBuf::new();
        for _ in 0..3 {
            learn(&mut b, 100);
        }
        assert_eq!(b.learned(), 3);
        let t = b.take();
        b.reopen_as(t, &[], 1, cap, false);
        assert_eq!(b.next_try, next, "{cap}");
        assert!(b.open(), "{cap}");
    }
}

/// An ageing row adds a run of 32 bytes unless it joins the last one, none
/// before the first learned row or once done.
#[test]
fn an_ageing_runs_bytes() {
    let mut b = RefitBuf::new();
    assert_eq!(b.age_bytes(0.9, 0.9), 0);
    learn(&mut b, OPEN);
    assert_eq!(b.age_bytes(0.9, 0.9), 32);
    b.age(0.9, 0.9, OPEN);
    assert_eq!(b.age_bytes(0.9, 0.9), 0);
    learn(&mut b, OPEN);
    assert_eq!(b.age_bytes(0.9, 0.9), 32);
    b.take();
    assert_eq!(b.age_bytes(0.9, 0.9), 0);
}

/// Ageing rows after the same learned row, by the same two factors, are one
/// run; other factors or another learned row start a new one.
#[test]
fn ageing_rows_of_one_run_count_up() {
    let mut b = RefitBuf::new();
    learn(&mut b, 100);
    b.age(0.5, 0.25, 100);
    b.age(0.5, 0.25, 100);
    assert_eq!(b.ages, [0.5, 0.25, 2.0, 1.0]);
    b.age(0.5, 0.75, 100);
    b.age(0.75, 0.75, 100);
    learn(&mut b, 100);
    b.age(0.75, 0.75, 100);
    assert_eq!(b.runs(), 4);
    assert_eq!(b.ages[12..], [0.75, 0.75, 1.0, 2.0]);

    // Over a span, the rows after one learned row fold into one product.
    let mut b = RefitBuf::new();
    learn(&mut b, OPEN);
    b.age(0.5, 0.25, OPEN);
    b.age(0.5, 0.25, OPEN);
    b.age(0.3, 0.1, OPEN);
    assert_eq!(b.ages, [0.25 * 0.3, 0.0625 * 0.1, 1.0, 1.0]);
}

/// Past four runs a row of the count the refit is given up.
#[test]
fn a_target_past_its_runs_gives_up() {
    let mut b = RefitBuf::new();
    learn(&mut b, 2);
    for k in 1..=4 * 2 {
        let f = 1.0 / f64::from(k + 1);
        assert!(b.age(f, f, 2).is_none(), "{k}");
    }
    assert!(!b.status().abandoned);
    assert!(b.age(0.99, 0.99, 2).is_some());
    assert!(b.status().abandoned && !b.open());
}

/// A span has passed once its length has run since the first learned row,
/// and never for a buffer that holds no first stamp or is done.
#[test]
fn a_span_passes_from_its_first_stamp() {
    use crate::Stamp::Ns;
    let s = 1_000_000_000_i128;
    let mut b = RefitBuf::new();
    assert!(!b.span_passed(Ns(100 * s), 3.0));
    learn(&mut b, OPEN);
    assert!(!b.span_due(Ns(2 * s), 3.0, 1));
    assert!(!b.span_passed(Ns(5 * s - 1), 3.0));
    assert!(b.span_passed(Ns(5 * s), 3.0));
    assert_eq!(b.learned(), 1);
    b.take();
    assert!(!b.span_passed(Ns(100 * s), 3.0));
}

/// A restored buffer is the one its configuration writes: every clause.
#[test]
fn a_restored_buffers_shape_is_checked() {
    let buffer = |keep_resid: bool| {
        let mut b = if keep_resid {
            RefitBuf::keeping_resid()
        } else {
            RefitBuf::new()
        };
        for _ in 0..3 {
            learn(&mut b, 10);
        }
        b.age(0.9, 0.9, 10);
        learn(&mut b, 10);
        b
    };
    let fits = |b: &RefitBuf, mad| b.fits(1, 10, mad);
    assert!(fits(&buffer(false), false));
    assert!(fits(&buffer(true), true));
    assert!(!fits(&buffer(true), false), "residuals without the MAD");
    assert!(!buffer(false).fits(2, 10, false), "another feature count");
    assert!(!buffer(false).fits(1, 4, false), "full");
    assert!(buffer(false).fits(1, 5, false), "one short of full");

    let broken = |f: &dyn Fn(&mut RefitBuf)| {
        let mut b = buffer(true);
        f(&mut b);
        fits(&b, true)
    };
    assert!(!broken(&|b| b.rows[1 + 1] = 0.0), "no weight");
    assert!(!broken(&|b| b.rows[1 + 1] = f64::INFINITY), "weight");
    assert!(!broken(&|b| b.rows[1 + 2] = 1.5), "factor");
    assert!(!broken(&|b| b.rows[1 + 3] = -0.5), "scale's factor");
    assert!(!broken(&|b| b.ages[0] = 2.0), "run factor");
    assert!(!broken(&|b| b.ages[1] = 2.0), "run scale factor");
    assert!(!broken(&|b| b.ages[2] = 0.0), "empty run");
    assert!(!broken(&|b| b.ages[2] = 1.5), "part of a row");
    assert!(!broken(&|b| b.ages[3] = 0.0), "before the first row");
    assert!(!broken(&|b| b.ages[3] = 5.0), "after the last row");
    assert!(!broken(&|b| b.ages.push(1.0)), "a run of another size");
    assert!(!broken(&|b| {
        for _ in 0..40 {
            b.ages.extend([1.0, 1.0, 1.0, 4.0]);
        }
    }));
    assert!(!broken(&|b| b.learned = 5), "rows missing");
    assert!(!broken(&|b| b.resid.as_mut().unwrap().truncate(3)));
    assert!(!broken(&|b| b.resid.as_mut().unwrap()[0] = -2.0));
    assert!(!broken(&|b| b.resid.as_mut().unwrap()[0] = f64::INFINITY));
    assert!(broken(&|b| b.resid.as_mut().unwrap()[0] = 0.0));
    assert!(broken(&|b| b.resid.as_mut().unwrap()[0] = NOT_TAKEN));
    assert!(!broken(&|b| b.next_try = 4), "a try already passed");
    assert!(broken(&|b| b.next_try = 5));
    assert!(!broken(&|b| b.next_try = 10), "a try at the count");
    assert!(!broken(&|b| b.abandoned = true));
    assert!(!broken(&|b| b.failed = true));
    assert!(!broken(&|b| b.over_budget = true));
    assert!(!broken(&|b| b.passes = 1));

    // Signed residuals, for quantile alone.
    let signed = |f: &dyn Fn(&mut RefitBuf)| {
        let mut b = buffer(true);
        b.signed = true;
        f(&mut b);
        (b.fits_signed(1, 10, true, true), b.fits(1, 10, true))
    };
    assert_eq!(signed(&|_| {}), (true, false));
    assert_eq!(
        signed(&|b| b.resid.as_mut().unwrap()[0] = -5.0),
        (true, false)
    );
    assert_eq!(
        signed(&|b| b.resid.as_mut().unwrap()[0] = SIGNED_NOT_TAKEN),
        (true, false)
    );
    assert!(!signed(&|b| b.resid.as_mut().unwrap()[0] = f64::NAN).0);
    let mut none = buffer(false);
    none.signed = true;
    assert!(!none.fits_signed(1, 10, true, true), "no residuals");
    let mut b = buffer(true);
    b.signed = true;
    assert!(!b.fits_signed(1, 10, false, true), "no MAD");

    // Done: it holds nothing and plans no try.
    let done = |f: &dyn Fn(&mut RefitBuf)| {
        let mut b = buffer(true);
        b.take();
        f(&mut b);
        fits(&b, true)
    };
    assert!(done(&|_| {}));
    assert!(!done(&|b| b.rows.push(1.0)));
    assert!(!done(&|b| b.ages.push(1.0)));
    assert!(!done(&|b| b.next_try = 3));
    assert!(!done(&|b| b.resid.as_mut().unwrap().push(1.0)));
}

/// A run past the exact length is one decay by the factor's power.
#[test]
fn a_long_run_is_one_decay() {
    let mut got = Vec::new();
    Event::age_run(0.5, EXACT_RUN, |l, n| got.push((l, n)));
    Event::age_run(0.999_999, EXACT_RUN + 1, |l, n| got.push((l, n)));
    assert_eq!(
        got,
        [(0.5, EXACT_RUN), (pow_n(0.999_999, EXACT_RUN + 1), 1)]
    );
}

/// Each row's leverage is read from its own features: ten rows far out, the
/// last ten of 100, leave the try open.
#[test]
fn a_try_reads_each_rows_own_features() {
    let mut buf = rows_of(2, &[1.0; 100], |_| 1.0);
    for i in 90..100 {
        buf[i * 6] = 1000.0;
    }
    let rows = Rows::new(&buf, &[], 2);
    assert!(!try_settled(
        &rows,
        1.0,
        true,
        None,
        &[0.0, 0.0],
        16,
        agreeing(3)
    ));
}

/// A buffer of rows of the given features, unit weights and factors.
fn plain_rows(x: &[&[f64]]) -> Vec<f64> {
    let mut buf = Vec::new();
    for r in x {
        buf.extend_from_slice(r);
        buf.extend([0.0, 1.0, 1.0, 1.0]);
    }
    buf
}

/// The stop reads the largest move of a kept row's fitted value against the
/// floor and the rounding of that value's terms.
#[test]
fn the_stop_is_the_largest_move_against_the_floor_and_the_rounding() {
    let buf = plain_rows(&[&[1.0], &[2.0]]);
    let rows = Rows::new(&buf, &[], 1);
    let all = |_| true;
    // The fitted values move by 0.5 and 1.0.
    let moves = |floor| stops(&rows, true, &[0.0, 1.0], &[0.0, 1.5], floor, all);
    assert!(moves(1.0) && !moves(0.999));
    // Only the rows kept are read.
    assert!(stops(&rows, true, &[0.0, 1.0], &[0.0, 1.5], 0.6, |i| i == 0));

    // A move within 256 eps of the fitted values' terms is rounding: here
    // the terms are 4 · 4 = 16.
    let buf = plain_rows(&[&[4.0]]);
    let rows = Rows::new(&buf, &[], 1);
    let within = |moved: f64| stops(&rows, false, &[4.0 - moved / 4.0], &[4.0], 0.0, all);
    assert!(within(7e-13));
    assert!(!within(2e-12));
    // Exactly at the allowance, the terms being 1: within it.
    let buf = plain_rows(&[&[1.0]]);
    let rows = Rows::new(&buf, &[], 1);
    let r = REFIT_ROUNDING;
    assert!(stops(&rows, false, &[1.0 - r], &[1.0], 0.0, all));

    // The terms are each row's own, not the bound over every row: terms 4,
    // bound 8.
    let buf = plain_rows(&[&[4.0, 0.0], &[0.0, 4.0]]);
    let rows = Rows::new(&buf, &[], 2);
    let at = |d: f64| stops(&rows, false, &[1.0 - d, 1.0], &[1.0, 1.0], 0.0, all);
    assert!(at(r / 2.0));
    assert!(!at(1.5 * r));
}

/// A pass stops where no fitted value moved past `REFIT_TOL` of the scale.
#[test]
fn converged_is_the_stop_at_the_scales_tolerance() {
    let buf = plain_rows(&[&[1.0]]);
    let rows = Rows::new(&buf, &[], 1);
    let after = [0.0, 1.0];
    let at = |moved: f64, scale| converged(&rows, true, Some(&[0.0, 1.0 - moved]), &after, scale);
    assert!(at(2e-10, Some(4.0)));
    assert!(!at(8e-10, Some(4.0)));
    assert!(!at(2e-10, Some(1.0)));
    assert!(!at(2e-10, None));
    assert!(!converged(&rows, true, None, &after, Some(4.0)));
}

/// The move and the terms a pass makes, read in full.
#[test]
fn a_passes_move_and_its_terms() {
    let buf = plain_rows(&[&[2.0], &[-3.0]]);
    let rows = Rows::new(&buf, &[], 1);
    assert_eq!(pass_move(&rows, true, &[1.0, 1.0], &[2.0, 1.5]), (2.0, 6.5));
    assert_eq!(pass_move(&rows, false, &[1.0], &[-1.5]), (7.5, 4.5));
    assert_eq!(fitted_terms(&rows, &[-2.0, 1.5], true), 6.5);
    assert_eq!(fitted_terms(&rows, &[-1.5], false), 4.5);
}

/// The columns' largest `|x|`; a prefix is the buffer as it stood; a range
/// is its rows; the columns cut keep each row's tail.
#[test]
fn a_views_rows_prefix_and_columns() {
    let mut b = RefitBuf::new();
    b.learn_scored(&[-5.0, 1.0], 1.0, 0.0, 2.0, 0.5, 0.5, 10);
    b.age(0.5, 0.5, 10);
    b.learn_scored(&[2.0, -7.0], 2.0, 0.0, 3.0, 0.25, 0.25, 10);
    b.age(0.25, 0.25, 10);
    b.learn_scored(&[1.0, 3.0], 3.0, 0.0, 5.0, 0.75, 0.75, 10);
    let rows = Rows::new(&b.rows, &b.ages, 2);
    assert_eq!(rows.col_max(), [5.0, 7.0]);

    // The third row's ageing does not reach the first two: 2 · 1/4 · 1/2.
    let two = rows.prefix(2);
    assert_eq!(two.len(), 2);
    assert_eq!(two.decayed_weights(), [2.0 * 0.5 * 0.25, 3.0]);
    assert_eq!(rows.prefix(9).len(), 3);

    let mid = rows.range(1, 2);
    assert_eq!((mid.len(), mid.x(0), mid.y(0)), (1, &[2.0, -7.0][..], 2.0));
    assert_eq!(rows.range(2, 9).y(0), 3.0);

    assert_eq!(
        rows.with_columns(&[1]),
        [
            1.0, 1.0, 2.0, 0.5, 0.5, -7.0, 2.0, 3.0, 0.25, 0.25, 3.0, 3.0, 5.0, 0.75, 0.75
        ]
    );
}
