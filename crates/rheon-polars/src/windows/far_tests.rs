//! Windows read far from their rows, in half-lives, and at the ends of the
//! doubles (the 2026-11-23 review, PLAN 578d): each output here is held to
//! the definition written out at a scale where nothing underflows, since a
//! mean, a variance or a quantile is a ratio of weights and depends only on
//! the weights' proportions, however small each is seen from the row.
use rheon_core::{ClockCfg, OnClockReset};

use super::*;

const NAN: f64 = f64::NAN;

fn kernel(direction: Direction, half_life: f64, window: Option<f64>, closed: Closed) -> KernelDef {
    KernelDef {
        ties: crate::windows::Ties::Instant,
        direction,
        half_life,
        window_size: window,
        window_ns: None,
        closed,
        since: None,
    }
}

fn op(kernel: usize, stat: Stat) -> OpDef {
    OpDef {
        kernel,
        stat,
        input: 0,
        min_samples: 1,
        partial: Partial::Keep,
        bias: false,
        quantile: (stat == Stat::Quantile).then_some(0.5),
        max_state_bytes: None,
        interpolation: None,
        rank_method: None,
        quantile_center: QuantileCenter::default(),
    }
}

fn clock(gap_cap: f64) -> ClockCfg {
    ClockCfg {
        gap_cap,
        on_clock_reset: OnClockReset::Error,
        session_gap: None,
        min_backwards_jump: 0.0,
    }
}

/// Each operator's output at each row of `(stamp, value)` rows (NaN for a
/// null), one group, drained after every row and finished at the end; and
/// the core, for a check of its state.
fn outputs(
    kernels: Vec<KernelDef>,
    ops: Vec<OpDef>,
    cfg: ClockCfg,
    rows: &[(f64, f64)],
) -> (Vec<Vec<f64>>, Windows) {
    let n_ops = ops.len();
    let mut core = Windows::new(kernels, ops, cfg).unwrap();
    let mut out = vec![Vec::new(); n_ops];
    for &(t, x) in rows {
        let group = core.group(None);
        core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[x],
            accept: true,
            lists: &[],
        })
        .unwrap();
        for (o, col) in core.drain().values.into_iter().enumerate() {
            out[o].extend(col);
        }
    }
    for (o, col) in core.finish().values.into_iter().enumerate() {
        out[o].extend(col);
    }
    (out, core)
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{what}: {got} against {want}"
    );
}

/// `∫_a^b λ^(T - s) ds` / `∫_a^b λ^(s - T) ds`, the part of `[a, b]` on
/// the far side of `T` none: the integral itself, by Gauss-Legendre
/// quadrature of the integrand `2^(-|T - s| / h)`, five nodes a panel and
/// no panel longer than half a half-life (the rule's error there is
/// under `1e-17` of the panel). Every term is above 0, so nothing
/// cancels however far `[a, b]` is from `T`, and it shares no closed
/// form with `mass_between`: that took the difference of two masses from
/// `T`, which this function took too, and both were 0 from 54 half-lives
/// (review 2026-11-23, WIN-1). What lies more than 64 half-lives past the
/// interval's near end is under `2^-64` of it and is left out, so an
/// interval with no far end has a sum.
pub(super) fn mass_bf(k: &KernelDef, t: f64, a: f64, b: f64) -> f64 {
    let (a, b) = match k.direction {
        Direction::Backward => (a, b.min(t)),
        Direction::Forward => (a.max(t), b),
    };
    if b <= a {
        return 0.0;
    }
    let h = k.half_life;
    if h.is_infinite() {
        return b - a;
    }
    // From the near end `s0` outward over `len`, `s = s0 ± u`.
    let (s0, sign) = match k.direction {
        Direction::Backward => (b, -1.0),
        Direction::Forward => (a, 1.0),
    };
    let len = (b - a).min(64.0 * h);
    let panels = (len / (0.5 * h)).ceil().max(1.0);
    let width = len / panels;
    // The five-point rule on [-1, 1]: nodes 0 and
    // `±(1/3) sqrt(5 ∓ 2 sqrt(10/7))`, weights `128/225` and
    // `(322 ± 13 sqrt(70)) / 900`.
    let r = (10.0_f64 / 7.0).sqrt();
    let (x1, x2) = ((5.0 - 2.0 * r).sqrt() / 3.0, (5.0 + 2.0 * r).sqrt() / 3.0);
    let s70 = 70.0_f64.sqrt();
    let (w0, w1, w2) = (
        128.0 / 225.0,
        (322.0 + 13.0 * s70) / 900.0,
        (322.0 - 13.0 * s70) / 900.0,
    );
    let rule = [(0.0, w0), (-x1, w1), (x1, w1), (-x2, w2), (x2, w2)];
    let mut total = 0.0;
    // Farthest panel first: the smallest terms are added first.
    for p in (0..panels as usize).rev() {
        let mid = (p as f64 + 0.5) * width;
        let mut panel = 0.0;
        for (x, w) in rule {
            let s = s0 + sign * (mid + 0.5 * width * x);
            panel += w * (-((t - s).abs() / h)).exp2();
        }
        total += 0.5 * width * panel;
    }
    total
}
/// WIN-1, each form of an interval's mass against the integral itself
/// ([`mass_bf`]: quadrature of the decay, no closed form): the plain form,
/// the one a backward window's cut takes through its memo, and the one a
/// forward mean's close takes from its sums' anchor. The intervals lie on
/// either side of the row and across it (only the part on the kernel's
/// side counts), touch it, are empty, and sit up to 900 half-lives from it,
/// where the difference of two masses from the row was 0. With no decay
/// each is the length.
#[test]
fn each_form_of_an_intervals_mass_is_its_integral() {
    let near = |got: f64, want: f64, what: &str| {
        assert!(
            (got - want).abs() <= 1e-12 * want.abs(),
            "{what}: {got:e} against {want:e}"
        );
    };
    for h in [0.3, 1.0, 7.0, f64::INFINITY] {
        for direction in [Direction::Backward, Direction::Forward] {
            let k = kernel(direction, h, Some(1e6), Closed::Right);
            let mut memo = DecayMemo::default();
            // `(a, b)` as distances from the row on the kernel's side.
            for (lo, hi) in [
                (0.0, 0.25),
                (0.5, 2.5),
                (-1.5, 2.0),
                (-3.0, -1.0),
                (2.0, 2.0),
                (10.0, 10.001),
                (53.0, 55.5),
                (200.0, 260.0),
                (900.0 * h.min(1.0), 900.0 * h.min(1.0) + 0.75),
            ] {
                let t = 1000.0;
                let (a, b) = match direction {
                    Direction::Backward => (t - hi, t - lo),
                    Direction::Forward => (t + lo, t + hi),
                };
                let what = format!("h {h} {direction:?} [{a}, {b}] from {t}");
                let want = mass_bf(&k, t, a, b);
                let got = mass_between(&k, t, a, b);
                assert_eq!(want > 0.0, hi > lo.max(0.0), "{what}");
                near(got, want, &what);
                // Through the memo: the same function of the same bits,
                // asked twice.
                for _ in 0..2 {
                    let memoed = mass_between_in(&k, &mut memo, t, a, b);
                    assert_eq!(memoed.to_bits(), got.to_bits(), "{what}, memo");
                }
                if direction == Direction::Forward && a >= t {
                    // A close reads the open row's interval from its sums'
                    // anchor: from the row itself that is the plain form,
                    // and from a time between the row and the interval it
                    // is the mass seen from there.
                    for from in [t, t + 0.5 * lo] {
                        let closed = mass_between_close(&k, &mut memo, t, from, a, b);
                        let seen = if h.is_infinite() { t } else { from };
                        near(
                            closed,
                            mass_bf(&k, seen, a, b),
                            &format!("{what}, close from {from}"),
                        );
                    }
                }
            }
        }
    }
}

/// A backward interval's mass is taken from its far end (`mass_back`):
/// the length below `MASS_LINEAR_BELOW` of a half-life, the far end's
/// discount times `(h / ln 2) expm1(u)` below one half-life, the
/// difference of the ends' discounts from one on. Each side of each switch,
/// and a far end 1,100 half-lives back, whose discount is 0, against the
/// integral; through the memo the same bits. From a half-life of `2^511`
/// it is the near end's discount times the interval's own mass.
#[test]
fn a_backward_mass_is_its_integral_on_each_side_of_each_switch() {
    for h in [0.3, 1.0, 7.0, 1e6] {
        let k = kernel(Direction::Backward, h, Some(1e9 * h), Closed::Right);
        let mut memo = DecayMemo::default();
        // `(far, len)`: the far end's distance from the row and the
        // interval's length, in half-lives. The far end is at 0, so an
        // interval of `1e-17` half-lives is one the doubles hold.
        for (far, len) in [
            (5.0, 1e-17),
            (5.0, 1e-15),
            (0.5, 0.25),
            (2.0, 1.0 - 1e-12),
            (2.0, 1.0),
            (2.0, 1.0 + 1e-12),
            (10.0, 3.0),
            (100.0, 1e-3),
            (100.0, 99.0),
            (1100.0, 100.0),
        ] {
            let t = far * h;
            let (a, b) = (0.0, len * h);
            let what = format!("h {h}, [{a}, {b}] from {t}");
            let want = mass_bf(&k, t, a, b);
            let got = mass_between(&k, t, a, b);
            assert!(want > 0.0 && got > 0.0, "{what}: {got:e} against {want:e}");
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "{what}: {got:e} against {want:e}"
            );
            for _ in 0..2 {
                let memoed = mass_between_in(&k, &mut memo, t, a, b);
                assert_eq!(memoed.to_bits(), got.to_bits(), "{what}, memo");
            }
        }
    }
    let k = kernel(Direction::Backward, 1e200, Some(1e300), Closed::Right);
    let (t, a, b) = (3e200, 1e200, 2.5e200);
    assert_eq!(
        mass_between(&k, t, a, b).to_bits(),
        (k.discount(t - b) * k.mass(b - a)).to_bits()
    );
}

/// WIN-1: a backward mean read 54 half-lives after its last value. Its
/// window's mass was `M(far) − M(near)`, which cancels to 0 once both
/// masses round to `h / ln 2`, so a null row read the mean as null and the
/// variance as null, and a row two values old dropped the older value. The
/// windowed mean with a window that holds every row of weight is the
/// unbounded one.
#[test]
fn a_backward_window_read_far_past_its_rows_keeps_their_proportions() {
    let ks = || {
        vec![
            kernel(Direction::Backward, 1.0, None, Closed::Right),
            kernel(Direction::Backward, 1.0, Some(200.0), Closed::Right),
        ]
    };
    let mut var = op(1, Stat::Var);
    var.bias = true;
    let ops = vec![op(0, Stat::Mean), op(1, Stat::Mean), var];
    let (out, _) = outputs(ks(), ops.clone(), clock(1e9), &[(0.0, 42.0), (54.0, NAN)]);
    close(out[0][1], 42.0, "unbounded");
    close(out[1][1], 42.0, "windowed");
    close(out[2][1], 0.0, "windowed variance");
    // 100 held over [−146, 0] and 200 over (0, 1], seen from 54: masses
    // `c (2^-54 − 2^-200)` and `c 2^-54`.
    let (out, _) = outputs(
        ks(),
        ops,
        clock(1e9),
        &[(0.0, 100.0), (1.0, 200.0), (54.0, NAN)],
    );
    let want = (100.0 * (1.0 - 2f64.powi(-146)) + 200.0) / (2.0 - 2f64.powi(-146));
    close(out[0][2], 150.0, "unbounded");
    close(out[1][2], want, "windowed");
}

/// WIN-1, looking ahead: the row at 0 sees 42 held over `[54, 200]`, then
/// 100 over `[54, 55)` and 200 over `[55, 200]`, every mass about `2^-54`
/// of the row's own.
#[test]
fn a_forward_window_read_far_ahead_of_its_rows_keeps_their_proportions() {
    let ks = || vec![kernel(Direction::Forward, 1.0, Some(200.0), Closed::Right)];
    let (out, _) = outputs(
        ks(),
        vec![op(0, Stat::Mean)],
        clock(1e9),
        &[(0.0, 1.0), (54.0, 42.0), (201.0, 99.0)],
    );
    close(out[0][0], 42.0, "one value");
    let (out, _) = outputs(
        ks(),
        vec![op(0, Stat::Mean)],
        clock(1e9),
        &[(0.0, 1.0), (54.0, 100.0), (55.0, 200.0), (201.0, 999.0)],
    );
    // `c 2^-54 (1 − 2^-1)` against `c 2^-55 (1 − 2^-145)`.
    let (a, b) = (0.5, 0.5 * (1.0 - 2f64.powi(-145)));
    close(out[0][0], (100.0 * a + 200.0 * b) / (a + b), "two values");
}

/// WIN-2 (3): a forward mean whose window holds a value only far ahead of
/// the row and is closed by a null row: the close discounted it from the
/// row, `2^-1102`, which underflows. A mean is a ratio, the same seen from
/// any time, so the close reads it where its sums are anchored: at the
/// first row in the window with a value.
#[test]
fn a_forward_mean_closed_far_from_its_row_is_its_value() {
    let (out, _) = outputs(
        vec![kernel(Direction::Forward, 1.0, Some(1202.0), Closed::Right)],
        vec![op(0, Stat::Mean)],
        clock(1e9),
        &[(1198.0, NAN), (2300.0, 42.0), (2401.0, NAN)],
    );
    close(out[0][0], 42.0, "row 0");
    // The window's oldest rows null, and two values: 42 over `[2300, 2302)`
    // and 50 over `[2302, 2400]`, masses `c (1 − 2^-2)` and `c 2^-2 (1 −
    // 2^-98)` from the first of them. The row that closes the window is
    // the one that ends the 50's interval, or one after it.
    let (a, b) = (0.75, 0.25 * (1.0 - 2f64.powi(-98)));
    let want = (42.0 * a + 50.0 * b) / (a + b);
    for last in [vec![(2401.0, NAN)], vec![(2350.0, NAN), (2401.0, 7.0)]] {
        let mut rows = vec![(1198.0, NAN), (1199.0, NAN), (2300.0, 42.0), (2302.0, 50.0)];
        rows.extend(last);
        let (out, _) = outputs(
            vec![kernel(Direction::Forward, 1.0, Some(1202.0), Closed::Right)],
            vec![op(0, Stat::Mean)],
            clock(1e9),
            &rows,
        );
        close(out[0][0], want, "two values, row 0");
    }
}

/// WIN-2 (1), (2): a quantile's weights are its rows' discounts, which past
/// 1074 half-lives underflow seen from a row that is not theirs. Its value
/// depends only on their proportions, so the same rows moved together give
/// the same quantile.
#[test]
fn a_quantile_far_from_its_anchor_is_the_quantile_of_the_rows_moved_close() {
    let backward = |rows: &[(f64, f64)]| {
        outputs(
            vec![
                kernel(Direction::Backward, 1.0, Some(2000.0), Closed::Right),
                kernel(Direction::Backward, 1.0, None, Closed::Right),
            ],
            vec![op(0, Stat::Quantile), op(1, Stat::Quantile)],
            clock(1e9),
            rows,
        )
        .0
    };
    // Row 3 holds 42 alone in its window, its newest rows null.
    let out = backward(&[(0.0, 99.0), (10.0, 42.0), (1100.0, NAN), (2001.0, NAN)]);
    assert!(!out[1][3].is_nan(), "the unbounded quantile");
    assert_eq!(out[0][3].to_bits(), out[1][3].to_bits(), "{:?}", out);
    let forward = |rows: &[(f64, f64)]| {
        outputs(
            vec![kernel(Direction::Forward, 1.0, Some(5000.0), Closed::Right)],
            vec![op(0, Stat::Quantile)],
            clock(1e9),
            rows,
        )
        .0
    };
    // Row 1 sees 100, 100 and 300 at weights 4 : 2 : 1, 1199 half-lives on;
    // the last row closes every window before it.
    let xs = [1.0, 2.0, 100.0, 100.0, 300.0, 7.0];
    let rows = |t: [f64; 6]| t.into_iter().zip(xs).collect::<Vec<_>>();
    let far = forward(&rows([0.0, 1.0, 1200.0, 1201.0, 1202.0, 1e4]));
    let near = forward(&rows([0.0, 1.0, 2.0, 3.0, 4.0, 1e4]));
    assert!(!near[0][1].is_nan());
    assert_eq!(
        far[0][1].to_bits(),
        near[0][1].to_bits(),
        "{far:?} {near:?}"
    );
}

/// WIN-8: null rows discount a mean's sums, numerator and mass alike, so
/// the mean is the same on every null row, however far: 42 over `(−∞, 0]`
/// and 50 over `(0, 1]` weigh the same from any later row, a mean of 46
/// and a variance of 16, 32 with the count correction. The sums sank into
/// the subnormals, the mean went to 33, then null; a row with no value now
/// moves no anchor, and a ratio is read where its sums are anchored (PLAN
/// 584 B4b, option (d)).
#[test]
fn a_mean_over_null_rows_holds_however_far_they_run() {
    let rows: Vec<(f64, f64)> = (0..1100)
        .map(|i| {
            (
                f64::from(i),
                [42.0, 50.0].get(i as usize).copied().unwrap_or(NAN),
            )
        })
        .collect();
    let k = || vec![kernel(Direction::Backward, 1.0, None, Closed::Right)];
    let (out, _) = outputs(
        k(),
        vec![op(0, Stat::Mean), op(0, Stat::Var), op(0, Stat::Std)],
        clock(1e9),
        &rows,
    );
    for (i, ((m, v), s)) in out[0].iter().zip(&out[1]).zip(&out[2]).enumerate().skip(1) {
        close(*m, 46.0, &format!("mean at row {i}"));
        close(*v, 32.0, &format!("variance at row {i}"));
        close(*s, 32f64.sqrt(), &format!("std at row {i}"));
    }
}

/// WIN-8 (2): under `"left"` a row reads its window without itself, so
/// at 540 and at 1080 the window holds 42 and 50 alone, 539 half-lives and
/// more back: the variance went null at 540, the mean at 1080. Read where
/// their sums are anchored, they hold (PLAN 584 B4b, option (d)).
#[test]
fn a_left_closed_window_far_from_its_rows_keeps_their_proportions() {
    let k = || vec![kernel(Direction::Backward, 1.0, Some(5000.0), Closed::Left)];
    let ops = || vec![op(0, Stat::Mean), op(0, Stat::Var)];
    let (out, _) = outputs(
        k(),
        ops(),
        clock(1e9),
        &[(0.0, 42.0), (1.0, 50.0), (540.0, 60.0), (1080.0, 70.0)],
    );
    close(out[0][2], 46.0, "mean at 540");
    close(out[1][2], 32.0, "variance at 540");
    let (out, _) = outputs(
        k(),
        ops(),
        clock(1e9),
        &[(0.0, 42.0), (1.0, 50.0), (1080.0, 70.0)],
    );
    close(out[0][2], 46.0, "mean at 1080");
}

/// WIN-8 (3): a windowed kernel's operators on two columns, one null for
/// 2,600 half-lives while the other is valued on every row. Rows 100 apart,
/// a window of 3,000: when row 0 leaves at 3,100 the rest turn over into the
/// older stack, whose sums for `x` held 42 at 500 and 50 at 501 anchored at
/// the newest row with `y` beside them, 2,600 half-lives on, where every
/// mass is 0: the mean and the variance read null. Each operator now keeps
/// its own anchor on each held row: 42 over `(400, 500]` and 50 over `(500,
/// 501]` weigh the same from any later row, a mean of 46 and a variance of
/// 32, until 500 leaves the window at 3,500.
#[test]
fn a_windowed_operator_null_for_a_long_run_beside_a_valued_one_keeps_its_proportions() {
    let mut times: Vec<f64> = (0..=40).map(|i| f64::from(i) * 100.0).collect();
    times.insert(6, 501.0);
    let rows: Vec<(f64, [f64; 2])> = times
        .iter()
        .map(|&t| {
            let x = match t {
                500.0 => 42.0,
                501.0 => 50.0,
                _ => NAN,
            };
            (t, [x, (t / 100.0).floor() % 7.0])
        })
        .collect();
    for closed in [Closed::Right, Closed::Left, Closed::Both, Closed::Neither] {
        let y = |stat| OpDef {
            input: 1,
            ..op(0, stat)
        };
        let mut core = Windows::new(
            vec![kernel(Direction::Backward, 1.0, Some(3000.0), closed)],
            vec![op(0, Stat::Mean), op(0, Stat::Var), y(Stat::Mean)],
            clock(1e9),
        )
        .unwrap();
        let mut out = vec![Vec::new(); 3];
        for (t, x) in &rows {
            let group = core.group(None);
            core.push(&RowIn {
                group,
                clock: Some(ClockValue::F64(*t)),
                session: None,
                values: x,
                accept: true,
                lists: &[],
            })
            .unwrap();
            for (o, col) in core.drain().values.into_iter().enumerate() {
                out[o].extend(col);
            }
        }
        for (o, col) in core.finish().values.into_iter().enumerate() {
            out[o].extend(col);
        }
        for (i, &t) in times.iter().enumerate() {
            // Read without the row under "left" and "none": 501's own read
            // has 42 alone.
            if (3100.0..3500.0).contains(&t) {
                close(out[0][i], 46.0, &format!("{closed:?}: mean at {t}"));
                close(out[1][i], 32.0, &format!("{closed:?}: variance at {t}"));
            }
        }
    }
}

/// WIN-10, WIN-4, WIN-5 (option (b)): a half-life near the largest double is
/// a kernel `check` takes, under which rows a few units apart weigh alike.
/// A mean's sum `m·x`, the unbounded mass `h / ln 2` and the variance's `V1²`
/// overflowed on ordinary values, and the outputs came out infinite or null.
/// Keeping each kernel's masses in a power-of-two unit `2^k` from `h >= 2^511`
/// (and `t * scale` where `t ln 2 / h < 2^-53`) keeps `h * scale < 2^511` with
/// no extra state bytes and no change below `2^511`.
/// Unbounded, the first value is held from before the stretch, a
/// mass `m₀ = h / ln 2` against the 1 of each later row: a mean of 10, and
/// a count-corrected variance `q V1 / 2e` of `500 (m₀ + 2) / (4 m₀ + 2)`,
/// 125. Read at 2 over a window of 10 the first value is held over `[−8,
/// 0]`: masses 8, 1 and 1, a mean of 13 and a variance of `410 · 10 / 34`.
#[test]
fn a_half_life_near_the_largest_double_weighs_its_rows_alike() {
    let below_cut = f64::from_bits(held_mass::MASS_SCALE_FROM.to_bits() - 1);
    for h in [
        1e150,
        below_cut,
        held_mass::MASS_SCALE_FROM,
        1e200,
        1e210,
        1e300,
        1e308,
        1.5e308,
        f64::MAX,
    ] {
        let (out, core) = outputs(
            vec![
                kernel(Direction::Backward, h, None, Closed::Right),
                kernel(Direction::Backward, h, Some(10.0), Closed::Right),
            ],
            vec![
                op(0, Stat::Mean),
                op(1, Stat::Mean),
                op(0, Stat::Var),
                op(1, Stat::Std),
            ],
            clock(1e9),
            &[(0.0, 10.0), (1.0, 20.0), (2.0, 30.0)],
        );
        core.check().unwrap();
        close(out[0][2], 10.0, &format!("h {h}: unbounded mean"));
        close(out[1][2], 13.0, &format!("h {h}: windowed mean"));
        close(out[2][2], 125.0, &format!("h {h}: unbounded variance"));
        close(
            out[3][2],
            (410.0 * 10.0 / 34.0f64).sqrt(),
            &format!("h {h}: windowed std"),
        );
    }
}

/// WIN-4, WIN-5, WIN-10 (option (b)): the mass unit is 1.0 below `2^511` and
/// for `inf`, and otherwise a power of two `2^-k` placing `h * scale` in
/// `[2^510, 2^511)`. Below `2^511`, `mass`, `clock_mass` and `mass_held_in`
/// match the unscaled closed form to the bit whenever `t ln 2 / h >= 2^-53`.
#[test]
fn mass_scale_is_one_below_2_511_and_bounds_huge_half_lives() {
    let limit = held_mass::MASS_SCALE_FROM;
    let below = f64::from_bits(limit.to_bits() - 1);
    assert_eq!(limit, 2f64.powi(511));
    for h in [
        f64::MIN_POSITIVE,
        0.5,
        10.0,
        1e100,
        1e150,
        below,
        f64::INFINITY,
    ] {
        let k = kernel(Direction::Backward, h, None, Closed::Right);
        assert_eq!(k.mass_scale(), 1.0, "h = {h}");
    }
    let half_limit = 2f64.powi(510);
    for h in [
        limit,
        2f64.powi(512),
        1e200,
        1e210,
        1e300,
        1e308,
        1.5e308,
        f64::MAX,
    ] {
        let k = kernel(Direction::Backward, h, None, Closed::Right);
        let s = k.mass_scale();
        assert!(s > 0.0 && s < 1.0, "h = {h}: scale {s}");
        // Exact power of two: zero mantissa bits.
        assert_eq!(s.to_bits() & ((1u64 << 52) - 1), 0, "h = {h}: {s}");
        let hs = h * s;
        assert!(
            (half_limit..limit).contains(&hs),
            "h = {h}: scaled {hs:e} outside [2^510, 2^511)"
        );
        let m0 = hs / std::f64::consts::LN_2;
        assert!((m0 * m0).is_finite(), "h = {h}: m0^2 overflowed");
        assert!((m0 * 1e100).is_finite(), "h = {h}: m0 * 1e100 overflowed");
        assert_eq!(k.mass(f64::INFINITY).to_bits(), m0.to_bits(), "h = {h}");
        let mut memo = DecayMemo::default();
        assert_eq!(
            k.mass_held_in(f64::INFINITY, &mut memo).to_bits(),
            m0.to_bits(),
            "held inf h = {h}"
        );
        assert_eq!(
            k.mass_held_in(1.0, &mut memo).to_bits(),
            s.to_bits(),
            "held 1.0 h = {h}"
        );
    }
    // Below `2^511`, a tiny step whose `t ln 2 / h` underflows to 0 still
    // returns `t` (both `mass` and `clock_mass`), never 0.
    let k150 = kernel(Direction::Backward, 1e150, None, Closed::Right);
    assert_eq!(k150.mass(1e-180).to_bits(), 1e-180f64.to_bits());
    assert_eq!(k150.clock_mass(1e-180).to_bits(), 1e-180f64.to_bits());
    // Bit identity below `2^511` wherever `t ln 2 / h >= 2^-53`.
    let ln2 = std::f64::consts::LN_2;
    for h in [0.5, 5.0, 1000.0, 1e9, 1e12, 1e150, below] {
        let k = kernel(Direction::Backward, h, None, Closed::Right);
        let mut memo = DecayMemo::default();
        for mult in [1e-14, 1e-6, 1e-3, 0.05, 1.0, 10.0, 100.0] {
            let t = h * mult;
            if !t.is_finite() {
                continue;
            }
            let old = -(h / ln2) * (-(t * ln2 / h)).exp_m1();
            assert_eq!(k.mass(t).to_bits(), old.to_bits(), "mass h={h} t={t}");
            assert_eq!(
                k.clock_mass(t).to_bits(),
                old.to_bits(),
                "clock_mass h={h} t={t}"
            );
            let old_held = if t / h >= held_mass::HELD_MASS_FROM {
                (h / ln2) * (1.0 - k.discount(t))
            } else {
                old
            };
            assert_eq!(
                k.mass_held_in(t, &mut memo).to_bits(),
                old_held.to_bits(),
                "mass_held_in h={h} t={t}"
            );
        }
    }
}

/// WIN-10 and WIN-4: `[1e100, 1e100]` at `h = 1e210` (and up to `f64::MAX`),
/// `[10, 20]` at `1e308` and `1.5e308`, and `Stat::Rate` (backward unbounded,
/// backward windowed, forward windowed) across `1e150..=f64::MAX` plus short
/// and infinite half-lives.
#[test]
fn extreme_half_lives_keep_large_values_rates_and_forward_means() {
    for h in [1e150, 1e200, 1e210, 1e300, 1e308, 1.5e308, f64::MAX] {
        // WIN-10: `[1e100, 1e100]` at `1e210` overflowed `m * x` to `+inf`.
        let (out, core) = outputs(
            vec![kernel(Direction::Backward, h, None, Closed::Right)],
            vec![op(0, Stat::Mean)],
            clock(1e9),
            &[(0.0, 1e100), (1.0, 1e100)],
        );
        core.check().unwrap();
        close(out[0][0], 1e100, &format!("h {h}: [1e100, 1e100] row 0"));
        close(out[0][1], 1e100, &format!("h {h}: [1e100, 1e100] row 1"));

        // WIN-10 / WIN-4: `[10, 20]` at `1e308` gave `+inf`, at `1.5e308` null;
        // rate at `1.5e308` gave `0.0` because `h / ln 2` overflowed.
        let (out, core) = outputs(
            vec![
                kernel(Direction::Backward, h, None, Closed::Right),
                kernel(Direction::Backward, h, Some(10.0), Closed::Right),
                kernel(Direction::Forward, h, Some(10.0), Closed::Right),
            ],
            vec![
                op(0, Stat::Mean),
                op(0, Stat::Rate),
                op(1, Stat::Rate),
                op(2, Stat::Mean),
                op(2, Stat::Rate),
            ],
            clock(1e9),
            &[(0.0, 10.0), (1.0, 20.0), (2.0, 30.0), (12.0, 40.0)],
        );
        core.check().unwrap();
        close(out[0][1], 10.0, &format!("h {h}: [10, 20] unbounded mean"));
        assert!(out[1][0].is_nan(), "h {h}: rate at span 0 is null");
        close(out[1][1], 30.0, &format!("h {h}: unbounded rate at t=1"));
        close(out[1][2], 30.0, &format!("h {h}: unbounded rate at t=2"));
        close(
            out[1][3],
            100.0 / 12.0,
            &format!("h {h}: unbounded rate at t=12"),
        );
        close(out[2][2], 30.0, &format!("h {h}: windowed rate at t=2"));
        // At t=12 over (2, 12], only row (12, 40) is inside the window of 10.
        close(out[2][3], 4.0, &format!("h {h}: windowed rate at t=12"));
        // Forward from t=0 over (0, 10]: 20 held over [1, 2) (mass 1) and 30
        // over [2, 10] (mass 8), mean = (20 + 240) / 9; sum = 20 + 30 = 50 over span 10.
        close(
            out[3][0],
            260.0 / 9.0,
            &format!("h {h}: forward mean at t=0"),
        );
        close(out[4][0], 5.0, &format!("h {h}: forward rate at t=0"));
    }

    // Short, huge and no decay on a finite window: rate and mean stay accurate
    // across all three regimes.
    let ln2 = std::f64::consts::LN_2;
    for h in [0.5, 10.0, 1e150, 1.5e308, f64::MAX, f64::INFINITY] {
        let (out, core) = outputs(
            vec![
                kernel(Direction::Backward, h, Some(10.0), Closed::Right),
                kernel(Direction::Forward, h, Some(10.0), Closed::Right),
            ],
            vec![
                op(0, Stat::Mean),
                op(0, Stat::Rate),
                op(0, Stat::Var),
                op(1, Stat::Mean),
                op(1, Stat::Rate),
            ],
            clock(1e9),
            &[(0.0, 10.0), (1.0, 20.0), (2.0, 30.0), (12.0, 40.0)],
        );
        core.check().unwrap();
        if h.is_finite() && h >= 1e150 || h.is_infinite() {
            close(out[0][2], 13.0, &format!("h {h}: bwd mean"));
            close(out[1][2], 30.0, &format!("h {h}: bwd rate"));
            close(out[2][2], 410.0 * 10.0 / 34.0, &format!("h {h}: bwd var"));
            close(out[3][0], 260.0 / 9.0, &format!("h {h}: fwd mean"));
            close(out[4][0], 5.0, &format!("h {h}: fwd rate"));
        } else {
            let d1 = (-1.0 / h).exp2();
            let d2 = (-2.0 / h).exp2();
            let span_m = (h / ln2) * (1.0 - d2);
            close(
                out[1][2],
                (10.0 * d2 + 20.0 * d1 + 30.0) / span_m,
                &format!("h {h}: short-decay rate"),
            );
            assert!(out[0][2].is_finite() && out[2][2].is_finite());
            assert!(out[3][0].is_finite() && out[4][0].is_finite());
        }
    }
}

/// WIN-4/10 (option (b)) with tiny steps (`1e-12`) at extreme half-lives:
/// where `t * ln 2 / h < 2^-53` (subnormal at `h = f64::MAX`), `mass` uses
/// the interval length `t * scale` directly instead of `exp_m1`, keeping means
/// and rates accurate to full precision rather than ~1e-4 off.
///
/// Scope boundary (option (c), not implemented here): at `h = f64::MAX`
/// (`scale = 2^-513`), a windowed unbiased variance over steps under `1e-9`
/// still returns null because `e = Σ m_i m_j ~ (1e-9 * 2^-513)^2` underflows
/// `f64::MIN_SUBNORMAL` (`REVIEW-2026-11-23-OUTCOMES.md`, WIN-5).
#[test]
fn small_steps_at_huge_half_lives_weigh_accurately_and_document_var_floor() {
    let dt = 1e-12;
    let w = 10.0 * dt;
    let rows = [(0.0, 10.0), (dt, 20.0), (2.0 * dt, 30.0), (12.0 * dt, 40.0)];
    for h in [
        1e150,
        held_mass::MASS_SCALE_FROM,
        1e200,
        1e308,
        1.5e308,
        f64::MAX,
    ] {
        let mut var_biased = op(0, Stat::Var);
        var_biased.bias = true;
        let (out, core) = outputs(
            vec![
                kernel(Direction::Backward, h, Some(w), Closed::Right),
                kernel(Direction::Forward, h, Some(w), Closed::Right),
            ],
            vec![
                op(0, Stat::Mean),
                op(0, Stat::Rate),
                var_biased,
                op(1, Stat::Mean),
                op(1, Stat::Rate),
            ],
            clock(1e9),
            &rows,
        );
        core.check().unwrap();
        close(out[0][2], 13.0, &format!("h {h}: tiny-step bwd mean"));
        close(
            out[1][2],
            60.0 / (2.0 * dt),
            &format!("h {h}: tiny-step bwd rate"),
        );
        close(out[2][2], 41.0, &format!("h {h}: tiny-step biased var"));
        close(
            out[3][0],
            260.0 / 9.0,
            &format!("h {h}: tiny-step fwd mean"),
        );
        close(out[4][0], 50.0 / w, &format!("h {h}: tiny-step fwd rate"));
    }

    // Documented option (b) boundary for WIN-5: at `h = f64::MAX`, `scale = 2^-513`,
    // so a windowed unbiased variance over `1e-9` steps underflows `e = Σ m_i m_j`
    // (`8 * (1e-9 * 2^-513)^2 < 2^-1074`) and returns null (NaN), whereas
    // biased variance and mean stay accurate.
    let tiny = 1e-9;
    let (out, core) = outputs(
        vec![kernel(
            Direction::Backward,
            f64::MAX,
            Some(10.0 * tiny),
            Closed::Right,
        )],
        vec![op(0, Stat::Mean), op(0, Stat::Var)],
        clock(1e9),
        &[(0.0, 10.0), (tiny, 20.0), (2.0 * tiny, 30.0)],
    );
    core.check().unwrap();
    close(out[0][2], 13.0, "1e-9 step mean at f64::MAX");
    assert!(
        out[1][2].is_nan(),
        "expected null unbiased var when pairs' product e underflows at f64::MAX (option (c) boundary), got {}",
        out[1][2]
    );
}

/// Hard rule 9 / zero-mass rows at extreme half-lives: repeated stamps
/// (zero held interval, mass 0) and null values (`NaN`, including leading
/// nulls) never poison sums with NaN and leave means/variances invariant.
#[test]
fn zero_mass_and_null_rows_do_not_poison_extreme_half_lives() {
    for h in [0.5, 1e150, 1e200, 1.5e308, f64::MAX, f64::INFINITY] {
        let mut ks = vec![kernel(Direction::Backward, h, Some(10.0), Closed::Right)];
        let mut ops = vec![op(0, Stat::Mean), op(0, Stat::Var), op(0, Stat::Rate)];
        if h.is_finite() {
            ks.push(kernel(Direction::Backward, h, None, Closed::Right));
            ops.push(op(1, Stat::Mean));
            ops.push(op(1, Stat::Var));
            ops.push(op(1, Stat::Rate));
        }
        // Leading null, repeated stamp (mass 0), mid-stream null, repeated stamp.
        let rows = [
            (0.0, NAN),
            (1.0, 10.0),
            (1.0, 999.0),
            (2.0, NAN),
            (3.0, 20.0),
            (3.0, -999.0),
            (4.0, 30.0),
        ];
        let (out, core) = outputs(ks.clone(), ops.clone(), clock(1e9), &rows);
        core.check().unwrap();
        // Leading null yields null outputs; later rows stay finite with no NaN
        // poisoning from the zero-mass repeated stamps or null values.
        assert!(out[0][0].is_nan(), "h {h}: leading null mean");
        assert!(out[1][0].is_nan(), "h {h}: leading null var");
        // Without the repeated-stamp 999/-999 rows, means and variances match
        // (repeated stamps hold interval length 0 so weigh nothing in mean/var).
        let clean = [
            (0.0, NAN),
            (1.0, 10.0),
            (2.0, NAN),
            (3.0, 20.0),
            (4.0, 30.0),
        ];
        let (want, _) = outputs(ks, ops, clock(1e9), &clean);
        // Row 6 of `rows` corresponds to row 4 of `clean` (t = 4.0).
        close(out[0][6], want[0][4], &format!("h {h}: windowed mean"));
        close(out[1][6], want[1][4], &format!("h {h}: windowed var"));
        assert!(out[2][6].is_finite(), "h {h}: windowed rate");
        if h.is_finite() {
            close(out[3][6], want[3][4], &format!("h {h}: unbounded mean"));
            close(out[4][6], want[4][4], &format!("h {h}: unbounded var"));
            assert!(out[5][6].is_finite(), "h {h}: unbounded rate");
        }
    }
}

/// Extreme half-lives with `clock_mass` on spans near `f64::MAX`: `clock_mass`
/// never overflows for any finite span (even `t = 1e308` or `f64::MAX` at
/// `h = f64::MAX`).
#[test]
fn clock_mass_stays_finite_for_huge_finite_spans() {
    let ln2 = std::f64::consts::LN_2;
    for h in [1e200, 1e308, 1.5e308, f64::MAX] {
        let k = kernel(Direction::Backward, h, None, Closed::Right);
        // `t = h`: `∫_0^h 2^(-s/h) ds = (h / ln 2) * 0.5 = 0.5 * h / ln 2`,
        // always <= 0.722 * h < f64::MAX.
        let got = k.clock_mass(h);
        let want = (0.5 * h) / ln2;
        assert!(got.is_finite(), "h = {h}: got {got}");
        close(got, want, &format!("h {h}: clock_mass(h)"));
        // Tiny span near underflow stays exact without scaling through `scale`.
        let tiny = 1e-200;
        assert_eq!(k.clock_mass(tiny), tiny, "h = {h}: clock_mass(1e-200)");
    }
}

/// WIN-9: a number clock whose every step is finite can run past the
/// largest double from its stretch's first row; the policy time was then
/// infinite, every later output null, and the state saved there refused as
/// damaged at its load. The row that takes it there is refused by name; a
/// step of the same size from a nearer origin is not.
#[test]
fn a_clock_past_the_largest_double_from_its_origin_is_refused() {
    let k = vec![kernel(Direction::Backward, 10.0, Some(50.0), Closed::Right)];
    let mut core = Windows::new(k, vec![op(0, Stat::Mean)], clock(1e308)).unwrap();
    let push = |core: &mut Windows, t: f64| {
        let group = core.group(None);
        core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[1.0],
            accept: true,
            lists: &[],
        })
    };
    push(&mut core, -1e308).unwrap();
    push(&mut core, 0.0).unwrap();
    core.check().unwrap();
    let err = push(&mut core, 1e308).expect_err("refused");
    assert!(
        matches!(err, Refusal::Span { seq: 2, origin: ClockValue::F64(o), now: ClockValue::F64(n) }
            if o == -1e308 && n == 1e308),
        "{err:?}"
    );
    // From an origin at 0 the same clock runs to 1e308 and on.
    let k = vec![kernel(Direction::Backward, 10.0, Some(50.0), Closed::Right)];
    let mut core = Windows::new(k, vec![op(0, Stat::Mean)], clock(1e308)).unwrap();
    for t in [0.0, 1e308, 1.5e308] {
        push(&mut core, t).unwrap();
    }
    core.check().unwrap();
}

/// Review 2026-12-05, THY-21 (1): the point-mass mean (`adjust=True`)
/// looking ahead from null rows whose next values are `gap` half-lives on.
/// Past 1,074 half-lives their weights from the null rows are 0, and the
/// null rows' empty sums met them and kept their own: the mean read 0.0.
/// The mean is a ratio of weights alone, the values' own `1, ½, ¼, ⅛`,
/// `11.8`, at every gap; the first valued row reads it too.
#[test]
fn a_point_mean_looking_ahead_from_null_rows_across_any_gap_is_its_values() {
    let vals = [10.0, 20.0, 5.0, 7.0];
    let want = (10.0 + 20.0 / 2.0 + 5.0 / 4.0 + 7.0 / 8.0) / 1.875;
    for gap in [10.0, 1072.0, 1073.0, 1074.0, 1075.0, 1100.0, 3000.0] {
        let w = gap + 12.0;
        let mut rows = vec![(0.0, NAN), (1.0, NAN)];
        for (i, &v) in vals.iter().enumerate() {
            rows.push((1.0 + gap + i as f64, v));
        }
        rows.push((rows[rows.len() - 1].0 + w + 1.0, 0.0));
        let (out, _) = outputs(
            vec![kernel(Direction::Forward, 1.0, Some(w), Closed::Both)],
            vec![op(0, Stat::PointMean)],
            clock(1e9),
            &rows,
        );
        for (i, &m) in out[0][..3].iter().enumerate() {
            close(m, want, &format!("gap {gap}, row {i}"));
        }
    }
}

/// THY-21 (1) at the sums: a point-mass mean's sums of no row joined to a
/// mean whose weight was discounted to 0 take that mean, from either side;
/// joined to sums of rows, a weight of 0 adds nothing.
#[test]
fn an_empty_point_mean_joined_to_one_of_no_weight_takes_its_value() {
    let gone = Acc {
        s: 13.5,
        w: 0.0,
        n: 2.0,
        ..Acc::default()
    };
    let got = Acc::default().plus_point(gone);
    assert_eq!((got.s, got.w, got.n), (13.5, 0.0, 2.0));
    let got = gone.plus_point(Acc::default());
    assert_eq!((got.s, got.w, got.n), (13.5, 0.0, 2.0));
    let held = Acc {
        s: 4.0,
        w: 1.0,
        n: 1.0,
        ..Acc::default()
    };
    let got = held.plus_point(gone);
    assert_eq!((got.s, got.w, got.n), (4.0, 1.0, 3.0));
}

/// A point-mass mean joined by a segment that holds nothing keeps its own
/// sums and its own anchor, undiscounted, looking back (the later segment
/// adds no row: nothing moves), and looking ahead the mirror: an empty
/// nearer segment leaves the later one's sums at its anchor.
#[test]
fn an_empty_segment_leaves_a_point_means_sums_where_they_are() {
    let held = Acc {
        s: 4.0,
        w: 1.0,
        n: 1.0,
        ..Acc::default()
    };
    let back = kernel(Direction::Backward, 3.0, None, Closed::Right);
    let (got, at) = acc::then_by_point(&back, 0.25, held, 7.0, Acc::default(), 9.0);
    assert_eq!((got.s, got.w, got.n, at), (4.0, 1.0, 1.0, 7.0));
    let ahead = kernel(Direction::Forward, 3.0, None, Closed::Right);
    let (got, at) = acc::then_by_point(&ahead, 0.25, Acc::default(), 7.0, held, 9.0);
    assert_eq!((got.s, got.w, got.n, at), (4.0, 1.0, 1.0, 9.0));
    // And one that holds rows moves them: discounted by `f` and joined.
    let (got, at) = acc::then_by_point(&back, 0.25, held, 7.0, held, 9.0);
    assert_eq!((got.w, got.n, at), (0.25 + 1.0, 2.0, 9.0));
}
