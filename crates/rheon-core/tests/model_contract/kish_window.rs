// ---------------------------------------------------------------------------
// Kish's size inside a window, after a very heavy row has left it (PLAN 778).
// ---------------------------------------------------------------------------

/// The window of every model here, in clock units: rows a clock unit apart,
/// so a row's window holds the 39 learned rows before it (age under 40).
const KW_WINDOW: f64 = 40.0;

/// The stream's rows, the heavy one's index, and how many follow it.
const KW_ROWS: usize = 200;
const KW_HEAVY: usize = 50;

/// One stream: features, targets from `y_of`, a clock step of 1, and the
/// weights `base(i)` but for row [`KW_HEAVY`], of weight `heavy`. Every
/// weight is an integer, so the oracle's sums are exact.
fn kw_stream(
    targets: usize,
    y_of: fn(&[f64], usize) -> f64,
    heavy: u64,
    base: fn(usize) -> u64,
) -> (Vec<KishRow>, Vec<u64>) {
    let mut s = 20261217u64;
    let weights: Vec<u64> = (0..KW_ROWS)
        .map(|i| if i == KW_HEAVY { heavy } else { base(i) })
        .collect();
    let rows = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let x: Vec<f64> = (0..K).map(|_| lcg(&mut s)).collect();
            let y = (0..targets).map(|j| Some(y_of(&x, j))).collect();
            (x, y, if i == 0 { 0.0 } else { 1.0 }, w as f64)
        })
        .collect();
    (rows, weights)
}

/// The oracle: Kish's size `(Σw)² / Σw²` and the weight `Σw` of the rows
/// inside row `i`'s window -- the learned rows of age under the window --
/// each sum taken exactly over the integer weights, and the ratio rounded
/// once from the exact integers. No decay: the window's rows weigh their
/// own weights.
fn kw_oracle(weights: &[u64], i: usize) -> (f64, f64, usize) {
    let inside = (0..i).filter(|&j| ((i - j) as f64) < KW_WINDOW);
    let (mut s, mut q, mut n) = (0u128, 0u128, 0usize);
    for j in inside {
        let w = u128::from(weights[j]);
        s += w;
        q += w * w;
        n += 1;
    }
    let kish = if q == 0 { 0.0 } else { (s * s) as f64 / q as f64 };
    (kish, s as f64, n)
}

/// Each row's Kish size as the floor reads it, the window's weight, and
/// whether the step served the row (its predictions, or `marginal`'s first
/// pair's correlation, not withheld), run on `threads` threads.
fn kw_run<M: OnlineModel + Send>(
    mut m: M,
    rows: &[KishRow],
    threads: usize,
    served: fn(&M, &Step) -> bool,
) -> Vec<KwRead> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        assert_eq!(rayon::current_num_threads(), threads);
        m.set_min_weight_kish(true);
        let mut t = 0.0;
        let mut step = Step::default();
        rows.iter()
            .map(|(x, y, d, w)| {
                t += d;
                m.stamp_next(Stamp::Raw(t, 0.0));
                let mut size = Vec::new();
                assert!(m.target_kish_into(&mut size));
                m.step_into(x, y, *d, *w, &mut step);
                (size[0], step.n_eff, served(&m, &step))
            })
            .collect()
    })
}

fn kw_pred_served<M>(_: &M, step: &Step) -> bool {
    !step.pred.is_empty() && step.pred.iter().all(|v| !v.is_nan())
}

fn kw_marginal_served(m: &Marginal, _: &Step) -> bool {
    !m.pair(0, 0).corr.is_nan()
}

fn kw_flat() -> Decay {
    Decay::Halflife(f64::INFINITY)
}

/// Each row's read in [`kw_run`]: Kish's size, the weight, whether served.
type KwRead = (f64, f64, bool);

/// The four models whose floor reads the windowed Kish size by a
/// subtraction of squares, each run on 1 and 2 threads, the two runs to
/// the bit; returned per model, by name.
fn kw_models(heavy: u64, base: fn(usize) -> u64) -> Vec<(&'static str, Vec<u64>, Vec<KwRead>)> {
    let window = Some(KW_WINDOW);
    let mut out = Vec::new();
    let mut each = |name: &'static str, weights: Vec<u64>, run: &dyn Fn(usize) -> Vec<KwRead>| {
        let one = run(1);
        let two = run(2);
        let bits = |r: &[KwRead]| {
            r.iter().map(|(k, w, s)| (k.to_bits(), w.to_bits(), *s)).collect::<Vec<_>>()
        };
        assert_eq!(bits(&one), bits(&two), "{name}: one thread and two read otherwise");
        out.push((name, weights, one));
    };
    let (rows, weights) = kw_stream(1, kish_line, heavy, base);
    each("lasso", weights, &|threads| {
        let cfg = LassoCfg { decay: kw_flat(), window, ..lasso_cfg() };
        kw_run(Lasso::new(cfg).unwrap(), &rows, threads, kw_pred_served)
    });
    let (rows_cov, weights) = kw_stream(0, kish_line, heavy, base);
    each("ew_cov", weights, &|threads| {
        let cfg = EwCovCfg {
            decay: kw_flat(),
            window,
            stats: vec![EwCovStat::Mean, EwCovStat::Var, EwCovStat::Corr],
            lags: Vec::new(),
            ..ew_cov_model_cfg()
        };
        kw_run(EwCovModel::new(cfg).unwrap(), &rows_cov, threads, kw_pred_served)
    });
    let (rows_class, weights) = kw_stream(1, kish_label, heavy, base);
    each("ew_class", weights, &|threads| {
        let cfg = EwClassCfg { decay: kw_flat(), window, ..ew_class_cfg() };
        kw_run(EwClass::new(cfg).unwrap(), &rows_class, threads, kw_pred_served)
    });
    let (rows_marg, weights) = kw_stream(2, kish_line, heavy, base);
    each("marginal", weights, &|threads| {
        let cfg = MarginalCfg { decay: kw_flat(), window, lags: Vec::new(), ..marginal_cfg() };
        kw_run(Marginal::new(cfg).unwrap(), &rows_marg, threads, kw_marginal_served)
    });
    out
}

/// The first row whose window no longer holds the heavy row.
fn kw_after() -> usize {
    KW_HEAVY + KW_WINDOW as usize
}

/// A row of weight 1e8 through a window of 40 unit rows, no decay: once it
/// has left, every model reads the window's Kish size, the exact count of
/// its unit rows, and serves the row. The subtraction `Q − Q_u` of the
/// squares kept no digit of the window's 39 (`1e16 + 1` is `1e16` in
/// doubles), so the size read 0 and every later row was withheld with
/// `below_min_weight`, for good. Each model's first wrong row is reported.
#[test]
fn a_heavy_row_that_left_the_window_withholds_no_later_row() {
    let mut wrong = Vec::new();
    for (name, weights, run) in kw_models(100_000_000, |_| 1) {
        // While the heavy row is inside, the size is its own, near 1.
        let (kish, ..) = run[KW_HEAVY + 5];
        let (want, ..) = kw_oracle(&weights, KW_HEAVY + 5);
        assert!((kish - want).abs() <= 1e-9 * want, "{name}: {kish} against {want}");
        let first = run.iter().enumerate().skip(kw_after()).find_map(|(i, &(kish, w, served))| {
            let (want, w_want, n) = kw_oracle(&weights, i);
            assert_eq!(n, 39, "{name}: row {i}");
            assert!((w - w_want).abs() <= 1e-9 * w_want, "{name}: row {i}: weight {w}, the rows' {w_want}");
            ((kish - want).abs() > 1e-12 * want || !served)
                .then(|| format!("{name}: row {i}: Kish's size {kish}, the rows' {want}, served {served}"))
        });
        wrong.extend(first);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The window's Kish size is exact past a heavy row, on uneven weights
/// inside the window (1 and 2 by turns, `Q_R` about 97 over 39 rows, where
/// the count of rows, 39, overstates the size, about 35): the sum of the
/// squares is kept with the rounding its adds left out (a compensated
/// pair), so without decay the window's `Q − Q_u` is the difference of two
/// exact sums. The plain subtraction kept no digit of `Q_R` past a heavy
/// weight of about `8e7` (`64ε·Q` near 97), and the size read the count.
/// Held against the exact integer sums at heavy weights from `7.5e7` to
/// `1e13`, the most whose window weight `W − W_u` keeps its digits (past
/// about `4e13` it is within `1e-12` of `W`, and the window reads as
/// empty). The count stays the last resort where the pair's own bound
/// fails (`sqsum`'s tests) or no pair is kept: under decay, below. Each
/// model's first wrong row is reported.
#[test]
fn the_window_kish_size_is_exact_past_a_heavy_row() {
    let uneven = |i: usize| 1 + (i % 2) as u64;
    let mut wrong = Vec::new();
    for heavy in [75_000_000u64, 90_000_000, 1_000_000_000_000, 10_000_000_000_000] {
        for (name, weights, run) in kw_models(heavy, uneven) {
            let first = run.iter().enumerate().skip(kw_after()).find_map(|(i, &(kish, _, served))| {
                let (want, _, n) = kw_oracle(&weights, i);
                ((kish - want).abs() > 1e-12 * want || !served).then(|| {
                    format!("{name} at {heavy}: row {i}: Kish's size {kish}, the rows' {want}, {n} rows, served {served}")
                })
            });
            wrong.extend(first);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// On a stream with no heavy row whose sums of squares are past the
/// doubles' integers -- weights drawn from `[2^24, 2^25)`, squares near
/// `2^49`, the live sum past `2^53` by the 30th row, so each add rounds --
/// every row's window size is the exact sums' to a few roundings of the
/// ratio, from the first row: without the low parts the window's `Q − Q_u`
/// carried the history's rounding since the snapshot, some tens of units
/// in the last place of the size here (PLAN 778). Against the exact integer
/// sums.
#[test]
fn the_window_kish_size_is_exact_where_the_squares_round() {
    fn drawn(i: usize) -> u64 {
        let mut s = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5eed;
        s ^= s >> 29;
        s = s.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        s ^= s >> 32;
        (1 << 24) + (s >> 40)
    }
    let mut wrong = Vec::new();
    let mut worst = 0.0f64;
    for (name, weights, run) in kw_models(drawn(KW_HEAVY), drawn) {
        let first = run.iter().enumerate().skip(1).find_map(|(i, &(kish, _, served))| {
            let (want, _, n) = kw_oracle(&weights, i);
            let ulps = (kish - want).abs() / (f64::EPSILON * want);
            worst = worst.max(ulps);
            (ulps > 4.0 || !(served || n < 4)).then(|| {
                format!("{name}: row {i}: Kish's size {kish}, the rows' {want}, {n} rows, served {served}")
            })
        });
        wrong.extend(first);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    eprintln!("the window's Kish size within {worst:.2} ε of the exact sums'");
}

/// Under decay too, on the same uneven weights: past a heavy row the size is
/// that of the window's own rows, each at its weight decayed by its age. A
/// half-life of `1e7` clock units, and of 5.
#[test]
fn under_decay_a_heavy_rows_window_reads_its_own_rows() {
    let mut wrong = Vec::new();
    let (rows, weights) = kw_stream(1, kish_line, 100_000_000, |i| 1 + (i % 2) as u64);
    for half_life in [1e7, 5.0] {
        let decay = Decay::Halflife(half_life);
        let cfg = LassoCfg { decay, window: Some(KW_WINDOW), ..lasso_cfg() };
        let run = kw_run(Lasso::new(cfg).unwrap(), &rows, 1, kw_pred_served);
        for (i, &(kish, _, served)) in run.iter().enumerate().skip(kw_after()) {
            let inside = (0..i).filter(|&j| ((i - j) as f64) < KW_WINDOW);
            let (s, q) = inside.fold((0.0, 0.0), |(s, q), j| {
                let w = weights[j] as f64 * 0.5f64.powf((i - j) as f64 / half_life);
                (s + w, q + w * w)
            });
            let want = s * s / q;
            if (kish - want).abs() > 1e-12 * want || !served {
                wrong.push(format!("{half_life}: row {i}: Kish's size {kish}, the rows' {want}, served {served}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same heavy row through a windowed `ewridge`, each target on its own
/// rows and on the shared ones, and `lasso`: once it has left, the noise
/// gate's statistic `sqrt(1 + edf / n_kish)` reads the window's size and
/// is finite, and the rows are served, on one thread and on two alike. The
/// statistic read no size there, and was infinite for good.
#[test]
fn a_heavy_row_that_left_the_window_leaves_the_error_inflation_finite() {
    fn run<M: OnlineModel + Send>(mut m: M, rows: &[KishRow], threads: usize) -> Vec<(Vec<u64>, bool)> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            m.set_min_weight_kish(true);
            let mut t = 0.0;
            rows.iter()
                .map(|(x, y, d, w)| {
                    t += d;
                    m.stamp_next(Stamp::Raw(t, 0.0));
                    let mut infl = Vec::new();
                    assert!(m.error_inflation_into(&mut infl));
                    let step = m.step(x, y, *d, *w);
                    let served = step.pred.iter().all(|v| !v.is_nan());
                    (infl.iter().map(|v| v.to_bits()).collect(), served)
                })
                .collect()
        })
    }
    let window = Some(KW_WINDOW);
    let mut wrong = Vec::new();
    let mut check = |name: String, one: Vec<(Vec<u64>, bool)>, two: Vec<(Vec<u64>, bool)>| {
        assert_eq!(one, two, "{name}: one thread and two read otherwise");
        let first = one.iter().enumerate().skip(kw_after()).find_map(|(i, (infl, served))| {
            let infl: Vec<f64> = infl.iter().map(|&b| f64::from_bits(b)).collect();
            (!served || infl.iter().any(|v| !v.is_finite()))
                .then(|| format!("{name}: row {i}: inflation {infl:?}, served {served}"))
        });
        wrong.extend(first);
    };
    let (rows, _) = kw_stream(2, kish_line, 100_000_000, |_| 1);
    for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        let build = || {
            EwRidge::new(EwRidgeCfg {
                decay: kw_flat(),
                window,
                target_gaps: gaps,
                ..ewridge_cfg()
            })
            .unwrap()
        };
        check(format!("ewridge {gaps:?}"), run(build(), &rows, 1), run(build(), &rows, 2));
    }
    let (rows, _) = kw_stream(1, kish_line, 100_000_000, |_| 1);
    let build = || Lasso::new(LassoCfg { decay: kw_flat(), window, ..lasso_cfg() }).unwrap();
    check("lasso".into(), run(build(), &rows, 1), run(build(), &rows, 2));
    assert!(wrong.is_empty(), "{wrong:#?}");
}
