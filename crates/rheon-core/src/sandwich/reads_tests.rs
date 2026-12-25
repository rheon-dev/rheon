//! Every read of a sandwich -- covariance, standard errors and Wald's
//! statistic -- against its definition: `over · scale · T B⁻¹ M B⁻¹ T'` with
//! faer's LU (`crate::oracle`), `T` the move of the intercept from the
//! sums' frame to the features' own units, `M` the meat `Γ_0 + Σ w_l (Γ_l +
//! Γ_l')` (or the clock's lag sum beside `Γ_0`), over every combination of
//! order, feature subset, pick, window, cover and quantile density.

use super::*;
use crate::{ClockKernel, ClockLags, HacKernel, LagKernel};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// How the lag part of the meat is made.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lags {
    None,
    /// Lags of rows at Bartlett's weights, or at `kernel`'s beside them.
    Rows(HacKernel),
    /// Lags on the clock (an exact ring, or buckets), Bartlett's or beside
    /// `kernel`'s.
    Clock(bool, HacKernel),
}

#[derive(Clone, Copy, Debug)]
struct Cfg {
    k: usize,
    intercept: bool,
    lags: Lags,
    cover: bool,
    quantile: bool,
    /// Errors that alternate in sign, which make a window's meat indefinite.
    alternate: bool,
}

const H: usize = 3;

fn built(c: Cfg, seed: u64) -> Sandwich {
    let rows = match c.lags {
        Lags::Rows(_) => 2 * H,
        _ => 0,
    };
    let types = [RobustSeType::Hc0, RobustSeType::Hc2, RobustSeType::Cluster];
    let mut s = Sandwich::with_types(c.k, c.intercept, rows, &types);
    let d = c.k + usize::from(c.intercept);
    match c.lags {
        Lags::Clock(ring, _) => {
            s = s.with_clock(if ring {
                ClockLags::Ring(ClockKernel::new(4.0, None, d, true, u64::MAX))
            } else {
                ClockLags::Buckets(crate::ClockBuckets::new(4.0, None, d, 16))
            });
        }
        _ => {}
    }
    if let Lags::Rows(kernel) | Lags::Clock(_, kernel) = c.lags {
        s = s.with_kernel(LagKernel { kernel, horizon: H });
    }
    if c.quantile {
        s = s.with_quantile(0.5);
    }
    if c.cover {
        s = s.with_cover();
    }
    let mut st = seed;
    let shocks: Vec<f64> = (0..400).map(|_| lcg(&mut st)).collect();
    let n = 70 + 10 * c.k;
    for t in 0..n {
        let x: Vec<f64> = (0..c.k).map(|i| 2.0 + i as f64 + lcg(&mut st)).collect();
        let e = if c.alternate {
            (if t % 2 == 0 { 1.0 } else { -1.0 }) * (1.0 + 0.3 * lcg(&mut st))
        } else {
            (shocks[t] + shocks[t + 1] + shocks[t + 2]) * (1.0 + x[0].abs() / 5.0)
        };
        let (lam, w) = (0.98, 0.75 + lcg(&mut st));
        s.hand_clock(1.0, None);
        if c.quantile {
            let y = 1.0 + x[0] + e;
            s.update_quantile_ready(&x, e, y, lam, w, t >= 9);
        } else if c.cover {
            s.update_scored_ready(&x, e, 1.0, lam, w, 1.1 + 0.1 * lcg(&mut st).abs(), t >= 9);
        } else {
            s.update_inflated(&x, e, lam, w, 1.1 + 0.1 * lcg(&mut st).abs());
        }
        if t % 11 == 10 {
            s.close_cluster();
        }
    }
    s
}

/// The positions in `z` of `idx`'s coefficients, the intercept first.
fn positions(s: &Sandwich, idx: &[usize]) -> Vec<usize> {
    let off = usize::from(s.intercept);
    (0..off).chain(idx.iter().map(|&i| i + off)).collect()
}

fn block(m: &[f64], pos: &[usize], d: usize) -> Vec<f64> {
    pos.iter()
        .flat_map(|&i| pos.iter().map(move |&j| m[i * d + j]))
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Meat {
    Plain,
    Bartlett,
    Window,
    Hc2,
    Cluster,
}

/// `M` over `pos`, from the stored sums at the lag weights the definition
/// names.
fn meat(s: &Sandwich, which: Meat, pos: &[usize]) -> Vec<f64> {
    let d = s.dim();
    let p = pos.len();
    let v = s.variants.as_ref().unwrap();
    let source = match which {
        Meat::Hc2 => v.meat_hc2.clone(),
        Meat::Cluster => {
            let c = v.more.as_ref().unwrap().cluster.as_ref().unwrap();
            (0..d * d)
                .map(|n| c.closed[n] + c.open[n / d] * c.open[n % d])
                .collect()
        }
        _ => s.meat.clone(),
    };
    let mut m = block(&source, pos, d);
    if matches!(which, Meat::Bartlett | Meat::Window) {
        for (l, g) in s.gammas.iter().enumerate() {
            let weight = match (which, s.kernel) {
                (Meat::Window, Some(k)) => k.weight(l + 1, s.lags),
                _ => 1.0 - (l + 1) as f64 / (s.lags as f64 + 1.0),
            };
            let g = block(g, pos, d);
            for i in 0..p {
                for j in 0..p {
                    m[i * p + j] += weight * (g[i * p + j] + g[j * p + i]);
                }
            }
        }
        if let Some(c) = s.clock.as_deref() {
            let full = match which {
                Meat::Window => c.lagged_window().unwrap_or(c.lagged()),
                _ => c.lagged(),
            };
            for (a, b) in m.iter_mut().zip(block(full, pos, d)) {
                *a += b;
            }
        }
    }
    m
}

/// `over · scale · T B⁻¹ M B⁻¹ T'`, `p × p`, the penalty `pen` (the
/// features' own units) added to `B`.
fn definition(s: &Sandwich, which: Meat, idx: &[usize], pen: Option<&[f64]>) -> Vec<f64> {
    let d = s.dim();
    let pos = positions(s, idx);
    let p = pos.len();
    let mut t = vec![0.0; p * p];
    for i in 0..p {
        t[i * p + i] = 1.0;
    }
    if s.intercept {
        for (a, &i) in idx.iter().enumerate() {
            t[a + 1] = -s.origin[i];
        }
    }
    let mut b = block(&s.bread, &pos, d);
    if let Some(pen) = pen {
        for a in 0..p {
            for i in 0..p {
                for j in 0..p {
                    b[i * p + j] += t[a * p + i] * pen[pos[a]] * t[a * p + j];
                }
            }
        }
    }
    let x = crate::oracle::solve_columns(&b, &meat(s, which, &pos), p);
    let xt: Vec<f64> = (0..p * p).map(|n| x[(n % p) * p + n / p]).collect();
    let v = crate::oracle::solve_columns(&b, &xt, p);
    // `T V T'` (`oracle::congruence(M, V)` is `M' V M`).
    let tt: Vec<f64> = (0..p * p).map(|n| t[(n % p) * p + n / p]).collect();
    let v = crate::oracle::congruence(&tt, &v);
    let over = s
        .more()
        .and_then(|m| m.density.as_ref())
        .map_or(1.0, |q| (q.kde_w / q.kde).powi(2));
    let scale = match &s.cover {
        None => 1.0,
        Some(c) => {
            c.all
                / match which {
                    Meat::Hc2 => c.hc2,
                    _ => c.ready,
                }
        }
    };
    v.iter().map(|v| v * over * scale).collect()
}

fn near(got: f64, want: f64, scale: f64, what: &dyn Fn() -> String) {
    assert!(
        (got - want).abs() <= 1e-7 * want.abs().max(scale),
        "{}: {got} against {want}",
        what()
    );
}

/// `d' V⁻¹ d` over the block `pick` of `v`.
fn quad(v: &[f64], p: usize, pick: &[usize], d: &[f64]) -> f64 {
    let sub = block(v, pick, p);
    let x = crate::oracle::solve(&sub, d);
    x.iter().zip(d).map(|(a, b)| a * b).sum()
}

fn windowed(c: Cfg) -> bool {
    matches!(
        c.lags,
        Lags::Rows(k) | Lags::Clock(_, k) if k != HacKernel::Bartlett
    )
}

/// Which side of each choice the cases reached.
#[derive(Default, Debug)]
struct Seen {
    window_smaller: u32,
    bartlett_floor: u32,
    indefinite: u32,
    floored_variance: u32,
}

fn subsets(k: usize) -> Vec<Vec<usize>> {
    let all: Vec<usize> = (0..k).collect();
    let mut out = vec![all.clone()];
    if k > 1 {
        out.push(all.iter().rev().copied().collect());
        out.push(all[1..].to_vec());
        out.push(vec![k - 1]);
        out.push(all[..k - 1].to_vec());
    }
    if k > 2 {
        out.push(vec![2, 0]);
    }
    out
}

fn picks(p: usize) -> Vec<Vec<usize>> {
    let all: Vec<usize> = (0..p).collect();
    let mut out = vec![all.clone(), vec![0], vec![p - 1]];
    if p >= 2 {
        out.push(vec![0, p - 1]);
        out.push(vec![p - 1, 0]);
        out.push(vec![1, p - 2]);
    }
    if p >= 3 {
        out.push(vec![1, 2]);
        out.push(vec![0, 1, 2]);
        out.push(vec![2, 0, 1]);
        out.push(all[1..].to_vec());
    }
    if p >= 5 {
        out.push(vec![4, 1, 3, 0]);
    }
    out.retain(|v| {
        let mut u = v.clone();
        u.sort_unstable();
        u.dedup();
        u.len() == v.len()
    });
    out.dedup();
    out
}

fn check(c: Cfg, seed: u64, seen: &mut Seen) {
    let s = built(c, seed);
    let off = usize::from(c.intercept);
    let tag = |w: &str| format!("{c:?} seed {seed}: {w}");
    assert_eq!(s.windowed(), windowed(c), "{}", tag("windowed"));
    for idx in subsets(c.k) {
        let p = idx.len() + off;
        let pos = positions(&s, &idx);
        // Hc0, Hc2 and the cluster member, without lags.
        let plain = definition(&s, Meat::Plain, &idx, None);
        let hc2 = if c.quantile {
            Vec::new()
        } else {
            definition(&s, Meat::Hc2, &idx, None)
        };
        let cluster = definition(&s, Meat::Cluster, &idx, None);
        let biggest = (0..p).map(|a| plain[a * p + a]).fold(0.0f64, f64::max);
        for (kind, want) in [
            (RobustSeType::Hc0, &plain),
            (RobustSeType::Hc2, &hc2),
            (RobustSeType::Cluster, &cluster),
        ] {
            // A quantile fit's rows carry no inflation, so it keeps no
            // `hc2` meat.
            if c.quantile && kind == RobustSeType::Hc2 {
                assert!(s.covariance_of(&idx, kind).is_none(), "{}", tag("hc2"));
                assert!(s.standard_errors_of(&idx, kind).is_none(), "{}", tag("hc2"));
                continue;
            }
            let got = s
                .covariance_of(&idx, kind)
                .unwrap_or_else(|| panic!("{}", tag(&format!("covariance_of {kind:?}"))));
            for n in 0..p * p {
                near(got[n], want[n], biggest * 1e-3, &|| {
                    tag(&format!("covariance_of {kind:?} {idx:?} entry {n}"))
                });
            }
            let se = s.standard_errors_of(&idx, kind).unwrap();
            check_se(
                &s,
                &idx,
                &se,
                want,
                &tag(&format!("se_of {kind:?} {idx:?}")),
            );
        }
        // Under a window of rows or of the clock, `covariance` reads the
        // window's meat where it is positive definite, else Bartlett's.
        let bart = definition(&s, Meat::Bartlett, &idx, None);
        let win = definition(&s, Meat::Window, &idx, None);
        // The crate's own test of definiteness chooses the meat here; its
        // threshold is held by `hac_kernel.rs`'s tests
        // (`positive_definiteness_is_tested_without_jitter`).
        let definite = crate::positive_definite(&meat(&s, Meat::Window, &pos), p, &mut Vec::new());
        let lagged = if windowed(c) && definite { &win } else { &bart };
        let got = s.covariance(&idx, true).unwrap();
        for n in 0..p * p {
            near(got[n], lagged[n], biggest * 1e-3, &|| {
                tag(&format!("covariance hac {idx:?} entry {n}"))
            });
        }
        let got = s.covariance(&idx, false).unwrap();
        for n in 0..p * p {
            near(got[n], plain[n], biggest * 1e-3, &|| {
                tag(&format!("covariance {idx:?} entry {n}"))
            });
        }
        if windowed(c) && !definite {
            seen.indefinite += 1;
        }
        // Each coefficient's variance is the larger of the window's and
        // Bartlett's.
        let mut floored = bart.clone();
        if windowed(c) {
            floored = win.clone();
            for a in 0..p {
                if bart[a * p + a] > win[a * p + a] {
                    floored[a * p + a] = bart[a * p + a];
                    seen.floored_variance += 1;
                }
            }
        }
        for hac in [false, true] {
            let want = if hac { &floored } else { &plain };
            let se = s.standard_errors(&idx, hac).unwrap();
            check_se(&s, &idx, &se, want, &tag(&format!("se {hac} {idx:?}")));
        }
        let (first, second) = s.standard_errors_both(&idx, true, None);
        check_se(&s, &idx, &first.unwrap(), &plain, &tag("both, plain"));
        check_se(&s, &idx, &second.unwrap(), &floored, &tag("both, hac"));
        let (first, second) = s.standard_errors_both(&idx, false, None);
        check_se(&s, &idx, &first.unwrap(), &plain, &tag("both off, plain"));
        assert!(second.is_none(), "{}", tag("both off"));
        // The fit's penalty in the bread.
        let pen: Vec<f64> = (0..c.k + off).map(|i| 3.0 + i as f64).collect();
        let want = definition(&s, Meat::Plain, &idx, Some(&pen));
        let se = s
            .standard_errors_of_penalized(&idx, RobustSeType::Hc0, Some(&pen))
            .unwrap();
        check_se(&s, &idx, &se, &want, &tag("penalized of"));
        let want = definition(&s, Meat::Bartlett, &idx, Some(&pen));
        let want = if windowed(c) {
            let w = definition(&s, Meat::Window, &idx, Some(&pen));
            let mut f = w.clone();
            for a in 0..p {
                f[a * p + a] = w[a * p + a].max(want[a * p + a]);
            }
            f
        } else {
            want
        };
        let se = s.standard_errors_penalized(&idx, true, Some(&pen)).unwrap();
        check_se(&s, &idx, &se, &want, &tag("penalized hac"));
        let (_, second) = s.standard_errors_both(&idx, true, Some(&pen));
        check_se(&s, &idx, &second.unwrap(), &want, &tag("both penalized"));
        // Wald's statistic over each pick of the coefficients.
        for pick in picks(p) {
            let q = pick.len();
            let d: Vec<f64> = (0..q).map(|i| 0.4 - 0.27 * i as f64 + 0.05).collect();
            for hac in [false, true] {
                let base = if hac { &bart } else { &plain };
                let w_base = quad(base, p, &pick, &d);
                let mut want = w_base;
                if hac && windowed(c) && definite {
                    let sub = block(&win, &pick, p);
                    if crate::positive_definite(&sub, q, &mut Vec::new()) {
                        let w_win = quad(&win, p, &pick, &d);
                        if w_win < w_base * 0.99 {
                            seen.window_smaller += 1;
                        } else if w_win > w_base * 1.01 {
                            seen.bartlett_floor += 1;
                        }
                        want = w_win.min(w_base);
                    }
                }
                let got = s
                    .wald(&idx, hac, &pick, &d)
                    .unwrap_or_else(|| panic!("{}", tag(&format!("wald {hac} {idx:?} {pick:?}"))));
                near(got, want, 0.0, &|| {
                    tag(&format!("wald {hac} {idx:?} {pick:?}"))
                });
            }
        }
        assert!(s.wald(&idx, true, &[p], &[1.0]).is_none(), "outside");
        assert!(s.wald(&idx, true, &[0], &[1.0, 2.0]).is_none(), "length");
        assert!(s.wald(&idx, true, &[], &[]).is_none(), "nothing picked");
    }
}

/// The standard errors are the square roots of the diagonal of `v` in the
/// layout `coef` reads: the intercept, then each feature, NaN outside `idx`.
fn check_se(s: &Sandwich, idx: &[usize], got: &[f64], v: &[f64], what: &str) {
    let off = usize::from(s.intercept);
    let p = idx.len() + off;
    assert_eq!(got.len(), s.k + off, "{what}");
    for i in 0..s.k + off {
        let a = if i < off {
            Some(0)
        } else {
            idx.iter().position(|&f| f == i - off).map(|a| a + off)
        };
        match a {
            None => assert!(got[i].is_nan(), "{what} at {i}: {}", got[i]),
            Some(a) => near(got[i], v[a * p + a].max(0.0).sqrt(), 0.0, &|| {
                format!("{what} at {i}")
            }),
        }
    }
}

/// Every read over small and larger orders: the windowed Wald test of up to
/// 8 coefficients has a form of its own on the stack, and past it the
/// general one; both, with the intercept or without, over any subset and
/// pick, are the definition's.
#[test]
fn every_read_is_its_definition_over_orders_windows_covers_and_densities() {
    let mut seen = Seen::default();
    let windows = [
        Lags::None,
        Lags::Rows(HacKernel::Bartlett),
        Lags::Rows(HacKernel::Truncated),
        Lags::Rows(HacKernel::Trapezoid),
        Lags::Clock(true, HacKernel::Bartlett),
        Lags::Clock(true, HacKernel::Truncated),
        Lags::Clock(false, HacKernel::Trapezoid),
    ];
    for (n, &lags) in windows.iter().enumerate() {
        for (m, (k, intercept)) in [(1, true), (2, false), (3, true), (4, false)]
            .into_iter()
            .enumerate()
        {
            for (cover, quantile) in [(false, false), (true, false), (false, true), (true, true)] {
                let c = Cfg {
                    k,
                    intercept,
                    lags,
                    cover,
                    quantile,
                    alternate: false,
                };
                check(c, 1000 + (n * 10 + m) as u64, &mut seen);
            }
        }
    }
    // The stack form's largest order, and one past it.
    for (k, intercept) in [(7, true), (8, false), (8, true), (9, false)] {
        for lags in [
            Lags::Rows(HacKernel::Truncated),
            Lags::Rows(HacKernel::Trapezoid),
        ] {
            for quantile in [false, true] {
                let c = Cfg {
                    k,
                    intercept,
                    lags,
                    cover: true,
                    quantile,
                    alternate: false,
                };
                check(c, 77 + k as u64, &mut seen);
            }
        }
    }
    // The meats of one row solved together against one factor, up to an
    // order of 16, and one by one past it.
    for (k, intercept) in [(15, true), (16, true), (17, false)] {
        for lags in [
            Lags::None,
            Lags::Rows(HacKernel::Bartlett),
            Lags::Rows(HacKernel::Truncated),
        ] {
            let c = Cfg {
                k,
                intercept,
                lags,
                cover: true,
                quantile: false,
                alternate: false,
            };
            check(c, 900 + k as u64, &mut seen);
        }
    }
    // A window whose meat is not positive definite, read as Bartlett's.
    for (k, intercept) in [(1, false), (2, true), (3, true), (4, false)] {
        for lags in [
            Lags::Rows(HacKernel::Truncated),
            Lags::Clock(true, HacKernel::Truncated),
        ] {
            for seed in [3, 4] {
                let c = Cfg {
                    k,
                    intercept,
                    lags,
                    cover: false,
                    quantile: false,
                    alternate: true,
                };
                check(c, seed, &mut seen);
            }
        }
    }
    // More windows on fresh seeds, so that each side of the floor is met.
    for seed in 0..30 {
        let c = Cfg {
            k: 3,
            intercept: seed % 2 == 0,
            lags: Lags::Rows(HacKernel::Truncated),
            cover: false,
            quantile: false,
            alternate: false,
        };
        check(c, 5000 + seed, &mut seen);
    }
    assert!(
        seen.window_smaller > 5
            && seen.bartlett_floor > 5
            && seen.indefinite > 5
            && seen.floored_variance > 5,
        "{seen:?}"
    );
}
