//! The pool calibration alone (`rheon_core::PoolCalibrator`), over pools read
//! from stdin, for `tests/test_second_opinion_pool_calibration.py` to hold to
//! scipy, scikit-learn and statsmodels.
//!
//! The first stdin line is `K share`: the class count, and `1` to learn with
//! the share returned to the prior after each row or `0` for the plain Bayes
//! posterior. Each later line is `y w p_0 .. p_{K-1}`: the row's class (`-1`
//! for none), its weight and its pool. Each row is read, then learned. Each
//! output line is the row's calibrated forecast `q_0 .. q_{K-1}`, a tab, then
//! its tempered pools `s_jk` (temperature-major, `15 K` numbers; empty where
//! the pool is not read); the last line is `posterior` and a tab, then the
//! 105 posterior weights (temperature-major, then ceiling) and the posterior
//! means of `b` and `g`. Numbers in Rust's shortest form that reads back to
//! the same double.

use std::io::{BufRead, Write};

use rheon_core::PoolCalibrator;

fn main() {
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let head = lines
        .next()
        .expect("a header line")
        .expect("stdin is readable");
    let h: Vec<&str> = head.split_whitespace().collect();
    let k: usize = h[0].parse().expect("K is a count");
    let share = h[1] == "1";
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut cal = PoolCalibrator::default();
    let (mut s, mut q) = (Vec::new(), vec![0.0; k]);
    let join = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    for line in lines {
        let line = line.expect("stdin is readable");
        let f: Vec<f64> = line
            .split_whitespace()
            .map(|v| v.parse().expect("a number"))
            .collect();
        if f.is_empty() {
            continue;
        }
        assert_eq!(f.len(), 2 + k, "a row is `y w p_0 .. p_(K-1)`: {line:?}");
        let (y, w, p) = (f[0], f[1], &f[2..]);
        let read = PoolCalibrator::tempered_into(p, &mut s);
        if read {
            cal.read_into(&s, &mut q);
            if y >= 0.0 {
                if share {
                    cal.learn(&s, k, y as usize, w);
                } else {
                    cal.learn_without_share(&s, k, y as usize, w);
                }
            }
        } else {
            q.fill(f64::NAN);
        }
        writeln!(out, "{}\t{}", join(&q), join(&s)).expect("stdout is writable");
    }
    let pi: Vec<f64> = cal.posterior().iter().flatten().copied().collect();
    let (b, g) = cal.means();
    writeln!(out, "posterior\t{} {b} {g}", join(&pi)).expect("stdout is writable");
}
