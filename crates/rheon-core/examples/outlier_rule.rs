//! `rheon_core::outlier` over rows written to stdin, for the test that holds
//! it to the written rule in exact rationals and to scipy's Student t
//! (`tests/test_second_opinion_outlier.py`).
//!
//! One command a line, numbers as Rust parses them (`nan` and `inf` too):
//!
//! ```text
//! cut c nu             prints q(c, nu)²
//! new c k              starts an empty target scale and k features' ranges
//! target y p w lam     prints the factor, then the state as JSON
//! features w lam x...  the same, the factor the least of the k
//! ```

use std::io::{BufRead, Write};

use rheon_core::outlier::{FeatureRanges, TargetScale, Threshold};

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let threshold = |c: f64| Threshold::new(c).expect("a finite threshold above 1");
    let (mut c, mut target, mut features) = (
        threshold(5.0),
        TargetScale::default(),
        FeatureRanges::new(1),
    );
    for line in stdin.lock().lines() {
        let line = line.expect("a line of stdin");
        let mut words = line.split_whitespace();
        let command = words.next().expect("a command");
        let v: Vec<f64> = words.map(|w| w.parse().expect("a number")).collect();
        let (factor, state) = match (command, &v[..]) {
            ("cut", &[c, nu]) => {
                writeln!(out, "{:e}", threshold(c).cut_squared(nu)).expect("stdout");
                continue;
            }
            ("new", &[scales, k]) => {
                c = threshold(scales);
                target = TargetScale::default();
                features = FeatureRanges::new(k as usize);
                continue;
            }
            ("target", &[y, p, w, lam]) => (
                target.learn(c, y, p, w, lam),
                serde_json::to_string(&target),
            ),
            ("features", [w, lam, xs @ ..]) => (
                features.learn(c, xs, *w, *lam),
                serde_json::to_string(&features),
            ),
            _ => panic!("no such command: {line}"),
        };
        writeln!(out, "{factor:e} {}", state.expect("finite numbers")).expect("stdout");
    }
}
