//! Scratch timer (not committed): ns a row of each case's measured block,
//! the median of `reps` fresh setups, printed as JSON.
use std::time::Instant;
fn main() {
    let reps: usize = std::env::args().nth(1).map_or(5, |s| s.parse().unwrap());
    let models = ["ewridge_k5", "ewridge_k20", "ewridge_k200", "ewridge_gram_t10"];
    let banks = ["bank_ewridge_k5", "bank_ewridge_k5_grid"];
    let mut out = Vec::new();
    let only = std::env::args().nth(2);
    let keep = |id: &str| only.as_deref().is_none_or(|o| o == id);
    for id in models.into_iter().filter(|id| keep(id)) {
        let mut t = Vec::new();
        for _ in 0..reps {
            let mut run = rheon_bench::model_setup(id);
            let s = Instant::now();
            std::hint::black_box(rheon_bench::rheon_budget_model_rows(&mut run));
            t.push(s.elapsed().as_nanos() as f64 / rheon_bench::ROWS as f64);
        }
        t.sort_by(f64::total_cmp);
        out.push(format!("\"{id}\": {:.1}", t[t.len() / 2]));
    }
    for id in banks.into_iter().filter(|id| keep(id)) {
        let mut t = Vec::new();
        for _ in 0..reps {
            let mut run = rheon_bench::bank_setup(id);
            let s = Instant::now();
            std::hint::black_box(rheon_bench::rheon_budget_bank_rows(&mut run));
            t.push(s.elapsed().as_nanos() as f64 / rheon_bench::ROWS as f64);
        }
        t.sort_by(f64::total_cmp);
        out.push(format!("\"{id}\": {:.1}", t[t.len() / 2]));
    }
    println!("{{{}}}", out.join(", "));
}
