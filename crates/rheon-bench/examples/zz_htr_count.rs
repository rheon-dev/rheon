// scratch, not committed: retired instructions of the budget case's block, in process.
use std::hint::black_box;
unsafe extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    fn getpid() -> i32;
}
fn instr() -> u64 {
    let mut b = [0u64; 64];
    // SAFETY: flavor 4 (rusage_info_v4) fills fewer than 64 u64s.
    let rc = unsafe { proc_pid_rusage(getpid(), 4, b.as_mut_ptr()) };
    assert_eq!(rc, 0);
    b[2 + 29]
}
fn main() {
    let id = std::env::args().nth(1).unwrap_or_else(|| "hoeffding_tree_regressor".into());
    let reps: usize = std::env::args().nth(2).map_or(15, |s| s.parse().unwrap());
    let mut v = Vec::new();
    for _ in 0..reps {
        let mut run = rheon_bench::model_setup(&id);
        let a = instr();
        let b = rheon_bench::rheon_budget_model_rows(&mut run);
        let c = instr();
        black_box(&b);
        black_box(&run.model);
        v.push(c - a);
    }
    v.sort();
    println!("{id}: min {} median {} max {}", v[0], v[v.len() / 2], v[v.len() - 1]);
}
