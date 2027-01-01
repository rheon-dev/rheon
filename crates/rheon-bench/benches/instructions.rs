//! Instruction counts of the hot paths, under Callgrind, for `budgets.toml`.
//!
//!     cargo bench -p rheon-bench --bench instructions -- --output-format=json
//!
//! Linux only, where Valgrind runs: CI's `budgets` workflow runs it on every
//! push and pull request and holds each count to its budget
//! (`scripts/budgets.py`). Each case is set up outside the count
//! (`rheon_bench`'s `*_setup`), and Callgrind's entry point is the case's
//! measured function, so a count is the block of rows and nothing else.
//! Every case runs on one thread of each pool: Callgrind collects from an
//! entry point on the thread that enters it, so a second thread's share of
//! the work would be missing from the count. A case on a pool of four
//! threads, counted on every thread between Callgrind's client requests,
//! was tried and taken out (2026-10-13): two runs of one binary differed
//! by 0.655%, past the quarter of the tolerance the check allows, since the
//! pool's idle workers spin and steal work for as long as the scheduler
//! lets them. Pool sizes are held instead by the bit-identity tests at 1,
//! 2, 4 and 8 threads and by the measured table in docs/PERFORMANCE.md.
//!
//! A case added here needs an entry in `budgets.toml`; its first CI run
//! reports its count, which is then committed as its budget. The scaling
//! cases (`scale_*`) have no budget: their entry is the cell's in
//! `[scaling.cells]`, and their ratio is checked within the run.

use std::hint::black_box;

use gungraun::prelude::*;
use gungraun::{Callgrind, EntryPoint};
use rheon_bench::poll::{PollRun, poll_setup, rheon_budget_poll_rows};
use rheon_bench::scaling::{ScaleRun, rheon_budget_scale_rows, scale_setup};
use rheon_bench::{
    BankRun, BarsCase, ClockRun, ModelRun, WindowsCase, bank_setup, bars_setup, clock_setup,
    model_setup, rheon_budget_bank_rows, rheon_budget_bars_rows, rheon_budget_clock_rows,
    rheon_budget_model_rows, rheon_budget_windows_rows, windows_setup,
};

/// Count from `entry` on, with each pool held to one thread, and under the
/// clock the run was started with.
///
/// The harness clears the environment, so the variables that freeze the
/// clock (`FAKETIME_ENV`) are passed through by name: unset, as off CI,
/// nothing is passed and the clock is the machine's.
fn counted_from(entry: &str) -> LibraryBenchmarkConfig {
    let mut config = LibraryBenchmarkConfig::default();
    config
        .tool(Callgrind::default().entry_point(EntryPoint::Custom(entry.to_owned())))
        .env("RHEON_MAX_THREADS", "1")
        .env("POLARS_MAX_THREADS", "1")
        .pass_through_envs(FAKETIME_ENV);
    config
}

/// The variables of a frozen clock, which CI's Budgets job sets on its
/// counting step (libfaketime preloaded, the wall clock stopped at one
/// instant, the monotonic clock left running).
///
/// Polars' maps hash with a seed drawn once a process from, among other
/// things, the time since the epoch. The seed decides where each key lands,
/// so the order in which a table grows and frees, so how far the
/// allocator searches its bins: two runs of one binary counted a bank case
/// up to 2% apart at the machine's clock, and within 0.001% under a frozen
/// one, with address randomization on or off. The product keeps its seeds
/// (a fixed one would open a bank to keys chosen to collide); only the
/// count's process sees the stopped clock. `LD_PRELOAD` the harness keeps
/// anyway; it is named so the list is the whole of what freezes the clock.
const FAKETIME_ENV: [&str; 4] = [
    "LD_PRELOAD",
    "FAKETIME",
    "FAKETIME_DONT_FAKE_MONOTONIC",
    "NO_FAKE_STAT",
];

#[library_benchmark(config = counted_from("rheon_budget_model_rows"))]
#[bench::ewridge_k5(args = ("ewridge_k5"), setup = model_setup)]
#[bench::ewridge_k20(args = ("ewridge_k20"), setup = model_setup)]
#[bench::ewridge_k200(args = ("ewridge_k200"), setup = model_setup)]
#[bench::ewridge_gram_t10(args = ("ewridge_gram_t10"), setup = model_setup)]
#[bench::ewridge_window_k8(args = ("ewridge_window_k8"), setup = model_setup)]
#[bench::huber_k20(args = ("huber_k20"), setup = model_setup)]
#[bench::huber_k20_sets(args = ("huber_k20_sets"), setup = model_setup)]
#[bench::huber_k20_sum(args = ("huber_k20_sum"), setup = model_setup)]
#[bench::huber_k20_refit(args = ("huber_k20_refit"), setup = model_setup)]
#[bench::sgd(args = ("sgd"), setup = model_setup)]
#[bench::fm(args = ("fm"), setup = model_setup)]
#[bench::fm_ffm(args = ("fm_ffm"), setup = model_setup)]
#[bench::sgd_huber(args = ("sgd_huber"), setup = model_setup)]
#[bench::sgd_huber_refit(args = ("sgd_huber_refit"), setup = model_setup)]
#[bench::pa(args = ("pa"), setup = model_setup)]
#[bench::glm_k20(args = ("glm_k20"), setup = model_setup)]
#[bench::tobit_k20(args = ("tobit_k20"), setup = model_setup)]
#[bench::expectile_k20(args = ("expectile_k20"), setup = model_setup)]
#[bench::expectile_k20_slide(args = ("expectile_k20_slide"), setup = model_setup)]
#[bench::expectile_window(args = ("expectile_window"), setup = model_setup)]
#[bench::seqtest(args = ("seqtest"), setup = model_setup)]
#[bench::bocpd(args = ("bocpd"), setup = model_setup)]
#[bench::kmeans(args = ("kmeans"), setup = model_setup)]
#[bench::micro(args = ("micro"), setup = model_setup)]
#[bench::kalman(args = ("kalman"), setup = model_setup)]
#[bench::kalman_unequal_k8(args = ("kalman_unequal_k8"), setup = model_setup)]
#[bench::kalman_unequal_sqrt_k8(args = ("kalman_unequal_sqrt_k8"), setup = model_setup)]
#[bench::kalman_smooth_k5(args = ("kalman_smooth_k5"), setup = model_setup)]
#[bench::kalman_smooth_k20(args = ("kalman_smooth_k20"), setup = model_setup)]
#[bench::kalman_ekf_k5(args = ("kalman_ekf_k5"), setup = model_setup)]
#[bench::kalman_ekf_k20(args = ("kalman_ekf_k20"), setup = model_setup)]
#[bench::kalman_ukf_scalar_k5(args = ("kalman_ukf_scalar_k5"), setup = model_setup)]
#[bench::kalman_ukf_scalar_k20(args = ("kalman_ukf_scalar_k20"), setup = model_setup)]
#[bench::kalman_ukf_merwe_k5(args = ("kalman_ukf_merwe_k5"), setup = model_setup)]
#[bench::kalman_ukf_merwe_k20(args = ("kalman_ukf_merwe_k20"), setup = model_setup)]
#[bench::ew_cov(args = ("ew_cov"), setup = model_setup)]
#[bench::ew_cov_k5(args = ("ew_cov_k5"), setup = model_setup)]
#[bench::ew_cov_lw_k5(args = ("ew_cov_lw_k5"), setup = model_setup)]
#[bench::ew_cov_lw(args = ("ew_cov_lw"), setup = model_setup)]
#[bench::lasso_k20(args = ("lasso_k20"), setup = model_setup)]
#[bench::rls(args = ("rls"), setup = model_setup)]
#[bench::quantile(args = ("quantile"), setup = model_setup)]
#[bench::quantile_refit(args = ("quantile_refit"), setup = model_setup)]
#[bench::quantile_start(args = ("quantile_start"), setup = model_setup)]
#[bench::ftrl(args = ("ftrl"), setup = model_setup)]
#[bench::holt(args = ("holt"), setup = model_setup)]
#[bench::marginal(args = ("marginal"), setup = model_setup)]
#[bench::marginal_bins_huber(args = ("marginal_bins_huber"), setup = model_setup)]
#[bench::ew_class(args = ("ew_class"), setup = model_setup)]
#[bench::ew_class_bernoulli(args = ("ew_class_bernoulli"), setup = model_setup)]
#[bench::multinomial(args = ("multinomial"), setup = model_setup)]
#[bench::ordinal(args = ("ordinal"), setup = model_setup)]
#[bench::deco(args = ("deco"), setup = model_setup)]
#[bench::hmm(args = ("hmm"), setup = model_setup)]
#[bench::rcov(args = ("rcov"), setup = model_setup)]
#[bench::rcov_spot(args = ("rcov_spot"), setup = model_setup)]
#[bench::rcov_spot_k20(args = ("rcov_spot_k20"), setup = model_setup)]
#[bench::audit_continuous(args = ("audit_continuous"), setup = model_setup)]
#[bench::bocpd_full(args = ("bocpd_full"), setup = model_setup)]
#[bench::ew_cov_lags(args = ("ew_cov_lags"), setup = model_setup)]
#[bench::corrchange_monitor_w2500(args = ("corrchange_monitor_w2500"), setup = model_setup)]
#[bench::corrchange_window_w100(args = ("corrchange_window_w100"), setup = model_setup)]
#[bench::hawkes(args = ("hawkes"), setup = model_setup)]
#[bench::garch(args = ("garch"), setup = model_setup)]
#[bench::garch_figarch(args = ("garch_figarch"), setup = model_setup)]
#[bench::dcc(args = ("dcc"), setup = model_setup)]
#[bench::dcc_margins(args = ("dcc_margins"), setup = model_setup)]
#[bench::realized(args = ("realized"), setup = model_setup)]
#[bench::pca(args = ("pca"), setup = model_setup)]
#[bench::power_variation(args = ("power_variation"), setup = model_setup)]
#[bench::tdigest(args = ("tdigest"), setup = model_setup)]
#[bench::ddsketch(args = ("ddsketch"), setup = model_setup)]
#[bench::isotonic(args = ("isotonic"), setup = model_setup)]
#[bench::knn_regressor(args = ("knn_regressor"), setup = model_setup)]
#[bench::knn_regressor_rbf(args = ("knn_regressor_rbf"), setup = model_setup)]
#[bench::ar(args = ("ar"), setup = model_setup)]
#[bench::spectral(args = ("spectral"), setup = model_setup)]
#[bench::vector_ar(args = ("vector_ar"), setup = model_setup)]
#[bench::krls(args = ("krls"), setup = model_setup)]
#[bench::dependence(args = ("dependence"), setup = model_setup)]
#[bench::hoeffding_tree_classifier(args = ("hoeffding_tree_classifier"), setup = model_setup)]
#[bench::hoeffding_tree_regressor(args = ("hoeffding_tree_regressor"), setup = model_setup)]
#[bench::sarima(args = ("sarima"), setup = model_setup)]
#[bench::dynamic_factor(args = ("dynamic_factor"), setup = model_setup)]
fn model(mut run: ModelRun) -> ModelRun {
    black_box(rheon_budget_model_rows(black_box(&mut run)));
    run
}

#[library_benchmark(config = counted_from("rheon_budget_clock_rows"))]
#[bench::clock_float(args = ("clock_float"), setup = clock_setup)]
#[bench::clock_temporal(args = ("clock_temporal"), setup = clock_setup)]
fn clock(mut run: ClockRun) -> ClockRun {
    black_box(rheon_budget_clock_rows(black_box(&mut run)));
    run
}

// On the bank's own pool, where `fit_predict`'s hand-off to the pool runs
// inline: the entry point and the rows it learns are on one thread. (A
// plain comment: the harness's attribute refuses a doc comment.)
#[library_benchmark(config = counted_from("rheon_budget_bank_rows"))]
#[bench::bank_seqtest(args = ("bank_seqtest"), setup = bank_setup)]
#[bench::bank_ewridge_k5(args = ("bank_ewridge_k5"), setup = bank_setup)]
#[bench::bank_seqtest_groups(args = ("bank_seqtest_groups"), setup = bank_setup)]
#[bench::bank_ewridge_k5_groups(args = ("bank_ewridge_k5_groups"), setup = bank_setup)]
#[bench::formula_target_held1k(args = ("formula_target_held1k"), setup = bank_setup)]
#[bench::bank_ewridge_k10_outliers(args = ("bank_ewridge_k10_outliers"), setup = bank_setup)]
#[bench::bank_rls_k10_outliers(args = ("bank_rls_k10_outliers"), setup = bank_setup)]
#[bench::bank_kalman_k10_outliers(args = ("bank_kalman_k10_outliers"), setup = bank_setup)]
#[bench::bank_ew_cov_wide_t1(args = ("bank_ew_cov_wide_t1"), setup = bank_setup)]
#[bench::bank_clock_embargo_breaks_spec_40k(args = ("bank_clock_embargo_breaks_spec_40k"), setup = bank_setup)]
#[bench::bank_kalman_smooth_span(args = ("bank_kalman_smooth_span"), setup = bank_setup)]
fn bank(mut run: BankRun) -> BankRun {
    let pool = rheon_polars::pool().expect("the bank's pool, built by the setup");
    black_box(pool.install(|| rheon_budget_bank_rows(black_box(&mut run))));
    run
}

// Twelve banks on the default pool of one thread, as the bank cases run:
// each call's hand-off to the pool runs inline, on the entry's thread.
#[library_benchmark(config = counted_from("rheon_budget_poll_rows"))]
#[bench::poll_plain_12(args = ("poll_plain_12"), setup = poll_setup)]
#[bench::poll_arrow_12(args = ("poll_arrow_12"), setup = poll_setup)]
fn poll(mut run: PollRun) -> PollRun {
    let pool = rheon_polars::pool().expect("the bank's pool, built by the setup");
    black_box(pool.install(|| rheon_budget_poll_rows(black_box(&mut run))));
    run
}

#[library_benchmark(config = counted_from("rheon_budget_windows_rows"))]
#[bench::window_ewm_mean_w10k(args = ("window_ewm_mean_w10k"), setup = windows_setup)]
#[bench::window_ewm_sum_w10k(args = ("window_ewm_sum_w10k"), setup = windows_setup)]
#[bench::window_ewm_quantile_w10k(args = ("window_ewm_quantile_w10k"), setup = windows_setup)]
#[bench::window_ewm_quantile_running(args = ("window_ewm_quantile_running"), setup = windows_setup)]
#[bench::window_ewm_sum_groups10k(args = ("window_ewm_sum_groups10k"), setup = windows_setup)]
#[bench::window_invert_cubic(args = ("window_invert_cubic"), setup = windows_setup)]
#[bench::window_ewm_mean_running(args = ("window_ewm_mean_running"), setup = windows_setup)]
#[bench::window_clock_step_running(args = ("window_clock_step_running"), setup = windows_setup)]
fn windows(mut run: WindowsCase) -> WindowsCase {
    black_box(rheon_budget_windows_rows(black_box(&mut run)));
    run
}

#[library_benchmark(config = counted_from("rheon_budget_bars_rows"))]
#[bench::bars_volume(args = ("bars_volume"), setup = bars_setup)]
#[bench::bars_volume_groups100(args = ("bars_volume_groups100"), setup = bars_setup)]
fn bars(mut run: BarsCase) -> BarsCase {
    black_box(rheon_budget_bars_rows(black_box(&mut run)));
    run
}

// The scaling table's cells, each at its two sizes (`rheon_bench::scaling`):
// `scripts/budgets.py` holds the ratio of a cell's two counts to the growth
// `budgets.toml`'s `[scaling.cells]` declares, within the run. A bank's cell
// runs on the bank's pool, as the bank cases do.
#[library_benchmark(config = counted_from("rheon_budget_scale_rows"))]
#[bench::scale_ewridge_by_k_small(args = ("ewridge.k:small"), setup = scale_setup)]
#[bench::scale_ewridge_by_k_large(args = ("ewridge.k:large"), setup = scale_setup)]
#[bench::scale_ewridge_by_history_small(args = ("ewridge.history:small"), setup = scale_setup)]
#[bench::scale_ewridge_by_history_large(args = ("ewridge.history:large"), setup = scale_setup)]
#[bench::scale_huber_by_history_small(args = ("huber.history:small"), setup = scale_setup)]
#[bench::scale_huber_by_history_large(args = ("huber.history:large"), setup = scale_setup)]
#[bench::scale_quantile_by_history_small(args = ("quantile.history:small"), setup = scale_setup)]
#[bench::scale_quantile_by_history_large(args = ("quantile.history:large"), setup = scale_setup)]
#[bench::scale_glm_by_history_small(args = ("glm.history:small"), setup = scale_setup)]
#[bench::scale_glm_by_history_large(args = ("glm.history:large"), setup = scale_setup)]
#[bench::scale_expectile_by_history_small(args = ("expectile.history:small"), setup = scale_setup)]
#[bench::scale_expectile_by_history_large(args = ("expectile.history:large"), setup = scale_setup)]
#[bench::scale_hawkes_by_history_small(args = ("hawkes.history:small"), setup = scale_setup)]
#[bench::scale_hawkes_by_history_large(args = ("hawkes.history:large"), setup = scale_setup)]
#[bench::scale_garch_by_history_small(args = ("garch.history:small"), setup = scale_setup)]
#[bench::scale_garch_by_history_large(args = ("garch.history:large"), setup = scale_setup)]
#[bench::scale_sgd_by_k_small(args = ("sgd.k:small"), setup = scale_setup)]
#[bench::scale_sgd_by_k_large(args = ("sgd.k:large"), setup = scale_setup)]
#[bench::scale_ew_cov_by_k_small(args = ("ew_cov.k:small"), setup = scale_setup)]
#[bench::scale_ew_cov_by_k_large(args = ("ew_cov.k:large"), setup = scale_setup)]
#[bench::scale_ew_cov_by_window_small(args = ("ew_cov.window:small"), setup = scale_setup)]
#[bench::scale_ew_cov_by_window_large(args = ("ew_cov.window:large"), setup = scale_setup)]
#[bench::scale_marginal_by_k_small(args = ("marginal.k:small"), setup = scale_setup)]
#[bench::scale_marginal_by_k_large(args = ("marginal.k:large"), setup = scale_setup)]
#[bench::scale_bank_by_groups_seen_small(args = ("bank.groups_seen:small"), setup = scale_setup)]
#[bench::scale_bank_by_groups_seen_large(args = ("bank.groups_seen:large"), setup = scale_setup)]
#[bench::scale_bank_by_groups_seen_per_call_small(args = ("bank.groups_seen_per_call:small"), setup = scale_setup)]
#[bench::scale_bank_by_groups_seen_per_call_large(args = ("bank.groups_seen_per_call:large"), setup = scale_setup)]
#[bench::scale_bank_by_chunk_rows_long_small(args = ("bank.chunk_rows_long:small"), setup = scale_setup)]
#[bench::scale_bank_by_chunk_rows_long_large(args = ("bank.chunk_rows_long:large"), setup = scale_setup)]
#[bench::scale_bank_by_history_small(args = ("bank.history:small"), setup = scale_setup)]
#[bench::scale_bank_by_history_large(args = ("bank.history:large"), setup = scale_setup)]
#[bench::scale_bank_by_embargo_small(args = ("bank.embargo:small"), setup = scale_setup)]
#[bench::scale_bank_by_embargo_large(args = ("bank.embargo:large"), setup = scale_setup)]
#[bench::scale_bank_by_label_clock_small(args = ("bank.label_clock:small"), setup = scale_setup)]
#[bench::scale_bank_by_label_clock_large(args = ("bank.label_clock:large"), setup = scale_setup)]
#[bench::scale_bank_by_formula_window_small(args = ("bank.formula_window:small"), setup = scale_setup)]
#[bench::scale_bank_by_formula_window_large(args = ("bank.formula_window:large"), setup = scale_setup)]
#[bench::scale_bank_by_specs_small(args = ("bank.specs:small"), setup = scale_setup)]
#[bench::scale_bank_by_specs_large(args = ("bank.specs:large"), setup = scale_setup)]
#[bench::scale_bank_by_specs_distinct_small(args = ("bank.specs_distinct:small"), setup = scale_setup)]
#[bench::scale_bank_by_specs_distinct_large(args = ("bank.specs_distinct:large"), setup = scale_setup)]
#[bench::scale_bank_by_specs_mixed_small(args = ("bank.specs_mixed:small"), setup = scale_setup)]
#[bench::scale_bank_by_specs_mixed_large(args = ("bank.specs_mixed:large"), setup = scale_setup)]
#[bench::scale_bank_by_specs_per_call_small(args = ("bank.specs_per_call:small"), setup = scale_setup)]
#[bench::scale_bank_by_specs_per_call_large(args = ("bank.specs_per_call:large"), setup = scale_setup)]
#[bench::scale_windows_by_groups_seen_small(args = ("windows.groups_seen:small"), setup = scale_setup)]
#[bench::scale_windows_by_groups_seen_large(args = ("windows.groups_seen:large"), setup = scale_setup)]
#[bench::scale_windows_by_rows_held_small(args = ("windows.rows_held:small"), setup = scale_setup)]
#[bench::scale_windows_by_rows_held_large(args = ("windows.rows_held:large"), setup = scale_setup)]
#[bench::scale_windows_by_history_small(args = ("windows.history:small"), setup = scale_setup)]
#[bench::scale_windows_by_history_large(args = ("windows.history:large"), setup = scale_setup)]
#[bench::scale_windows_by_window_mean_small(args = ("windows.window_mean:small"), setup = scale_setup)]
#[bench::scale_windows_by_window_mean_large(args = ("windows.window_mean:large"), setup = scale_setup)]
#[bench::scale_windows_by_kernels_small(args = ("windows.kernels:small"), setup = scale_setup)]
#[bench::scale_windows_by_kernels_large(args = ("windows.kernels:large"), setup = scale_setup)]
#[bench::scale_refresh_by_groups_small(args = ("refresh.groups:small"), setup = scale_setup)]
#[bench::scale_refresh_by_groups_large(args = ("refresh.groups:large"), setup = scale_setup)]
#[bench::scale_refresh_by_history_small(args = ("refresh.history:small"), setup = scale_setup)]
#[bench::scale_refresh_by_history_large(args = ("refresh.history:large"), setup = scale_setup)]
fn scaling(mut run: ScaleRun) -> ScaleRun {
    if run.on_the_pool() {
        let pool = rheon_polars::pool().expect("the bank's pool, built by the setup");
        black_box(pool.install(|| rheon_budget_scale_rows(black_box(&mut run))));
    } else {
        black_box(rheon_budget_scale_rows(black_box(&mut run)));
    }
    run
}

library_benchmark_group!(
    name = hot_paths,
    benchmarks = [model, clock, bank, poll, windows, bars, scaling]
);

main!(library_benchmark_groups = hot_paths);
