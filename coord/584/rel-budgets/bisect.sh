#!/bin/bash
# rel-budgets: build budgettime at each sha and time the cases; logs in coord/584/rel-budgets/
set -u
cd /Users/hgilde/dev/polars-online/.claude/slots/2
export CARGO_BUILD_JOBS=6
OUT=/Users/hgilde/dev/polars-online/.claude/coord/584/rel-budgets
CASES="ar audit_continuous bank_ewridge_k5_groups bank_seqtest_groups bocpd bocpd_full ddsketch dependence ew_cov_k5 ew_cov_lw_k5 ewridge_gram_t10 ewridge_k20 ewridge_k5 expectile_k20 expectile_window ftrl garch glm_k20 hawkes hmm hoeffding_tree_classifier hoeffding_tree_regressor holt kalman kalman_ekf_k20 kalman_ekf_k5 kalman_ukf_merwe_k20 kalman_ukf_merwe_k5 kalman_ukf_scalar_k20 kalman_ukf_scalar_k5 kmeans lasso_k20 marginal pca poll_arrow_12 poll_plain_12 power_variation quantile realized seqtest sgd_huber_refit spectral vector_ar window_ewm_mean_running window_ewm_mean_w10k window_ewm_quantile_running window_ewm_quantile_w10k window_ewm_sum_groups10k window_ewm_sum_w10k deco"
for sha in "$@"; do
  git checkout -q --detach "$sha" || exit 1
  cp $OUT/budgettime.rs crates/rheon-bench/examples/budgettime.rs; cp $OUT/bocpdprobe.rs crates/rheon-bench/examples/bocpdprobe.rs
  if ! cargo build -q --release -p rheon-bench --example budgettime --example bocpdprobe > $OUT/build-$sha.txt 2>&1; then echo "BUILD FAIL $sha"; continue; fi
  echo "# $sha $(uptime)" > $OUT/t-$sha.txt
  RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1 target/release/examples/budgettime 5 $CASES >> $OUT/t-$sha.txt 2>&1
  RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1 target/release/examples/bocpdprobe > $OUT/p-$sha.txt 2>&1
  echo "DONE $sha"
done
