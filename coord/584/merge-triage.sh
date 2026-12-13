#!/usr/bin/env bash
# Run the merged head's failing Python tests on each branch head (slot 2).
cd /Users/hgilde/dev/polars-online/.claude/slots/2 || exit 1
source scripts/env.sh
export CARGO_BUILD_JOBS=6
T="tests/test_regimes_doc.py::test_a_section_reads_what_its_experiments_print
tests/test_docstring_examples.py::test_a_docstring_recipe_prints_what_it_shows
tests/test_highlights_page.py::test_every_block_runs_in_order_and_prints_what_the_page_shows
tests/test_robust_se_types.py::test_max_state_bytes_cap_refusal_warning_and_raise
tests/test_mutants_report.py::test_every_equivalent_still_finds_its_line
tests/test_online_diagnostics.py::test_robust_se_is_the_least_squares_fits
tests/test_clock_events_every_kind.py::test_a_numeric_session_gap_is_the_clock_rewritten
tests/test_clock_health.py::test_what_the_operators_refuse
tests/test_common_parameters.py::test_a_cap_is_every_step_cut_to_it
tests/test_common_parameters.py::test_a_weight_k_is_k_copies_of_the_row
tests/test_weight_scale.py::test_only_the_documented_exceptions_move_with_the_weights_scale
tests/test_semantics_all_models.py::TestNullPolicy::test_target_null_is_predict_only
tests/test_second_opinion_regimes.py::TestHmmPriorIsQdasShrinkage"
for b in fix-584-M1 fix-584-M4 fix-584-M6 fix-584-B1 fix-584-B2 fix-584-B4 fix-584-B5; do
  git checkout -q --detach "$b" || exit 1
  uv run maturin develop --profile dev-wheel -m crates/rheon-py/Cargo.toml >/dev/null 2>&1 || echo "$b BUILD FAILED"
  ids=()
  for t in $T; do f=${t%%::*}; [ -f "$f" ] && ids+=("$t"); done
  echo "== $b"
  uv run pytest -q -p no:cacheprovider -n 4 "${ids[@]}" 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed' | sed -E 's/\[[^]]*\]//' | sort | uniq -c
done
git checkout -q integration-584
uv run maturin develop --profile dev-wheel -m crates/rheon-py/Cargo.toml >/dev/null 2>&1 && echo "back on integration-584, rebuilt"
