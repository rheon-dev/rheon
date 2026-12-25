Draft, for the owner (rule 5, the frozen files' check; the number is the coordinator's to give). **Not granted: the
check is as it was, and fails on macOS once the four current fixtures below are regenerated.**

Question:

> An `hmm` now sorts its first rows into regimes in units of each feature's spread. Models saved by 2.2.0 keep the old
> way, bit for bit, even where they had not started yet; only new banks change. The mark that keeps them on the old way
> is saved with them. So two old test files no longer save as the bytes of the new file of the same case. May those two
> files be held to loading, carrying on exactly and saving their own state instead?

The Nth, **to be granted by the user** (PLAN 906, `hmm`'s seeding), of the same kind as the seventy-seventh
(`refit_rule`): a bank of schema 75 or earlier loads with a new pin, `hmm_seed_metric = "raw"` (`spec::pinned`,
`pin_released`), and a spec built now pins `"spread"`. The pin has no keyword. No schema moves: 76 is unreleased.
Which released states: banks of 2.1.0 and 2.2.0 with an `hmm` that seeds itself (no `means`, no `target`).
What continues, to the bit: every row of every one of them, before the start, after it, and in a group first met after
the load. What moves, and what restarts: nothing.
Seen on the 2.2.0 wheel: a grouped bank saved there at row 120 of a warm-up of 150 rows and loaded here gives the 13
columns of the 1,380 rows after it as 2.2.0 gave them, in the group it held and in one first met after the load.
A new bank gives other regimes on those rows, where a noise ten times as wide as the feature that tells the regimes
apart is beside it: 0.88 and 0.83 of the two groups' rows are in the right regime, where 2.2.0 had 0.52 and 0.71.
The relaxation: two frozen files, `v72/bank_hmm_bocpd_ext` and `v75/bank_hmm_bocpd_ext`. Each loads and continues to
the bit against its own frozen rows, but saves `"raw"` where the current fixture of the case holds `"spread"`.
Asked for: that they be held to tier (a) there, saved bytes that load back the same.
A new seeded `hmm` holds the setting in each group: 121 bytes more, by the count of its keys, whatever its size.
The alternative: none that keeps the bytes. Without the mark, a 2.2.0 bank would start the new way after a load.
To regenerate, on macOS arm64, the writer of every set: four current fixtures, which gain the pin.
`PRINT_STATE_FIXTURES=bank_diagnosed,bank_hmm_bocpd_ext,bank_smoothed_embargo,bank_smooth_span cargo test -p rheon-polars --test state_fixtures`
Tried on Linux, and put back: the four regenerated, the two files above are the only kept ones that no longer convert.
Tests: `a_schema_75_hmm_saved_before_its_start_seeds_on_the_raw_metric` (`bank/pinned_tests.rs`) and
`a_schema_75_hmm_keeps_the_raw_seed_metric` (`spec/pinned.rs`).
