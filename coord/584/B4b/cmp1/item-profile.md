# Output comparison

- A: `/private/tmp/claude-501/-Users-hgilde-dev-polars-online/1500c11d-aa39-4246-b368-45247642bebb/scratchpad/A_f775/rheon/polars/__init__.py` version 2.0.0, native 7e97299872fc, polars 2.1.0
- B: `/Users/hgilde/dev/polars-online/.claude/slots/4/python/rheon/polars/__init__.py` version 2.0.0, native e9154111c226, polars 2.1.0
- floor 1e-12, threads 2, 2026-12-02 00:12

## profile

Relative movement = |a-b| / max(|a|, |b|, 1e-12); max, 99.9th percentile and median are the worst column's, over the rows where both are finite. `live` is the median over float columns of the share of A's values that are not null: a case that never leaves warm-up shows it. Ulps are the doubles between a and b, no floor: max and p99.9 over the finite pairs, median over those that moved, and the count over the threshold.

| case | rows | float cols (moved) | live | max | p99.9 | median | ulps max / p99.9 / median moved | over N ulps | rows differing | nulls -/+ | flips | state | time A min/med | time B min/med | B/A min, med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| profile/mean-K1 | 20,000 | 1 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/mean-K2 | 20,000 | 1 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/mean-K8 | 20,000 | 1 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/var-K1 | 20,000 | 1 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/var-K2 | 20,000 | 1 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/var-K8 | 20,000 | 1 (0) | 99% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/std-K1 | 20,000 | 1 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/std-K2 | 20,000 | 1 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| profile/std-K8 | 20,000 | 1 (0) | 99% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
