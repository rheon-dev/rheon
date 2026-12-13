# Output comparison

- A: `/private/tmp/claude-501/-Users-hgilde-dev-polars-online/1500c11d-aa39-4246-b368-45247642bebb/scratchpad/A_7b6b/rheon/polars/__init__.py` version 2.0.0, native e9154111c226, polars 2.1.0
- B: `/Users/hgilde/dev/polars-online/.claude/slots/4/python/rheon/polars/__init__.py` version 2.0.0, native 07008a43964b, polars 2.1.0
- floor 1e-12, threads 2, 2026-12-02 05:20

## win8

Relative movement = |a-b| / max(|a|, |b|, 1e-12); max, 99.9th percentile and median are the worst column's, over the rows where both are finite. `live` is the median over float columns of the share of A's values that are not null: a case that never leaves warm-up shows it. Ulps are the doubles between a and b, no floor: max and p99.9 over the finite pairs, median over those that moved, and the count over the threshold.

| case | rows | float cols (moved) | live | max | p99.9 | median | ulps max / p99.9 / median moved | over N ulps | rows differing | nulls -/+ | flips | state | time A min/med | time B min/med | B/A min, med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| win8/wNone-right-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/wNone-right-n0.3 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/wNone-left-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/wNone-left-n0.3 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/wNone-both-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/wNone-both-n0.3 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/wNone-none-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/wNone-none-n0.3 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/w3-right-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/w3-right-n0.3 | 20,000 | 7 (5) | 100% | 1.45e-12 | 3.78e-14 | 1.35e-16 | 9554 / 325 / 2 | 4,429 | 15,779 | 0/0 | 0 | - | - | - | - |
| win8/w3-left-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/w3-left-n0.3 | 20,000 | 7 (5) | 100% | 9.40e-13 | 6.40e-14 | 1.42e-16 | 6940 / 467 / 2 | 4,413 | 16,053 | 0/0 | 0 | - | - | - | - |
| win8/w3-both-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/w3-both-n0.3 | 20,000 | 7 (5) | 100% | 1.45e-12 | 3.95e-14 | 1.38e-16 | 9554 / 256 / 2 | 4,270 | 15,801 | 0/0 | 0 | - | - | - | - |
| win8/w3-none-n0.0 | 20,000 | 7 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | - | - | - | - |
| win8/w3-none-n0.3 | 20,000 | 7 (5) | 100% | 1.56e-12 | 6.89e-14 | 1.39e-16 | 9855 / 441 / 2 | 4,356 | 16,005 | 0/0 | 0 | - | - | - | - |

**win8/w3-right-n0.3**

| column | max | p99.9 | median | median (moved) | ulps max / p99.9 / median moved | over N ulps | abs max / p99.9 | rows differing | nulls -/+ | worst row |
|---|---|---|---|---|---|---|---|---|---|---|
| `mean` | 1.45e-12 | 3.41e-14 | 1.35e-16 | 2.67e-16 | 9554 / 218 / 2 | 1,345 | 5.55e-16 / 3.33e-16 | 10,850 | 0/0 | 8250 |
| `sum` | 8.92e-13 | 3.78e-14 | 0 | 2.72e-16 | 6144 / 256 / 2 | 1,466 | 3.55e-15 / 3.55e-15 | 9,689 | 0/0 | 14596 |
| `rate` | 8.92e-13 | 3.78e-14 | 0 | 2.96e-16 | 6922 / 325 / 2 | 1,481 | 5.55e-17 / 4.16e-17 | 9,271 | 0/0 | 14596 |
| `var` | 1.48e-15 | 1.05e-15 | 1.32e-16 | 2.24e-16 | 9 / 7 / 2 | 136 | 3.55e-15 / 1.33e-15 | 11,119 | 0/0 | 1899 |
| `std` | 7.66e-16 | 5.65e-16 | 0 | 1.80e-16 | 6 / 4 / 1 | 1 | 1.11e-15 / 6.66e-16 | 8,245 | 0/0 | 1899 |

**win8/w3-left-n0.3**

| column | max | p99.9 | median | median (moved) | ulps max / p99.9 / median moved | over N ulps | abs max / p99.9 | rows differing | nulls -/+ | worst row |
|---|---|---|---|---|---|---|---|---|---|---|
| `mean` | 9.40e-13 | 4.68e-14 | 1.42e-16 | 2.74e-16 | 6940 / 323 / 2 | 1,359 | 6.66e-16 / 3.89e-16 | 11,141 | 0/0 | 12726 |
| `rate` | 8.68e-13 | 6.39e-14 | 0 | 3.01e-16 | 5102 / 404 / 2 | 1,462 | 6.25e-17 / 4.16e-17 | 9,754 | 0/0 | 4417 |
| `sum` | 8.68e-13 | 6.40e-14 | 1.17e-16 | 2.76e-16 | 6038 / 467 / 2 | 1,444 | 4.44e-15 / 3.55e-15 | 10,185 | 0/0 | 4417 |
| `var` | 1.42e-15 | 1.04e-15 | 1.36e-16 | 2.21e-16 | 12 / 7 / 1 | 145 | 2.22e-15 / 1.33e-15 | 11,347 | 0/0 | 18306 |
| `std` | 7.02e-16 | 5.71e-16 | 0 | 1.79e-16 | 6 / 4 / 1 | 3 | 6.66e-16 / 6.66e-16 | 8,402 | 0/0 | 15419 |

**win8/w3-both-n0.3**

| column | max | p99.9 | median | median (moved) | ulps max / p99.9 / median moved | over N ulps | abs max / p99.9 | rows differing | nulls -/+ | worst row |
|---|---|---|---|---|---|---|---|---|---|---|
| `mean` | 1.45e-12 | 3.95e-14 | 1.38e-16 | 2.70e-16 | 9554 / 219 / 2 | 1,367 | 4.44e-16 / 3.33e-16 | 10,951 | 0/0 | 8250 |
| `sum` | 8.92e-13 | 3.81e-14 | 0 | 2.63e-16 | 4096 / 256 / 2 | 1,354 | 3.55e-15 / 3.55e-15 | 9,680 | 0/0 | 14596 |
| `rate` | 8.92e-13 | 3.80e-14 | 0 | 2.87e-16 | 6922 / 217 / 2 | 1,395 | 5.55e-17 / 4.17e-17 | 9,247 | 0/0 | 14596 |
| `var` | 1.63e-15 | 1.09e-15 | 1.32e-16 | 2.27e-16 | 11 / 8 / 2 | 151 | 2.00e-15 / 1.33e-15 | 11,087 | 0/0 | 18972 |
| `std` | 8.43e-16 | 5.96e-16 | 0 | 1.81e-16 | 6 / 4 / 1 | 3 | 8.88e-16 / 5.57e-16 | 8,278 | 0/0 | 18969 |

**win8/w3-none-n0.3**

| column | max | p99.9 | median | median (moved) | ulps max / p99.9 / median moved | over N ulps | abs max / p99.9 | rows differing | nulls -/+ | worst row |
|---|---|---|---|---|---|---|---|---|---|---|
| `sum` | 1.56e-12 | 6.89e-14 | 1.22e-16 | 2.79e-16 | 9855 / 441 / 2 | 1,406 | 5.33e-15 / 3.55e-15 | 10,388 | 0/0 | 18798 |
| `rate` | 1.56e-12 | 6.87e-14 | 0 | 3.07e-16 | 8327 / 395 / 2 | 1,452 | 6.94e-17 / 4.16e-17 | 9,927 | 0/0 | 18798 |
| `mean` | 7.26e-13 | 4.70e-14 | 1.39e-16 | 2.67e-16 | 6059 / 300 / 2 | 1,372 | 6.66e-16 / 4.44e-16 | 11,084 | 0/0 | 8548 |
| `var` | 1.37e-15 | 9.83e-16 | 1.36e-16 | 2.22e-16 | 11 / 7 / 1 | 124 | 2.22e-15 / 1.33e-15 | 11,334 | 0/0 | 15958 |
| `std` | 7.61e-16 | 5.49e-16 | 0 | 1.78e-16 | 6 / 4 / 1 | 2 | 8.88e-16 / 6.66e-16 | 8,420 | 0/0 | 9586 |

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
