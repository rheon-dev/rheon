# Output comparison

- A: `/Users/hgilde/dev/polars-online/.claude/coord/rv-bounded-qp/base/rheon/polars/__init__.py` version 2.1.0, native c43223df54e9, polars 2.1.0
- B: `/Users/hgilde/dev/polars-online/.claude/slots/6/python/rheon/polars/__init__.py` version 2.1.0, native 4d1679c2d33f, polars 2.1.0
- floor 1e-12, threads 2, 2026-12-12 15:19

## smoke

Relative movement = |a-b| / max(|a|, |b|, 1e-12); max, 99.9th percentile and median are the worst column's, over the rows where both are finite. `live` is the median over float columns of the share of A's values that are not null: a case that never leaves warm-up shows it. Ulps are the doubles between a and b, no floor: max and p99.9 over the finite pairs, median over those that moved, and the count over the threshold.

| case | rows | float cols (moved) | live | max | p99.9 | median | ulps max / p99.9 / median moved | over N ulps | rows differing | nulls -/+ | flips | state | time A min/med | time B min/med | B/A min, med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke/k4-g3-c500 | 6,000 | 12 (0) | 99% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | same | - | - | - |
| smoke/k4-g3-save | 6,000 | 12 (0) | 99% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | same | - | - | - |

## bounded

Relative movement = |a-b| / max(|a|, |b|, 1e-12); max, 99.9th percentile and median are the worst column's, over the rows where both are finite. `live` is the median over float columns of the share of A's values that are not null: a case that never leaves warm-up shows it. Ulps are the doubles between a and b, no floor: max and p99.9 over the finite pairs, median over those that moved, and the count over the threshold.

| case | rows | float cols (moved) | live | max | p99.9 | median | ulps max / p99.9 / median moved | over N ulps | rows differing | nulls -/+ | flips | state | time A min/med | time B min/med | B/A min, med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bounded/k4-g3 | 20,000 | 39 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | same | - | - | - |
| bounded/k8-g1 | 20,000 | 39 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | same | - | - | - |
| bounded/k6-t2-save-shift | 20,000 | 57 (0) | 100% | 0 | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0/0 | 0 | same | - | - | - |
