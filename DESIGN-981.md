# 981: a window that never subtracts (not for merging; design only, nothing built)

## Proposal

**Replace the window's subtraction with sums that are only ever added to.** Keep the ring, but let each
snapshot hold the rows *after* it instead of the rows before it.

- **Front.** A snapshot at row `i` holds the sums of rows `i..f`, `f` the row of the last flip. A row leaves the
  window by its snapshot being dropped.
- **Back.** The rows since `f`: each row itself (`k + targets + 2` doubles), and their sums.
- **Read.** The snapshot at the window's edge pooled with the back's sums:
  `C = a C₁ + b C₂ + a b (m₂ − m₁)(m₂ − m₁)ᵀ`, `a`, `b` the two shares of the weight. The formula has the
  subtraction's terms with every sign positive.
- **Flip.** When the front runs out, one pass over the back's rows, newest first, learns each and writes a snapshot
  after it. The back is then empty. One pass a window, so one more rank-1 update a row on average.

This is the two-stack queue of Tangwongsan, Hirzel and Schneider ("General incremental sliding-window
aggregation", VLDB 2015).

A wild row is in the sums of the snapshots at or before it and in no other. When it leaves, the sums that held it
leave. So there is no loss to detect, no mark, no window started over, no guess about a held column, no guard and no
scale to carry. The review's musts 1 to 4 and shoulds 2 to 5 fall away, and so does should 1: the row a value leaves on is read
from sums that never held it. A column that holds a value reads a
variance of exactly 0, since each term added is 0.

## Against the other forms

One feature and one target, a window of 200, 1,600 rows, against exact rationals over the rows inside
(`PORT-981.py`'s model for the first three columns, ports of the other two). An entry is the worst relative error of
the two variances and of the covariance over their root, from about 80 rows sampled in each stream, more
densely while the value is inside and just after. "lost" is sampled rows read from fewer than the window's rows. "bad" is
sampled rows more than 10% off.

| stream | 2.2.0 | 981 as built | 981 with the review's musts | segments apart | two stacks |
|---|---|---|---|---|---|
| normal | 1.4e-14 | 1.4e-14 | 1.4e-14 | 1.3e-14 | 1.4e-15 |
| target 0, 3 on a row in 200 | 9.4e-15 | 9.5e-15 | 9.4e-15 | 4.2e-15 | 8.8e-16 |
| target 0 or 1 | 1.4e-14 | 5 lost | 1.4e-14 | 1.5e-15 | 1.6e-15 |
| `x`: one of 1e7 | 9.3e-4 | 3.5e-4 | 3.5e-4 | 5.8e-15 | 1.4e-15 |
| `y`: one of 1e7 | 4.7e-3 | 3.4e-2 | 1.8e-3 | 5.5e-15 | 1.5e-15 |
| `x`: one of 6e7 | 3.4e-2 | 2.1e-2 | 2.1e-2 | 6.3e-15 | 1.2e-15 |
| `x`: one of 1e9, 1e14, 1e15, 1e20, 1e100 | 61 bad | 1 to 2 bad, 42 to 43 lost | 1 bad, 43 lost | 1.3e-14 | 1.5e-15 |
| `y`: one of 1e15 | 61 bad | 44 bad | 1 bad, 43 lost | 6.4e-15 | 1.3e-15 |
| `x`: 1e9, then 1e5 | 51 bad | 41 bad | 1 bad, 37 lost | 6.0e-15 | 1.4e-15 |
| `y`: five sizes | 58 bad | 1 bad, 40 lost | 1 bad, 40 lost | 5.9e-15 | 1.2e-15 |
| level moves by 1e6 | 4.0e-3 | 1.0e-3 | 1.0e-3 | 5.1e-11, 200 segments | 1.7e-15 |
| level moves by 1e10 | 62 bad | 1 bad, 44 lost | 1 bad, 44 lost | 1.1e-6, 200 segments | 1.0e-15 |
| scale falls by 1e9 | 62 bad | 1 bad, 44 lost | 1 bad, 44 lost | **40 bad**, 200 segments | 1.3e-15 |
| scale rises by 1e9 | 1.7e-14 | 1.7e-14 | 1.7e-14 | 4.1e-15, 200 segments | 1.1e-15 |
| scale halves every 50 rows | 7 bad | 3.8e-6 | 3.8e-6 | **5 bad**, 200 segments | 1.2e-15 |
| a trend; Cauchy rows | 5.6e-13 | 5.6e-13 | 5.6e-13 | 5.6e-13 | 1.5e-15 |
| weights fall from 1 to 1e-6 | 2.6e-8 | 2.6e-8 | 2.6e-8 | 2.6e-8 | 2.9e-15 |
| log-normal weights, sigma 3 | 1.2e-12 | 1.2e-12 | 1.2e-12 | 1.1e-12 | 1.8e-15 |

**Segments (the review's should 8) is not enough.** As worded, a new origin at the row that is 2^26 off the window's
variance puts the ordinary rows after a wild one into the wild one's segment. It is then 2.2.0 for the first window
after the value: 37 to 43 rows bad. The column above is the best rule I found, in which each such row stands alone. It
is exact for wild values, and fails where a scale falls, because a small row beside large ones does not look wild. A
level that moves opens a segment a row, so a read costs `O(window · k²)`.

## Cost

**State, bytes a slot of the ring**, `p = K(K + 1)/2` the co-moments of `K` columns, in the port's layout:

| | snapshot, `8 (K + p + 3)` | row, `8 (K + 1)` |
|---|---|---|
| K = 3 | 96 | 32 |
| K = 6 | 240 | 56 |
| K = 21 | 2,040 | 176 |

Today every slot is a snapshot. Here a slot is a snapshot in the front and a row in the back, so the ring is at most
today's size, just after a flip, and at its least a third to a twelfth of it. Beside it are one more set of sums and
two counts, whatever the window. Nothing grows with the stream. The review's fix of 981 added
`16 targets + 8 (k + targets) + 16` bytes.

**Instructions a row**, Callgrind, a window of 200, both forms written on the same primitives with nothing else in
the loop. Then the same difference against a whole row of the models as 2.2.0 has them, measured on this branch
earlier:

| columns | subtract | two stacks | more | of a whole `ewridge` row | of a whole `ew_cov` row |
|---|---|---|---|---|---|
| 2 | 636 | 809 | 173 | | 4.8% of 3,618 |
| 3 | 782 | 991 | 209 | 3.1% of 6,749 (2 features) | |
| 6 | 1,332 | 1,675 | 343 | 4.4% of 7,751 (5) | |
| 21 | 5,348 | 6,883 | 1,535 | 10.6% of 14,481 (20) | |

The whole-row shares are the difference over the measured row, not a measurement of a build. Not counted in its
favour: the runs, the rounding floors and the loss tests that a window no longer needs.

**Latency.** The flip is one row that costs a window's updates. Timed here, the extra work comes to 11 to 14 ns a
row at 3 columns and 145 to 170 at 21. So a window of 20,000 rows flips in about 0.3 and 3 ms.

## What it changes

1. **Every windowed output moves in its last places**, toward the exact window: from up to 1.4e-14 off to 1.4e-15 on
   normal rows. By the three-step rule that is a move past 5 ulps settled by an oracle, the exact sums.
2. **States of 2.2.0 load.** Each old snapshot becomes `live − snapshot`, one pass at the load. The first read is then
   the one the old state would have given. Later reads part from 2.2.0's by rounding, so the frozen fixtures with a window
   do not continue to the bit. That is tier (b) of rule 5 and a new exception.
3. **A layout change**, schema 77, with the fixtures of every windowed kind.
4. **`marginal` is cured by the same change**, which no form of the rebuild did: its pairs are pooled as any other sums.
5. **A decay** scales the front, the back and the rows alike. The rows keep the running product of factors the snapshots
   keep today.
6. **A coarse cadence** (`gram_block_rows`, spans, thinning): a slot of the back is then the sums of its rows, as large as a snapshot.
   The ring is today's size.
7. **A late label** is learned into the front's snapshots at or before its row, as today. One that falls in the back goes in the
   back's rows, which is cheaper.
8. **A read past the front that changes nothing**, `predict` at a stamp a long way on, finds its edge among the back's
   rows and has to add up the ones inside: `O(rows · k²)` where today is `O(k²)`. A step flips instead.

## Questions

1. **The cost.** 3% to 11% a windowed row is past the 1% the brief allows. I would take it: the rebuild keeps a loss test, a
   guard and a scale in the state, and still loses the first window after a value past 1e8 spreads.
2. **The exception to rule 5** in point 2 is the owner's to give.

## To run it again

`PORT-981-forms.py` holds the two new forms, `PORT-981-compare.py` the streams and the table, `PORT-981-cost.rs` the
counts. Copy `PORT-981.py` to `port981.py` and `PORT-981-forms.py` to `forms981.py` beside the second, and run it.

## Not checked

Nothing was built in `rheon-core`. The port has one feature, one target, no decay, no Kish pairs, no late label, no cadence, no
groups. The solve is not in it, nor are `ew_class`'s classes, `lasso`'s path or `marginal`'s pairs. The load of an old state is reasoned,
not ported. The error of `ar` and `vector_ar` is taken to be `ewridge`'s.

## Order of a build

(1) The ring's front, back and flip under `Snapshots`, with the exact window as its test on every stream above. (2) `ew_cov`, then
`Acc` (`ewridge`, `lasso`, `ar`, `vector_ar`), `ew_class`, `marginal`. (3) The load of 2.2.0's states and the exception. (4) The runs and
floors that only the subtraction needed taken out, and the row counted again.
