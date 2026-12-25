# The text an exception for task 1017 would need

A draft for the owner, who has not granted it. Nothing in `CLAUDE.md` or
`docs/records/STATE-CONTINUATION.md` names or counts it.

## The text

(PLAN 1017): a saved `quantile` state goes on under the new bound on a step, a
change of definition (tier (c)). *Which states*: every `quantile` state, of
every schema that loads and under either scale. One solved on every row
(`max_rows_between_solves=1`, or `solve_every=0`) goes on to the bit. *The
change*: a row outside the band steps the fit at most to its own target. That
bound was read at the fit of the last solve, for each row alone; it is now read
at the fit the sums already solve to, where the row's step, repeated over the
weight learned since the last solve, would pass its target. *What continues*:
everything the state holds, each field under the meaning it had; no field is
added, and the file's bytes keep their layout. *What restarts*: nothing. *What
moves*: the steps of rows learned after the load that meet the new bound, so
the coefficients from the next solve on, and with them the predictions,
residuals, level, scale and diagnostics. The first prediction after the load is
the old one to the bit, and so is every one until such a row. *Why there is no
way to keep the old rule for old states*: it is the fault. A state kept on it
still runs away after a feature's lasting shift, and telling old states apart
would need a new field.

*The relaxation of the frozen fixtures' checks*: none. No `quantile` file of the
core or the bank, current or kept, reaches the new bound; all pass under the
checks they have.

## The figures

2,160 states, saved by the build before this change and gone on with for 1,000
rows by that build and by this one. They are not files of the 2.2.0 wheel: 889
already moves those, and the two changes would have been read together. All
load. Streams of normal, correlated or heavy-tailed features, and of normal
ones where one feature shifts by 100 deviations 100 rows after the load; 1, 3
and 10 features; quantiles 0.1, 0.5, 0.9 and 0.99; half-lives of 50 and 500
rows and none; saved at rows 200, 500 and 1,500; five streams a cell; the
default cadence, equal weights. "Distance" is a prediction's mean distance from
the true quantile, the noise's deviation being 0.5.

| streams | states | that move on some row | distance, new over old, of those that move |
|---|---|---|---|
| normal features | 540 | 42 | 0.98 to 1.01 |
| correlated features | 540 | 30 | 0.97 to 1.01 |
| heavy-tailed features | 540 | 217 | 0.98 to 1.04 |
| a shift | 540 | 450 | 2e-7 to 2.7 |

Without a shift, 123 of the 289 that move end further off and 166 nearer. With
one, the worst single error falls from 1.5e7 to 19.

## The 55 of 450 that end further off after a shift

**All 55 are streams the old bound happened not to throw.** Its worst error on
them is 4.6. Of the 450, 134 are such streams (the old worst error under 5): 55
end further off and 79 nearer, and over the 134 the distance is 0.89 of what it
was. Where the old bound did throw the fit, none of 316 ends further off.

- 36 of the 55 are at quantiles 0.9 and 0.99, where 220 of the 450 are, and 51
  at a half-life of 500 rows or none, where 343 are. The count of
  features (24 of the 55 at one, 19 at three, 12 at ten) and the row the state was
  saved at (14, 16 and 25 at rows 200, 500 and 1,500) say less.
- 36 of the 55 are within 1.1 times. Three are past 1.3: 2.70 (0.27 for 0.10),
  2.44 (0.087 for 0.036) and 1.55 (0.059 for 0.038), all saved at row 1,500 at
  0.9 or 0.99.
- For 45 of the 55 the coefficients' own prediction, without the level served
  on top, is further off too (1.08 times over the 55). In the worst of all, and
  in some others, the coefficients are about as good and it is the level that
  stays off. An earlier commit of this branch (0ceaba8dc) supposed that to be
  the common cause; the count says it is not.

So I find no cause they share beyond the old bound having held by luck. After
the shift the two builds take different steps, and either can land nearer.
900 fresh streams say the same (1 and 3 features; 0.5, 0.9 and 0.99; half-life
500 or none; 150 seeds a cell; the shift at row 1,600, 1,000 rows after it).
The old bound did not throw 601 of them. Over their last 400 rows 257 are
further off under the new bound and 344 nearer; 74 are more than 1.5 times
further and 82 more than 1.5 times nearer, all but 5 of the 74 with no
half-life. The furthest is 18 times (0.068 for 0.0038).

**What stays slow, under either bound**: with no half-life at 0.99, the level
taken from the first rows after a shift outweighs the later ones for a long
time. In one stream traced, the prediction was still 0.67 too high 900 rows
after the shift, the coefficients alone 0.26 too low, and every target of a
block of 50 rows fell under the prediction where 99 in 100 should. That is the
level of task 889, not this change.
