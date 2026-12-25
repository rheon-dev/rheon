# 1077: what a saved 2.2.0 `garch(vol="figarch")` reads otherwise

**The change.** A FIGARCH start is served where the fit's error of `d` is small enough. Where the fit ends at
`phi = beta` the two cancel, and the rows cannot tell `omega`, `phi` and `beta` apart along one direction; `d` has no
part in it. Its error is now read with that direction left out. 2.2.0 inverted the whole information, singular but for
its rounding, and got the same error or an infinite one by the sign of the last pivot. Where `omega` sits on its floor,
which is not tested, its own error no longer has to be finite, which was the same rounding.

**Which saved models.** `garch` under `vol="figarch"` saved while it still waits for its start. A model that has started
reads none of it. The layout is unchanged and no state is refused.

**What moves on ordinary streams.** Nothing seen. Over 200 simulated streams at `truncation=100`, of up to 4,200 rows, 40 of each of five
kinds, half under the default start, the old and the new reading gave one decision on each of the 1,063 tries of a start.
A stream with long memory does not meet the case: the information was singular on none of 823 tries at `(phi, d, beta)` of
`(0.2, 0.45, 0.4)`, `(0.1, 0.6, 0.5)`, `(0, 0.45, 0)` and `(0.2, 0.45, 0.2)`. At constant variance it was on 58 of 240,
at `d` near 0 and `phi = beta` anywhere from 0 to 0.5. `omega` was off its floor on each, and its own error, which the
direction does reach, refused the try before and refuses it now.

Against the 2.2.0 wheel, 70 `garch` streams of 2,500 rows (the four processes, with an input and without on the three that
take one, the default start and `warm_rows=400`, five seeds each) give the same output to the bit in all 350 columns.

**What it cures.** Rows whose level falls to 1e-5 half way, 2,000 of them, at `truncation=100`: 24 of 24 samples fit at
`phi = beta = 0` with `omega` on its floor. 2.2.0's reading served 13 and refused 11, and one of them differently on Linux
and macOS. All 24 are served now. At the default `truncation` of 1,000 the case was not met: none of the same 24 samples
ends at `phi = beta`, and all 24 are served by either reading.

**What gets worse.** Those 11 kinds of stream start where they waited, on the evidence the 13 did.

**Fixtures.** No fixture of `rheon-core` moves (90 of 90 tests pass).
