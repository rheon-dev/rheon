# For `docs/records/STATE-CONTINUATION.md`: the exception's text (1057)

**`dist_fit`'s `lognormal`, `gamma` and `weibull` under a `resolution`
(task 1057).** The information of a rounded row is summed from the law's mode
outwards where the first 81 bins above `floc` do not hold the law.

What the frozen checks show: one of the three checks of core's `state_fixtures`,
`the_committed_fixtures_are_what_this_build_writes`, fails for one more file,
`dist_fit_gamma_resolution`. That check trains the model anew for 300 rows. Its
second target's log scale comes out at -0.26017843283 where the file holds
-0.26017843996, 3e-8 of itself. The start's search tried laws wider than 81 bins on its way
and stops 7e-9 from where it did.
The other two checks do not fail for it: the file loads, saves its own bytes
again, and its next 16 rows come out as they were, to the bit.

What continues: every saved state loads and saves the same bytes, and where the
first 81 bins hold the law every number after is as it was, to the bit.
What moves: a fit whose law lies past them. A state of 2.2.0 that served nothing
serves after as many rows as a new fit needs, and ends within 3e-3 of the
never-stopped model's parameters. Measured on 27 states, three families at levels of 50 and
100, saved at rows 40, 1,000 and 2,300 of 4,000: all loaded. The longest wait to
the first served row was 2,990 rows, a `weibull` that 2.2.0 had held at a
wrong fit, saved at row 40.
What restarts: nothing.

The alternative, the former sum for saved states, would keep them from serving.

# For the owner, in plain words

Models that fit a positive distribution to rounded numbers did not work where
the numbers are large beside their spread, such as prices near 100 that move by
1. Two of the three gave no answer, and the third stuck to its first one. That
is cured, also for models already saved. One stored reference model, when
trained again from nothing, now differs from its record in the eighth digit.
May that record be renewed?
