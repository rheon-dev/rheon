# For `docs/records/STATE-CONTINUATION.md`: the exception's text (1057)

**`dist_fit`'s `lognormal`, `gamma` and `weibull` under a `resolution`
(task 1057).** The information of a rounded row is a sum over the bins. It was
right only where the first 81 bins above `floc` hold the law but for 1e-7. Elsewhere
it is now summed from the law's mode outwards. The `gamma` also reads a bin over
four of its spreads wide at more nodes, in a row's own score too.

What continues: every saved state loads and saves the same bytes, and goes on
to the bit where the first 81 bins hold the law and, for the `gamma`, a step is
at most four of its spreads.
What moves, each to the right value:
- A law far above `floc` for its spread. 2.2.0 served nothing there, or held a
  `weibull` at its first fit.
- A law that starts at `floc` and is wider than 81 steps, as waiting times
  recorded to a hundredth of their mean are. 2.2.0 ran on information that
  was off: for an exponential at a step of 0.003 to 0.05 of its scale, 31 to
  38% too much for the scale. The fits served, and their steps and
  their test of convergence read it.
- A `gamma` whose step is over four of its spreads. 2.2.0's score of the bin
  that holds the law was off by 1e-3 of itself at 5 spreads and 3% at 6, and
  had the wrong sign and size from 8.
What restarts: nothing.
Measured on 27 states of 2.2.0, three families at levels of 50 and 100, saved
at rows 40, 1,000 and 2,300 of 4,000: all loaded, and all ended within 3e-3 of
the never-stopped model's parameters. The longest wait to the first served row
was 2,990 rows, a `weibull` that 2.2.0 had held at a wrong fit, saved at row 40.

What the frozen checks show: `the_committed_fixtures_are_what_this_build_writes`
fails in core for one more file, `dist_fit_gamma_resolution`. It trains the
model anew for 300 rows. The start's search ends where the likelihood stops
rising at the rounding, and its path now passes right information. Of the
state's 46 doubles 12 differ, one target's: a sum of slopes that nearly cancels
by 5.5e-7 of itself, the parameters by 4.5e-8 and 6.5e-9, the information by
1.0e-8. The next 16 rows differ by at most 1.2e-8.
The other checks hold for it: the file loads, goes on to the bit and saves its
own bytes again, and the released schema's file converts to its bytes. So
the file must stay as committed: renewed, that conversion would fail instead.

The relaxation asked for: that one check holds this file to 1e-6 of each frozen
double and its layout to the letter, as the forty-eighth exception does
(`PER_NODE_INFORMATION`), and a regeneration leaves the file. It is not in
this branch: the check fails until the owner has answered.

The alternative, the former sum for saved states, would keep them from serving,
and needs a mark in the saved state.

# For the owner, in plain words

Fits of a lognormal, gamma or weibull to rounded numbers were wrong in 2.2.0
wherever the distribution did not lie within the first 81 rounding steps above
its lower bound. Far above it (prices near 100 that move by 1) two families
gave no answer and the third kept its first. For wide data that starts at the
bound (waiting times recorded to a hundredth of their mean) the fit ran on
information 20 to 40% off. Both are cured, saved models included. They load
unchanged, go on to the bit where 2.2.0 was right, and move to the right fit
elsewhere. A gamma whose step is over four of its spreads also reads each row
more finely. One reference model, trained again from nothing, now ends within
6e-7 of its record. May that one check be held to "within 1e-6 of the record",
the record kept as it is, as for the forty-eighth exception?
