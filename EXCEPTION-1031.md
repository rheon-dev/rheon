# 1031: what a saved 2.2.0 state does (not for merging)

No layout moves, and no fixture or golden. The fit runs at a start, from the
rows a state has buffered, and the online step projects onto the same region,
so two things can move for a `dcc` saved before its start or after it:

- a start whose fit stopped short at `a = b = 0` goes on from there, so its
  coefficients, and the row it is let through on, could differ;
- a coordinate the projection holds at 0 is 0 where it was a residue of about
  1e-17.

Measured: states saved by 2.2.0 after 20 of 160 rows, two series, 600 streams
of three kinds (no dynamics, strong, weak) at each of six settings
(`asymmetric` or not; `warm_rows` unset, 24, 64), carried on by 2.2.0 and by
this build. 13 of the 3,600 started within the 160 rows, on the same row in
both; every correlation is the same to the bit but in 3 streams under
`asymmetric`, by at most 7e-16. A further 144 streams of 700 rows, saved at 30, 60 and
300 rows, are the same to the bit. The streams the fault stops short are ones
whose dynamics the start's own test does not find, so they are withheld as
`not_identified` before and after.
