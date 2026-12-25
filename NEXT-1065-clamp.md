# 1065: the clamp must not act at the curvature's probes

`GARCH-FIGARCH.md` is the review. Your 4a01d58a8 form is the right one for the fixtures. One must:

- `optim::curvature` steps to +-1e-5 outside the set. On the face `beta = phi + d` the weights there
  are truly below 0 (lam_1 = -5e-6, no rounding), the value is clamped and the derivative is not, and
  M is off the Hessian by 27 to 31% of its largest entry (5e-7 without the clamp). Read a weight as 0
  only at a point the set holds (`phi >= 0`, `d >= 0`, `2 phi + d <= 1`, `beta <= phi + d`, to the 1e-12
  `in_metric` accepts); elsewhere leave it, as 2.2.0 did. If that makes the size test of 4a01d58a8
  needless, drop it only if `garch_figarch` still does not move.
- Keep the derivative row beside a clamped weight as it is: it is the one-sided slope into the set.
- Test first: the curvature at a face point with `d` well above 0 equals second differences of the
  objective; and a point inside, and one off the set.

Run garch's tests, extended ones in, the core and polars frozen fixtures, golden, clippy, fmt. Say in
the commit which fixtures move (none should). Delete this file and the note, and end with a commit
titled "Done: 1065 clamp". The rest of your 1070-review answers (1077, 1079, 1080) are still being
read. Push at least every 30 minutes, to this branch only.
