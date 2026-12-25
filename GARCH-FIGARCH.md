# `garch_figarch` on the wave, and 1065's clamp

Asked by the coordinator, 2026-12-25. Python only (`c/`: `mp.py` decodes the fixtures, `obj.py` is the
likelihood at 60 digits, `probe.py` and `probe2.py` the optimiser's curvature and slopes on the fork's
port `b/figarch_port.py`). No Rust was built: the 1-minute load was 20 to 39 throughout.

## What the 8 doubles are

`garch_figarch` is a model that has **not started**: both series `started: false`, `refits: 1`,
`tried: 2000`. The 8 doubles are the two series' `theta`, the fit the try at 2,000 rows withheld.
`Series::no_effect` reads them for being finite and nothing else reads them before a start
(`garch/series.rs:284`, `garch.rs:947`). The next try starts from the grid.

| series | | omega | phi | d | beta | omega/(1 - beta) |
|---|---|---|---|---|---|---|
| 0 | frozen | 0.032652316418177584 | 0.49999988382306626 | 6.2e-20 | phi + 2 ulp | 0.0653046176625747033 |
| 0 | regenerated | 0.03265232136536154 | 0.49999980806756633 | 1.3e-22 | phi + 2 ulp | 0.0653046176625746943 |
| 1 | frozen | 0.12697024403766471 | 0.4999999972327572 | 1.0e-24 | phi + 2 ulp | 0.25394048666989951 |
| 1 | regenerated | 0.12697027766187954 | 0.49999986482293446 | 2.3e-27 | phi + 2 ulp | 0.25394048666989952 |

Both fits are constant variance: `d = 0`, `phi = beta`, on the vertex of `d >= 0`, `beta <= phi + d`
and near `2 phi + d <= 1`. Along `(omega, phi, beta)` with `omega / (1 - beta)` fixed and `phi = beta`
the likelihood is exactly flat. The two files hold two points of that line: `omega / (1 - beta)` agrees
to 1.4e-16 and 6.5e-17 of itself, `omega`, `phi` and `beta` differ by 1.52e-7 and 2.65e-7.

## 1. Is `wts[j] = [lam.max(0.0), ...]` the cause, and why here

Yes, by mechanism and by the session's own run; the revert was not run on this Mac.

- At the end point `lam_1 = d - beta + phi = -1.11e-16`, and `lam_j = beta^(j-1) lam_1` for every lag,
  all below 0. 67015d2e2 reads them all as 0. On the fixture's own rows that moves `f` by 8 ulps and the
  slopes by up to 8e-12: the slope in `omega` reads 6.3e-12 before and -1.8e-12 after.
- The information scaled to a unit diagonal has an eigenvalue of -6e-15 there (the flat line). The
  step is `(M + 1e-10 diag M)^-1 g`, so along that line a slope's rounding is divided by 1e-10: 1e-14
  of slope in unit coordinates is a step of 1e-4, about 2e-6 of `omega` before the projection and the
  line search. 1.5e-7 and 2.6e-7 are that.
- The session found the same on Linux and corrected it: 4a01d58a8, "The form in Done: 1064, 1065 moved
  the frozen fixture garch_figarch (omega by 1.5e-7) ... the fixtures had not been run". The wave has
  67015d2e2 and not 4a01d58a8.
- The corrected form reads a weight as 0 only where `-lam * largest > 1e-10 * omega`. On this fit that
  never holds at a point the fit evaluates (1.1e-16 times a square of order 1 against 3e-12), and the
  only probes that would reach it fail first (`d - h < 0`, so `curvature` falls back to the
  Gauss-Newton matrix), so the arithmetic is what it was before 1065. The session's fixtures pass on it
  on Linux (90 of 90).

To confirm on this Mac, in the wave's tree: merge `4a01d58a8` (or `refs/vm/fix-904`) and run
`cargo test -p rheon-core --test state_fixtures`.

## 2. Which end point is lower, and is 2.6e-7 inside the stop

Neither, and yes by ten orders. At 60 digits, on the 2,000 rows each fit read:

| series | reading | f(regenerated) - f(frozen) | one ulp of f |
|---|---|---|---|
| 0 | weights as they are | +5.8e-19 | 2.7e-14 |
| 0 | weights below 0 as 0 | -4.4e-20 | 2.7e-14 |
| 1 | weights as they are | -4.3e-23 | 3.6e-13 |
| 1 | weights below 0 as 0 | -1.1e-29 | 3.6e-13 |

The optimiser reads a gain from the slopes once it is under `1e-10 (1 + |f|)`, 1.2e-8 and 1.7e-7 nats
here. No stop rule fixes a place on the line: the place is the slopes' rounding times 1e10.

## 3. The derivative beside a weight read as 0

Keeping `[lp, ld, lb]` is right. Zeroing the row with the weight would be wrong.

- Inside the set a weight is at or above 0, and one below 0 is the rounding of a weight that is 0. The
  likelihood's slope there is the one-sided slope into the set, which is the unclamped derivative. On a
  simulated FIGARCH at `(0.1, 0.2, 0.4, phi + d)`: the slope into the set by differences of the clamped
  `f` is 405.4572 along `-beta`, 1081.5901 along `d`, 416.1329 along `phi`; the code gives 405.4579,
  1081.5913, 416.1333. With lag 1's row zeroed it would give -263, 413 and -253: two signs wrong, and
  the fit would not leave the face.

**But the clamp is wrong at the curvature's probes, in both forms (must, 1065).**
`optim::curvature` differences the gradient at `theta +- 1e-5 |theta_j|`. On the face `beta = phi + d`
one probe of `beta`, of `phi` and of `d` is outside the set, with `lam_1` near -5e-6. That is no
rounding, and both 67015d2e2 and 47f8b7392 read it as 0 there (5e-6 of a square is far over 1e-10 of
`omega`) while its derivatives stay. The probe's gradient is then of neither function, and the
curvature is wrong: at the point above, `M` differs from the Hessian by 27 to 31% of its largest entry
(by 5e-7 without the clamp, as in 2.2.0), and the Newton decrement reads 131.8 for 118.2. Inside the
set (`beta = 0.55`) nothing moves. The fixture does not show it because `d` is 0 there and the probe
`d - h` is refused, so `M` is the Gauss-Newton matrix.

What it costs: on a fit that ends on that face (first-lag weight 0, long memory in the rest) the steps
are no longer Newton's, the fit converges linearly, and the decrement that `sound` is read from is off
by tens of percent near the cut. The stationary point is the same. "An ordinary start does not move"
(CHANGELOG) is false for such a fit.

Cure: read a weight as 0 only where its being below 0 is rounding, which is at a point the set holds:
`phi >= 0`, `d >= 0`, `2 phi + d <= 1`, `beta <= phi + d`, each to the 1e-12 the projection already
accepts (`in_metric`). Elsewhere leave the weight as it is, as 2.2.0 did: a probe is then the smooth
continuation, or refused where a square makes its variance negative, and `curvature` falls back as it
always has. Keep 4a01d58a8's size condition beside it if the bits of a fit on the face are to stay.
Test: on a face point with `d` well above 0, `curvature` equals the second differences of `f` to 1e-5,
and differs by over 10% with the condition removed.

## 4. The bound, if a frozen check is to be relaxed

First choice: relax nothing. With 47f8b7392's form the three files stand as they are (by the Linux run
and the reading above; to be run on this Mac).

If the owner prefers the form without a constant (every weight below 0 read as 0 inside the set, which
is what the filter runs), then for `garch_figarch`, current, `v72/` and `v75/`:

- keep all three frozen files as written. Each still loads, goes on to the bit and saves its own bytes:
  nothing a saved state is owed moves, because nothing reads those doubles but for being numbers;
- relax only "a fresh run of the case gives the file" and "a kept file saves the current file's bytes",
  and only on `series[i].theta` of a series with `started: false`: every other byte equal. Hold `theta`
  to what the likelihood can see: `omega / (1 - beta)` within 1e-12 of itself (measured 1.4e-16),
  `beta - phi` equal to the bit (measured: equal), `d` within 1e-15 (measured 6.2e-20). `omega`, `phi`
  and `beta` themselves are a place on a flat line and are held to the set only.
- If one plain number is wanted instead: 1e-5 relative on `omega`, `phi`, `beta` (measured 2.65e-7; the
  step that rounding takes along the line is about 2e-6 of `omega`), 1e-15 absolute on `d`.

## Wording for the owner, `garch` together (1053 and 1065)

> Two `garch` fixes move numbers in frozen fixtures. (1053) The projection onto the limits now returns
> the nearest point inside them; the fits of `garch_started` and `garch_skewt` move by 4.7e-8 of a
> coefficient, so the 2.1.0 and 2.2.0 files of those two cases no longer save the current bytes. They
> still load and go on to the bit. May those four files be held to that? (1065) Nothing need move: the
> session's corrected form keeps `garch_figarch` to the bit. Only if you prefer the form with no
> constant: a model still waiting keeps another point of a line the data cannot tell apart (2.6e-7 of
> `omega`, same variance to 16 digits), read by nothing. May that one field be compared by its variance?

(1053's figures are the 1053 review's; I did not re-measure them.)

## Not done

- No Rust run on this Mac: neither the revert nor 47f8b7392's form on the fixture.
- The optimiser is not ported: that the clamp moves the end point by this much is from the slopes'
  change and the ridge, and from the session's Linux run, not from a replayed fit.
- How often a real FIGARCH fit ends on the face `beta = phi + d` with `d` above 1e-7 was not measured.
