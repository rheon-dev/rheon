# 1129's saved states: the text for `docs/records/STATE-CONTINUATION.md` (not for merging as a file)

No number is given or counted here: that is the owner's.

Without a number (PLAN 1129, the first row that moves a feature a `quantile` fit has seen stand still; tier (c), a
change of definition), approved by the owner, 2026-12-25, as relayed by the coordinating session: "a state of any
earlier release loads unchanged and takes the new rule from the first row it applies to". No layout changes, no field
is added, no state is refused, no kept or current fixture moves and no check is relaxed.

*Which states*: a `quantile` state in which a feature has had one value on every row inside the smoothing band, so
that its variance in the band (through the origin its mean square) is exactly 0. A state whose features all have a
variance there goes on to the bit.

*The change*: a row that moves such a feature and lies outside the band enters the band's Gram as a least-squares row
at its own target and the weight `w s |psi(r)| / |r|`, and its target is solved on it. It added to the cross-moments
alone.

*Tier (a)*: holds. Every field is read under the meaning it had.

*What restarts*: the cross-moment of every feature with a variance of 0 in the band, at the first row that moves one
of them. No row inside the band ever moved those features, so all that is there came from rows outside it, with no
curvature beside it. *What continues*: everything else. Every prediction is 2.2.0's to the bit until that row (but
for what 889 and 1017 move).

*What is not healed*: a state the fault has already thrown. Once a row inside the band has given the feature a sliver
of variance, the rule does not read it, and the state goes on as 2.2.0 leaves it until it is refit. Saved 500 rows
after an indicator turned on, at the 0.9 quantile and a half-life of 500: 136 off at worst under either rule. In
the review's port, 176 at worst and 50 off a thousand rows later. PLAN 1136 is to find such states.

*The alternative*: a mark in the state that keeps a file saved before on the rule it was saved under. It needs a new
schema, and it keeps the fault in every such file: an indicator that turns on after the load throws it by hundreds
of the noise's deviations, or is never learned.

*Measured*: states saved by the build before the change, 0, 20, 200 and 500 rows after an indicator of effect 5
turned on at row 1,500 (three features, noise 0.5, 12 streams a cell), and gone on with to row 3,000. The largest
error from 20 rows after the load on, in the worst of the 12:

| quantile, half-life, solved | saved | the old rule | the new | the new without the restart |
|---|---|---|---|---|
| 0.5, 500, default | 20 rows after | 243 | 1.0 | 22 |
| | 200 | 243 | 0.63 | 667 |
| | 500 | 243 | 2.9 | 676 |
| 0.9, 500, default | 20 | 168 | 1.3 | 86 |
| | 200 | 168 | 1.6 | 496 |
| | 500 | 136 | 136 | 136 |
| 0.5, none, every row | 20 | 5.5 | 0.63 | 4.7 |
| | 200 | 5.5 | 0.67 | 900 |
| | 500 | 5.5 | 0.54 | 2,230 |
| 0.9, none, every row | 20 | 446 | 0.58 | 86 |
| | 200 | 446 | 0.76 | 833 |
| | 500 | 446 | 1.1 | 1,920 |

So the restart is needed: with the rule and without it, a saved state is thrown harder than before.

`crates/rheon-core/src/robust/still_feature_tests.rs` holds the rule to its definition, and the restart on each side
of its condition.
