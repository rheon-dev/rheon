# REVIEW b-cl: robust.rs, refs/vm/survivors-b d3b429ca6 against 2e43b7e3f

Files are under crates/rheon-core/src/robust/ unless given. Scratch: b-cl/ (sim.py, hub.py, irls.py, row.py).

## 1. Production code
- robust.rs:3381, 3422, 3483, 3524: `#[cfg(test)] costs::count(..)` in `band_system_into` and `band_scales_into`, with `#[cfg(test)] mod costs` at the end. Compiled out of a build; behaviour cannot move. The same pattern as quantile_refit.rs's `PASS_KINDS`. No change. optional
- refit_tests.rs:489, 506, 520: `one`, `adaptive`, `commit_row` become `pub(super)`; a test file. No change. optional
- Repository root: BRIEF.md, caught-cl.txt, survivors-cl.txt, strip_tests.py are the session's own files. Leave them out of the merge. must

## 2. The lists
- mutants_equivalent, `band_scales_into`, `> with >=` on `if !(v > 0.0 && v.is_finite()) {`: NOT equivalent. The reason says a spread scale of 0 makes the band's variance exactly 0, since the band's rows are some of the same rows. The two are weighted differently (raw weight against the loss's weight), so one underflows before the other. A 0/1 feature on in two early rows and off after, half-life 1 row, a fifth of the rows at Huber weight 0.05: by row 624 to 1,080 the spread's variance is 0 and the band's 5e-324, in 158 of 300 simulated streams (b-cl/hub.py; also at lam 0.45 and 0.3). There the original takes the band's scale and the mutant divides by a scale of 0. Delete the entry and add `vec![2.5, 0.0, 7.0, 1.5]` to `spread_choices` (system_tests.rs:88): no choice there has 0 as its only unusable scale, and this one parts the two at any variance. must
- mutants_equivalent, `replay_rows`, `*= with +=` and `*= with /=` (two entries): the reason bounds the band's width below and not above. `quantile_eps` need only be finite, so `w / (2 width)` is 0 for a weight of 1e-100 at an eps past about 1e224, and a quantile's row takes the branch with `wband` held. Also `replay_rows` takes its updates from a closure, so a test reaches the branch directly: see row_tests.rs:51 below. Delete both entries. must
- mutants_equivalent, the other 12: derived and true. `adapt_refit` (no buffers with both off; a clock beside a count is refused), `band_system_into && with ||` (scales exactly 1.0), the five of `variance_is_usable`'s ignored argument, `usable && scale > 0.0`, `band_misses_active_feature` (columns 84 and 91 are `raw`'s), the two at `raw = 0`, `mark_spread_scale_dirty`. No change. optional
- mutants_tolerated, `refit_target` `> with >=`: true, a tie. No change. optional
- mutants_tolerated, `band_system_into` `delete !`: true, 3 ulps again over 2,000,000 draws. Give the derived bound too: six roundings of 2^-53 between the two forms. optional
- docs/TESTING.md:1864, 1881: 2352 and 814 entries are the files' counts. The three deletions above lower the first by 3, and 889 edits the same lines. must

## 3. Expected values from the code under test
- bank_reads_tests.rs:100, 117: `want` is `target_kish_obs` and `support` is `cov.n_kish()`, the expressions the functions return, so only the forwarding is tested. With a delta no residual reaches (1e6), where no row is down-weighted, (sum w)^2 / sum w^2 by hand is 10 for targets 0 and 2 and 20/3 for target 1; assert those for `want`. optional
- bank_reads_tests.rs:46: `8 (nf + 4) + 48` is the code's own formula. Compare with the growth of `held_bytes` over a learned row, or say what the 48 bytes are. optional

## 4. A wrong behaviour pinned as right
- None found.

## 5. Fragile
- None that must change. The discrete outcomes were rerun apart from the crate: half_fit_tests.rs:324 reaches one basin from 80 to 150 warm passes and under 1e-15 jitter; refit_norm_tests.rs:174 leaves the exact line at row 20 from every start tried; the residuals of rho_tests.rs:191 are at least 0.0024 from the band's edge.
- adaptive_tests.rs:10, 25: the row a try settles at is a property of the seeds. It holds as a range; any change of the settling rule will need new seeds. optional

## 6. Weak
- row_tests.rs:46, 51: the comment says a row that teaches nothing only ages the sums, and no row does. Add a `RowUpdate::Fit { w: 0.0, .. }` row, in none of the sums and none of the band's weight; it kills the two `replay_rows` mutants listed as equivalent. must
- adaptive_tests.rs:16: for the quantile only `< 1000` is asserted, though the name says past 64 rows; assert a lower bound or name Huber alone. optional
- refit_norm_tests.rs:143, 209: `s < 2.0` and `s < 0.01`, where the scale is known: the MAD of the 40 rows' residuals at the try's fit. optional
- refit_norm_tests.rs:90: `wj > 0.5 n`, where the Huber weights sum to 115.72 of 120. optional
- bank_reads_tests.rs:134: the shares' shape alone. optional

## 7. On task-889-quantile-level (c14711928), by reading
- row_tests.rs: does NOT compile there. `row_update` takes `Option<Drawn>` for `(present, leans)`: lines 24 and 41 pass `None` in place of `10.0, true`. The replay test would hold. must, when 889 merges
- equality_tests.rs: holds, but 889 compares a new field, `level`. Add `("level", |m| drop_last(&mut m.level))`, or the file's claim of every field is false. must, when 889 merges
- adaptive_tests.rs: the two tests with a quantile (lines 10 and 25) cannot be settled by reading: the refit's width and level change, so the settling row can. Run them. The Huber halves and the two floor tests hold.
- spread_tests.rs, move_tests.rs: should hold. Both feed a quantile, whose band is drawn otherwise, and count rows (`outside > 0`, `moved > 20`); the relations they check are unchanged. Run them.
- half_fit_tests.rs, rho_tests.rs, system_tests.rs, cost_tests.rs, cfg_tests.rs, bank_reads_tests.rs, refit_norm_tests.rs: hold. `rho_at`, `half_fit`, `leans`, `quantile_width`, `validate` are the same text there, and the changes to the band functions are this branch's counters alone.
- mutants_equivalent, `replay_rows`: its reason names `quantile_width`'s bound, which 889 replaces for a stream row; one more reason to test it.

## Recomputed (over 25 values)
row_tests: 4 Tukey weights and the 5 sums of the replay in exact rationals. rho_tests: `leans` on both sides of its root at k = 1 to 12 through the origin and 2 to 12 with an intercept; the 8 band cases' widths and edges; the Huber cuts. half_fit_tests and refit_norm_tests: the four fits, their basins and the retry at row 20. move_tests: the underflows of `sum_unit`. The 3 ulps of the tolerated entry.

Names and comments that misstate the behaviour: 3.

Not read: robust.rs outside the functions these tests and entries name; refit_agree.rs; 889's own new tests and the whole of quantile_level.rs and quantile_centre.rs; caught-cl.txt beyond a search. Nothing was compiled or run in Rust.
