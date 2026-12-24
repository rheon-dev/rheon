**From the coordinator.** Batch Y was read by a second reader; the findings are below. In one commit, before going on with BB: the two
"must" items (exact block counts in the model test, or a `loop` entry if it still hangs; tests in place of the two false equivalences), and
the optional items you agree with. The docs of the block sizes (`spectral.rs`, kind 3) are the coordinator's: leave them. Delete this file
in that commit; batch Y is merged after it.

---

# Review y: 33b06aeea against 0ab74ae5b (read by git, nothing built)

## Must
- crates/rheon-core/src/spectral/model_tests.rs:34-46 (loop): `&& -> ||` in `Spectral::enforce` (spectral.rs:1632:49) hangs here: at
  the 1e-3-block budget the merge drops the last closed block, then re-pops and re-pushes the open one for ever (`bytes > limit`
  stays true). caught-y.txt:845 files it as caught; no `loop` entry, so a run against these tests would time out. Change: assert
  the exact block counts (5 at budget 5.0, 2 at 1e-3) instead of `< 9`; the mutant gives 2 at 5.0 and panics before the hang.
  (window_tests' thinning test panics first, but libtest still waits for the hung one.)
- scripts/mutants_equivalent.toml:4908 (`blocks_apart`, `> with >=`) and :4924 (`several_apart`'s `.filter`): "a block with no
  weight has `b` 0 too" is false. One block's `a` and `b` halve a row; at x = 1000, after 1075 halvings `a == 0`, `b = 2.5e-321`,
  `q == a*a` (checked in Python). b/a = inf then makes `values_apart` false (blocks_apart mutant) and `off` true (several_apart
  mutant): a discrete difference. Not an ordinary input (a half-life under 1/1075 of a block's span). Change: kill both with a
  hand-made block (a = 0, b = 1) in zones/tests.rs and drop the entries.

## Kind 3 (crate fault)
- crates/rheon-core/src/spectral.rs:216-217 (must, doc): module docs give a window block as `8 (4 + n (4F + 3))` bytes
  (`8 (4 + n (6F + 4))` Lomb-Scargle); `Block::bytes`, and the new anchor_tests block test, give `8 (6 + n (4F + 4))` and
  `8 (6 + n (6F + 4))`. The code counts what is stored; fix the doc.

## Kind 2
- spectral/window_tests.rs:33-45 (optional): `Rows::check` takes the number of held rows from the model's `n_eff`, so a window
  keeping an over-old row in both passes. Add `now - tau[from] < width` (no refusing budget in these callers).
- spectral/power_tests.rs:227 (optional): the oracle for a windowed step is the model's own `powers()`; compare with `longhand`.

## Kind 5
- specification/clock_tests.rs:58-74 (optional): "nothing moves" is checked on `w` alone, at lam = 1 where ageing is a no-op.
  Use lam < 1 and compare the whole set before and after a refused row.
- spectral/window_tests.rs:150 (optional): says this stream takes the block-older-than-window path; nothing asserts it.

## Kind 6 (optional)
- clock_tests.rs:232 wrong numbers (it is two and three spreads, m² = 16, 81). clock_tests.rs:55-56 "the row only ages"
  (`update` returns without ageing). anchor_tests.rs:745 "six of them shared" lists four. anchor_tests.rs:661 "a row and a half".
  window_tests.rs:73 "(row, bytes)" is MiB.

## Checked and fine
- Production code: only `#[cfg(test)] mod` lines. No `.borrow_mut()`. No build or timing tests.
- Platform: no fragile exact value found (exact decays are h = inf or whole half-lives; no libm under a tolerance below 1e-13).
- The other 15 new equivalent entries and the 3 tolerated ones hold (6 and 7 ulps reproduced over 4e6 draws). Counts 518 and 114.
- Recomputed by hand or Python (over 25): shift_due's cases, held's edges, flat/shift/restart at 2^-7, the exact-rounding and
  exact-level departures, the three exact guard identities, the determinant bounds, scaled powers 0.2 / 2e100 / 5e99, DFT reads
  80e218, 20e298, 1e-16, 100e-200, 6.25, linear bound 2^-25, block mean (5, 23), several_apart 2^-27, turned and rebuilt sums,
  loaded_count, origin spreads 26/17/5/10, state bytes, Nyquist, thinning merges; the restart test's path (Restart at row 41).
