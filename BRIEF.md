# Batch DY's corrections (tests and lists only, as before)

The batch is read and merged, thank you. The reading below asks for each item under Must; the optional ones are yours to choose. Prove each new test by its mutant. Text or code offered here was not compiled: check it, and say so if a finding is wrong. Counts in docs/TESTING.md follow from the merged lists on this branch. Leave any question about the crate itself alone; it is filed. The touched modules' tests, tests/test_mutants_report.py, fmt and Clippy are enough. Delete this file; push "Done: DY corrections".

# Review of batch DY (5c5a31986..92d2dd7b3): stats/signed/level.rs

Read by git only; no Rust built or run, no mutant run. Read whole: the diff, level.rs, the `Side32` half of signed.rs.
Production: a `#[cfg(test)]` counter (`switches::SUMMED`) in `Side32::place` and one test mod. Behaviour cannot move. The test code below is not compiled.

## Must
1. scripts/mutants_equivalent/rheon-core-stats.toml, `Side32::inward`, `&&` to `||` | "every bucket between the point's own and 0 ends at or under the point" is false by a rounding. An edge is `edge(k) * anchor` rounded, and
   the point's bucket is read from `far / anchor` rounded. At an anchor of 0.1 and a point one double under the edge 0.10625, the division rounds up into the next bucket, and the bucket below then ends one double
   past the point: the mutant keeps 1 - 4.4e-15 of its weight, the original all. 11,002 of 600,000 points at or beside an edge do so. Not equivalent. Item 2's test catches it.
2. same file, `Side32::outward`, `&&` to `||` | the value claim is true (0 of the same 600,000, and by algebra), but `n == 0` also saves the two edges of every bucket walked, and the rule used for batches EE and EI is that a
   broken fast path is not equivalent and is held by a cfg(test) count. Delete both entries, count in `Side32::part`, and add the test:

   ```rust
   // in `mod switches`
   /// The buckets asked what share of them is under a point ([`super::Side32::part`]).
   pub static SHARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
   // the first lines of `Side32::part`
   #[cfg(test)]
   switches::SHARED.with(|c| c.set(c.get() + 1));
   // in walk_tests.rs
   /// Of the buckets walked only the point's own is shared by it; the others are
   /// whole, and their edges are not read. The median, at 1 + 6/32, is 3.5
   /// buckets from either point, five buckets walked.
   #[test]
   fn only_the_points_own_bucket_is_shared() {
       let mut q = LevelSketch::new(1.0, 1.0);
       q.pos = twelve();
       for (at, want) in [(2.5, 3.5 / 32.0), (9.5, -3.5 / 32.0)] {
           let before = switches::SHARED.with(std::cell::Cell::get);
           let off = q.off(1.0 + at / 32.0, 0.5, 1.0 / 12.0, |_| 1.0);
           assert!((off - want).abs() < 1e-12, "{at}: {off}");
           assert_eq!(switches::SHARED.with(std::cell::Cell::get) - before, 1);
       }
   }
   ```
   If the coordinator keeps `outward`'s as one that only saves work, `inward`'s still goes.

With both, the batch adds 4 equivalents: 2538 on its own base. With DV's changes too, the wave's 2531 becomes 2537, and its 981 in 937 tolerated becomes 982 in 938.

## Optional
1. walk_tests.rs, doc of `a_window_takes_the_part_of_each_bucket_it_covers` | "the nearer end at the rank the walk meets first" is wrong for the walk up, which meets the far end first, as the test's own comment says. Replace the doc with:
   ```rust
   /// The mean over the window of the distances spread along each bucket, the
   /// nearer end at the higher rank whichever way the walk goes.
   ```
2. equivalent `Side32::spans`, `>` to `>=` | true, but it too only saves work, the two edges of each empty bucket at a move. A count of the spans yielded would catch it; the entry may stay.
3. `room_is_made_for_half_as_many_buckets_again` and `a_spread_up_to_the_least_normal_magnitude_is_held` overlap DZ's `a_half_is_given_room_only_past_its_room` and `an_interval_too_near_0_to_bucket_adds_to_0`, already merged. They agree; keep or drop.

## Checked and fine
- The other four entries (`take` `>=`, `spans` `>=`, `outward` and `inward` `>=`) are true: a weight of 0 gives a top not above its bottom, and `spread` returns on it. A loaded weight cannot be negative.
- No entry or test contradicts DZ's: no entry is on the same line, and the capacities (385 the most) agree.
- Merging conflicts in level.rs (`TAKEN` beside `switches`, the test mods), TESTING.md's count and the list: keep both sides.
- No platform function is called. Exact capacities rest on `reserve_exact` giving what is asked, as in DZ.

Recomputed by hand, all agree: both walks' ends (8th and 6th bucket); the four untouched buckets; 5.5, 22.5 and 6.5; the twelve places and the buckets summed; 0.25, 0, 0 at the least normal; 385 buckets from -384, the first
2^-12 (1 + 1/32), the last 1/64 and 0; 3 held and 3 returned; room 100, 150, 200, 385 and under 8.
No fault in the crate found.
Names and comments that do not state the behaviour: 1 (optional 1).
