# Batch DV's corrections (tests and lists only, as before)

The batch is read and merged, thank you. The reading below asks for each item under Must; the optional ones are yours to choose. Prove each new test by its mutant. Text or code offered here was not compiled: check it, and say so if a finding is wrong. Counts in docs/TESTING.md follow from the merged lists on this branch. Leave any question about the crate itself alone; it is filed. The touched modules' tests, tests/test_mutants_report.py, fmt and Clippy are enough. Delete this file; push "Done: DV corrections".

# Review of batch DV (5c5a31986..3bb762622): robust/quantile_level.rs, lines 432 to 788

Read by git only; no Rust built or run, no mutant run. Read whole: the diff, quantile_level.rs from `held_level_in` on, stats/signed/level.rs. Script: scratch port of `radius`, `apart`, `either_side_of_0` to Python doubles.
Production: one `#[cfg(test)]` counter (`RADIUS_KEPT`) and one test mod. Behaviour cannot move. The test code below is not compiled.

## Must
1. scripts/mutants_tolerated/rheon-core-robust.toml, `apart`, `(seen > 0.0).then(|| sum / seen)`, `>` to `>=` | the reason ends "The original's choice there is the rounding's, not the definition's". False where the
   light value is less than twice as far out: residuals 1.875 (weight 1) and 2.5 (weight 2^-53). By the definition g = 0.625, so 1.875 is whole on its side: 0 under, 1 over. The original gives that; the mutant
   gives 0.5 and 0.5. A test catches it. Delete the entry and add to quantile_level_store_tests.rs:

   ```rust
   /// A value whose only neighbour weighs less than its own rounding is whole on
   /// its side: the neighbour is 0.625 off, so it reaches half of that, and 0 is
   /// 1.875 off.
   #[test]
   fn a_neighbour_lost_to_rounding_moves_nothing_across_0() {
       let v = [1.0, 0.5 * f64::EPSILON];
       assert_eq!(either_side_of_0(&[1.875, 2.5], &v, 1.0, 1.0), (0.0, 1.0));
       assert_eq!(either_side_of_0(&[-1.875, -2.5], &v, 1.0, 1.0), (1.0, 0.0));
   }
   ```
2. same file, `LevelStore::level`, `if read < 1.0 {`, `<` to `<=` | "adds a zero" is false where `stood - moved` leaves the doubles: 0 times infinity is NaN. Out of a stream's reach (targets stop at 1e100), but
   `has_shape` accepts such a loaded state (each is finite). A test catches it. Delete the entry and add:

   ```rust
   /// A store that lacks no row does not look at where the fit of the rows it
   /// lacked stood, however far off that is.
   #[test]
   fn a_store_that_lacks_no_row_reads_only_its_own() {
       let mut s = LevelStore::new(0);
       (s.stood, s.moved) = (f64::MAX, -f64::MAX);
       assert!(s.has_shape(0));
       assert_eq!(s.level(0.5), 0.0);
   }
   ```
3. scripts/mutants_equivalent/rheon-core-robust.toml, `apart`, columns 36, `-` to `+` | the value claim is true, but `e.0 - x > x` is there to save the search `reaches` makes, and the rule used for batches EE and EI is that
   a broken fast path is not equivalent and is held by a cfg(test) count. Delete the entry; count the calls of `reaches`:

   ```rust
   // beside the other counters
   #[cfg(test)]
   thread_local! {
       /// The distances [`apart`] has asked the weight within, on this thread.
       static REACHES_ASKED: Cell<usize> = const { Cell::new(0) };
   }
   // the first lines of the closure `reaches`
   #[cfg(test)]
   REACHES_ASKED.with(|n| n.set(n.get() + 1));
   // the test
   /// A value no farther off than 0 is cannot be the first to bring a row's
   /// weight, which 0's distance has not: its distance is not asked about.
   #[test]
   fn a_neighbour_nearer_than_0_is_not_asked_about() {
       let mut own = Side {
           rows: vec![(1.0, 1.0), (1.25, 1.0), (1.5, 1.0), (1.75, 1.0)],
           ..Side::default()
       };
       own.sum();
       let mut other = Side::default();
       other.sum();
       let before = REACHES_ASKED.with(Cell::get);
       assert_eq!(apart(&own, &other, 0.0, 0, 10.0), Some(0.5));
       assert_eq!(REACHES_ASKED.with(Cell::get) - before, 1);
   }
   ```
   If the entry is kept as one that only saves work, its reason needs no change.

With all three, the batch adds 2 equivalents and 1 tolerated: 2536, and 931 in 894 on its own base.

## Optional
None.

## For the coordinator: a question on the crate, no test pins it
The batch's own note, confirmed: ten rows at a residual of 0.1 (weight 1 each) and one at 1e20. At weight 1e-3 that row moves half of the ten rows' weight across 0 (5 and 5.001); at 1e-30 it moves none (0 and 10).
The first is the definition's ("or of all there is"), so at a tau of 0.5 a row of 1e-4 of the weight turns the level off. The docs of `either_side_of_0` say a row long forgotten "does not set how far that one is spread". The two
sentences disagree where the other values hold less than a row's weight. The 1e-30 case departs from the definition by rounding: `seen` is a difference of running sums.

## Checked and fine
- Equivalent `apart` `>=`: at `e.0 - x == x`, `reaches(x)` has just been false. True.
- Equivalent `score` `<=`: at equal weights `to` is exactly 1. The sketch's decay is folded at every `age`, so ageing by 1 folds nothing, and a weight held is finite in any stream.
- Tolerated `radius` `+`: the kept set is the original's less the row at the reach, so the reach is the same in exact arithmetic. Of 200,000 random inputs of mine, a different one of theirs, 10,875 differ, none at whole weights; `either_side_of_0` moved on none of 20,000.
- No equality passes through a platform function; `powi` is used only under a tolerance of 1e-12.
- No entry or test contradicts DU's. Merging conflicts in quantile_level.rs (test mods at the end), TESTING.md's counts and both lists: keep both sides, and take the counts from the files.

Recomputed, all agree: all 21,000 radii and the test's own counts (4,973 exact, 4,392 short); 3 and 4 kept; both residual pairs; the bet 1, 1.5, 2.5, 4.375, 7.875, 14.4375 (exact in doubles, C(2k,k)/2^k); 100 let go to 5; the tail's 0.15 and its
level 2.0375; one row's six levels (3.056 at 0.9); the 22 damaged and 9 allowed stores.
Not recomputed: the 400-row store's levels, the 3,000 random reads in four units.
Names and comments that do not state the behaviour: 0.
