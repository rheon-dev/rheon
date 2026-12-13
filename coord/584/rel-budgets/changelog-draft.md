- **`glm` under the log and logit links factors its system twice a row**
  (review 584, B1b): before it scores a row it re-solves the fit at the
  penalty the row's features set, so a slope fitted while its feature had
  shown only small values is not carried at that size onto the feature's
  first value of its usual size (without it, a no-refit stream whose
  feature drew 0.009 and 0.04 first ended 138 standard errors from the
  batch fit at 300 rows). The penalty moves with the features' mean squares
  on every row, so the re-solve does too. At 21 coefficients (Poisson,
  adaptive refit) the instruction-count case runs 72.8 million
  instructions a 1,000-row block where it ran 38.5 million (CI's Linux
  count, +89%); on arm64 (retired instructions around the block, the
  least of five fresh setups, load 3 to 7) 37.1 to 70.9 million, of which
  the re-solve's commit 37.8 to 69.6.

- **`bocpd`'s default warm-up holds more rows, and the prior it sets keeps
  more run lengths live** (review 584, M16-6): the rows that set the
  prior's scale are held until its relative standard error is 1/2 (Kish's
  size of their weights at 9), where four features held 6. On the
  instruction-count cases' stream of blobs the wider prior finds fewer
  breaks, so each row carries about twice the live runs: 23.9
  million instructions a 1,000-row block where 10.2 million ran (CI's
  Linux count, +135%), 27.2 where 16.6 million with the full covariance
  (+64%); on arm64 9.0 to 20.4 and 15.3 to 24.8 million, the whole of it
  that one change.

- **The Hoeffding tree classifier's leaves go on learning after a split
  check that finds no split** (review 584, M20): a leaf no longer drops its
  observers for good, so every leaf keeps its naive Bayes scoring and its
  observers' updates. On arm64 the classifier's case went from 7.98 to
  12.63 million instructions a 1,000-row block (+58%) at that change; CI's
  Linux count, 9.8 to 16.6 million (+69%). The next entry takes it back
  below where it was.

- **The Hoeffding tree classifier scores naive Bayes once a row, where it
  scored the leaf twice, and asks once a row which features it scores.**
  The read before the row and the step that learns from it scored the same
  leaf for the same row, the second only for the class it picks; and each
  class's score asked every class whether it has a variance on each
  feature, which depends on the leaf alone (three classes asked nine times
  where three answer). The step takes the read's class, and the features
  are read once into a mask (the old way past 64 features). Outputs and
  states unchanged to the bit (a digest of every row's outputs and the
  final state, over the default, `naive_bayes`, river's rule, and 64 and 70
  features). On arm64 the case runs 6.55 million instructions a block
  where it ran 12.63 million (-48%), 7.98 million before the entry above.

- **`ddsketch` reads a sketch that never collapsed without marking its
  buckets.** The collapse at the cap (review 584, X3-7) marks the floor's
  bucket so a read from it is withheld, and every quantile's walk read each
  bucket's key to compare with the floor and carried the mark, which a
  sketch with no floor has no use for: such a sketch walks its buckets as
  it did before the collapse, every read the same. Outputs and states
  unchanged to the bit (a digest of every row's outputs and the final
  state, decayed, windowed, and collapsed with and without a window). On
  arm64 the case runs 15.6 million instructions a block where it ran 19.2
  million (-19%), 15.1 million before the collapse.

- **`holt` reads a target's weight without a power of two where the
  target was observed on the row before.** The step now reports each
  target's weight (below), the level's weight decayed over the clock since
  the target was last observed: `2^0` is 1 for every target of a stream
  with no gaps, and the trend's decay, which that weight does not read,
  was computed beside it. Outputs and states unchanged to the bit (the
  same digest, three targets with a tenth of their values missing, with
  and without decay). On arm64 the case runs 614,805 instructions a block
  where it ran 668,048 (-8%), 533,893 before the step reported weights.

- **A model's step reports why it withheld and each target's weight**
  (review 584, CC5): the weights the bank read before each row are now
  read by the step, so the model cases, which count the step alone, count
  that read too. In CI's Linux counts against 3d174eac1: `holt` +19%
  before its entry above (about +10% after it, by arm64's ratio),
  `spectral` +8% (each row's slots read for the null a reason names),
  `seqtest` +6%, `ewridge` +3% to +7%, `ew_cov`,
  `ftrl`, `marginal`, `kalman`'s linear filter, `kmeans`, `audit` and the
  Hoeffding regressor +1% to +7%; the bank's cases, whose rows read the
  weights before as well, +2% to +3% with the reason column (a
  `Categorical`, above).

- **`ar` checks its fit's Gram for definiteness after every learned row**
  (review 584, M12), not only until it is first definite: decay can take
  a definite Gram back below the check's floor where new rows are
  collinear, and the fit then withholds rather than predict from a system
  that no longer determines it. A Cholesky factorization of the lags'
  moments a row, with the noise gate's read: 12.3 million instructions a
  block where 9.9 million ran (CI's Linux count, +24%, the step's report
  above about 5 points of it).

- **`dependence` learns a held window's bin edges again where a margin
  has drifted from them** (review 584, M14-9): checked at the ranks'
  cadence against the shares the edges were learned at, which took the
  first form's 13.4 microseconds a row to 5.2. With the Miller-Madow term
  read at Kish's size (M14-7) the case runs 455 million instructions a
  block where 380 million ran (CI's Linux count, +20%).

- **`hmm`'s prior under `full` targets the pooled within-state covariance,
  and each state's scale steps on a winsorized deviation** (review 584,
  M2): 9.2 million instructions a block where 8.0 million ran (CI's Linux
  count, +15%).

- **`realized` reads Lee and Mykland's flag against Student's t of the
  products behind sigma, and a clock window at the row's own stamp**
  (review 584, M4-1 and CC1): the products' squared weights kept beside
  their sums, 3.0 million instructions a block where 2.6 million ran (CI's
  Linux count, +14%); `power_variation`, which keeps the same sums, +4%.

- **The review's other fixes cost 2% to 8% a row** (review 584, CI's Linux
  counts against 3d174eac1): `expectile` reads its penalty from the
  features' mean squares as `glm` does (M8), +7%; `lasso` its floor from
  its Gram's Kish size (M7-6), +7%; `pca` its test's critical value from
  the kurtosis (M19-6), +6%; `vector_ar` and `hawkes` their noise gates
  (M12-5, M16-8), +5%; `sgd`'s Huber refit its capped step (M6), +3%; a windowed
  `ewm_mean`, `ewm_sum` or `ewm_quantile` its anchor for each operator
  (WIN-8), so a null in one column no longer drifts another's, +2% to
  +8%; `kalman`'s filters as the entry on its EKF says; `garch` its
  start's gates (M3, M4), +4.6%, which on arm64 measured +6.5% at their
  merge and +0.2% at the head.
