# B4 (fix-584-B4) CHANGELOG material for X4

The CHANGELOG is at its 920 KB cap, so B4 wrote one compact entry at the top of
[Unreleased] ("PLAN 584 B4") and corrected two existing entries (the PLAN 567
settle entry's refusal claim, P2-14; the rename list's `ewm_profile(offset ->
origin)`, P1b-10). The fuller entries below are for the CHANGELOG fixer.

## Windows, formulas, profiles (parent)
- ewm_profile harmonic variance: v_B = z^T G^-1 sum w d z (x - z^T beta)^2, over c_B
  (bias=False, default), c_B = sum a_i (1 - 2 h_ii + sum_j H_ij^2); bias=True reads v_B
  (no longer refused). One pass from Fourier sums S, S2 (3K), T (2K), U (K): 18K+7 numbers
  a variance Gram, 10K+6 a mean (K=2: 344 / 208 bytes). Moves: every harmonic variance.
- ewm_profile harmonic mean and variance withheld where c(phi) = 1 - sum a_i^2 < -1e-12.
- ewm_profile: a gap past gap_cap or a session change keeps the profile; a reset empties
  it. Moves: profile reads after every cut.
- ewm_profile windowed bins and quantiles read where their sums are anchored (no 0/0 past
  1,074 half-lives). Moves: windowed bin var/std last bits.
- ewm_profile cap: a group's first row counted with its state; a resetting row checked
  against the fresh state.
- ewm_profile origin -> offset (Polars' name); any finite duration, 0 and negative too.
- cross_std: null where V1^2 - V2 <= 0 (was 0.0). Moves: those rows.
- Formulas: integer literal past i64 is UInt64 (exact); a typed literal of an uncastable
  dtype and an integer past u64 refused; datetime literals refused by name; `not`,
  `is_nan` nodes; refusal reasons split (reads other rows / not a read node); the unknown
  operator refusal lists every operator (OpKind::ALL).
- A row operator (run_length, clock_lag, clock_drift, clock_step) may be a window
  operator's input; a non-step row operator inside a step is refused.
- since checked as boolean whichever formula reads the node first.
- A state holding a row operator's column resumes under another spelling of a duration.
- settle: a later row of a settled group at the settled stamp in the same session is
  refused by row (windows state: Group.settled, unreleased layout).
- rp.ops.norm_cdf: invert's normal CDF node (Black-76 implied vol, held to brentq over
  scipy.stats.norm.cdf); inverts may run alone in with_windows.
- rolling_max/min/quantile/rank: warn once at half of max_state_bytes.
- Docs: ewm_rate's bias by arrivals and closed, with the interval form
  ewm_mean(x / increment(t)); rolling_quantile/rank Notes and Raises.
- Windows fixtures regenerated (unreleased layouts): with_windows_cross added.

## Bars and the Python package (fork)
See B4-fork-notes.md in this folder (written by the fork), all of it.
