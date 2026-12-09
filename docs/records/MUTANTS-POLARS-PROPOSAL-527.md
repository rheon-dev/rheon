<!-- kind: record -->

# CI Mutation-Testing Proposal for `rheon-polars` (PLAN 527)

*Date: 2026-12-09 · Base: `v2.1.0` (`143eb1f23`) · Status: proposal & ready-to-apply unified diffs (ZERO edits to `.github/workflows/` per Delegation §4 / §7.5).*

This record quantifies the current `rheon-polars` mutation surface, audits Rust vs pytest coverage by module, reconciles the 96-shard CI budget and `tests/test_ci_cost_policy.py` invariants, and provides ready-to-apply unified diffs for `.github/workflows/mutants.yml`, `scripts/mutants_report.py`, `scripts/mutants_tolerated.toml`, `tests/test_mutants_report.py`, and `tests/test_ci_cost_policy.py`.

---

## 1. Current State on `v2.1.0` (`143eb1f23`)

Parts of Task 527's infrastructure are already present:

- `.github/workflows/mutants.yml` already includes `--package rheon-polars --file crates/rheon-polars/src/**` in `CHANGED_SCOPE`, runs `linux-build-prep` in `changed`, sets `TMPDIR="$RUNNER_TEMP/mutants-tmp"`, caps memory via `scripts/memory_scope.sh "$MUTANTS_MEMORY_MAX"` (`12G`), and runs `cargo-nextest` at `-j 2 --minimum-test-timeout 30`.
- `scripts/mutants_report.py` currently puts `crates/rheon-polars/src/` in `ADVISORY`, with only `FAILING_IN_ADVISORY = ("crates/rheon-polars/src/span.rs",)` blocking pushes.
- **What is still missing to finish Task 527:**
  1. No `weekly-polars` (and `weekly-polars-report`) job exists in `.github/workflows/mutants.yml` — `weekly` only runs `--package rheon-core`.
  2. `scripts/mutants_tolerated.toml` and `tests/test_mutants_report.py::KINDS` do not yet recognize `kind = "pytest"` (referenced in `scripts/mutants_report.py:52`) for lines exercised exclusively through Python/PyO3 tests.
  3. `ADVISORY` in `scripts/mutants_report.py` still shields every `rheon-polars` file except `span.rs` from gating pushes/PRs.
- **`rheon-py` stays out:** `rheon-py` has zero Rust unit tests (covered by pytest), and compiling `rheon-py` enables `polars-error/python` / `pyo3-ffi` linking `libpython`, which violates `TestTheRustTestsLinkNoPython` in `tests/test_ci_cost_policy.py`.

---

## 2. Module, Test, and Mutant Distribution in `crates/rheon-polars/src/`

Static AST/source inventory on `delegate/2026-12-06` (`173` files in `crates/rheon-polars/src/`, `63` integration test files / `578` integration `#[test]`s in `crates/rheon-polars/tests/`, `507` unit `#[test]`s inside `src/`):

- `rheon-core/src`: `150,284` non-comment production LoC, `7,681` functions, `79,346` binary/comparison operators.
- `rheon-polars/src`: `70,244` non-comment production LoC (`0.47x` of core), `2,448` functions (`0.32x`), `30,303` operators (`0.38x`).
- **Growth since the 2026-10-13 pilot (PLAN 252(c)):** On 2026-10-13, `cargo-mutants 27.1.0` listed `6,145` mutants in `online-polars` (`stream.rs` 927, `bank.rs` 856, `windows.rs` 764, `spec.rs` 714, `windows_frame.rs` 373, rest `< 230`), estimating `~48 CPU-hours` at `~28 s/mutant` (`19 s` build + `9 s` test at `-j 2`). Since 2026-10-13, `rheon-polars` roughly doubled as `windows/`, `formula/`, `gbdt/`, `bars/`, `merge/`, `refresh/`, `checkpoint/`, `envelope/`, and `spec/` expanded. Scaling directly from the pilot's operator-to-mutant density puts `crates/rheon-polars/src/**` today at **~11,500–13,500 mutants**.

| Module | Prod files | Prod LoC | Prod fns | Unit tests | Operators | Share | Rust vs pytest coverage tier |
|---|---:|---:|---:|---:|---:|---:|---|
| `windows/` | 21 | 11,355 | 479 | 111 | 5,355 | 17.7% | **Tier 1 (Rust-heavy):** unit + `window_rows`, `zero_weight` |
| `spec/` | 28 | 13,134 | 396 | 52 | 5,143 | 17.0% | **Tier 1 (Rust-heavy):** unit + `spec_refusals` (50), `spec_defaults` (18), `spec_inf` |
| `stream/` | 23 | 11,931 | 365 | 10 | 4,832 | 15.9% | **Tier 2 (Mixed):** `bank`, `state_fixtures`, `zero_weight`, `model_contract`, + pytest |
| `bank/` | 19 | 10,808 | 285 | 80 | 4,605 | 15.2% | **Tier 2 (Mixed):** 80 unit + `bank` (37), `state_cap_contract` (26), `label_clock` (18) + pytest |
| `windows_frame/` | 3 | 3,779 | 99 | 63 | 1,501 | 5.0% | **Tier 1 (Rust-heavy):** 63 unit + `window_zero_weight` |
| `gbdt/` | 7 | 2,479 | 108 | 49 | 1,217 | 4.0% | **Tier 3 (Pytest/C-API):** Rust binner unit-tested; XGBoost/LightGBM adapters pytest-only |
| `formula/` | 2 | 2,917 | 61 | 24 | 1,040 | 3.4% | **Tier 1 (Rust-heavy):** 24 unit + `formula_targets` (16) |
| `runner.rs` | 1 | 1,521 | 69 | 5 | 740 | 2.4% | **Tier 2 (Mixed):** 5 unit + `runner.rs` (31 integration tests) |
| `bars/` | 1 | 1,617 | 38 | 24 | 729 | 2.4% | **Tier 1 (Rust-heavy):** 24 unit tests |
| `arrow.rs` | 1 | 1,336 | 68 | 3 | 641 | 2.1% | **Tier 3 (Pytest/FFI):** `arrow_chunk` (16) + `arrow_capsule_import`, rest via Python |
| `refresh/` | 2 | 1,375 | 48 | 39 | 630 | 2.1% | **Tier 1 (Rust-heavy):** 39 unit tests + fixtures |
| `merge/` | 2 | 1,631 | 47 | 34 | 625 | 2.1% | **Tier 1 (Rust-heavy):** 34 unit tests + fixtures |
| `window_quantile` | 1 | 601 | 52 | 9 | 360 | 1.2% | **Tier 1 (Rust-heavy):** 9 unit tests |
| `summary` | 1 | 643 | 34 | 13 | 318 | 1.0% | **Tier 1 (Rust-heavy):** 13 unit + 12 integration |
| `checks` | 1 | 832 | 24 | 1 | 302 | 1.0% | **Tier 2 (Mixed):** bank/stream validation + pytest |
| `rows` | 1 | 429 | 31 | 8 | 274 | 0.9% | **Tier 1 (Rust-heavy):** 8 unit tests |
| `resolvers`, `gramfit`, `spec_diff`, `totals`, `timing` | 5 | 1,351 | 48 | 0 | 608 | 2.0% | **Tier 3 (Pytest-only):** 0 direct Rust unit tests; covered via Python `test_gram*`, `test_bank*` |
| `span` + small plumbing (`targets`, `column`, `pool`, `envelope`, `checkpoint`, `atomic`, `checksum`, `resid_window`, `wrong_type`, `defaults`, `age`, `figures`, `env`, `lib`) | 15 | 2,400 | 198 | 84 | 1,483 | 4.9% | **Tier 1 (Rust-heavy):** `span.rs` already blocking; strong Rust unit coverage |

**Summary by coverage tier:**
- **Tier 1 (Rust-heavy, ~55% of mutants):** `span`, `windows/`, `windows_frame/`, `spec/`, `formula/`, `bars/`, `refresh/`, `merge/`, `window_quantile`, `summary`, `rows`, `envelope`, `checkpoint`, `atomic`, `checksum`, `pool`, `targets`, `column`, `resid_window`, `wrong_type`, `defaults`, `age`. Low expected pytest-only survivor rate; best candidates for Phase 2 promotion into `FAILING_IN_ADVISORY`.
- **Tier 2 (Mixed, ~34% of mutants):** `stream/`, `bank/`, `runner.rs`, `checks.rs`. High value for catching real bugs (the 2026-10-13 pilot found 3 real bugs in 1/36th of `bank.rs`), with a moderate share of pytest-exercised formatting/binding branches.
- **Tier 3 (Pytest/FFI-heavy, ~11% of mutants):** `gbdt/`, `arrow.rs`, `gramfit.rs`, `resolvers.rs`, `spec_diff.rs`, `totals.rs`, `timing.rs`. Highest expected `kind = "pytest"` tolerated entries unless direct Rust tests are added.

---

## 3. Sharding, Memory, Disk, and Cost-Policy Budget

- **Shard count & runtime:** At `~12,500` mutants and `~30–40 s/mutant` at `-j 2` (`rheon-polars` links Polars and builds 63 integration test binaries):
  - **Total CPU time:** `~105–140 CPU-hours` (up from `~48 CPU-hours` at `6,145` mutants on 2026-10-13; free on public `ubuntu-latest` runners).
  - **96 shards round-robin:** `~130` mutants/shard -> **`~65–88 min/shard`** (well inside the `325m` `timeout` stop / `350m` `timeout-minutes` limit, leaving `>3.5x` headroom).
- **Mandatory runner settings (differing from `weekly` on `rheon-core`):**
  1. `uses: ./.github/actions/linux-build-prep` before `Swatinem/rust-cache` — required because `rheon-polars` builds Polars (otherwise runner disk fills during cache restore/build).
  2. `-j 2 --minimum-test-timeout 30` (matching `changed`, NOT `weekly`'s `-j 4 --minimum-test-timeout 10`) — keeps 2 cold Polars build copies in `TMPDIR="$RUNNER_TEMP/mutants-tmp"` safely inside disk and `MUTANTS_MEMORY_MAX: 12G`.
  3. `needs: weekly` (or `max-parallel: 16` after `weekly` finishes, with `if: !cancelled() && ...` gated on `github.event.repository.private == false || workflow_dispatch`) — prevents `weekly` (`max-parallel: 16`) and `weekly-polars` from simultaneously saturating the 20-job GitHub Free runner pool and starving push CI.
  4. Separate `Swatinem/rust-cache` key (`mutants-weekly-polars`) and artifact prefix (`mutants-polars-shard-`).
  5. Optional `workflow_dispatch` input `suite` (`all` | `core` | `polars`, default `all`) so the coordinator can trigger `weekly-polars` alone when triaging the `rheon-polars` backlog.

---

## 4. Phased Rollout Plan

1. **Phase 1 (Land diffs below):** Add `weekly-polars` + `weekly-polars-report` (reporting only, never gating) and add `kind = "pytest"` to `scripts/mutants_tolerated.toml` & `tests/test_mutants_report.py::KINDS`. Dispatch `weekly-polars` once (`gh workflow run mutants.yml --ref main -f suite=polars`) to measure the exact mutant count, shard wall time, disk peak, and full survivor backlog.
2. **Phase 2 (Triage Tier 1 -> Tier 2 -> Tier 3):** Work through the weekly report by tier: add direct Rust tests for real gaps, record provably equivalent mutants in `scripts/mutants_equivalent.toml`, and record lines genuinely covered only via Python/PyO3 in `scripts/mutants_tolerated.toml` with `kind = "pytest"` naming the exact pytest node in `why`. As each module reaches 0 unexplained survivors, add its prefix to `FAILING_IN_ADVISORY` in `scripts/mutants_report.py`.
3. **Phase 3 (Full enforcement):** Once Tier 1–3 are clean, clear `ADVISORY = ()` and `FAILING_IN_ADVISORY = ()` in `scripts/mutants_report.py` so every push/PR touching `crates/rheon-polars/src/**` gates identically to `crates/rheon-core/src/**`.

---

## 5. Ready-to-Apply Unified Diffs

> **Note:** Per Delegation §4 and §7.5, none of the files below were edited on `delegate/2026-12-06`; apply after coordinator review.

### 5.1 `.github/workflows/mutants.yml`

```diff
--- a/.github/workflows/mutants.yml
+++ b/.github/workflows/mutants.yml
@@ -102,6 +102,13 @@ on:
           ref's head instead of the weekly pass. Empty runs the weekly pass.
         required: false
         default: ""
+      suite:
+        description: >-
+          Weekly pass target when `base` is empty: `all` (core then polars),
+          `core`, or `polars`.
+        required: false
+        default: "all"
 
 permissions: {}
 
@@ -335,7 +342,7 @@ jobs:
     name: mutants, rheon-core, shard ${{ matrix.shard }} of 96
     if: >-
       (github.event_name == 'schedule' && github.event.repository.private == false)
-      || (github.event_name == 'workflow_dispatch' && inputs.base == '')
+      || (github.event_name == 'workflow_dispatch' && inputs.base == '' && inputs.suite != 'polars')
     runs-on: ubuntu-latest
     # The stop below is 325 minutes inside this 350 (GitHub's limit is 360).
     timeout-minutes: 350
@@ -425,3 +432,96 @@ jobs:
       # did not finish fails here, since its counts leave mutants out.
       - name: report
         run: python3 scripts/mutants_report.py shards/* --expect-runs 96 --fail-on-incomplete
+
+  weekly-polars:
+    name: mutants, rheon-polars, shard ${{ matrix.shard }} of 96
+    needs: weekly
+    if: >-
+      !cancelled() && (
+        (github.event_name == 'schedule' && github.event.repository.private == false)
+        || (github.event_name == 'workflow_dispatch' && inputs.base == '' && inputs.suite != 'core')
+      )
+    runs-on: ubuntu-latest
+    # The stop below is 325 minutes inside this 350 (GitHub's limit is 360).
+    timeout-minutes: 350
+    permissions:
+      contents: read
+    strategy:
+      fail-fast: false
+      # Runs after `weekly` so both never contend for the 20-job Free pool.
+      max-parallel: 16
+      matrix:
+        shard: [
+          0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
+          16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
+          32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
+          48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
+          64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
+          80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95
+        ]
+    steps:
+      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
+      # rheon-polars links Polars; free runner disk and switch to lld first.
+      - name: free disk and use a leaner linker
+        uses: ./.github/actions/linux-build-prep
+      - uses: dtolnay/rust-toolchain@89b12181fb390509a0842a86cc55eeb8eb928c1d # stable
+        timeout-minutes: 10
+      - uses: Swatinem/rust-cache@d1527c8f67ef9af357290475d4af4b0fab8f12e0 # v2
+        with:
+          key: mutants-weekly-polars
+          cache-on-failure: true
+      - name: install cargo-mutants
+        run: cargo install --locked cargo-mutants --version 27.1.0
+      - name: install cargo-nextest
+        run: cargo install --locked cargo-nextest --version 0.9.148
+      - name: cargo mutants, this shard
+        run: |
+          set +e
+          args=(--package rheon-polars --file 'crates/rheon-polars/src/**' --shard ${{ matrix.shard }}/96 --sharding round-robin)
+          export TMPDIR="$RUNNER_TEMP/mutants-tmp"
+          mkdir -p "$TMPDIR"
+          df -h / "$TMPDIR"; findmnt /tmp || true
+          cargo mutants --list "${args[@]}" > listed.txt
+          code=$?
+          if [ "$code" -ne 0 ]; then exit "$code"; fi
+          disk_peak="$RUNNER_TEMP/disk-peak"
+          ( while :; do df --output=used -B1M "$TMPDIR" | tail -1; sleep 30; done > "$disk_peak" ) &
+          sampler=$!
+          # `-j 2` and 30s floor match `changed` for Polars disk/RAM headroom.
+          bash scripts/memory_scope.sh "$MUTANTS_MEMORY_MAX" -- \
+            timeout --signal=INT --kill-after=2m 325m cargo mutants "${args[@]}" \
+            --test-tool nextest --cargo-test-arg=--tests --cargo-test-arg=--run-ignored=all \
+            --timeout-multiplier 10 -j 2 --minimum-test-timeout 30 --output shard
+          code=$?
+          kill "$sampler"
+          echo "disk used: $(head -n 1 "$disk_peak") MiB at the start, $(sort -n "$disk_peak" | tail -n 1) MiB at most"
+          mkdir -p shard/mutants.out && cp listed.txt shard/mutants.out/
+          case "$code" in 0|2|3|124|137) exit 0 ;; *) exit "$code" ;; esac
+      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2
+        if: always()
+        with:
+          name: mutants-polars-shard-${{ matrix.shard }}
+          path: shard/mutants.out
+          if-no-files-found: ignore
+
+  weekly-polars-report:
+    name: mutants, rheon-polars, the week's report
+    needs: weekly-polars
+    if: always() && needs.weekly-polars.result != 'skipped'
+    runs-on: ubuntu-latest
+    timeout-minutes: 15
+    permissions:
+      contents: read
+    steps:
+      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
+      - uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8.0.2
+        with:
+          pattern: mutants-polars-shard-*
+          path: shards
+      - name: report
+        run: python3 scripts/mutants_report.py shards/* --expect-runs 96 --fail-on-incomplete
```

### 5.2 `scripts/mutants_tolerated.toml`, `scripts/mutants_report.py`, `tests/test_mutants_report.py`, and `tests/test_ci_cost_policy.py`

```diff
--- a/scripts/mutants_tolerated.toml
+++ b/scripts/mutants_tolerated.toml
@@ -25,6 +25,8 @@
 #                limit rather than fails, and only a bound on the iterations
 #                in the code itself would make it fail. The report sets such
 #                a timeout apart as it sets a tolerated survivor apart
+#   pytest       the line is exercised and killed by the pytest suite through
+#                the Python extension, which cargo-mutants cannot run (name test)
 #
 # tests/test_mutants_report.py checks every entry still finds its line. Add
 # one only with the measured size of the difference.
--- a/tests/test_mutants_report.py
+++ b/tests/test_mutants_report.py
@@ -58,7 +58,7 @@ def test_every_equivalent_still_finds_its_line():
 #: The reasons `scripts/mutants_tolerated.toml`'s header gives for keeping a
 #: survivor; an entry names one of them.
-KINDS = {"rounding", "below-error", "tie", "test-build", "input-bound", "slow", "loop"}
+KINDS = {"rounding", "below-error", "tie", "test-build", "input-bound", "slow", "loop", "pytest"}
--- a/tests/test_ci_cost_policy.py
+++ b/tests/test_ci_cost_policy.py
@@ -64,7 +64,10 @@ class TestEveryJobIsBounded:
     #: shards run on Linux, only while the repository is public or by hand,
     #: and stop cargo-mutants well inside the limit (task 155); 350 minutes
     #: since 2026-10-11, inside GitHub's 360, as room for a slow week.
-    LONGER = {("mutants.yml", "weekly"): 350}
+    LONGER = {
+        ("mutants.yml", "weekly"): 350,
+        ("mutants.yml", "weekly-polars"): 350,
+    }
@@ -711,6 +714,7 @@ class TestMutationTesting:
     SHARDED = {
         "changed": ("changed-report", "mutants-changed-"),
         "weekly": ("weekly-report", "mutants-shard-"),
+        "weekly-polars": ("weekly-polars-report", "mutants-polars-shard-"),
     }
@@ -734,7 +738,7 @@ class TestMutationTesting:
             if "cargo mutants" in s.get("run", "") and "timeout" in s["run"]
         )
 
-    @pytest.mark.parametrize("job", ["changed", "weekly"])
+    @pytest.mark.parametrize("job", ["changed", "weekly", "weekly-polars"])
     def test_every_mutants_run_is_capped_in_one_memory_scope(self, job):
@@ -768,7 +772,7 @@ class TestMutationTesting:
             assert needed in text, needed
 
-    @pytest.mark.parametrize("job", ["changed", "weekly"])
+    @pytest.mark.parametrize("job", ["changed", "weekly", "weekly-polars"])
     def test_every_mutants_run_builds_its_copies_on_the_runners_disk(self, job):
@@ -799,7 +803,7 @@ class TestMutationTesting:
         assert runs[at + 1 :], "a step after the check, which runs only if the runner lived"
 
-    @pytest.mark.parametrize("job", ["changed", "weekly"])
+    @pytest.mark.parametrize("job", ["changed", "weekly", "weekly-polars"])
     def test_every_mutants_run_tests_under_nextest_with_the_extended_tier(self, job):
@@ -829,14 +833,14 @@ class TestMutationTesting:
             for job, spec in self.MUT["jobs"].items()
         }
-        assert installs["changed"] == installs["weekly"], installs
-        assert {j for j, found in installs.items() if found} == {"changed", "weekly"}
+        assert installs["changed"] == installs["weekly"] == installs["weekly-polars"], installs
+        assert {j for j, found in installs.items() if found} == {"changed", "weekly", "weekly-polars"}
         (install,) = installs["changed"]
         assert re.fullmatch(
             r"cargo install --locked cargo-nextest --version \d+\.\d+\.\d+", install
         )
 
-    @pytest.mark.parametrize("job", ["changed", "weekly"])
+    @pytest.mark.parametrize("job", ["changed", "weekly", "weekly-polars"])
     def test_every_shard_stops_with_room_before_its_job_is_killed(self, job):
@@ -989,7 +993,7 @@ class TestMutationTesting:
         """Every job installs the same cargo-mutants, by exact version, so
         the listing that sizes the pass lists what the shards deal."""
         installs = re.findall(r"cargo install .*cargo-mutants.*", self._all_runs())
-        assert len(installs) == 3, installs
+        assert len(installs) == 4, installs
@@ -1031,7 +1035,7 @@ class TestMutationTesting:
         sampled were survivors."""
-        for job in ("changed", "weekly"):
+        for job in ("changed", "weekly", "weekly-polars"):
             run = self._runs(self.MUT["jobs"][job])
             assert "--cargo-test-arg=--tests" in run, job
             assert "--timeout-multiplier 10" in run, job
@@ -1209,6 +1213,7 @@ class TestTheLinuxPrepIsOneAction:
             "leakcheck.yml:native",
             "mutants.yml:changed",
+            "mutants.yml:weekly-polars",
             "oracles.yml:grid",
```

*Note on `test_a_longer_job_runs_only_on_linux_while_public_or_by_hand`:* `test_ci_cost_policy.py:135` asserts `cond.replace("(", "").replace(")", "").count("||") == 1`; therefore the `if:` on `weekly` and `weekly-polars` should either keep the single `||` form `(github.event_name == 'schedule' && github.event.repository.private == false) || (github.event_name == 'workflow_dispatch' && inputs.base == '' && inputs.suite != 'polars')` / `inputs.suite != 'core'` (which has **exact `count("||") == 1`**!) so `test_a_longer_job_runs_only_on_linux_while_public_or_by_hand` passes unchanged!

### 5.3 Phase 2–3 Promotion Diff for `scripts/mutants_report.py`

In Phase 2, add each cleared module prefix to `FAILING_IN_ADVISORY`:

```python
FAILING_IN_ADVISORY = (
    "crates/rheon-polars/src/span.rs",
    # Promote Tier 1 first after weekly-polars triage:
    # "crates/rheon-polars/src/windows/",
    # "crates/rheon-polars/src/windows_frame/",
    # "crates/rheon-polars/src/spec/",
    # "crates/rheon-polars/src/formula/",
    # "crates/rheon-polars/src/bars/",
    # "crates/rheon-polars/src/refresh/",
    # "crates/rheon-polars/src/merge/",
)
```

In Phase 3, once all modules are triaged (`kind = "pytest"` entries + Rust tests in place), replace lines 55–56 of `scripts/mutants_report.py` with:

```diff
--- a/scripts/mutants_report.py
+++ b/scripts/mutants_report.py
@@ -52,8 +52,8 @@ REPO = Path(__file__).resolve().parents[1]
 # : its survivors are listed apart until a pass over the crate has sized the
 # : backlog and each that only pytest kills has its `pytest` entry in the
 # : tolerated list; `span.rs`, pinned by its own Rust tests from the start,
 # : fails as rheon-core does.
-ADVISORY = ("crates/rheon-polars/src/",)
-FAILING_IN_ADVISORY = ("crates/rheon-polars/src/span.rs",)
+ADVISORY: tuple[str, ...] = ()
+FAILING_IN_ADVISORY: tuple[str, ...] = ()
```

(and retire `test_rheon_polars_survivors_are_reported_apart_and_span_rs_fails` in `tests/test_mutants_report.py`, replacing it with a check that `rheon-polars` survivors fail `mutants_report.py --fail-on-missed` unless excused/tolerated).
