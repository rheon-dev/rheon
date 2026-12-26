#!/usr/bin/env bash
# The check gate, in two tiers (docs/TESTING.md, "Two tiers"):
#
#   ./scripts/gate.sh              the essentials: every commit while a task
#                                  is in progress. Every check, and the
#                                  tests' essentials tier.
#   ./scripts/gate.sh --extended   everything: before every push, always,
#                                  whatever the essentials said. CI and a
#                                  release run the same tier.
#   ./scripts/gate.sh --serial     either tier, every test in one process,
#                                  as the gate ran before it ran in parallel
#                                  (`--extended --serial` for both).
#
# The tests run in parallel (docs/TESTING.md, "Iterating"): cargo-nextest
# runs each Rust test as a process of its own, where it is installed, and
# pytest-xdist runs the Python tests in several processes. Both start as
# many as `scripts/workers.py` says the machine has cores free (2 to 8;
# GATE_WORKERS overrides it). The Python tests marked `serial`, which read
# their process's memory, run after the rest in one process, alone. nextest
# does not run doctests, so `cargo test --doc` runs them beside it. The same
# tests run either way, with the same results.
#
# The essentials leave out the tests marked `extended` (pytest
# `-m "not extended and not soak and not oracle_grid"`, cargo test without
# `--include-ignored`) and run the property tests at fewer examples
# (HYPOTHESIS_PROFILE=essential, PROPTEST_CASES below). The two test steps
# print their wall time, so a slow test creeping into the essentials shows.
#
# Neither tier runs the tests marked `oracle_grid`: the heavy grids against
# a third-party oracle (50 seeds, batch fits over long streams, downloads),
# which .github/workflows/oracles.yml runs on every push, sharded across
# jobs (the user, 2026-10-25: "we do not want to run more very long tests
# in the gate as it's already long"). `uv run pytest -m oracle_grid` runs
# them here.
#
# Exits non-zero on any failure and prints the actual diagnostics -- grepping
# this output for "FAILED" hides compile and lint errors, which is how two
# broken commits got through.
#
# Diagnostics are printed *after* the status table, and the last line is always
# a PASS/FAIL banner naming the tier, so `./scripts/gate.sh | tail -N` still
# shows the verdict. That matters because a pipe discards the exit status
# unless the caller sets `pipefail` -- a third broken commit got through
# exactly that way. Prefer running it unpiped, or chain with `&& git commit`.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

tier=essentials
serial=
for arg in "$@"; do
    case "$arg" in
        --extended) tier=extended ;;
        --serial) serial=1 ;;
        *) echo "usage: scripts/gate.sh [--extended] [--serial]" >&2; exit 2 ;;
    esac
done

# One machine's gates take turns: at most RHEON_GATES of them (default
# 2) run at once, across the main checkout and every worktree slot, and the
# rest wait for a token. Gates run side by side do no less work in all, but
# each one builds and links the release extension with every core, so five at
# once took 500-2,000 s each where one alone takes about 300 (2026-10-26);
# taking turns lets the first gates finish, and their branches merge, sooner.
# A token is a directory in the repository's common git directory holding its
# gate's pid; a token whose gate has died is taken back. CI runs one gate per
# job and takes no token.
if [ -z "${CI:-}" ]; then
    tokens="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gate-tokens"
    mkdir -p "$tokens"
    held=
    waited=0
    while [ -z "$held" ]; do
        for n in $(seq 1 "${RHEON_GATES:-2}"); do
            if mkdir "$tokens/$n" 2>/dev/null; then
                echo $$ > "$tokens/$n/pid"
                held="$tokens/$n"
                break
            fi
            pid="$(cat "$tokens/$n/pid" 2>/dev/null || true)"
            if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
                rm -rf "$tokens/$n"
            fi
        done
        if [ -z "$held" ]; then
            [ "$waited" -eq 0 ] && echo "gate: waiting for a gate token (scripts/gate.sh runs at most ${RHEON_GATES:-2} at once)"
            sleep 10
            waited=$((waited + 10))
        fi
    done
    trap 'rm -rf "$held"' EXIT
    [ "$waited" -gt 0 ] && echo "gate: took a token after ${waited} s"
    SECONDS=0
fi
workers=$(python3 scripts/workers.py)
if [ "$workers" -le 1 ]; then serial=1; fi
nextest=
if [ -z "$serial" ] && cargo nextest --version >/dev/null 2>&1; then nextest=1; fi

# What each tier runs. Every proptest property names its count as a multiple
# of proptest's own, 256 unless PROPTEST_CASES says otherwise, so the
# essentials' 32 runs each at an eighth: the generated contract streams at
# 16 rather than 128, the clock's at 256 rather than 2,048.
if [ "$tier" = extended ]; then
    export HYPOTHESIS_PROFILE=extended
    unset PROPTEST_CASES
    cargo_tier=(-- --include-ignored)
    nextest_tier=(--run-ignored all)
    marks="not soak and not oracle_grid"
else
    export HYPOTHESIS_PROFILE=essential
    export PROPTEST_CASES=32
    cargo_tier=()
    nextest_tier=()
    marks="not extended and not soak and not oracle_grid"
fi
if [ -n "$serial" ]; then
    echo "gate: the $tier tier, in one process"
else
    echo "gate: the $tier tier, in $workers processes${nextest:+ (cargo-nextest)}"
fi

# The cargo profile the Rust tests build with (Cargo.toml says why).
test_profile=test-opt

failed=()
diagnostics=""
step() {
    local name="$1"; shift
    printf '%-22s' "$name"
    local start=$SECONDS
    if out="$("$@" 2>&1)"; then
        echo "OK ($((SECONDS - start)) s)"
    else
        echo "FAILED ($((SECONDS - start)) s)"
        failed+=("$name")
        diagnostics+="
--- $name ---
$(echo "$out" | tail -25 | sed 's/^/    /')"
    fi
}

pytest_or_none() {
    uv run --no-sync pytest "$@"
    local rc=$?
    # Exit 5 is pytest's "no test selected". The essentials hold no `serial`
    # test today, so there that is not a failure; the extended tier holds the
    # memory tests, so there an empty selection is a mark gone wrong.
    [ "$rc" -eq 5 ] && [ "$tier" = essentials ] && return 0
    return "$rc"
}

# Before the first `uv run`, which re-locks by default and would rewrite a
# stale uv.lock before the check could see it.
step "uv lock"      uv lock --check
# Sync dev and docs dependencies without building the Rust extension (the
# static checks run before any build, and `maturin develop --release` builds
# it once, beside the Rust tests). `--inexact` keeps any installed `rheon`
# package metadata intact for static checks that read distribution metadata.
uv sync --inexact --locked --no-install-project --group docs --quiet
# The static checks first: the tests that need no build (the writing rules,
# the tiers, the repository's hygiene, the plan references;
# tests/static_checks.py), with the extension unimportable in their process
# and in every interpreter they start (tests/_site/static), so none reads a
# stale build. They take under a minute, where the Rust tests before them
# took twelve, and four of five failed gates on 2026-12-12 failed here
# only: the gate stops when they fail. The later pytest runs leave the
# `static` mark out, so between them every test runs once.
static_files=()
while IFS= read -r f; do static_files+=("$f"); done < <(python3 tests/static_checks.py)
static_procs=()
[ -z "$serial" ] && static_procs=(-n "$workers" --dist worksteal)
step "static checks" env RHEON_STATIC_CHECKS=1 PYTHONPATH="$PWD/tests/_site/static${PYTHONPATH:+:$PYTHONPATH}" \
    uv run --no-sync pytest -q \
    ${static_procs[@]+"${static_procs[@]}"} -m "$marks and static" "${static_files[@]}"
if [ ${#failed[@]} -gt 0 ]; then
    echo "$diagnostics"
    echo "gate: FAIL (${failed[*]}: stopped before the build) (the $tier tier)"
    exit 1
fi
step "cargo fmt"   cargo fmt --all -- --check
step "cargo clippy" cargo clippy --workspace --all-targets --locked -- -D warnings
step "ruff format"  uv run --no-sync ruff format --check .
step "ruff check"   uv run --no-sync ruff check .
step "mypy"         uv run --no-sync mypy
# The extension MUST be rebuilt before pytest. `uv run pytest` re-syncs the
# project but does not reliably pick up a Rust change, so without this the
# Python suite can silently test a stale binary -- which once made a working
# feature look like a no-op, because both branches of the comparison ran the
# same old code.
#
# It builds beside the Rust tests rather than after them. Its build is a
# chain of three crates each compiled whole, thin LTO and one codegen
# unit, so it keeps about one core busy for its length: 586 s of wall time
# for 1,400 s of CPU, cold, where rheon-core, rheon-polars and rheon-py
# took 55, 291 and 216 s one after another (`--timings`, macOS arm64,
# 2026-12-11, PLAN 592). Run after the Rust tests it added its whole length
# to the gate (462 s of 1,919 at 47f024631); beside them it costs a core.
# The release and test-opt builds lock separate directories of target/:
# run side by side after an edit to rheon-polars, each waited only on
# cargo's package cache, for a moment at the start, and the Rust tests'
# build took 333 s while the extension's took 592 (load 13 to 26).
# `--serial` keeps the old order.
maturin=(uv run --no-sync maturin develop --release -m crates/rheon-py/Cargo.toml)
maturin_log="target/gate-maturin.log"
if [ -z "$serial" ]; then
    mkdir -p target
    maturin_start=$SECONDS
    "${maturin[@]}" >"$maturin_log" 2>&1 &
    maturin_pid=$!
fi
# rheon-py is left out: it has no Rust tests, and with it in the build every
# test binary links libpython (.github/workflows/ci.yml says why that fails).
# `--locked` on every cargo step, as CI's: without it cargo re-resolves a
# Cargo.lock that no longer matches the manifests, silently, and the
# rewritten lock rides into the commit.
# The time printed includes the test build when Rust changed. The `+`
# expansions keep an empty tier's arguments empty under macOS's bash 3.2,
# where `set -u` calls an empty array unbound.
# The tests build with the `test-opt` profile (Cargo.toml): the dev profile
# with the workspace's own crates at opt-level 1: rheon-core's tests, summed
# over each test's own time, took 2,529 s on dev and 577 s on this profile,
# measured on the development Mac. `scripts/quick.sh`, the loop inside a task, stays on dev, whose
# rebuild after an edit is the faster. Clippy above is a check, not a build
# of the tests, so it is the dev profile's.
# With nextest, the Rust tests run in the background, and the parallel
# pytest run starts as soon as the extension is built, beside them; the
# `serial` tests, which read their own process's memory and time, wait
# for the Rust tests to finish. RHEON_GATE_OVERLAP=0 runs them one after
# another, as before.
overlap=
if [ -n "$nextest" ] && [ "${RHEON_GATE_OVERLAP:-1}" = 1 ]; then overlap=1; fi
# A step run in the background, its output and its status in files; read
# back by `background_done`.
background() {
    local name="$1"; shift
    local start=$SECONDS
    "$@" >"target/gate-$name.log" 2>&1
    echo "$? $((SECONDS - start))" >"target/gate-$name.rc"
}
background_done() {
    local name="$1" label="$2" rc secs
    read -r rc secs <"target/gate-$name.rc"
    printf '%-22s' "$label"
    if [ "$rc" -eq 0 ]; then
        echo "OK ($secs s, beside the Python tests)"
    else
        echo "FAILED ($secs s, beside the Python tests)"
        failed+=("$label")
        diagnostics+="
--- $label ---
$(tail -25 "target/gate-$name.log" | sed 's/^/    /')"
    fi
}
nextest_run=(cargo nextest run --cargo-profile "$test_profile" --workspace --exclude rheon-py --locked --no-fail-fast
    --test-threads "$workers" ${nextest_tier[@]+"${nextest_tier[@]}"})
doctests_run=(cargo test --profile "$test_profile" --workspace --exclude rheon-py --doc --locked
)
if [ -n "$overlap" ]; then
    mkdir -p target
    rm -f target/gate-nextest.rc target/gate-doctests.rc
    ( background nextest "${nextest_run[@]}"; background doctests "${doctests_run[@]}" ) &
    rust_pid=$!
elif [ -n "$nextest" ]; then
    step "cargo nextest"  "${nextest_run[@]}"
    step "cargo doctests" "${doctests_run[@]}"
else
    step "cargo test"   cargo test --profile "$test_profile" --workspace --exclude rheon-py --locked ${cargo_tier[@]+"${cargo_tier[@]}"}
fi
if [ -n "$serial" ]; then
    step "maturin develop" "${maturin[@]}"
else
    printf '%-22s' "maturin develop"
    if wait "$maturin_pid"; then
        echo "OK ($((SECONDS - maturin_start)) s, beside the Rust tests)"
    else
        echo "FAILED ($((SECONDS - maturin_start)) s, beside the Rust tests)"
        failed+=("maturin develop")
        diagnostics+="
--- maturin develop ---
$(tail -25 "$maturin_log" | sed 's/^/    /')"
    fi
fi
# The binaries the tests run, once, before pytest starts: built by the first
# test that asks for one, every other process waits for its lock, ten minutes
# after the caches were cleared. With nothing to build it takes two seconds.
step "test binaries" uv run --no-sync python tests/cargo_build.py
if [ -n "$serial" ]; then
    step "pytest"       uv run --no-sync pytest -q -m "$marks and not static"
else
    step "pytest"       uv run --no-sync pytest -q -n "$workers" --dist worksteal -m "$marks and not static and not serial"
    if [ -n "$overlap" ]; then
        wait "$rust_pid"
        background_done nextest "cargo nextest"
        background_done doctests "cargo doctests"
    fi
    step "pytest serial" pytest_or_none -q -m "$marks and not static and serial"
fi
# The API reference imports the package, so it runs after the build. -W: a
# docstring that is not valid reStructuredText fails here, not on the site.
# -E: a fresh environment, since the per-entry pages are generated at build
# time and a build left from another layout describes each object twice.
step "sphinx"       uv run --no-sync --group docs sphinx-build -W -q -E docs/reference docs/_build/html

if [ "$tier" = extended ]; then
    banner="the extended tier: the full suite, the pre-push check"
else
    banner="the essentials, not the pre-push check: run scripts/gate.sh --extended before every push"
fi
echo "gate: $SECONDS s in all"
if [ ${#failed[@]} -eq 0 ]; then
    echo "gate: PASS ($banner)"
    exit 0
fi
echo "$diagnostics"
echo "gate: FAIL (${failed[*]}) ($banner)"
exit 1
