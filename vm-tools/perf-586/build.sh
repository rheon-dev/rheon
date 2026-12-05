#!/usr/bin/env bash
# PLAN 586 I0: build the perf586 harness at one sha in one code layout.
#
#   build.sh <name> <src> <layout> <out>
#
#   name    v200 | pre584 | v210 (exported as PERF586_BUILD at build and run time, so the
#           harness can spell a case per sha with option_env!("PERF586_BUILD"))
#   src     a checkout of the sha (actions/checkout with `path:`), inside the workspace,
#           so cargo finds linux-build-prep's .cargo/config.toml (lld) by walking up
#   layout  default | aligned (every function on a 64-byte boundary)
#   out     where perf586.<name>.<layout> and its manifest line go
#
# The harness is this branch's crates/rheon-bench/examples/perf586.rs, copied into the
# sha's tree, as rel-budgets/bisect.sh and stage2-583/run_x86_583.sh did. The profile is
# release (thin LTO, one codegen unit) with line tables and the symbols kept, the
# perf-harness profile the Mac's binaries use, so Callgrind and nm read function names.
set -euo pipefail

name=$1 src=$2 layout=$3 out=$4
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
harness=$root/crates/rheon-bench/examples/perf586.rs
mkdir -p "$out"
out=$(cd "$out" && pwd)

[ -f "$harness" ] || { echo "::error::no harness at $harness (P0 commits it)"; exit 1; }
cp "$harness" "$src/crates/rheon-bench/examples/perf586.rs"

export PERF586_BUILD=$name
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
export CARGO_PROFILE_RELEASE_STRIP=none
export CARGO_TARGET_DIR=${RUNNER_TEMP:-$out/..}/target-$layout

# The harness leaves out what a sha does not have by `--cfg perf586_<name>` (2.0.0: no
# bars, poll or state accountant; pre584: no held_state/state_row_bytes), so every build
# sets RUSTFLAGS. RUSTFLAGS replaces the config's target rustflags, so on Linux each build
# names lld itself. v0 mangling on the aligned build only: the alignment check finds our
# functions by their `_R...rheon` names (as run_x86_583.sh's did).
unset RUSTFLAGS
flags="--cfg perf586_$name"
if [ "$layout" = aligned ]; then
  flags="$flags -C llvm-args=-align-all-functions=6 -C symbol-mangling-version=v0"
elif [ "$layout" != default ]; then
  echo "::error::layout must be default or aligned, not $layout"; exit 1
fi
if [ "$(uname -s)" = Linux ]; then flags="$flags -C link-arg=-fuse-ld=lld"; fi
export RUSTFLAGS=$flags

start=$(date +%s)
(cd "$src" && cargo build --release --locked -p rheon-bench --example perf586)
secs=$(( $(date +%s) - start ))
bin=$out/perf586.$name.$layout
cp "$CARGO_TARGET_DIR/release/examples/perf586" "$bin"

if [ "$layout" = aligned ]; then
  total=$(nm "$bin" | awk '$2 ~ /^[tT]$/ && $3 ~ /^_?_R.*rheon/ && $3 !~ /compiler_builtins/' | wc -l)
  bad=$(nm "$bin" | awk '$2 ~ /^[tT]$/ && $3 ~ /^_?_R.*rheon/ && $3 !~ /compiler_builtins/ {print $1}' |
    python3 -c 'import sys; print(sum(1 for l in sys.stdin if int(l, 16) % 64))')
  echo "$name.$layout: $total rheon Rust functions, $bad not on a 64-byte boundary" | tee "$out/alignment.$name.txt"
  if [ "$total" -le 500 ] || [ "$bad" -ne 0 ]; then
    echo "::error::alignment check failed for $name.$layout"; exit 1
  fi
fi

if command -v sha256sum >/dev/null; then hash=$(sha256sum "$bin" | cut -d' ' -f1); else hash=$(shasum -a 256 "$bin" | cut -d' ' -f1); fi
printf '%s\t%s\t%s\t%s\t%s\t%s\t%ss\t%s\n' "$name" "$layout" "$(git -C "$src" rev-parse HEAD)" "$(rustc -V)" \
  "${RUSTFLAGS:-<config>}" "$(uname -sm)" "$secs" "$hash" > "$out/manifest.$name.$layout.tsv"
cat "$out/manifest.$name.$layout.tsv"
