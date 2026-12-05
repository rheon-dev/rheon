#!/usr/bin/env bash
# PLAN 586 I2: the hardware counters, if the runner exposes a PMU (GitHub's VMs usually do not).
#
#   perfstat.sh <bindir> <layout> <out> <case>...
#
# Probes `perf stat` once; on success runs each case's `loop` mode for 2 s at its base build
# and at v210 under perf stat and keeps the CSV. Ratios only (IPC, branch misses and L1D
# misses per kilo-instruction): `loop` gives no row count. On failure writes "unavailable"
# and the probe's error, and exits 0: the counts then come from I1's simulation alone.
set -uo pipefail
bindir=$1 layout=$2 out=$3; shift 3
mkdir -p "$out"
events=cycles,instructions,branch-misses,L1-dcache-load-misses

sudo sysctl -w kernel.perf_event_paranoid=-1 >/dev/null 2>&1 || true
if ! command -v perf >/dev/null; then
  sudo apt-get install -y -q "linux-tools-$(uname -r)" linux-tools-common >/dev/null 2>&1 || true
fi
if ! perf stat -x, -e "$events" -o "$out/probe.csv" true 2>"$out/probe.err" ||
   grep -q '<not supported>\|<not counted>' "$out/probe.csv"; then
  { echo "unavailable"; cat "$out/probe.err" "$out/probe.csv" 2>/dev/null; } > "$out/perfstat.txt"
  echo "perf stat unavailable on this runner"; exit 0
fi
echo "available" > "$out/perfstat.txt"

for case in "$@"; do
  base=$(awk -F'\t' -v c="$case" '$1 == c {print $2}' "$(dirname "$0")/cases.tsv")
  for build in "$base" v210; do
    RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1 PERF586_BUILD=$build \
      perf stat -x, -e "$events" -o "$out/$case.$build.$layout.csv" -- \
      "$bindir/perf586.$build.$layout" loop "$case" 2 >/dev/null 2>&1 ||
      echo "$case $build: failed" >> "$out/perfstat.txt"
  done
done
