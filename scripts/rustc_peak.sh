#!/bin/bash
# RUSTC_WRAPPER for macOS: runs each rustc that compiles a crate under
# `/usr/bin/time -l` and appends "<crate> <wall seconds> <peak resident bytes>"
# to $RUSTC_PEAK_LOG. scripts/rustc_peak_report.py prints the table and fails
# when a process came within a margin of the machine's memory (release.yml's
# Mac jobs: a build that nears the runner's memory swaps for hours or is
# killed, and a push that grows it should say so before a release does).
#
# A version or feature query (no `--crate-name`) is run as it is, and so is a
# build with no log named. The compile's own output passes through unchanged,
# after the compile, since `time` writes its figures to the same stream.
#
# macOS only: `/usr/bin/time -l` is BSD's. sccache cannot be the wrapper at
# the same time (its server, not this process, would run rustc), so the jobs
# that use this one build with sccache off.
rustc="$1"; shift
log="${RUSTC_PEAK_LOG:-}"
crate=""; prev=""
for a in "$@"; do
  [ "$prev" = "--crate-name" ] && crate="$a"
  prev="$a"
done
if [ -z "$crate" ] || [ -z "$log" ]; then exec "$rustc" "$@"; fi
err=$(mktemp "${TMPDIR:-/tmp}/rustc-peak.XXXXXX") || exec "$rustc" "$@"
start=$(date +%s)
/usr/bin/time -l "$rustc" "$@" 2>"$err"
rc=$?
end=$(date +%s)
peak=$(awk '/maximum resident set size/ {print $1; exit}' "$err")
# rustc's own stderr: everything before `time`'s summary line ("N real ...").
awk '/^ *[0-9.]+ real /{exit} {print}' "$err" >&2
echo "$crate $((end - start)) ${peak:-0}" >> "$log"
rm -f "$err"
exit $rc
