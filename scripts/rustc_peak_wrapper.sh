#!/usr/bin/env bash
# RUSTC_WRAPPER for the mutants memory measurement (PLAN 684 M6): runs rustc under
# /usr/bin/time -v and appends "<peak RSS KiB> <crate name>" to $RUSTC_PEAK_LOG.
rustc="$1"; shift
name=unknown
prev=
for a in "$@"; do
    if [ "$prev" = "--crate-name" ]; then name="$a"; fi
    prev="$a"
done
tmp="$(mktemp)"
/usr/bin/time -f "%M" -o "$tmp" "$rustc" "$@"
status=$?
echo "$(tail -n 1 "$tmp") $name" >> "${RUSTC_PEAK_LOG:-/dev/null}"
rm -f "$tmp"
exit "$status"
