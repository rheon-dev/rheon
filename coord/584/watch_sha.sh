#!/bin/bash
sha=$1
while true; do
  out=$(gh run list -R rheon-dev/rheon -L 30 --json headSha,status --jq ".[] | select(.headSha | startswith(\"$sha\")) | .status" 2>/dev/null)
  n=$(printf '%s\n' "$out" | grep -c .)
  pending=$(printf '%s\n' "$out" | grep -c -v -x completed)
  if [ "$n" -gt 0 ] && [ "$pending" -eq 0 ]; then break; fi
  sleep 300
done
gh run list -R rheon-dev/rheon -L 30 --json name,conclusion,databaseId,headSha --jq ".[] | select(.headSha | startswith(\"$sha\")) | \"\(.databaseId) \(.name) \(.conclusion)\""
