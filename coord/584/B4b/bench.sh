#!/bin/bash
# usage: bench.sh <label> ; times harmonic profile cases on three builds, ABC alternated
out=$1
uptime | tee -a $out
for run in 1 2; do
 for case in "var 1" "var 2" "var 8" "mean 1" "mean 2" "std 1"; do
  set -- $case
  for b in 3d17 f775 new1; do
   r=$(WB_OPSET=profile WB_OP=$1 WB_HARM=$2 WB_ROWS=200000 WB_REPS=5 ./bin/winbench-$b | grep RESULT)
   ns=$(echo "$r" | sed 's/.*ns_row=\([0-9.]*\).*/\1/'); dg=$(echo "$r" | sed 's/.*digest=\([0-9a-f]*\).*/\1/')
   echo "run=$run op=$1 K=$2 build=$b ns_row=$ns digest=$dg" | tee -a $out
  done
 done
done
uptime | tee -a $out
