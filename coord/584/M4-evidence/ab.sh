set -e
cd /Users/hgilde/dev/polars-online/.claude/slots/1
source scripts/env.sh
export CARGO_BUILD_JOBS=6
D=/private/tmp/claude-501/-Users-hgilde-dev-polars-online/1500c11d-aa39-4246-b368-45247642bebb/scratchpad/m4
cargo build -q --release -p rheon-bench --example m4_time --example m4_null 2>&1 | tail -2
cp target/release/examples/m4_time $D/m4_time_after
cp target/release/examples/m4_null $D/m4_null_after
for i in 1 2 3; do
  uptime | sed 's/.*load/load/'
  echo -n "after  "; $D/m4_time_after dcc_margins 40
  echo -n "before "; $D/m4_time_before dcc_margins 40
  echo -n "after  "; $D/m4_time_after dcc 40
  echo -n "before "; $D/m4_time_before dcc 40
done
$D/m4_null_after
echo done
