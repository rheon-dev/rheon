set -e
cd /Users/hgilde/dev/polars-online/.claude/slots/1
source scripts/env.sh
export CARGO_BUILD_JOBS=6
D=/private/tmp/claude-501/-Users-hgilde-dev-polars-online/1500c11d-aa39-4246-b368-45247642bebb/scratchpad/m4
FILES="crates/rheon-core/src/realized.rs crates/rheon-core/src/realized/series.rs crates/rheon-core/src/power_variation.rs crates/rheon-core/src/power_variation/series.rs"
mkdir -p $D/keep2
for f in $FILES; do mkdir -p $D/keep2/$(dirname $f); cp $f $D/keep2/$f; git show fb0338513:$f > $f; done
cargo build -q --release -p rheon-bench --example m4_time 2>&1 | tail -2 || true
cp target/release/examples/m4_time $D/m4_time_before2
for f in $FILES; do cp $D/keep2/$f $f; done
echo restored2
git status --short $FILES
for i in 1 2 3; do
  uptime | sed 's/.*load/load/'
  for c in realized power_variation; do
    echo -n "after  "; $D/m4_time_after $c 40
    echo -n "before "; $D/m4_time_before2 $c 40
  done
done
echo done2
