import tomllib, re, sys
from pathlib import Path
wt = Path(sys.argv[1])
d = tomllib.loads((wt/"budgets.toml").read_text())
ins = d.get("instructions", {}); mem = d.get("memory", {})
kinds = re.findall(r'"([a-z_]+)",', re.search(r"KINDS: &'static \[&'static str\] = &\[(.*?)\];", (wt/"crates/rheon-polars/src/spec/kind.rs").read_text(), re.S).group(1))
print("instruction cases", len(ins), "memory specs", len(mem))
alias = {"ew_cov":["ew_cov","ewcov"],"ew_class":["ew_class","ewclass"],"pca":["pca","streampca"],"hoeffding_tree_classifier":["hoeffding","htc","tree_class"],"hoeffding_tree_regressor":["hoeffding","htr","tree_reg"],"half_space_trees":["hst","half_space"],"random_cut_forest":["rcf","random_cut"]}
def has(k, cases):
    w = alias.get(k, [k])
    return any(any(re.search(r"(^|_)%s($|_)" % re.escape(x), c) or c.startswith(x) for x in w) for c in cases)
print("kinds with no instruction budget:", [k for k in kinds if not has(k, ins)])
print("kinds with no memory budget:", [k for k in kinds if not has(k, mem)])
