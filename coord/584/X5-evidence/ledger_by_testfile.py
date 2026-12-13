import tomllib, sys, re
from pathlib import Path
wt = Path(sys.argv[1])
doc = tomllib.loads((wt/"oracles.toml").read_text())
g = doc["group"]
for k in ["seqtest","hawkes","power_variation","tdigest","ddsketch","ewm_moments","ar","spectral","vector_ar","random_cut_forest","dist_fit","gmm","sarima","deco","rcov","realized","pca","expectile","dcc","garch"]:
    hits = [n for n, e in g.items() if any(re.search(r"test_(second_opinion_|reference_)?%s(\.py|_|::)" % k, t) for t in e.get("tests", []))]
    print(f"{k:18s} {len(hits):3d} {hits[:4]}")
