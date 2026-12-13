"""The canonical-links grid on the branch build, each case's gap beside the ledger's value
(the ledger is CI's Linux; a Mac rerun is held to 5%, CI to 2%)."""
import sys, tomllib, math
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/4/tests")
import numpy as np
import test_second_opinion_glm_canonical as t
led = tomllib.load(open("/Users/hgilde/dev/polars-online/.claude/slots/3/oracles.toml", "rb"))["case"]
for name in sorted(t.CASES):
    gaps, nulls = zip(*(t.gap(name, s) for s in range(20)))
    g = np.sort(gaps); nn = np.sort(nulls)
    e = led[f"second_opinion_glm_canonical.canonical_links.{name}"]; en = led[f"second_opinion_glm_canonical.canonical_links.{name}_nulls"]
    flag = " <-- past 2%" if g[-1] > 1.02 * e["worst"] or g[18] > 1.02 * e["p95"] else ""
    print(f"{name:24s} worst {g[-1]:.4f} ({g[-1]/e['worst']:.3f} of ledger) p95 {g[18]:.4f} ({g[18]/e['p95']:.3f}) | nulls worst {nn[-1]} (ledger {en['worst']:.0f}) p95 {nn[18]} ({en['p95']:.0f}){flag}")
