"""M17: hll_tables.rs against datasketch.hyperloglog_const, and the strict-ascending claim."""
import re, sys, importlib.util
rs = open(sys.argv[1]).read()
const_path = sys.argv[2]
spec = importlib.util.spec_from_file_location("hc", const_path)
hc = importlib.util.module_from_spec(spec); spec.loader.exec_module(hc)
def arr(name):
    m = re.search(r"const %s: &\[f64\] = &\[(.*?)\];" % name, rs, re.S)
    return [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
thr = [float(x) for x in re.search(r"THRESHOLDS: \[f64; 9\] = \[(.*?)\];", rs, re.S).group(1).split(",") if x.strip()]
print("thresholds equal:", thr == [float(t) for t in hc._thresholds[4:13]], thr, hc._thresholds[4:13])
ok = True
for p in range(8, 17):
    raw, bias = arr(f"RAW_{p}"), arr(f"BIAS_{p}")
    draw, dbias = list(map(float, hc._raw_estimate[p-4])), list(map(float, hc._bias[p-4]))
    asc = all(a < b for a, b in zip(raw, raw[1:]))
    nondec = all(a <= b for a, b in zip(raw, raw[1:]))
    viol = [(i, raw[i], raw[i+1]) for i in range(len(raw)-1) if not raw[i] < raw[i+1]]
    print(p, len(raw), len(bias), "raw==ds", raw == draw, "bias==ds", bias == dbias, "strict asc", asc, "nondecreasing", nondec, viol[:4], "range", raw[0], raw[-1], "5m", 5*(1<<p))
