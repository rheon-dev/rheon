"""One line per (run, variant, family): python3 -I summary.py <prefix> <variant>... ; prefixes calib, long, hl50,
lognormal_start, lognormal_long. Per bin of the count nu: realised mse over mean reading on the served rows (rows served)."""
import re, sys, os
d = os.path.dirname(os.path.abspath(__file__))
f, names = sys.argv[1], sys.argv[2:]
for fam in ["Gamma cv 0.5", "Gamma cv 1", "Gamma cv 2", "Tweedie cv 1", "Tweedie cv 2"]:
    for n in names:
        L = [l for l in open(f"{d}/{f}_{n}.log") if f" {fam}:" in l]
        if not L:
            continue
        served = re.search(r"served (\d+) of (\d+)", L[0]).groups()
        bins = [(re.search(r"mse/reading ([\d.naNinf]+)", l).group(1), re.search(r"served\s+(\d+) of\s+(\d+)", l).groups()) for l in L if "]: served" in l]
        bins = [b for b in bins if b[1][1] != "0"]
        a = [l for l in L if "against the gate" in l][0]
        m = re.search(r"it serves (\d+) \(this gate withholds (\d+) of them\); it withholds (\d+) \(this gate serves (\d+) of them, their mse ([\d.]+)\)", a)
        print(f"{f} {n:>13} {fam:>12} served {served[0]}/{served[1]} | " + "  ".join(f"{r} ({k[0]})" for r, k in bins)
              + f" | oracle-served withheld {m.group(2)}/{m.group(1)}, oracle-withheld served {m.group(4)}/{m.group(3)} (mse {m.group(5)})")
