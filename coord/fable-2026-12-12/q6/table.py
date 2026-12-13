"""One line per variant and stream family from the calib_*.log files: rows served, then by bin of the
count nu the realised mse over the mean reading on the served rows (and the rows served), then the
band of readings in [0.5, 1], then against the gate at the true phi."""
import re, sys, glob, os
d = os.path.dirname(os.path.abspath(__file__))
names = sys.argv[1:] or sorted(os.path.basename(f)[6:-4] for f in glob.glob(d + "/calib_*.log"))
fams = ["Gamma cv 0.5", "Gamma cv 1", "Gamma cv 2", "Tweedie cv 1", "Tweedie cv 2"]
for fam in fams:
    print(f"\n{fam}: variant | served | mse/reading (rows served) by nu (2,5] (5,10] (10,20] (20,50] (50,inf) | band [0.5,1] | oracle-served rows withheld | oracle-withheld rows served (their mse) | mse of served")
    for n in names:
        try:
            t = open(f"{d}/calib_{n}.log").read()
        except OSError:
            continue
        L = [l for l in t.splitlines() if f" {fam}:" in l]
        if not L:
            continue
        served = re.search(r"served (\d+) of", L[0]).group(1)
        bins = [(re.search(r"mse/reading ([\d.na]+)", l).group(1), re.search(r"served\s+(\d+) of", l).group(1)) for l in L if "]: served" in l]
        band = re.search(r"mse/reading ([\d.na]+)", [l for l in L if "readings in" in l][0]).group(1)
        a = [l for l in L if "against the gate" in l][0]
        m = re.search(r"withholds (\d+) of them\); it withholds (\d+) \(this gate serves (\d+) of them, their mse ([\d.]+)\); mse of all this gate serves ([\d.]+)", a)
        print(f"  {n:>16} | {served:>6} | " + "  ".join(f"{r} ({k})" for r, k in bins) + f" | {band} | {m.group(1)} | {m.group(3)} ({m.group(4)}) | {m.group(5)}")
