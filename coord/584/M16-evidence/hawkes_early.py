"""What hawkes reports on its first rows at the default min_weight (0): the
replica of hawkes_same_clock.py (hawkes.rs's arithmetic, no window) on a
process simulated by Ogata's thinning (mu 0.5, alpha 0.6, beta 2; the
docstring's example), one row an event, the kernel at its true decay. The
reported intensity before each event against the true intensity there."""
import math, random, sys
src = open(sys.argv[1]).read().split("\ndef case(")[0]
ns = {}; exec(compile(src, "h", "exec"), ns)
Hawkes = ns["Hawkes"]
mu, alpha, beta = 0.5, 0.6, 2.0
def simulate(seed, n_events):
    rnd = random.Random(seed); t = 0.0; ex = 0.0; out = []
    while len(out) < n_events:
        bound = mu + ex; w = rnd.expovariate(bound); ex *= math.exp(-beta * w); t += w
        if rnd.random() * bound <= mu + ex:
            out.append((t, mu + ex)); ex += alpha * beta
    return out
first = {k: [0, 0, 0, 0] for k in (5, 10, 20, 50, 100, 300, 1000)}   # reported, negative, off by 3x+, n
seeds = 200
for seed in range(seeds):
    ev = simulate(seed, 1000); h = Hawkes(1, [beta]); last = 0.0
    for i, (t, truth) in enumerate(ev):
        h.advance(t - last); last = t
        lam, _ = h.read()
        if i + 1 in first:
            c = first[i + 1]; c[3] += 1
            if lam is not None:
                c[0] += 1; c[1] += lam[0] < 0; c[2] += not (truth / 3 <= lam[0] <= truth * 3)
        if seed == 0 and i < 12:
            print(f"seed 0, event {i + 1}: reported {'none' if lam is None else '%.3f' % lam[0]}, true intensity {truth:.3f}")
        h.learn([1.0])
for k, (rep, neg, off, n) in first.items():
    print(f"before event {k}: reported on {rep} of {n} streams; negative on {neg}; outside [truth/3, 3 truth] on {off}")
