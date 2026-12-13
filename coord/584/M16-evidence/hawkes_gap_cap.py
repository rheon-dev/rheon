"""What gap_cap does to a hawkes fit: the model is stepped with the clock
after the cap (each step min(gap, gap_cap)), so a quiet stretch longer than
the cap is observed as the cap. Replica of hawkes.rs (hawkes_same_clock.py),
one node, the docstring's process (mu 0.5, alpha 0.6, beta 2), 20,000 events."""
import math, random, sys
import numpy as np
src = open(sys.argv[1]).read().split("\ndef case(")[0]
ns = {}; exec(compile(src, "h", "exec"), ns)
Hawkes = ns["Hawkes"]
mu, alpha, beta = 0.5, 0.6, 2.0
rnd = random.Random(11); t = 0.0; ex = 0.0; times = []
while len(times) < 20000:
    bound = mu + ex; w = rnd.expovariate(bound); ex *= math.exp(-beta * w); t += w
    if rnd.random() * bound <= mu + ex:
        times.append(t); ex += alpha * beta
gaps = np.diff([0.0] + times)
for cap in (1e9, 10.0, 5.0, 2.0, 1.0):
    h = Hawkes(1, [beta])
    for g in gaps:
        h.advance(min(g, cap)); h.learn([1.0])
    G = np.array(h.gram()).reshape(2, 2); th = np.linalg.solve(G, np.array(h.b))
    cut = 1 - np.minimum(gaps, cap).sum() / gaps.sum()
    print(f"gap_cap {cap:g}: {100 * (gaps > cap).mean():.1f}% of steps capped, {100 * cut:.1f}% of the clock cut; "
          f"mu {th[0]:.3f} (true 0.5), alpha {th[1]:.3f} (true 0.6)")
print("a Poisson stream of rate mu under a cap c: mu_hat / mu = 1 / (1 - exp(-mu c)); at c = 1/mu:", 1 / (1 - math.exp(-1)))
