"""M17: Audit::clock_ahead (predict, no stamp handed) against step_with_hll's place.peek on the same
row. predict reads the edge as (own - s) + dt  [Raw(own, -dt) vs Raw(s, 0): (a-b)-(ra-rb)];
step reads it as (own + dt) - s            [Raw(own+dt, 0) vs Raw(s, 0)].
Search small decimal clocks for a row where the two put an entry on different sides of the window."""
import itertools
found = []
steps = [0.1, 0.2, 0.3, 0.7, 1.1]
for seq in itertools.product(steps, repeat=4):
    own = 0.0; stamps = [0.0]
    for d in seq[:-1]:
        own += d; stamps.append(own)
    dt = seq[-1]
    for s in stamps[:-1]:
        p = (own - s) - (-dt - 0.0)      # predict's difference
        q = (own + dt) - s               # step's difference
        if p != q:
            for span in (p, q):          # a window whose edge is one of the two
                left_p, left_q = p >= span, q >= span   # closed = right: left when diff >= span
                if left_p != left_q:
                    found.append((seq, s, own, dt, p, q, span, left_p, left_q))
print(len(found), "cases; first few:")
for f in found[:5]:
    print(f)

print("\nwith a window a user would write:")
nat = []
for seq in itertools.product(steps, repeat=5):
    own = 0.0; stamps = [0.0]
    for d in seq[:-1]:
        own += d; stamps.append(own)
    dt = seq[-1]
    for s in stamps[:-1]:
        p = (own - s) + dt; q = (own + dt) - s
        for span in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5):
            if (p >= span) != (q >= span):
                nat.append((seq, s, own, dt, p, q, span))
print(len(nat)); print(nat[:4])
