"""spectral's window edge is read on the model's summed f64 clock (learn_windowed: tau = win.clock,
left(closed_both, tau - b.origin, width)), not on the exact stamp the ring trims by.
Rows 0.1 s apart (100 ms on a temporal clock: d_clock = 1e8 ns * 1e-9), window 10 s, a block a row.
Under closed="right" a row exactly 10 s old has left: the window holds the last 100 rows, always."""
import collections
step = 1e8 * 1e-9          # what a 100 ms step of an integer-ns clock becomes as f64 seconds
width = 10.0
for both in (False, True):
    clock = 0.0
    blocks = collections.deque()   # origins
    hist = collections.Counter()
    for i in range(200_000):
        clock += step              # Snapshots::next_at: clock + d_clock
        blocks.append(clock)
        while len(blocks) > 1 and ((clock - blocks[0] > width) if both else (clock - blocks[0] >= width)):
            blocks.popleft()
        if i >= 1000:
            hist[len(blocks)] += 1
    exact = 101 if both else 100
    print("closed=%s: exact rows in window %d; rows held by the float edge: %s" %
          ("both" if both else "right", exact, dict(sorted(hist.items()))))
