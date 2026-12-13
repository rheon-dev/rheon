"""u64 arithmetic of TDigest::max_bytes (tdigest.rs:153-156) and DdSketchModelCfg::fixed_bytes
(ddsketch_model.rs:139-146) as a release build runs it (no overflow checks: wrapping), and
Rust's saturating f64 -> u64 casts. A debug build panics where this wraps."""
M = 1 << 64
def as_u64(x):  # Rust `f64 as u64`: saturating
    if x != x or x <= 0: return 0
    return min(int(x), M - 1)
def tdigest_max_bytes(c, header=88):
    import math
    pairs_exact = as_u64(math.floor(c)) + 1 + as_u64(8.0 * c)
    wrapped = (header + 16 * (pairs_exact % M)) % M
    return pairs_exact, 16 * pairs_exact + header, wrapped
CAP = 256 * 1024
print("tdigest: compression -> true bytes, bytes as computed (wrapping), passes the 256 KB cap?")
for c in (100.0, 1800.0, 1e6, 1e17, 1e18, 2.0**57, 2.0**60, 2.0**61, 2.0**62, 2.0**63, 3 * 2.0**60, 1e19, 1e300):
    pairs, true, wrapped = tdigest_max_bytes(c)
    print(f"  {c:<12g} true={true:.4g}  computed={wrapped}  passes={wrapped <= CAP}"
          + ("   <-- WRONGLY PASSES" if wrapped <= CAP and true > CAP else ""))
print("ddsketch: window_rows * ring_row_bytes (8 + 4 m), header ~ 300")
for m in (1, 2, 6):
    per = 8 + 4 * m
    for n in (10**6, 2**60, 2**61, 2**62, 2**63, 10**18, 3 * 2**62):
        if n >= M: continue
        true = n * per + 300; wrapped = true % M
        if wrapped <= CAP and true > CAP:
            print(f"  m={m} window_rows={n} (2^{n.bit_length()-1}{'' if n & (n-1) == 0 else '+'}): true={true:.4g} computed={wrapped}  <-- WRONGLY PASSES")
