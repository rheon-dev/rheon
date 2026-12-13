"""P1b small checks, each the arithmetic of the Rust line named, in IEEE doubles."""
import math
import numpy as np

print("1. cross.rs:246-257 Acc::value, bias=False: var = NaN where V1^2 - V2 is not above 0, then `var.max(0.0).sqrt()`.")
print("   Rust's f64::max returns the other argument for a NaN, so the read is 0.0, not null.")
for ws in [(1.0, 1.0), (1.0, 1e-9), (1.0, 1e-17), (3e154, 3e154)]:
    xs = (1.0, 3.0)
    n = v1 = v2 = m = m2 = 0.0
    for x, w in zip(xs, ws):
        n += 1; v1 += w; v2 += w * w; d = x - m; m += (w / v1) * d; m2 += w * d * (x - m)
    a = v1 * v1; den = a - v2
    var = m2 / v1 * (a / den) if den > 0.0 else float("nan")
    rust_max = 0.0 if math.isnan(var) else max(var, 0.0)     # f64::max(NaN, 0.0) == 0.0
    print(f"   weights {ws}: n={int(n)} V1^2-V2={den!r} var={var!r} -> cross_std reads {math.sqrt(rust_max)!r}"
          f"   (profile.rs:805/840 `if var < 0.0 {{ 0.0 }} else {{ var }}` keeps the NaN: null)")

print("2. profile.rs:444-461 Mom::merge after Mom::at (419-431) once both stacks' weight has underflowed:")
hl, gap = 1.0, 1100.0
d = 2.0 ** (-gap / hl)
front = dict(n=1.0, v1=1.0 * d, m=4.0); back = dict(n=1.0, v1=1.0 * d, m=6.0)
v1 = front["v1"] + back["v1"]
with np.errstate(invalid="ignore"):
    m = front["m"] + (back["m"] - front["m"]) * (np.float64(back["v1"]) / np.float64(v1))
print(f"   discount over {gap} half-lives = {d!r}; merged V1 = {v1!r}; mean = {m!r} (two rows, 4 and 6, n = 2 >= min_samples)")
print("   the bucket form (profile.rs:818-823) reads its mean undecayed at the same age: 5.0")

print("3. cross.rs:372-383: rows a stamp may hold under closed='right' at the default cap of 262,144 bytes,")
print("   per_row = 8 * (outputs of the whole call) + 8:")
for outs in (1, 5, 10, 30):
    print(f"   {outs:3d} operator columns in the call: {262144 // (8 * outs + 8):6d} rows a stamp"
          f"   (a rank or quantile, 16 bytes a row more: {262144 // (8 * outs + 8 + 16):6d})")
