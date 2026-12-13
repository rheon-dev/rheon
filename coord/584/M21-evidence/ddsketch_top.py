"""Port of ddsketch.rs log2 / exp2 / Mapping at 3d174eac1: the representative of the
top bucket (values within a factor gamma of f64::MAX) and a check of the port against math."""
import math, struct, sys
LN2 = math.log(2.0); LOG2E = 1.0 / LN2
def ln_near_one(m):
    s = (m - 1.0) / (m + 1.0); s2 = s * s; term = s; tot = 0.0; k = 1.0
    for _ in range(15):
        tot += term / k; term *= s2; k += 2.0
    return 2.0 * tot
def split(x):
    shift = 0
    if x < sys.float_info.min: x *= 2.0**54; shift = -54
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    e = ((bits >> 52) & 0x7ff) - 1023
    m = struct.unpack("<d", struct.pack("<Q", (bits & 0x000fffffffffffff) | 0x3ff0000000000000))[0]
    return (m / 2.0, e + 1 + shift) if m >= math.sqrt(2.0) else (m, e + shift)
def log2(x):
    m, e = split(x); return float(e) + ln_near_one(m) * 1.4426950408889634
def ln_1p(g):
    if g <= 0.4:
        s = g / (2.0 + g); s2 = s * s; term = s; tot = 0.0; k = 1.0
        for _ in range(20):
            tot += term / k; term *= s2; k += 2.0
        return 2.0 * tot
    return log2(1.0 + g) * 0.6931471805599453
def powi(e): return struct.unpack("<d", struct.pack("<Q", (e + 1023) << 52))[0]
def exp2(y):
    n = math.floor(y); t = (y - n) * 0.6931471805599453; s = 1.0
    for k in range(22, 0, -1): s = 1.0 + s * t / float(k)
    n = int(max(-2100.0, min(2100.0, n)))
    if -1022 <= n <= 1023: return s * powi(n)
    if n > 1023: return s * powi(1023) * powi(min(n - 1023, 1023))
    return s * powi(-1022) * powi(max(n + 1022, -1022))
class Mapping:
    def __init__(self, a):
        g = 2.0 * a / (1.0 - a); self.gamma = 1.0 + g; self.mu = 0.6931471805599453 / ln_1p(g); self.a = a
    def key(self, x): return math.ceil(log2(x) * self.mu)
    def value(self, k): return exp2(float(k) / self.mu) * (2.0 / (1.0 + self.gamma))
if __name__ == "__main__":
    m = Mapping(math.tanh(1 / 128))
    for x in (1.0, 123.456, 1e100, 1.7e308, 1.78e308, sys.float_info.max):
        k = m.key(x); v = m.value(k)
        true_rep = math.exp(k / m.mu * LN2 + math.log(2.0 / (1.0 + m.gamma))) if k / m.mu < 1024.02 else float("nan")
        print(f"x={x:.6g} key={k} value={v!r} (representative by exp/log: {true_rep!r})  rel err {abs(v - x) / x if math.isfinite(v) else float('inf'):.4g}")
