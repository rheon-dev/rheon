"""special/lanczos.rs ln_gamma_lanczos ported line for line; the Student-t's
gamma term gamma_diff(nu, a) = lnG((nu+a)/2) - lnG(nu/2) against closed forms: a = 8 is ln(x(x+1)(x+2)(x+3)), a = 1 the series 1/2 ln x - 1/(8x) + 1/(192x^3) - 1/(640x^5), x = nu/2 >= 50."""
import math
C = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
     -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
     1.5056327351493116e-7]
def lg(x):
    if x < 0.5:
        return math.log(math.pi / math.sin(math.pi * x)) - lg(1.0 - x)
    x -= 1.0
    a = C[0]; t = x + 7.5
    for i in range(1, 9):
        a += C[i] / (x + i)
    return 0.5 * math.log(2 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(a)
for nu in (103.0, 1003.0, 10003.0, 1e6 + 3, 1e8 + 3, 1e9 + 3):
    x = nu / 2
    for a in (1.0, 8.0):
        got = lg((nu + a) / 2) - lg(nu / 2)
        if a == 8.0:
            want = math.log(x) + math.log1p(1 / x) + math.log1p(2 / x) + math.log1p(3 / x) + 3 * math.log(x)
        else:
            want = 0.5 * math.log(x) - 1 / (8 * x) + 1 / (192 * x ** 3) - 1 / (640 * x ** 5)
        print(f"nu={nu:.0f} a={a:.0f}: gamma_diff {got:.15g}, error {got - want:+.2e}")
