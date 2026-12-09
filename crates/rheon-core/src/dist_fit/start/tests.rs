use super::*;

/// The Kish ratio's recursion against `Σω²/W²` written out over decayed
/// weights, at an ordinary and a tiny weight scale, where `Σω²` itself
/// would underflow.
#[test]
fn the_kish_ratio_is_the_sum_of_squares_over_the_square_of_the_sum() {
    for scale in [1.0, 1e-200] {
        let ws = [0.5, 1.0, 2.0, 0.25, 1.5].map(|w| w * scale);
        let lams = [1.0, 0.9, 0.5, 0.99, 0.7];
        let (mut kappa, mut big_w) = (0.0, 0.0);
        let mut omegas: Vec<f64> = Vec::new();
        for (&w, &lam) in ws.iter().zip(&lams) {
            kappa = kappa_after(kappa, lam * big_w, w);
            big_w = lam * big_w + w;
            for o in omegas.iter_mut() {
                *o *= lam;
            }
            omegas.push(w);
        }
        let s: f64 = omegas.iter().map(|o| o / scale).sum();
        let s2: f64 = omegas.iter().map(|o| (o / scale) * (o / scale)).sum();
        let want = s2 / (s * s);
        assert!((kappa - want).abs() < 1e-14, "{scale}: {kappa} vs {want}");
    }
}

/// Minimal 3-parameter normal-like probe to exercise `Start::fit`'s `MAD == 0`
/// fallback and geometric backoff directly across both sides of `kappa = 0.25`.
struct ProbeLik {
    calls: std::cell::Cell<usize>,
}

impl Likelihood<3, 6> for ProbeLik {
    fn ll_score(&self, y: f64, theta: &[f64; 3]) -> Option<(f64, [f64; 3])> {
        let s = libm::exp(theta[1]);
        let z = (y - theta[0]) / s;
        let ll = -theta[1] - 0.5 * z * z;
        let g0 = z / s;
        let g1 = z * z - 1.0;
        let g2 = -theta[2];
        Some((ll, [g0, g1, g2]))
    }

    fn info(&self, theta: &[f64; 3]) -> Option<[f64; 6]> {
        let s2 = libm::exp(2.0 * theta[1]);
        Some([1.0 / s2, 0.0, 0.0, 2.0, 0.0, 1.0])
    }

    fn shape_box(&self) -> ([f64; 3], [f64; 3]) {
        ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0])
    }

    fn guess(&self, loc: f64, sd: f64) -> Option<[f64; 3]> {
        self.calls.set(self.calls.get() + 1);
        let th = [loc, libm::log(sd), 0.0];
        th.iter().all(|v| v.is_finite()).then_some(th)
    }

    fn pinned(&self, _theta: &[f64; 3]) -> Vec<[f64; 3]> {
        vec![[0.0, 1.0, 0.0]]
    }
}

#[test]
fn mad_zero_fallback_activates_below_kappa_quarter_and_backs_off_on_constants() {
    // 1. Both sides of `kappa = 0.25` on half-tied lattice values (60% at 0):
    //    4 equal rows -> `kappa = 0.25` (does NOT trigger fallback; guess gets sd=0),
    //    5 equal rows -> `kappa = 0.20 < 0.25` (triggers mean-AD fallback, ascends cleanly).
    let mut s = Start::default();
    let lik = ProbeLik {
        calls: std::cell::Cell::new(0),
    };
    for &y in &[0.0, 0.0, 0.0, 1.0] {
        s.push(y, 1.0, 100);
    }
    assert!(s.fit(&lik, None).is_none());
    assert_eq!(s.wait, 0, "at kappa == 0.25 wait stays unchanged");
    assert!(
        s.cand.is_empty(),
        "at kappa == 0.25 MAD==0 still skips guess"
    );

    s.push(-1.0, 1.0, 100); // 5 rows: [0, 0, 0, 1, -1], MAD == 0, kappa == 0.20 < 0.25
    assert!(s.fit(&lik, None).is_none()); // not enough precision yet, but reached a candidate!
    assert_eq!(
        s.cand.len(),
        3,
        "mean-AD fallback reached an interior candidate"
    );
    assert!(s.cand[1].is_finite() && libm::exp(s.cand[1]) > 0.3);

    // 2. Truly constant buffer backs off geometrically instead of calling `guess`
    //    (and sorting twice) on every row.
    let mut c = Start::default();
    let clik = ProbeLik {
        calls: std::cell::Cell::new(0),
    };
    for _ in 0..1000 {
        c.push(0.0, 1.0, 2000);
        assert!(c.fit(&clik, None).is_none());
    }
    // 4 initial rows (kappa >= 0.25) + O(log2(1000)) ~ 9 backed-off tries <= 20 total calls.
    assert!(
        clik.calls.get() <= 20,
        "expected O(log N) guess attempts on constant stream, got {}",
        clik.calls.get()
    );
}
