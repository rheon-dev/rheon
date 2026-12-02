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
