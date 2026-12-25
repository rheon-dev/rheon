//! DDM's flag rule held to the paper's definition, and its restored shape.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// The recursion written out: `p` the error count over the rows, `s` its
/// binomial deviation, the minimum of `p + s` past the warm start, and a flag
/// (which starts again) where `p + s` passes `p_min + t s_min`.
struct Longhand {
    errors: f64,
    n: f64,
    min: Option<(f64, f64)>,
}

impl Longhand {
    fn update(&mut self, error: bool, warm: f64, t: f64) -> bool {
        self.n += 1.0;
        self.errors += if error { 1.0 } else { 0.0 };
        let p = self.errors / self.n;
        let s = (p * (1.0 - p) / self.n).sqrt();
        if self.n <= warm {
            return false;
        }
        if s > 0.0 && self.min.is_none_or(|(pm, sm)| p + s <= pm + sm) {
            self.min = Some((p, s));
        }
        if let Some((pm, sm)) = self.min
            && p + s > pm + t * sm
        {
            *self = Self {
                errors: 0.0,
                n: 0.0,
                min: None,
            };
            return true;
        }
        false
    }
}

#[test]
fn the_flags_are_the_definitions_row_by_row() {
    let mut d = Ddm::new(30, 2.0);
    let mut l = Longhand {
        errors: 0.0,
        n: 0.0,
        min: None,
    };
    let mut s = 71u64;
    let mut flags = 0;
    for row in 0..20_000 {
        let rate = if (row / 1500) % 2 == 0 { 0.1 } else { 0.35 };
        let e = lcg(&mut s) < rate;
        let got = d.update(e);
        assert_eq!(got, l.update(e, 30.0, 2.0), "row {row}");
        assert_eq!(d.n(), l.n, "row {row}");
        flags += usize::from(got);
    }
    assert!(flags > 3, "{flags}");
}

#[test]
fn a_minimum_that_is_no_rate_and_deviation_is_not_sound() {
    let mut d = Ddm::new(30, 3.0);
    let mut s = 3u64;
    for _ in 0..200 {
        d.update(lcg(&mut s) < 0.2);
    }
    assert!(d.sound());
    let bad = |f: &dyn Fn(&mut Ddm)| {
        let mut b = d.clone();
        f(&mut b);
        !b.sound()
    };
    assert!(bad(&|b| b.p_min = 2.0));
    // A minimum is none yet only where every part is infinite.
    assert!(bad(&|b| b.p_min = f64::INFINITY));
    assert!(bad(&|b| b.s_min = f64::INFINITY));
    assert!(bad(&|b| b.ps_min = f64::INFINITY));
    assert!(bad(&|b| b.s_min = f64::NAN));
    assert!(bad(&|b| b.s_min = -0.5));
    assert!(bad(&|b| b.ps_min = f64::NAN));
    assert!(bad(&|b| b.drift_threshold = 1.0));
    assert!(bad(&|b| b.drift_threshold = 0.5));
    let mut above = d.clone();
    above.drift_threshold = 1.0_f64.next_up();
    assert!(above.sound());
}
