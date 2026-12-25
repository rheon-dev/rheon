//! `matvec_sym`'s register-tiled product is the plain one, to the bit, at
//! every size: its tiles of four registers, the registers left over and the
//! entries past the last whole register (mutation testing of the SIMD tail).

use super::{TILED_PRODUCTS, matvec_sym};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// `out_j = Σ_i P_ji z_i`, summed in column order from 0: every size from 1 to
/// 80 reaches each count of registers and of entries left over, at two, four
/// and eight lanes a register.
#[test]
fn every_size_sums_each_row_in_column_order() {
    let mut s = 5;
    for k in 1..=80 {
        let mut p = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..=i {
                let v = lcg(&mut s) * 10f64.powi((i + j) as i32 % 7 - 3);
                p[i * k + j] = v;
                p[j * k + i] = v;
            }
        }
        let z: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let want: Vec<u64> = p
            .chunks_exact(k)
            .map(|row| {
                row.iter()
                    .zip(&z)
                    .fold(0.0, |a, (p, z)| a + p * z)
                    .to_bits()
            })
            .collect();
        let mut out = vec![f64::NAN; k];
        matvec_sym(&p, &z, &mut out);
        let got: Vec<u64> = out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "size {k}");
    }
}

/// The register-tiled kernel takes the products from size 8 up, and the plain
/// loop those below it.
#[test]
fn the_tiled_kernel_runs_from_size_eight() {
    for k in 1..=20 {
        let (p, z) = (vec![1.0; k * k], vec![1.0; k]);
        let mut out = vec![0.0; k];
        let before = TILED_PRODUCTS.with(std::cell::Cell::get);
        matvec_sym(&p, &z, &mut out);
        let ran = TILED_PRODUCTS.with(std::cell::Cell::get) - before;
        assert_eq!(ran, usize::from(k >= 8), "size {k}");
        assert_eq!(out, vec![k as f64; k], "size {k}");
    }
}
