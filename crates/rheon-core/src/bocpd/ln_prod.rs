//! The logs of products `bocpd`'s predictive reads, block by block: moved
//! from `bocpd.rs` to keep that file under the repository's size cap.

/// `Σ ln vᵢ` as a log of the product of each block
/// of 8, where the product is a normal number far from overflow, else the
/// logs one at a time.
///
/// The product is read only where every partial product on the way to it
/// is a normal number too: `1e-160 · 7.4e-164` passes through the
/// subnormals, keeping a bit of its 53, and `· 1e160 · 1e164` brought it
/// back into the range 0.4 off in its log (review 2026-11-23, BOCPD-2). A
/// partial product that overflows stays infinite, and the last one's range
/// refuses it; one falls below the normal numbers only where some value of
/// the block is below `2⁻¹²⁷` ([`PARTIAL_FLOOR`]: eight values from there up
/// keep every product above `2⁻¹⁰¹⁶`), so only such a block has its partial
/// products read.
pub(super) fn ln_sum_prod(v: &[f64]) -> f64 {
    let mut total = 0.0;
    for block in v.chunks(8) {
        let p: f64 = block.iter().product();
        let low = block.iter().fold(f64::INFINITY, |m, x| m.min(*x));
        total += if (1e-280..1e280).contains(&p)
            && (low >= PARTIAL_FLOOR || every_partial_normal(block))
        {
            p.ln()
        } else {
            block.iter().map(|x| x.ln()).sum::<f64>()
        };
    }
    total
}

/// `2⁻¹²⁷`: the least value of a block whose partial products
/// [`ln_sum_prod`] need not read.
pub(super) const PARTIAL_FLOOR: f64 = 5.877471754111438e-39;

/// [`ln_sum_prod`] where no partial product can fall below the normal
/// numbers: values each at least 1 (or NaN), whose partial products only
/// grow, or each at least [`PARTIAL_FLOOR`]. No partial product is read,
/// and the result is [`ln_sum_prod`]'s, to the bit.
pub(super) fn ln_sum_prod_from_floor(v: &[f64]) -> f64 {
    let mut total = 0.0;
    for block in v.chunks(8) {
        let p: f64 = block.iter().product();
        total += if (1e-280..1e280).contains(&p) {
            p.ln()
        } else {
            block.iter().map(|x| x.ln()).sum::<f64>()
        };
    }
    total
}

/// Whether every partial product of `block` is a normal number.
#[cold]
#[inline(never)]
fn every_partial_normal(block: &[f64]) -> bool {
    let mut q = 1.0f64;
    block.iter().all(|x| {
        q *= x;
        q.is_normal()
    })
}
