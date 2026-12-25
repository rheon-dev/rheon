//! Counter-based Philox4x64-10 pseudorandom draw stream (Salmon et al. 2011).
//!
//! Philox4x64-10 is a keyed bijection over four 64-bit counter words under a
//! two-word 128-bit key, using 10 rounds of two 128-bit multiplications and a
//! fixed permutation with Weyl key schedule. Its block function at a given
//! counter and key is `numpy.random.Philox`'s to the bit; numpy increments
//! its counter before its first block, so numpy's first draw from counter
//! `c` is this stream's block at `c + 1`. It requires no mutable generator
//! state beyond the counter word `n` a model keeps.
//!
//! ## Stream layout
//!
//! ```text
//! key     = [seed, group_hash]            two u64
//! counter = [j, lane, n, slot]            four u64
//!   j     block index within one row's draws (4 u64 words per block);
//!         forests place the tree index in the high 32 bits: (tree << 32) | block
//!   lane  frozen domain tag:
//!           0  bandit policy uniforms
//!           1  bandit policy standard normals
//!           2  half-space tree construction (n = 0)
//!           3  random cut forest insertion cuts
//!           4  adaptive random forest Poisson bagging draws
//!           5  adaptive random forest leaf feature subspaces
//!           6  Hoeffding adaptive tree leaf bootstrap draws
//!           7  aggregated Mondrian forest split-time and cut draws
//!           8  online bagging and boosting ensemble draws
//!           9  factorization machine initial latents (n = the target)
//!         the low 8 bits; the 56 above them hold the child stream
//!         ([`DrawStream::child`]): 0 for a model of its own, and for a
//!         base inside an online bagging or boosting wrapper its member's
//!         stream, 1 up
//!   n     the decision's index: for the bandit, the rows of positive weight
//!         stepped before it plus those scored ahead of it and not stepped
//!         yet, so every decision draws afresh and a zero-weight row draws
//!         with the next row of weight; for the forests, their own counts
//!   slot  hash of the spec name (0 in standalone core use)
//! ```
//!
//! ## Cross-platform bit-exactness
//!
//! All word conversions use integer arithmetic, IEEE-754 operations (`+`, `-`,
//! `*`, `/`, `sqrt`), and `libm` (`exp`, `lgamma`, `log`; never the host C
//! library), so every uniform, index, Wichura AS 241 standard normal,
//! exponential, Poisson, and subspace draw is bit-identical across macOS,
//! Linux, and Windows on both arm64 and x86-64.

use serde::{Deserialize, Serialize};

const M0: u64 = 0xD2E7_470E_E14C_6C93;
const M1: u64 = 0xCA5A_8263_9512_1157;
const W0: u64 = 0x9E37_79B9_7F4A_7C15;
const W1: u64 = 0xBB67_AE85_84CA_A73B;
const ROUNDS: usize = 10;

/// 2^-53, exact power of two.
const TWO_M53: f64 = 1.0 / ((1u64 << 53) as f64);

/// Frozen Philox lane: bandit policy uniform draws (explore coin, arm choice).
pub const LANE_POLICY_UNIFORM: u64 = 0;
/// Frozen Philox lane: bandit policy standard normal draws (Thompson sampling).
pub const LANE_POLICY_NORMAL: u64 = 1;
/// Frozen Philox lane: half-space tree construction draws (`n = 0`).
pub const LANE_HST_BUILD: u64 = 2;
/// Frozen Philox lane: random cut forest per-insertion cut draws.
pub const LANE_RCF_CUT: u64 = 3;
/// Frozen Philox lane: adaptive random forest per-row Poisson bagging draws.
pub const LANE_ARF_POISSON: u64 = 4;
/// Frozen Philox lane: adaptive random forest per-leaf feature subspace draws.
pub const LANE_ARF_SUBSPACE: u64 = 5;
/// Frozen Philox lane: Hoeffding adaptive tree leaf Poisson(1) bootstrap draws.
pub const LANE_HAT_BOOTSTRAP: u64 = 6;
/// Frozen Philox lane: aggregated Mondrian forest exponential/cut draws.
pub const LANE_AMF_CUT: u64 = 7;
/// Frozen Philox lane: online bagging and boosting ensemble draws.
pub const LANE_ENSEMBLE_DRAW: u64 = 8;
/// Frozen Philox lane: a factorization machine's initial latent draws, one
/// stream a target (`n` the target's index).
pub const LANE_FM_LATENT: u64 = 9;

/// Bits of the counter's lane word the lane tag takes; the child stream's id
/// ([`DrawStream::child`]) takes the ones above.
const LANE_BITS: u32 = 8;

/// The most child streams a [`DrawStream`] has, and the largest id of one.
pub const MAX_CHILD_STREAM: u64 = u64::MAX >> LANE_BITS;

const _: () = assert!(LANE_FM_LATENT >> LANE_BITS == 0, "a lane tag fits its bits");

/// Whether a saved stream id is that of no child, which a state leaves out.
#[allow(clippy::trivially_copy_pass_by_ref)]
pub(crate) fn is_no_child(stream: &u64) -> bool {
    *stream == 0
}

#[cfg(test)]
thread_local! {
    /// The candidates PTRS's squeeze took, which its outputs do not show
    /// (`philox/mutant_tests.rs`).
    static SQUEEZED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// And those its quick rejection dropped.
    static REJECTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One Philox4x64-10 block from a 256-bit counter and 128-bit key.
#[inline]
pub fn philox4x64(ctr: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = ctr;
    let [mut k0, mut k1] = key;
    for r in 0..ROUNDS {
        if r > 0 {
            k0 = k0.wrapping_add(W0);
            k1 = k1.wrapping_add(W1);
        }
        let p0 = u128::from(M0) * u128::from(c0);
        let p1 = u128::from(M1) * u128::from(c2);
        let hi0 = (p0 >> 64) as u64;
        let lo0 = p0 as u64;
        let hi1 = (p1 >> 64) as u64;
        let lo1 = p1 as u64;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
    }
    [c0, c1, c2, c3]
}

/// Uniform double in `[0, 1)`: the top 53 bits times `2^-53`, bit-identical
/// to `numpy.random.Generator.random`.
#[inline]
pub fn u01(w: u64) -> f64 {
    ((w >> 11) as f64) * TWO_M53
}

/// Uniform double strictly in `(0, 1)`: the top 52 bits with a low `1` bit
/// appended, times `2^-53` (an odd multiple of `2^-53`, exact in `f64`).
#[inline]
pub fn u01_open(w: u64) -> f64 {
    (((w >> 11) | 1) as f64) * TWO_M53
}

/// Uniform integer index in `0..k` via Lemire's multiply-shift
/// `((w as u128) * (k as u128)) >> 64` (bias at most `k / 2^64`).
///
/// Panics in debug builds if `k == 0`.
#[inline]
pub fn below(w: u64, k: usize) -> usize {
    debug_assert!(k > 0, "below requires k > 0");
    ((u128::from(w) * (k as u128)) >> 64) as usize
}

// Wichura (1988), Algorithm AS 241, PPND16 coefficients.
#[allow(clippy::excessive_precision)]
const AS241_A: [f64; 8] = [
    3.387_132_872_796_366_6e0,
    1.331_416_678_917_843_8e2,
    1.971_590_950_306_551_4e3,
    1.373_169_376_550_946_1e4,
    4.592_195_393_154_987e4,
    6.726_577_092_700_87e4,
    3.343_057_558_358_813e4,
    2.509_080_928_730_122_7e3,
];
const AS241_B: [f64; 8] = [
    1.0,
    4.231_333_070_160_091e1,
    6.871_870_074_920_579e2,
    5.394_196_021_424_751e3,
    2.121_379_430_158_659_6e4,
    3.930_789_580_009_271e4,
    2.872_908_573_572_194_3e4,
    5.226_495_278_852_855e3,
];
const AS241_C: [f64; 8] = [
    1.423_437_110_749_683_6e0,
    4.630_337_846_156_545e0,
    5.769_497_221_460_691e0,
    3.647_848_324_763_204_6e0,
    1.270_458_252_452_368_4e0,
    2.417_807_251_774_506e-1,
    2.272_384_498_926_918_5e-2,
    7.745_450_142_783_414e-4,
];
const AS241_D: [f64; 8] = [
    1.0,
    2.053_191_626_637_759e0,
    1.676_384_830_183_803_8e0,
    6.897_673_349_851e-1,
    1.481_039_764_274_800_8e-1,
    1.519_866_656_361_645_7e-2,
    5.475_938_084_995_345e-4,
    1.050_750_071_644_416_8e-9,
];
const AS241_E: [f64; 8] = [
    6.657_904_643_501_104e0,
    5.463_784_911_164_114e0,
    1.784_826_539_917_291_4e0,
    2.965_605_718_285_049e-1,
    2.653_218_952_657_612_3e-2,
    1.242_660_947_388_078_4e-3,
    2.711_555_568_743_487_6e-5,
    2.010_334_399_292_288e-7,
];
const AS241_F: [f64; 8] = [
    1.0,
    5.998_322_065_558_88e-1,
    1.369_298_809_227_358e-1,
    1.487_536_129_085_061_5e-2,
    7.868_691_311_456_133e-4,
    1.846_318_317_510_054_7e-5,
    1.421_511_758_316_446e-7,
    2.044_263_103_389_939_8e-15,
];

#[inline]
fn horner8(c: &[f64; 8], x: f64) -> f64 {
    let mut s = c[7];
    s = s * x + c[6];
    s = s * x + c[5];
    s = s * x + c[4];
    s = s * x + c[3];
    s = s * x + c[2];
    s = s * x + c[1];
    s * x + c[0]
}

/// Standard normal quantile of `p` in `(0, 1)` via Wichura's Algorithm AS 241
/// (`PPND16`). Uses `libm::log` on the 15% tail branch for cross-OS bit-exact
/// reproducibility.
#[inline]
pub fn ppnd16(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        return q * horner8(&AS241_A, r) / horner8(&AS241_B, r);
    }
    let tail = if q < 0.0 { p } else { 1.0 - p };
    let r = (-libm::log(tail)).sqrt();
    let v = if r <= 5.0 {
        let r = r - 1.6;
        horner8(&AS241_C, r) / horner8(&AS241_D, r)
    } else {
        let r = r - 5.0;
        horner8(&AS241_E, r) / horner8(&AS241_F, r)
    };
    if q < 0.0 { -v } else { v }
}

/// Standard normal draw from a 64-bit Philox word via `ppnd16(u01_open(w))`.
#[inline]
pub fn normal(w: u64) -> f64 {
    ppnd16(u01_open(w))
}

/// Coordinates of one model instance's Philox draw stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DrawStream {
    pub seed: u64,
    pub group_hash: u64,
    pub slot: u64,
    /// The child's id ([`Self::child`]); 0 for a stream that is no child.
    #[serde(default, skip_serializing_if = "is_no_child")]
    child: u64,
}

impl DrawStream {
    #[inline]
    pub const fn new(seed: u64, group_hash: u64, slot: u64) -> Self {
        Self {
            seed,
            group_hash,
            slot,
            child: 0,
        }
    }

    /// The child stream `stream_id` of this model's draws: what a member of
    /// an online bagging or boosting wrapper draws from, so that members
    /// built as copies of one base draw apart. 0 is the stream itself.
    ///
    /// The id fills the bits of the counter's lane word above the lane tag,
    /// and no other word: `[j, lane | stream_id << 8, n, slot]`. So a child
    /// reads no block of its parent, of another child or of another lane,
    /// whatever its rows `n` and whatever a model puts in the high half of
    /// `j` (a forest's tree, a multi-target tree's target), and Philox, a
    /// bijection of the counter under one key, gives distinct counters
    /// distinct blocks. A hash of the id into the seed or the slot would
    /// make a coincidence unlikely, not impossible. A child has no children:
    /// a second call replaces the id.
    ///
    /// `stream_id` is at most [`MAX_CHILD_STREAM`]; what holds one checks it.
    #[inline]
    #[must_use]
    pub const fn child(self, stream_id: u64) -> Self {
        debug_assert!(stream_id <= MAX_CHILD_STREAM);
        Self {
            child: stream_id,
            ..self
        }
    }

    /// The counter's lane word: the lane tag, and the child above it.
    #[inline]
    const fn lane_word(self, lane: u64) -> u64 {
        lane | (self.child << LANE_BITS)
    }

    #[inline]
    pub const fn key(self) -> [u64; 2] {
        [self.seed, self.group_hash]
    }

    /// Block `j` of `(lane, n, slot)`.
    #[inline]
    pub fn block(self, j: u64, lane: u64, n: u64) -> [u64; 4] {
        philox4x64([j, self.lane_word(lane), n, self.slot], self.key())
    }

    /// Word `idx` of `(lane, n, slot)` (sequential block `idx / 4`, word `idx % 4`).
    #[inline]
    pub fn word(self, idx: u64, lane: u64, n: u64) -> u64 {
        self.block(idx >> 2, lane, n)[(idx & 3) as usize]
    }

    /// Lazy 4-word buffered reader over `(lane, n, slot)` with an optional
    /// high-32-bit prefix on `j` (`j_high = (tree as u64) << 32` for forests,
    /// `0` for flat streams).
    #[inline]
    pub const fn reader(self, lane: u64, n: u64, j_high: u64) -> LaneReader {
        LaneReader {
            key: self.key(),
            lane: self.lane_word(lane),
            n,
            slot: self.slot,
            j_high,
            block_idx: 0,
            pos: 4,
            buf: [0; 4],
        }
    }
}

/// Allocation-free lazy buffered reader for one Philox `(lane, n, j_high)` stream.
#[derive(Debug, Clone)]
pub struct LaneReader {
    key: [u64; 2],
    lane: u64,
    n: u64,
    slot: u64,
    j_high: u64,
    block_idx: u64,
    pos: usize,
    buf: [u64; 4],
}

impl LaneReader {
    #[inline]
    pub fn next_word(&mut self) -> u64 {
        if self.pos >= 4 {
            let j = self.j_high | self.block_idx;
            self.buf = philox4x64([j, self.lane, self.n, self.slot], self.key);
            self.block_idx += 1;
            self.pos = 0;
        }
        let w = self.buf[self.pos];
        self.pos += 1;
        w
    }

    #[inline]
    pub fn next_u01(&mut self) -> f64 {
        u01(self.next_word())
    }

    #[inline]
    pub fn next_u01_open(&mut self) -> f64 {
        u01_open(self.next_word())
    }

    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        normal(self.next_word())
    }

    /// Exponential draw with rate `rate > 0`: `-ln(U) / rate` using `libm::log`
    /// for cross-platform bit-exactness. Returns `0.0` for non-positive or
    /// non-finite rates.
    #[inline]
    pub fn next_exponential(&mut self, rate: f64) -> f64 {
        if !(rate.is_finite() && rate > 0.0) {
            return 0.0;
        }
        -libm::log(self.next_u01_open()) / rate
    }

    /// Poisson(`rate`) draw via Knuth's exact product algorithm for `rate <= 30`
    /// and Hoermann's PTRS transformed-rejection algorithm for `rate > 30`
    /// (pure integer + `libm::{exp, log, lgamma}`, cross-OS bit-exact).
    ///
    /// Non-positive or NaN rates return `0`; extreme rates past `1e12` clamp to
    /// the nearest `u64` expectation so extreme boosting weights cannot loop.
    pub fn next_poisson(&mut self, rate: f64) -> u64 {
        if !(rate.is_finite() && rate > 0.0) {
            return 0;
        }
        if rate <= 30.0 {
            let limit = libm::exp(-rate);
            let mut prod = 1.0;
            let mut k = 0u64;
            loop {
                prod *= self.next_u01_open();
                if prod <= limit {
                    return k;
                }
                k += 1;
            }
        }
        if rate > 1e12 {
            return rate.min(u64::MAX as f64) as u64;
        }
        // Hoermann (1993) Algorithm PTRS.
        let smu = rate.sqrt();
        let b = 0.931 + 2.53 * smu;
        let a = -0.059 + 0.024_83 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        let log_rate = libm::log(rate);
        loop {
            let u = self.next_u01() - 0.5;
            let v = self.next_u01_open();
            let us = 0.5 - u.abs();
            let k_f = ((2.0 * a / us + b) * u + rate + 0.43).floor();
            if k_f < 0.0 {
                continue;
            }
            if us >= 0.07 && v <= vr {
                #[cfg(test)]
                SQUEEZED.with(|c| {
                    c.set(c.get() + 1);
                });
                return k_f as u64;
            }
            if us < 0.013 && v > us {
                #[cfg(test)]
                REJECTED.with(|c| {
                    c.set(c.get() + 1);
                });
                continue;
            }
            let lhs = libm::log(v * inv_alpha / (a / (us * us) + b));
            let rhs = -rate + k_f * log_rate - libm::lgamma(k_f + 1.0);
            if lhs <= rhs {
                return k_f as u64;
            }
        }
    }

    /// Sample `m` distinct indices in `0..n` uniformly without replacement via
    /// partial Fisher-Yates using [`below`], returned in strictly increasing
    /// order. When `m >= n`, returns `0..n` without consuming words.
    pub fn sample_without_replacement(&mut self, n: usize, m: usize) -> Vec<u32> {
        if m == 0 || n == 0 {
            return Vec::new();
        }
        if m >= n {
            return (0..n as u32).collect();
        }
        let mut pool: Vec<u32> = (0..n as u32).collect();
        for i in 0..m {
            let offset = below(self.next_word(), n - i);
            pool.swap(i, i + offset);
        }
        pool.truncate(m);
        pool.sort_unstable();
        pool
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox4x64_matches_random123_kat_vectors() {
        // Random123 kat_vectors for Philox4x64-10: zeros, all-ones, pi digits.
        let kats: [([u64; 4], [u64; 2], [u64; 4]); 3] = [
            (
                [0, 0, 0, 0],
                [0, 0],
                [
                    0x1655_4D9E_CA36_314C,
                    0xDB20_FE9D_672D_0FDC,
                    0xD7E7_72CE_E186_176B,
                    0x7E68_B68A_EC7B_A23B,
                ],
            ),
            (
                [u64::MAX; 4],
                [u64::MAX; 2],
                [
                    0x87B0_92C3_013F_E90B,
                    0x438C_3C67_BE8D_0224,
                    0x9CC7_D7C6_9CD7_77B6,
                    0xA09C_AEBF_594F_0BA0,
                ],
            ),
            (
                [
                    0x243F_6A88_85A3_08D3,
                    0x1319_8A2E_0370_7344,
                    0xA409_3822_299F_31D0,
                    0x082E_FA98_EC4E_6C89,
                ],
                [0x4528_21E6_38D0_1377, 0xBE54_66CF_34E9_0C6C],
                [
                    0xA528_F454_03E6_1D95,
                    0x38C7_2DBD_566E_9788,
                    0xA5A1_610E_72FD_18B5,
                    0x57BD_43B5_E52B_7FE6,
                ],
            ),
        ];
        for (ctr, key, want) in kats {
            assert_eq!(philox4x64(ctr, key), want);
        }
    }

    #[test]
    fn word_conversions_stay_in_bounds() {
        assert_eq!(u01(0), 0.0);
        let u_max = u01(u64::MAX);
        assert!(u_max < 1.0 && u_max == 1.0 - TWO_M53);

        let o_min = u01_open(0);
        let o_max = u01_open(u64::MAX);
        assert!(o_min > 0.0 && o_min == TWO_M53);
        assert!(o_max < 1.0 && o_max == 1.0 - TWO_M53);

        for k in [1usize, 2, 5, 7, 100] {
            assert_eq!(below(0, k), 0);
            assert_eq!(below(u64::MAX, k), k - 1);
        }
    }

    #[test]
    fn ppnd16_matches_exact_normal_quantiles_across_all_branches() {
        // Central branch (|p - 0.5| <= 0.425), intermediate tail (r <= 5),
        // and extreme tail (r > 5, p < exp(-25) ~ 1.38e-11).
        assert_eq!(ppnd16(0.5), 0.0);
        let cases = [
            (0.25, -0.674_489_750_196_081_7),
            (0.75, 0.674_489_750_196_081_7),
            (0.975, 1.959_963_984_540_054),
            (0.025, -1.959_963_984_540_054),
            (0.001, -3.090_232_306_167_813),
            (0.999, 3.090_232_306_167_813),
            (1e-12, -7.034_483_825_301_131),
            (1.0 - 1e-12, 7.034_486_910_047_835),
        ];
        for (p, want) in cases {
            let got = ppnd16(p);
            assert!(
                (got - want).abs() < 1e-12,
                "ppnd16({p}) = {got}, expected {want}"
            );
        }
        // Antisymmetry on exact dyadic points.
        for shift in [1u64, 17, 1023, 1 << 40] {
            let p = (shift as f64) * TWO_M53;
            let q = 1.0 - p;
            assert_eq!(ppnd16(p), -ppnd16(q));
        }
    }

    #[test]
    fn lane_reader_matches_direct_word_indexing() {
        let s = DrawStream::new(42, 0x9c36_b920_8d67_1c14, 7);
        let mut r = s.reader(LANE_POLICY_NORMAL, 13, 0);
        for i in 0..17u64 {
            assert_eq!(r.next_word(), s.word(i, LANE_POLICY_NORMAL, 13));
        }
        let tree = 5u64;
        let mut tr = s.reader(LANE_RCF_CUT, 9, tree << 32);
        for b in 0..3u64 {
            let blk = s.block((tree << 32) | b, LANE_RCF_CUT, 9);
            for w in blk {
                assert_eq!(tr.next_word(), w);
            }
        }
    }

    /// A child's blocks against `numpy.random.Philox` at the counter
    /// `[j, 6 + 256 child, n, slot]`, the child's id above the lane tag, a
    /// target's prefix in `j` or none; and child 0 is the stream itself.
    #[test]
    fn a_child_streams_blocks_are_numpys_at_its_counter() {
        let s = DrawStream::new(42, 17, 3);
        let kats = [
            (
                0,
                2,
                [
                    0xb4a4_0279_4047_19b9,
                    0x439e_06aa_cecc_3f29,
                    0x46af_bf08_38cf_237f,
                    0x4fa7_0fdb_07ba_455f,
                ],
            ),
            (
                1,
                2,
                [
                    0x46b6_eddc_4783_0ace,
                    0x6488_eff6_d1cf_4863,
                    0x4d33_2271_397f_4232,
                    0x2876_ec1c_0847_80da,
                ],
            ),
            (
                70_000,
                (3 << 32) | 2,
                [
                    0x76b2_2761_bf8c_0db4,
                    0xc106_d928_03b2_b030,
                    0x71c3_bd45_8b21_f2e8,
                    0xc468_f8bf_da08_85f9,
                ],
            ),
        ];
        for (child, j, want) in kats {
            let c = s.child(child);
            assert_eq!(c.block(j, LANE_HAT_BOOTSTRAP, 5), want, "child {child}");
            let mut r = c.reader(LANE_HAT_BOOTSTRAP, 5, j & !0xffff_ffff);
            let read: Vec<u64> = (0..12).map(|_| r.next_word()).collect();
            assert_eq!(read[8..], want, "child {child}: its reader");
        }
        assert_eq!(s.child(0), s);
    }

    /// No two of a parent and its children share a block: every (child,
    /// lane, row, target prefix, block) has a counter of its own, at the
    /// ends of each word's range too, and so a block of its own.
    #[test]
    fn child_streams_share_no_block_with_the_parent_or_each_other() {
        let s = DrawStream::new(9, 11, 13);
        let children = [0, 1, 2, 3, 255, 256, 257, 1 << 32, MAX_CHILD_STREAM];
        let mut counters = std::collections::HashSet::new();
        let mut blocks = std::collections::HashSet::new();
        let mut count = 0;
        for child in children {
            let c = s.child(child);
            for lane in 0..=LANE_FM_LATENT {
                for n in [0, 1, 6, 256, 1536, u64::MAX] {
                    for target in [0u64, 1, 6, u64::from(u32::MAX)] {
                        for b in [0u64, 1, 6, u64::from(u32::MAX)] {
                            let j = (target << 32) | b;
                            counters.insert([j, c.lane_word(lane), n, c.slot]);
                            blocks.insert(c.block(j, lane, n));
                            count += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(counters.len(), count);
        assert_eq!(blocks.len(), count);
    }

    /// Sibling streams' `Poisson(1)` draws at the same rows are uncorrelated:
    /// each pair's correlation over 4,000 rows is within 5 of its standard
    /// errors, `1 / sqrt(n)`, of 0.
    #[test]
    fn sibling_streams_draw_uncorrelated_counts() {
        let s = DrawStream::new(3, 0, 0);
        let n = 4_000u64;
        let draws: Vec<Vec<f64>> = (0..8)
            .map(|c| {
                (0..n)
                    .map(|i| {
                        s.child(c)
                            .reader(LANE_HAT_BOOTSTRAP, i, 0)
                            .next_poisson(1.0) as f64
                    })
                    .collect()
            })
            .collect();
        for a in 0..draws.len() {
            for b in 0..a {
                // Mean and variance 1, exactly.
                let r = draws[a]
                    .iter()
                    .zip(&draws[b])
                    .map(|(x, y)| (x - 1.0) * (y - 1.0))
                    .sum::<f64>()
                    / n as f64;
                assert!(r.abs() < 5.0 / (n as f64).sqrt(), "{a} and {b}: {r}");
            }
        }
    }

    #[test]
    fn poisson_draws_pass_mean_variance_and_chi_square_gof() {
        // Tier 1 goodness-of-fit across Knuth (<= 30), algorithm boundary
        // (29.9 <-> 30.1), and Hoermann PTRS (> 30).
        let stream = DrawStream::new(2026_0615, 0x1111_2222, 0);
        let n_draws = 20_000usize;
        for (idx, &lam) in [0.5_f64, 1.0, 6.0, 29.9, 30.1, 100.0].iter().enumerate() {
            let mut reader = stream.reader(LANE_ARF_POISSON, idx as u64, 0);
            let mut sum = 0.0;
            let mut sum2 = 0.0;
            let max_k = (lam + 6.0 * lam.sqrt()).ceil() as usize + 6;
            let mut counts = vec![0usize; max_k + 1];
            for _ in 0..n_draws {
                let k = reader.next_poisson(lam) as usize;
                let kf = k as f64;
                sum += kf;
                sum2 += kf * kf;
                counts[k.min(max_k)] += 1;
            }
            let mean = sum / n_draws as f64;
            let var = (sum2 - sum * sum / n_draws as f64) / (n_draws - 1) as f64;
            let se_mean = (lam / n_draws as f64).sqrt();
            // Var(S^2) = (2 * lam^2 + lam) / N for Poisson(lam).
            let se_var = ((2.0 * lam * lam + lam) / n_draws as f64).sqrt();
            assert!(
                (mean - lam).abs() < 4.0 * se_mean,
                "lam={lam}: mean={mean}, se={se_mean}"
            );
            assert!(
                (var - lam).abs() < 4.5 * se_var,
                "lam={lam}: var={var}, se={se_var}"
            );

            // Pearson chi-square test merging low-expected tail bins (>= 10).
            let mut exp_bin = 0.0;
            let mut obs_bin = 0.0;
            let mut chi2 = 0.0;
            let mut bins = 0usize;
            let mut cum_p = 0.0;
            for (k, &obs) in counts.iter().enumerate() {
                let p = if k < max_k {
                    let pk = libm::exp(
                        -lam + (k as f64) * libm::log(lam) - libm::lgamma(k as f64 + 1.0),
                    );
                    cum_p += pk;
                    pk
                } else {
                    (1.0 - cum_p).max(0.0)
                };
                exp_bin += p * n_draws as f64;
                obs_bin += obs as f64;
                if exp_bin >= 10.0 {
                    let d = obs_bin - exp_bin;
                    chi2 += d * d / exp_bin;
                    bins += 1;
                    exp_bin = 0.0;
                    obs_bin = 0.0;
                }
            }
            if exp_bin > 0.0 {
                // Fold trailing partial bin into chi2 if >= 5, else ignore tiny tail.
                if exp_bin >= 5.0 {
                    let d = obs_bin - exp_bin;
                    chi2 += d * d / exp_bin;
                    bins += 1;
                }
            }
            let df = (bins.saturating_sub(1)) as f64;
            let p_val = crate::special::chi2_sf(chi2, df);
            assert!(
                p_val > 1e-3,
                "lam={lam}: chi2={chi2:.2} on df={df} gave p={p_val:.4e}"
            );
        }
        assert_eq!(stream.reader(LANE_ARF_POISSON, 0, 0).next_poisson(0.0), 0);
        assert_eq!(stream.reader(LANE_ARF_POISSON, 0, 0).next_poisson(-1.0), 0);
        assert_eq!(
            stream.reader(LANE_ARF_POISSON, 0, 0).next_poisson(f64::NAN),
            0
        );
    }

    #[test]
    fn exponential_draws_pass_ks_goodness_of_fit() {
        let stream = DrawStream::new(0xE123_4567, 99, 1);
        let n = 20_000usize;
        for (i, &rate) in [0.5_f64, 2.5].iter().enumerate() {
            let mut r = stream.reader(LANE_AMF_CUT, i as u64, 0);
            let mut vals = Vec::with_capacity(n);
            let mut sum = 0.0;
            for _ in 0..n {
                let x = r.next_exponential(rate);
                assert!(x > 0.0 && x.is_finite());
                vals.push(x);
                sum += x;
            }
            let mean = sum / n as f64;
            let expected_mean = 1.0 / rate;
            let se = expected_mean / (n as f64).sqrt();
            assert!((mean - expected_mean).abs() < 4.0 * se);
            vals.sort_by(f64::total_cmp);
            let mut d_max = 0.0_f64;
            for (idx, &x) in vals.iter().enumerate() {
                let cdf = 1.0 - libm::exp(-rate * x);
                let d1 = ((idx + 1) as f64 / n as f64 - cdf).abs();
                let d2 = (cdf - idx as f64 / n as f64).abs();
                d_max = d_max.max(d1.max(d2));
            }
            let crit = 1.95 / (n as f64).sqrt();
            assert!(d_max < crit, "rate={rate}: KS D={d_max:.5} >= {crit:.5}");
        }
    }

    #[test]
    fn sample_without_replacement_matches_exact_marginals_and_pairs() {
        let stream = DrawStream::new(0x50B5_ACE0, 7, 2);
        let (k, m, n) = (10usize, 4usize, 20_000usize);
        let mut single = [0usize; 10];
        let mut pair = [[0usize; 10]; 10];
        for i in 0..n {
            let mut r = stream.reader(LANE_ARF_SUBSPACE, i as u64, 0);
            let sub = r.sample_without_replacement(k, m);
            assert_eq!(sub.len(), m);
            assert!(sub.windows(2).all(|w| w[0] < w[1]));
            for &a in &sub {
                single[a as usize] += 1;
                for &b in &sub {
                    if a < b {
                        pair[a as usize][b as usize] += 1;
                    }
                }
            }
        }
        let p1 = m as f64 / k as f64;
        let se1 = (p1 * (1.0 - p1) / n as f64).sqrt();
        for (f, &c) in single.iter().enumerate() {
            let emp = c as f64 / n as f64;
            assert!((emp - p1).abs() < 4.0 * se1, "f={f}: emp={emp}, p1={p1}");
        }
        let p2 = (m * (m - 1)) as f64 / (k * (k - 1)) as f64;
        let se2 = (p2 * (1.0 - p2) / n as f64).sqrt();
        for (a, row) in pair.iter().enumerate() {
            for (b, &cnt) in row.iter().enumerate().skip(a + 1) {
                let emp = cnt as f64 / n as f64;
                assert!(
                    (emp - p2).abs() < 4.5 * se2,
                    "pair ({a},{b}): emp={emp}, p2={p2}"
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "philox/mutant_tests.rs"]
mod mutant_tests;
