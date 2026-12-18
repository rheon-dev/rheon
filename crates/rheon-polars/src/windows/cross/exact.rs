//! Exact weighted moments for the carried cross-sections: the sums
//! `S0 = sum w`, `S1 = sum w x`, `S2 = sum w x^2` and `V2 = sum w^2`, each
//! held exactly in a small superaccumulator, so a value taken out is taken
//! out exactly and the sums are the same number whatever order the values
//! came and went in.
//!
//! **Terms.** A double is `m 2^e` with `m` a 53-bit integer, so each term
//! is an integer times a power of two: `w x` is `m_w m_x 2^(e_w + e_x)`, a
//! product of at most 106 bits, and `w x^2` one of at most 159 bits. The
//! products are taken in integers (`u128`), not as a TwoProduct of doubles:
//! the integer product is exact for every pair of doubles, including where a
//! TwoProduct's error term falls below the least subnormal (a value near
//! `1e-200`, whose square underflows), and it needs no fused multiply-add,
//! which x86-64's baseline has not. A term that is not a finite number
//! never reaches the accumulator: a value or weight that is not usable
//! (`usable`, `usable_weight`) is screened out before it is added.
//!
//! **The accumulator.** A fixed-point number over the range every term can
//! reach (the inputs are within `1e100` and a weight at least `1e-100`, so
//! `w x^2` lies between `2^-2533` and `2^997`), as 32-bit digits each held
//! in an `i64` (Neal's small superaccumulator, "Fast exact summation using
//! small and large superaccumulators", 2015): a term adds to at most seven
//! digits with no carry, and the carries are taken only when the value is
//! read, or after `2^30` terms, well before a digit could overflow.
//!
//! **Reading.** The sums are read as integers ([`Big`]), and the variance's
//! numerator `S0 S2 - S1^2` and denominator `S0^2 - V2` (or `S0^2` under
//! `bias`) are each formed exactly. The mean `S1 / S0` and the variance
//! `N / D` are each the exact quotient of the two integers rounded once, to
//! nearest with ties to even ([`ratio`]): the double nearest the exact
//! value, and the same bits on every platform (integer arithmetic alone).
//! The deviation is the square root of the once-rounded variance, which
//! IEEE 754 rounds exactly (in the subnormal range, rounded once more).

/// The exponent of the least bit each sum can hold: every term's lowest set
/// bit is at or above it (a weight's at `2^-385`, a value's at `2^-1074`).
const LO_S0: i32 = -416;
const LO_S1: i32 = -1472;
const LO_S2: i32 = -2560;
const LO_V2: i32 = -800;
/// One past the exponent of the largest sum: a term is below `2^333` (`w`),
/// `2^665` (`w x`, `w^2`) or `2^997` (`w x^2`), and `2^32` of them sum below
/// 32 more bits.
const HI_S0: i32 = 366;
const HI_S1: i32 = 698;
const HI_S2: i32 = 1030;
const HI_V2: i32 = 698;

/// Terms between two carries: each adds less than `2^32` to a digit, which
/// an `i64` holds `2^31` of.
const CARRY_EVERY: u32 = 1 << 30;

/// A double as `(negative, m, e)` with `x = (-1)^negative m 2^e`, `m` below
/// `2^53`; `m` is 0 for a zero.
#[inline]
fn parts(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let neg = bits >> 63 != 0;
    let field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if field == 0 {
        (neg, frac, -1074)
    } else {
        (neg, frac | (1u64 << 52), field - 1075)
    }
}

/// `p m` for a product `p` of at most 128 bits and `m` of at most 64, as
/// three 64-bit words, low first.
#[inline]
fn mul_wide(p: u128, m: u64) -> [u64; 3] {
    let lo = u128::from(p as u64) * u128::from(m);
    let hi = u128::from((p >> 64) as u64) * u128::from(m);
    let mid = (lo >> 64) + u128::from(hi as u64);
    [lo as u64, mid as u64, ((mid >> 64) + (hi >> 64)) as u64]
}

/// One exact sum: a fixed-point number of 32-bit digits from `2^lo` up,
/// each digit carried in an `i64`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ExactSum {
    lo: i32,
    digits: Vec<i64>,
    adds: u32,
}

impl ExactSum {
    fn new(lo: i32, hi: i32) -> Self {
        debug_assert_eq!(lo.rem_euclid(32), 0);
        // Two digits above the largest magnitude, so the top digit after a
        // carry holds the sign alone.
        let n = ((hi - lo) as usize).div_ceil(32) + 2;
        Self {
            lo,
            digits: vec![0; n],
            adds: 0,
        }
    }

    /// Add `(-1)^neg m 2^e`, `m` of at most 192 bits as three words.
    #[inline]
    fn add(&mut self, neg: bool, m: [u64; 3], e: i32) {
        if m == [0; 3] {
            return;
        }
        let off = e - self.lo;
        debug_assert!(off >= 0, "a term below the sum's least bit");
        let (c, r) = ((off / 32) as usize, (off % 32) as u32);
        // `m` as six 32-bit limbs, then shifted up by `r` into seven digits.
        let limbs = [
            m[0] as u32,
            (m[0] >> 32) as u32,
            m[1] as u32,
            (m[1] >> 32) as u32,
            m[2] as u32,
            (m[2] >> 32) as u32,
        ];
        let mut below = 0u32;
        for (k, &limb) in limbs.iter().chain(&[0]).enumerate() {
            let wide = (u64::from(limb) << 32) | u64::from(below);
            let d = ((wide >> (32 - r)) & 0xffff_ffff) as i64;
            below = limb;
            if d != 0 {
                let slot = &mut self.digits[c + k];
                if neg {
                    *slot -= d;
                } else {
                    *slot += d;
                }
            }
        }
        self.adds += 1;
        if self.adds >= CARRY_EVERY {
            carry(&mut self.digits);
            self.adds = 0;
        }
    }

    /// The sum's value, exactly.
    pub(super) fn value(&self) -> Big {
        let mut d = self.digits.clone();
        carry(&mut d);
        let neg = d.last().is_some_and(|&t| t < 0);
        if neg {
            for x in &mut d {
                *x = -*x;
            }
            carry(&mut d);
        }
        debug_assert!(d.last().is_some_and(|&t| (0..1 << 32).contains(&t)));
        Big::of(
            neg,
            d.iter().map(|&x| x as u32).collect(),
            i64::from(self.lo),
        )
    }

    fn clear(&mut self) {
        self.digits.fill(0);
        self.adds = 0;
    }
}

/// Take every digit's carry up, the top digit keeping the sign: each digit
/// below the top ends in `[0, 2^32)`.
fn carry(d: &mut [i64]) {
    let n = d.len();
    for i in 0..n - 1 {
        let c = d[i] >> 32;
        d[i] -= c << 32;
        d[i + 1] += c;
    }
}

/// An exact number: `(-1)^neg mag 2^exp`, `mag` in 32-bit limbs, low first,
/// with no zero limb at either end; zero has none.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Big {
    neg: bool,
    mag: Vec<u32>,
    exp: i64,
}

impl Big {
    fn of(neg: bool, mut mag: Vec<u32>, mut exp: i64) -> Self {
        while mag.last() == Some(&0) {
            mag.pop();
        }
        let low = mag.iter().take_while(|&&l| l == 0).count();
        if low > 0 {
            mag.drain(..low);
            exp += 32 * low as i64;
        }
        let neg = neg && !mag.is_empty();
        Self { neg, mag, exp }
    }

    /// A whole number.
    pub(super) fn int(n: u64) -> Self {
        Self::of(false, vec![n as u32, (n >> 32) as u32], 0)
    }

    pub(super) fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }

    pub(super) fn is_negative(&self) -> bool {
        self.neg
    }

    pub(super) fn mul(&self, o: &Self) -> Self {
        if self.is_zero() || o.is_zero() {
            return Self::of(false, Vec::new(), 0);
        }
        let mut out = vec![0u32; self.mag.len() + o.mag.len()];
        for (i, &a) in self.mag.iter().enumerate() {
            let mut c = 0u64;
            for (j, &b) in o.mag.iter().enumerate() {
                let t = u64::from(a) * u64::from(b) + u64::from(out[i + j]) + c;
                out[i + j] = t as u32;
                c = t >> 32;
            }
            out[i + o.mag.len()] = c as u32;
        }
        Self::of(self.neg != o.neg, out, self.exp + o.exp)
    }

    /// `self - o`. Both exponents are whole limbs apart: every sum starts at
    /// a multiple of 32, and so does every product of two.
    pub(super) fn sub(&self, o: &Self) -> Self {
        let neg_o = Self {
            neg: !o.neg && !o.is_zero(),
            ..o.clone()
        };
        self.add(&neg_o)
    }

    fn add(&self, o: &Self) -> Self {
        if o.is_zero() {
            return self.clone();
        }
        if self.is_zero() {
            return o.clone();
        }
        debug_assert_eq!((self.exp - o.exp).rem_euclid(32), 0);
        let base = self.exp.min(o.exp);
        let at = |b: &Self| ((b.exp - base) / 32) as usize;
        let len = (at(self) + self.mag.len()).max(at(o) + o.mag.len()) + 1;
        let spread = |b: &Self| {
            let mut v = vec![0u32; len];
            v[at(b)..at(b) + b.mag.len()].copy_from_slice(&b.mag);
            v
        };
        let (a, b) = (spread(self), spread(o));
        if self.neg == o.neg {
            let mut out = vec![0u32; len];
            let mut c = 0u64;
            for k in 0..len {
                let t = u64::from(a[k]) + u64::from(b[k]) + c;
                out[k] = t as u32;
                c = t >> 32;
            }
            return Self::of(self.neg, out, base);
        }
        // Opposite signs: the larger magnitude less the smaller, its sign.
        let a_big = a.iter().rev().cmp(b.iter().rev()) != std::cmp::Ordering::Less;
        let (hi, lo, neg) = if a_big {
            (&a, &b, self.neg)
        } else {
            (&b, &a, o.neg)
        };
        let mut out = vec![0u32; len];
        let mut borrow = 0i64;
        for k in 0..len {
            let mut t = i64::from(hi[k]) - i64::from(lo[k]) - borrow;
            borrow = i64::from(t < 0);
            if t < 0 {
                t += 1 << 32;
            }
            out[k] = t as u32;
        }
        Self::of(neg, out, base)
    }

    /// The bits of `mag` from `from` up, `count` of them (at most 64).
    #[cfg(test)]
    fn bits(&self, from: u64, count: u32) -> u64 {
        let mut v = 0u64;
        for i in 0..count {
            let b = from + u64::from(i);
            let (l, s) = ((b / 32) as usize, b % 32);
            if l < self.mag.len() && (self.mag[l] >> s) & 1 == 1 {
                v |= 1 << i;
            }
        }
        v
    }

    fn bit_len(&self) -> u64 {
        match self.mag.last() {
            None => 0,
            Some(&top) => 32 * (self.mag.len() as u64 - 1) + u64::from(32 - top.leading_zeros()),
        }
    }

    /// Rounded once to 53 bits, to nearest with ties to even, with an
    /// exponent of any size: `(negative, m, e)`, the value `m 2^e`.
    #[cfg(test)]
    pub(super) fn round(&self) -> (bool, u64, i64) {
        let len = self.bit_len();
        if len <= 53 {
            return (self.neg, self.bits(0, len as u32), self.exp);
        }
        let shift = len - 53;
        let mut m = self.bits(shift, 53);
        let half = self.bits(shift - 1, 1) == 1;
        // Any bit below the rounding bit: the limbs wholly below, and the
        // rest of the limb the bit is in.
        let below = shift - 1;
        let whole = (below / 32) as usize;
        let sticky = self.mag[..whole.min(self.mag.len())]
            .iter()
            .any(|&l| l != 0)
            || self.bits(32 * whole as u64, (below % 32) as u32) != 0;
        let mut e = self.exp + shift as i64;
        if half && (sticky || m & 1 == 1) {
            m += 1;
            if m == 1 << 53 {
                m >>= 1;
                e += 1;
            }
        }
        (self.neg, m, e)
    }
}

/// `2^e` for `e` in `[-1022, 1023]`, built from its bits.
fn pow2(e: i64) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `v 2^e` for a normal `v`: exact where the result is a normal double,
/// rounded once more where it is subnormal, 0 or infinite past the range.
fn scaled(v: f64, e: i64) -> f64 {
    let mut v = v;
    let mut e = e;
    while e > 1000 {
        v *= pow2(1000);
        e -= 1000;
        if v.is_infinite() {
            return v;
        }
    }
    while e < -1000 {
        v *= pow2(-1000);
        e += 1000;
        if v == 0.0 {
            return v;
        }
    }
    v * pow2(e)
}

/// `v << k` for a whole number `v` in 32-bit limbs, low first.
fn shl(v: &[u32], k: u64) -> Vec<u32> {
    let (limbs, bits) = ((k / 32) as usize, (k % 32) as u32);
    let mut out = vec![0u32; limbs + v.len() + 1];
    for (i, &l) in v.iter().enumerate() {
        let wide = u64::from(l) << bits;
        out[limbs + i] |= wide as u32;
        out[limbs + i + 1] |= (wide >> 32) as u32;
    }
    out
}

/// The bits of a whole number of limbs.
fn len_of(v: &[u32]) -> u64 {
    match v.iter().rposition(|&l| l != 0) {
        None => 0,
        Some(top) => 32 * top as u64 + u64::from(32 - v[top].leading_zeros()),
    }
}

/// `floor(v / 2^s)`, for a quotient below 2^128.
fn top(v: &[u32], s: u64) -> u128 {
    let mut out = 0u128;
    for (i, &l) in v.iter().enumerate() {
        let at = 32 * i as i64 - s as i64;
        if at >= 128 || at <= -32 {
            continue;
        }
        let l = u128::from(l);
        out |= if at >= 0 { l << at } else { l >> -at };
    }
    out
}

/// `v m` for a whole number `v` of limbs and `m` below 2^64.
fn times(v: &[u32], m: u64) -> Vec<u32> {
    let mut out = Vec::with_capacity(v.len() + 3);
    let mut c = 0u128;
    for &l in v {
        let t = u128::from(l) * u128::from(m) + c;
        out.push(t as u32);
        c = t >> 32;
    }
    while c != 0 {
        out.push(c as u32);
        c >>= 32;
    }
    out
}

/// The order of two whole numbers of limbs.
fn order(a: &[u32], b: &[u32]) -> std::cmp::Ordering {
    let (la, lb) = (len_of(a), len_of(b));
    if la != lb {
        return la.cmp(&lb);
    }
    let n = la.div_ceil(32) as usize;
    a[..n].iter().rev().cmp(b[..n].iter().rev())
}

/// `a - b` for `a >= b`.
fn minus(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0u64;
    for (i, &x) in a.iter().enumerate() {
        let y = u64::from(b.get(i).copied().unwrap_or(0));
        let t = u64::from(x).wrapping_sub(y).wrapping_sub(borrow);
        out.push(t as u32);
        borrow = u64::from(t >> 63 != 0);
    }
    debug_assert_eq!(borrow, 0);
    out
}

/// The bits a quotient is taken to, past a double's 53: the rounding bit
/// and room to spare.
const QUOTIENT_BITS: u64 = 58;

/// `|a| / |b|`, exactly, as its whole part `q` of `QUOTIENT_BITS + 1` or
/// `+ 2` bits and whether a fraction is left: the value `(q + f) 2^e`, `f`
/// in `[0, 1)` and above 0 exactly where the flag says so. The quotient of
/// the two numbers' leading bits, within a few units of the whole part,
/// then corrected to it by the exact remainder.
fn divide(a: &Big, b: &Big) -> (u128, i64, bool) {
    let (la, lb) = (a.bit_len(), b.bit_len());
    // `a 2^k / b` lies in `(2^58, 2^60)`, or `a / (b 2^-k)` where `k < 0`.
    let k = QUOTIENT_BITS as i64 + 1 + lb as i64 - la as i64;
    let (num, den) = if k >= 0 {
        (shl(&a.mag, k as u64), b.mag.clone())
    } else {
        (a.mag.clone(), shl(&b.mag, k.unsigned_abs()))
    };
    // The leading 64 bits of `den` and the bits of `num` from the same
    // place, at most 124: a quotient within a few units of the true one.
    let s = len_of(&den).saturating_sub(64);
    let q = top(&num, s) / top(&den, s);
    let mut q = u64::try_from(q).expect("a quotient below 2^61");
    let mut p = times(&den, q);
    while order(&p, &num) == std::cmp::Ordering::Greater {
        p = minus(&p, &den);
        q -= 1;
    }
    let mut r = minus(&num, &p);
    while order(&r, &den) != std::cmp::Ordering::Less {
        r = minus(&r, &den);
        q += 1;
    }
    debug_assert!(q >> QUOTIENT_BITS != 0 && q >> (QUOTIENT_BITS + 2) == 0);
    (u128::from(q), a.exp - b.exp - k, r.iter().any(|&l| l != 0))
}

/// `(q + f) 2^e` (see [`divide`]) rounded once, to nearest with ties to
/// even, to `bits(m)` significant bits, where `bits` is given the exponent
/// of the leading bit: `(m, e)`, the value `m 2^e`.
fn rounded(q: u128, e: i64, frac: bool, bits: impl Fn(i64) -> i64) -> (u64, i64) {
    let len = 128 - i64::from(q.leading_zeros());
    let keep = bits(e + len - 1);
    let drop = len - keep;
    debug_assert!(drop >= 2);
    let below = |n: i64| -> u128 {
        if n >= 128 {
            q
        } else if n <= 0 {
            0
        } else {
            q & ((1u128 << n) - 1)
        }
    };
    let m = if drop >= 128 { 0 } else { q >> drop };
    let half = drop <= 128 && (q >> (drop - 1)) & 1 == 1;
    let sticky = frac || below(drop - 1) != 0;
    let m = if half && (sticky || m & 1 == 1) {
        m + 1
    } else {
        m
    };
    (m as u64, e + drop)
}

/// `a / b` as a double, rounded once: NaN where `b` is zero. The quotient
/// is taken exactly and rounded at the double's last bit, a subnormal's
/// included.
pub(super) fn ratio(a: &Big, b: &Big) -> f64 {
    if b.is_zero() {
        return f64::NAN;
    }
    if a.is_zero() {
        return 0.0;
    }
    let (q, e, frac) = divide(a, b);
    // 53 bits from a leading bit of 2^-1022 up; below it, the bits down to
    // 2^-1074, a subnormal's last.
    let (m, e) = rounded(q, e, frac, |lead| 53 - (-1022 - lead).max(0));
    let v = scaled(m as f64, e);
    if a.neg != b.neg { -v } else { v }
}

/// The square root of `a / b`, for `a / b` at least 0: the root of the
/// quotient rounded once to 53 bits with an exponent of any size, so a
/// quotient below the least double still has its root, and one in the
/// doubles' range has the root of that double, `sqrt(a / b)` as the double
/// `a / b` gives it.
fn sqrt_ratio(a: &Big, b: &Big) -> f64 {
    if b.is_zero() {
        return f64::NAN;
    }
    if a.is_zero() {
        return 0.0;
    }
    let (q, e, frac) = divide(a, b);
    let (m, e) = rounded(q, e, frac, |_| 53);
    let odd = e.rem_euclid(2);
    // `m 2^odd` is below 2^54, exact as a double.
    scaled(((m << odd) as f64).sqrt(), (e - odd) / 2)
}

/// The four sums an operator reads, as its statistic needs them: `S1` for
/// a mean, all four for a standard deviation; `S0` and `V2` only where the
/// operator has a weight (else each is the count of values).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Sums {
    s0: Option<ExactSum>,
    s1: ExactSum,
    s2: Option<ExactSum>,
    v2: Option<ExactSum>,
    /// The values held.
    n: u64,
}

impl Sums {
    pub(super) fn new(weighted: bool, second: bool) -> Self {
        Self {
            s0: weighted.then(|| ExactSum::new(LO_S0, HI_S0)),
            s1: ExactSum::new(LO_S1, HI_S1),
            s2: second.then(|| ExactSum::new(LO_S2, HI_S2)),
            v2: (weighted && second).then(|| ExactSum::new(LO_V2, HI_V2)),
            n: 0,
        }
    }

    /// Add (`out` false) or take out the value `x` of weight `w`, both
    /// usable, `w` above 0.
    #[inline]
    pub(super) fn put(&mut self, x: f64, w: f64, out: bool) {
        if out {
            self.n -= 1;
        } else {
            self.n += 1;
        }
        let (nx, mx, ex) = parts(x);
        let (_, mw, ew) = parts(w);
        if let Some(s0) = &mut self.s0 {
            s0.add(out, [mw, 0, 0], ew);
        }
        if let Some(v2) = &mut self.v2 {
            let p = u128::from(mw) * u128::from(mw);
            v2.add(out, [p as u64, (p >> 64) as u64, 0], 2 * ew);
        }
        let wx = u128::from(mw) * u128::from(mx);
        self.s1
            .add(out != nx, [wx as u64, (wx >> 64) as u64, 0], ew + ex);
        if let Some(s2) = &mut self.s2 {
            s2.add(out, mul_wide(wx, mx), ew + 2 * ex);
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> u64 {
        self.n
    }

    /// The bytes the sums hold, for [`Self::new`]'s arguments.
    pub(super) fn bytes(weighted: bool, second: bool) -> u64 {
        let digits = |lo: i32, hi: i32| ((hi - lo) as u64).div_ceil(32) + 2;
        8 * (digits(LO_S1, HI_S1)
            + if weighted { digits(LO_S0, HI_S0) } else { 0 }
            + if second { digits(LO_S2, HI_S2) } else { 0 }
            + if weighted && second {
                digits(LO_V2, HI_V2)
            } else {
                0
            })
    }

    pub(super) fn clear(&mut self) {
        for s in [&mut self.s0, &mut self.s2, &mut self.v2]
            .into_iter()
            .flatten()
        {
            s.clear();
        }
        self.s1.clear();
        self.n = 0;
    }

    fn s0(&self) -> Big {
        self.s0
            .as_ref()
            .map_or_else(|| Big::int(self.n), ExactSum::value)
    }

    /// The weighted mean `S1 / S0`.
    pub(super) fn mean(&self) -> f64 {
        ratio(&self.s1.value(), &self.s0())
    }

    /// The weighted variance's numerator and denominator, exactly:
    /// `S0 S2 - S1^2` over `S0^2 - V2`, or over `S0^2` under `bias`. `None`
    /// where the denominator is not above 0.
    fn var_parts(&self, bias: bool) -> Option<(Big, Big)> {
        let s0 = self.s0();
        let s1 = self.s1.value();
        let s2 = self.s2.as_ref().expect("a deviation's sums").value();
        let num = s0.mul(&s2).sub(&s1.mul(&s1));
        let sq = s0.mul(&s0);
        let den = if bias {
            sq
        } else {
            let v2 = self
                .v2
                .as_ref()
                .map_or_else(|| Big::int(self.n), ExactSum::value);
            sq.sub(&v2)
        };
        if den.is_zero() || den.is_negative() {
            return None;
        }
        // Exactly at least 0 (Cauchy-Schwarz) for any input.
        debug_assert!(!num.is_negative());
        Some((num, den))
    }

    /// The weighted variance; NaN where its denominator is not above 0.
    #[cfg(test)]
    pub(super) fn var(&self, bias: bool) -> f64 {
        self.var_parts(bias)
            .map_or(f64::NAN, |(n, d)| ratio(&n, &d))
    }

    /// The weighted standard deviation, the root of [`Self::var`] taken
    /// before the exponent is fitted to a double.
    pub(super) fn std(&self, bias: bool) -> f64 {
        self.var_parts(bias)
            .map_or(f64::NAN, |(n, d)| sqrt_ratio(&n, &d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An exact rational `p / 2^k` of `i128`s, for values whose sums fit.
    fn dyadic(x: f64, k: i32) -> i128 {
        let v = x * 2f64.powi(k);
        assert_eq!(v.fract(), 0.0, "{x} is not a multiple of 2^-{k}");
        v as i128
    }

    /// The sums of values that are multiples of `2^-10` and weights of
    /// `2^-4`, against `i128` arithmetic on the same numbers: the mean and
    /// the variance each a correctly rounded ratio of two exact integers.
    #[test]
    fn the_sums_are_the_exact_sums_of_dyadic_values() {
        let mut s = 11u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as i64
        };
        let mut rows: Vec<(f64, f64)> = Vec::new();
        let mut sums = Sums::new(true, true);
        for i in 0..400 {
            let x = (next() % 2_000_000 - 1_000_000) as f64 / 1024.0;
            let w = (1 + next() % 64) as f64 / 16.0;
            sums.put(x, w, false);
            rows.push((x, w));
            // Take some back out, out of order.
            if i % 7 == 3 {
                let (x, w) = rows.remove((next() as usize) % rows.len());
                sums.put(x, w, true);
            }
        }
        let (mut s0, mut s1, mut s2, mut v2) = (0i128, 0i128, 0i128, 0i128);
        for &(x, w) in &rows {
            let (x, w) = (dyadic(x, 10), dyadic(w, 4));
            s0 += w;
            s1 += w * x;
            s2 += w * x * x;
            v2 += w * w;
        }
        assert_eq!(sums.len(), rows.len() as u64);
        // mean = (s1 / 2^14) / (s0 / 2^4): each integer is below 2^53, so
        // a double holds it and the division rounds once.
        let mean = (s1 as f64 / s0 as f64) / 1024.0;
        assert_eq!(sums.mean().to_bits(), mean.to_bits());
        let num = s0 * s2 - s1 * s1; // over 2^(4 + 24) * ... exact in i128
        let den = s0 * s0 - v2;
        // Both scale by powers of two only: num / 2^28, den / 2^8.
        let want = big_ratio(num, den) / 2f64.powi(20);
        assert_eq!(sums.var(false).to_bits(), want.to_bits());
        let want = big_ratio(num, s0 * s0) / 2f64.powi(20);
        assert_eq!(sums.var(true).to_bits(), want.to_bits());
    }

    /// `a / b` rounded once to a double (to nearest, ties to even): the
    /// definition the sums are read by. Long division a bit at a time, to
    /// 63 bits or more, then rounded with the remainder as the sticky bit;
    /// it shares no arithmetic with [`divide`]'s estimate and corrections.
    /// Rounding `a` and `b` to doubles first and dividing those rounds
    /// twice, which a numerator of 65 bits needs, and differs from the
    /// once-rounded quotient on about a quarter of such draws.
    fn big_ratio(a: i128, b: i128) -> f64 {
        let v = long_ratio(a.unsigned_abs(), b.unsigned_abs());
        if (a < 0) != (b < 0) { -v } else { v }
    }

    /// [`big_ratio`] of two magnitudes: `n / d`, `d > 0`, in the normal
    /// range of a double.
    fn long_ratio(n: u128, d: u128) -> f64 {
        assert!(d > 0);
        if n == 0 {
            return 0.0;
        }
        let (mut q, mut r) = (n / d, n % d);
        let mut e = 0i32;
        while q >> 62 == 0 {
            // `r < d`, so `2 r` is below `2 d`; compare before it could
            // overflow.
            let carry = r >= d - r;
            r = if carry { r - (d - r) } else { 2 * r };
            q = (q << 1) | u128::from(carry);
            e -= 1;
        }
        let len = 128 - q.leading_zeros() as i32;
        let drop = len - 53;
        let m = q >> drop;
        let half = (q >> (drop - 1)) & 1 == 1;
        let sticky = r != 0 || q & ((1u128 << (drop - 1)) - 1) != 0;
        let m = if half && (sticky || m & 1 == 1) {
            m + 1
        } else {
            m
        };
        (m as f64) * 2f64.powi(e + drop)
    }

    /// The quotient of operands of up to 128 bits, where the divisor does
    /// not fit 64 bits and [`divide`]'s estimate from the leading bits is
    /// not the quotient, so its corrections run: against long division of
    /// the `u128` values, to the bit.
    #[test]
    fn a_quotient_of_wide_operands_is_rounded_once() {
        let mut s = 29u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let big = |n: u128| Big::of(false, (0..4).map(|i| (n >> (32 * i)) as u32).collect(), 0);
        let mut wide = 0;
        for i in 0..20_000u32 {
            let a = (u128::from(next()) << 64 | u128::from(next())) >> (i % 64);
            let b = ((u128::from(next()) << 64 | u128::from(next())) >> (i % 61 + 1)).max(1);
            if b >> 64 != 0 {
                wide += 1;
            }
            assert_eq!(
                ratio(&big(a), &big(b)).to_bits(),
                long_ratio(a, b).to_bits(),
                "{a} / {b}"
            );
        }
        assert!(wide > 5_000, "{wide}");
        // Quotients a unit either side of the estimate: a divisor of
        // 2^64 + 1 against numerators at and beside its multiples.
        let d = (1u128 << 64) + 1;
        for k in [1u128, 3, (1 << 58) - 1, 1 << 60] {
            for n in [k * d - 1, k * d, k * d + 1] {
                assert_eq!(
                    ratio(&big(n), &big(d)).to_bits(),
                    long_ratio(n, d).to_bits(),
                    "{n}"
                );
            }
        }
    }

    /// A quotient is rounded once: of two whole numbers below 2^53, the
    /// division of their doubles, which IEEE rounds once; scaled into the
    /// subnormals, the nearest multiple of 2^-1074 (ties to even), from
    /// whole-number division.
    #[test]
    fn a_quotient_is_rounded_once() {
        let mut s = 5u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s >> 11
        };
        for i in 0..20_000 {
            let (a, b) = (next() >> (i % 40), (next() >> (i % 37)).max(1));
            let big = |n: u64, e: i64| Big::of(false, vec![n as u32, (n >> 32) as u32], e);
            assert_eq!(
                ratio(&big(a, 0), &big(b, 0)).to_bits(),
                (a as f64 / b as f64).to_bits(),
                "{a} / {b}"
            );
            // a 2^-1100 / b, on the grid of 2^-1074: round(a / (b 2^26)).
            let den = u128::from(b) << 26;
            let (q, r) = (u128::from(a) / den, u128::from(a) % den);
            let up = 2 * r > den || (2 * r == den && q & 1 == 1);
            // A multiple of 2^-1074 below 2^-1022 is that many subnormal units.
            let want = f64::from_bits((q + u128::from(up)) as u64);
            assert_eq!(
                ratio(&big(a, -1100), &big(b, 0)).to_bits(),
                want.to_bits(),
                "{a} 2^-1100 / {b}"
            );
        }
        // Ties to even at the last bit: (2^53 + 1) / 2 and (2^53 + 3) / 2.
        let two = Big::int(2);
        assert_eq!(ratio(&Big::int((1 << 53) + 1), &two), 2f64.powi(52));
        assert_eq!(ratio(&Big::int((1 << 53) + 3), &two), 2f64.powi(52) + 2.0);
        assert_eq!(ratio(&Big::int(3).sub(&Big::int(7)), &two), -2.0);
    }

    /// Terms whose squares underflow as doubles are held exactly: the
    /// deviation of `1e-170` and `3e-170` is `sqrt(2) 1e-170`, where a
    /// square in doubles is subnormal (`1e-340`) and a TwoProduct's error
    /// term is lost; and a variance below the least double still has its
    /// root.
    #[test]
    fn values_whose_squares_underflow_are_held_exactly() {
        let mut sums = Sums::new(false, true);
        sums.put(1e-170, 1.0, false);
        sums.put(3e-170, 1.0, false);
        let want = 2f64.sqrt() * 1e-170;
        let got = sums.std(false);
        assert!(((got - want) / want).abs() < 4e-16, "{got} against {want}");
        assert!(((sums.mean() - 2e-170) / 2e-170).abs() < 4e-16);
        // The variance itself, 2e-340, is below the least double: 0 as a
        // double, while its root is read from the exact ratio.
        assert_eq!(sums.var(false), 0.0);
        let mut sums = Sums::new(false, true);
        sums.put(1e-160, 1.0, false);
        sums.put(3e-160, 1.0, false);
        let got = sums.var(false);
        let want = 2e-320_f64;
        assert!(got > 0.0 && ((got - want) / want).abs() < 1e-3, "{got}");
    }

    /// Adding and taking out leaves exactly zero, at any magnitudes.
    #[test]
    fn a_value_taken_out_leaves_nothing() {
        let mut sums = Sums::new(true, true);
        let rows = [
            (1e100, 1e-100),
            (-3.5e-300, 7.0),
            (5e-324, 1e100),
            (-1e100, 1e100),
            (0.1, 0.3),
        ];
        for &(x, w) in &rows {
            sums.put(x, w, false);
        }
        for &(x, w) in rows.iter().rev() {
            sums.put(x, w, true);
        }
        assert_eq!(sums, {
            let mut s = Sums::new(true, true);
            // The digits are back to zero; `adds` counts the terms.
            s.s0.as_mut().unwrap().adds = 10;
            s.s1.adds = 10;
            s.s2.as_mut().unwrap().adds = 10;
            s.v2.as_mut().unwrap().adds = 10;
            s
        });
        assert!(sums.s1.value().is_zero() && sums.s2.as_ref().unwrap().value().is_zero());
    }

    /// Rounding at the halfway point goes to the even neighbour, and any
    /// bit below it rounds up.
    #[test]
    fn a_big_rounds_to_nearest_even() {
        // 2^53 + 1: halfway between 2^53 and 2^53 + 2: to 2^53.
        let b = Big::int((1 << 53) + 1);
        assert_eq!(b.round(), (false, 1 << 52, 1));
        // 2^53 + 3: halfway between 2^53 + 2 and 2^53 + 4: to + 4.
        let b = Big::int((1 << 53) + 3);
        assert_eq!(b.round(), (false, (1 << 52) + 2, 1));
        // 2^54 + 3: 3/4 of the way: up.
        let b = Big::int((1 << 54) + 3);
        assert_eq!(b.round(), (false, (1 << 52) + 1, 2));
        // A sticky bit far below.
        // (2^53 + 1) 2^40 is halfway: to even; with 2^-64 more, up.
        let b = Big::int((1 << 53) + 1).mul(&Big::int(1 << 40));
        assert_eq!(b.round(), (false, 1 << 52, 41));
        let b = b.add(&Big::of(false, vec![1], -64));
        assert_eq!(b.round(), (false, (1 << 52) + 1, 41));
    }

    /// Subtraction of a larger magnitude changes the sign.
    #[test]
    fn a_big_subtracts_across_zero() {
        let a = Big::int(5);
        let b = Big::int(9);
        let d = a.sub(&b);
        assert!(d.is_negative());
        assert_eq!(d.round(), (true, 4, 0));
        assert!(a.sub(&a).is_zero());
        assert_eq!(ratio(&d, &Big::int(2)), -2.0);
    }

    /// Many terms through the periodic carry: two-to-the-thirtieth adds is
    /// slow, so the carry is driven by hand.
    #[test]
    fn a_carried_sum_reads_the_same() {
        let mut a = ExactSum::new(LO_S1, HI_S1);
        for i in 0..1000u64 {
            let (_, m, e) = parts((i as f64) * 0.37 - 100.0);
            a.add(i % 3 == 0, [m, 0, 0], e);
        }
        let before = a.value();
        carry(&mut a.digits);
        assert_eq!(a.value(), before);
    }
}
