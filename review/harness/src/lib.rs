#![allow(clippy::all, dead_code, unused)]
pub mod constraint;
pub mod qp_new;
pub mod qp_old;

pub fn variance_is_usable(var: f64, _raw: f64) -> bool {
    var > 0.0 && var.is_finite()
}

#[derive(Default)]
pub struct Refusals {
    found: Vec<String>,
}
impl Refusals {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn refuse(&mut self, p: impl Into<String>) {
        self.found.push(p.into());
    }
    pub fn is_empty(&self) -> bool {
        self.found.is_empty()
    }
    pub fn finish(self) -> Result<(), String> {
        if self.found.is_empty() { Ok(()) } else { Err(self.found.join("\n")) }
    }
}

use constraint::Constraint;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice::from_raw_parts as sl;

unsafe fn opt<'a>(p: *const f64, n: usize) -> Option<&'a [f64]> {
    if p.is_null() { None } else { Some(unsafe { sl(p, n) }) }
}

macro_rules! status {
    ($s:expr, $m:ident) => {
        match $s {
            $m::QpStatus::Converged => 0,
            $m::QpStatus::MaxIter => 1,
            $m::QpStatus::Failed => 2,
        }
    };
}

/// which: 0 = new, 1 = old. Returns 0 Converged, 1 MaxIter, 2 Failed, -1 panic.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qp_solve(
    which: i32,
    d: usize,
    h: *const f64,
    c: *const f64,
    lo: *const f64,
    hi: *const f64,
    a: *const f64,
    rhs: f64,
    x0: *const f64,
    out: *mut f64,
    iters: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| unsafe {
        let (h, c, lo, hi, x0) = (sl(h, d * d), sl(c, d), sl(lo, d), sl(hi, d), sl(x0, d));
        let out = std::slice::from_raw_parts_mut(out, d);
        let eq = opt(a, d).map(|a| (a, rhs));
        if which == 0 {
            let mut w = qp_new::QpWork::default();
            let o = qp_new::solve_qp(h, c, d, lo, hi, eq, x0, &mut w, out);
            *iters = o.iters;
            status!(o.status, qp_new)
        } else {
            let mut w = qp_old::QpWork::default();
            let o = qp_old::solve_qp(h, c, d, lo, hi, eq, x0, &mut w, out);
            *iters = o.iters;
            status!(o.status, qp_old)
        }
    }));
    r.unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ridge_qp(
    which: i32,
    k: usize,
    a_mat: *const f64,
    rhs: *const f64,
    ridge: f64,
    standardize: i32,
    raw_diag: *const f64,
    prior: *const f64,
    lo: *const f64,
    hi: *const f64,
    has_sum: i32,
    sum: f64,
    warm: *const f64,
    out: *mut f64,
    iters: *mut usize,
    singular: *mut i32,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| unsafe {
        let (a_mat, rhs) = (sl(a_mat, k * k), sl(rhs, k));
        let con = Constraint {
            lo: sl(lo, k).to_vec(),
            hi: sl(hi, k).to_vec(),
            sum: if has_sum != 0 { Some(sum) } else { None },
        };
        let out = std::slice::from_raw_parts_mut(out, k);
        let (rd, pr, wm) = (opt(raw_diag, k), opt(prior, k), opt(warm, k));
        if which == 0 {
            let mut w = qp_new::QpWork::default();
            let o = qp_new::solve_ridge_qp(a_mat, rhs, k, ridge, standardize != 0, rd, pr, &con, wm, &mut w, out);
            *iters = o.iters;
            *singular = w.singular as i32;
            status!(o.status, qp_new)
        } else {
            let mut w = qp_old::QpWork::default();
            let o = qp_old::solve_ridge_qp(a_mat, rhs, k, ridge, standardize != 0, rd, pr, &con, wm, &mut w, out);
            *iters = o.iters;
            *singular = w.singular as i32;
            status!(o.status, qp_old)
        }
    }));
    r.unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn con_validate(k: usize, lo: *const f64, hi: *const f64, has_sum: i32, sum: f64) -> i32 {
    let con = unsafe {
        Constraint { lo: sl(lo, k).to_vec(), hi: sl(hi, k).to_vec(), sum: if has_sum != 0 { Some(sum) } else { None } }
    };
    con.validate(k, "x").is_ok() as i32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn con_project(k: usize, lo: *const f64, hi: *const f64, has_sum: i32, sum: f64, v: *mut f64) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| unsafe {
        let con = Constraint { lo: sl(lo, k).to_vec(), hi: sl(hi, k).to_vec(), sum: if has_sum != 0 { Some(sum) } else { None } };
        let v = std::slice::from_raw_parts_mut(v, k);
        let mut s = constraint::Scratch::default();
        con.project(v, None, &mut s);
        0
    }));
    r.unwrap_or(-1)
}

/// Time `reps` solves of `n` problems laid end to end (each d): total ns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qp_bench(
    which: i32,
    reps: usize,
    n: usize,
    d: usize,
    h: *const f64,
    c: *const f64,
    lo: *const f64,
    hi: *const f64,
    a: *const f64,
    rhs: f64,
    x0: *const f64,
    sink: *mut f64,
) -> u64 {
    unsafe {
        let (h, c, lo, hi, x0) = (sl(h, n * d * d), sl(c, n * d), sl(lo, d), sl(hi, d), sl(x0, n * d));
        let eq = opt(a, d).map(|a| (a, rhs));
        let mut out = vec![0.0; d];
        let mut acc = 0.0;
        let mut wn = qp_new::QpWork::default();
        let mut wo = qp_old::QpWork::default();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for p in 0..n {
                let (hp, cp, xp) = (&h[p * d * d..(p + 1) * d * d], &c[p * d..(p + 1) * d], &x0[p * d..(p + 1) * d]);
                if which == 0 {
                    let o = qp_new::solve_qp(hp, cp, d, lo, hi, eq, xp, &mut wn, &mut out);
                    acc += o.iters as f64;
                } else {
                    let o = qp_old::solve_qp(hp, cp, d, lo, hi, eq, xp, &mut wo, &mut out);
                    acc += o.iters as f64;
                }
                acc += out[0];
            }
        }
        let ns = t.elapsed().as_nanos() as u64;
        *sink = acc;
        ns
    }
}
