# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **move** `vector_ar/fit.rs` `Factor::coefficients`: `replace + with *` on `let s: f64 = (i + 1..m).map(|q| self.l[q * d + i] * out[q * k + c]).sum();`. An empty f64 sum is -0.0 in this Rust, so at i=m-1 a right side of -0.0 parts them: S=[16], szy=[-5e-324] gives r=-0.0, B=(-0.0)-(-0.0)=+0.0 as written and (-0.0)-(+0.0)=-0.0 in the mutant. The sign of a zero alone: tolerated, rounding.
- **wrong** `vector_ar/fit.rs` `Factor::of`: `replace > with >=` on `&& a > DEFINITE * a0) {`, columns [40]. The tie is easy to build: Factor::of on Moments{d:2, s:[1, b, b, c]}, ridge 0, b=158113.88300051328, c=2.5e10 has a = c - b*b = 2.5 = 1e-10*c to the bit. Original: pass 1; mutant: pass 2. The doc of `of` settles the side ("at or below DEFINITE"), so a test may hold it.
