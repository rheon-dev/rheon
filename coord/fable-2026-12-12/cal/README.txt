Evidence for ../DESIGN-BOOST-CALIBRATION.md (Fable, 2026-12-12). Scratch, not repo code.

How the figures were made
  1. A Cargo workspace outside the repo with a copy of crates/rheon-core/src from slot 3 at
     a63dc1623 (branch ensemble-pool-lean, PLAN 608) and one crate, `cal`, depending on it:
       dump.rs   (was crates/cal/src/main.rs)      cal <outdir> <seeds> [streams]
       proto.rs  (was crates/cal/src/bin/proto.rs) proto <seeds> <rows>
     Cargo.toml.cal is the crate's manifest. Build with CARGO_BUILD_JOBS=6, --release.
  2. `cal data2 50 e1,e1n0,e1n15,e1imb,e1k3,e1k4,e1drift,e1w` writes one f32 file per stream and
     wrapper (nba trees, ten members): per row y, w, emitted[K], (member probs[K], vote) x 10,
     pooled shares[K], pooled naive Bayes[K]. About 1 GB. Deleted after the design was written.
     An earlier dump (`data`, 4.3 GB, the wrapper before (a), bases mc / nb / nba / EwClass)
     used the same binary against the older source; also deleted.
  3. Python (the repo's .venv: numpy, scipy, scikit-learn), run from the directory holding
     the scripts and `data2/`:
       final.py      the calibrator as specified (calibrate), the pool lean (lean), and the
                     mixture over several sources (calibrate_multi)
       calib.py      loading, pooling and scoring helpers; hindsight softmax fit
       o4_table.py   calz (the per-seed z), ece
       o9_pairs.py   section 5: lean-then-calibrate, joint, calibrate-each-then-lean
       o10_two.py    section 5, form B: one calibrator over (a)'s output and the members' own pool
       o11_early.py  section 4: log loss by row window
       o12_class.py  section 5: whether form B moves the class
       o6_grid.py, o8_weights.py, h1_families.py, online.py, online2.py
                     grid sensitivity, the weight exponent, the families, and the rules set
                     aside (recursive Newton, the exact leader, one-temperature mixture,
                     histogram binning); these read the older `data/` dump
     e.g.  python o9_pairs.py e1,e1imb oza_boost,bole
           python o10_two.py e1,e1imb,e1drift oza_boost,adwin_boost,bole,bole_adwin
  4. proto.rs holds `PoolCalibrator` in f64 as section 3 specifies it, runs it on E1 behind
     the branch's six wrappers, and times it beside the wrapper's step. Its output:

oza_bag     uncalibrated ll=0.4875 calibrated ll=0.4884 conf/acc=0.7693/0.7686 seeds over 3 se: 0/50   wrapper step 3.50 us/row, calibrator 0.116 us/row (3.3%)
lev_bag     uncalibrated ll=0.4434 calibrated ll=0.4403 conf/acc=0.8016/0.8050 seeds over 3 se: 0/50   wrapper step 9.43 us/row, calibrator 0.122 us/row (1.3%)
oza_boost   uncalibrated ll=0.5555 calibrated ll=0.4994 conf/acc=0.7654/0.7701 seeds over 3 se: 0/50   wrapper step 4.77 us/row, calibrator 0.116 us/row (2.4%)
adwin_boost uncalibrated ll=0.5582 calibrated ll=0.5030 conf/acc=0.7633/0.7680 seeds over 3 se: 0/50   wrapper step 4.97 us/row, calibrator 0.115 us/row (2.3%)
bole        uncalibrated ll=0.5739 calibrated ll=0.5028 conf/acc=0.7557/0.7663 seeds over 3 se: 0/50   wrapper step 5.19 us/row, calibrator 0.114 us/row (2.2%)
bole_adwin  uncalibrated ll=0.5746 calibrated ll=0.5060 conf/acc=0.7549/0.7652 seeds over 3 se: 0/50   wrapper step 5.35 us/row, calibrator 0.116 us/row (2.2%)

     (macOS arm64, 1-minute load 28 during the run: read the shares, not the microseconds.)
