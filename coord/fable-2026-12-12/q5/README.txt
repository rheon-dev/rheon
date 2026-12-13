Q5 evidence (Fable, 2026-12-12). Nothing here is part of the repo's build; the slot's sources were not edited.

q5_main.rs, q5_Cargo.toml   the E1 grid (wrapper x leaf x merit_preprune), 50 seeds, per-seed log loss on "#lls" lines
scratch-switches.patch      environment switches added to a COPY of slot 5's crates/rheon-core/src (at 3ab546532)
                            Q5_ROW_ONCE  the lean's sums count a replicated row once (weight w2/w)
                            Q5_SWITCH    the hard Brier switch (the leaf before fdd964055)
                            Q5_RIDGE/Q5_A0  a ridge on the lean; Q5_INHERIT=1 children inherit the parent's lean sums pro rata
                            Q5_N_TOTAL   the split bound's n is the leaf's whole weight (river's count), rest of the pre-prune kept
                            Q5_NO_NULL   no null-split arm; Q5_IMPORTANCE a replicated row is one row at weight k w
                            Q5_POOL=1|2|3  boosting pools (softmax of the vote; logarithmic pools)
                            main.rs only: Q5_POOL_LEAN (one lean for the pool), Q5_NODRIFT, Q5_NOISE, ll_temp (online temperature)
river_q5.py                 river 0.26.1 on the same 50 streams with each leaf (mc, nb, nba)
q5_paired.py                paired-by-stream differences and standard errors from the logs
q5_toy.py                   a one-leaf toy of Oza boosting (direction only)
*.log                       the runs quoted in ANSWERS-1.md, Q5

Rebuild: a scratch workspace holding the slot's Cargo.toml (members trimmed to rheon-core and q5), Cargo.lock, a copy of
crates/rheon-core (src, Cargo.toml without dev-dependencies, build.rs) with the patch applied, and crates/q5;
cargo build --release --offline -p q5 (1m48s at 4 jobs); `q5 50` runs the grid in 15 s.
