Q7 evidence (Fable, 2026-12-12). Nothing here is built by the repo.

q7_main.rs, scratch-switches.patch
    the scratch copy: the worker's commit 02d8b20d9 (slot 7), crates/rheon-core alone in a trimmed workspace
    outside the repo, glm.rs patched by scratch-switches.patch (test accessors made public; switches), built
    with cargo build --release --offline -p q7 (3 jobs, niced), then deleted. Slot 7 was not touched.
    q7 <gamma|tweedie> <phi> <p> <confidence> <streams> [prior]   120-row streams, the worker's generator, seed 69313
    Q7 (a bit mask): 1 the family's sums weigh a row by 1/(1 + h) | 2 the Tweedie reads no dispersion before a
    positive target | 4 the Tweedie's count is its positive targets' | 8 the Tweedie's sums start at its first
    positive target (no state). Q7_HL: a half-life.
coverage.log    as built: by bin of the count, the share of rows whose bound alone is under the true phi, the rows the
                gate at the true phi withholds / serves and what this gate did with each
variants.log    Q7 = 1, 2, 4, 3, 5, 6     variants2.log   Q7=1 at confidence 0.9; Q7=3 on the Tweedie at phi = 1
variants3.log   Q7 = 9 (1 + 8) on the Tweedie at p = 1.1 and 1.5
prior.log       slopes drawn from the penalty's own prior, as built and Q7=1
decay.log       a half-life of 20, as built and Q7=1
show.py         python3 -I show.py <log>: one line a bin
