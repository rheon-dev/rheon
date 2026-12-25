Draft, for the owner (rule 5, tier (c); the number is the coordinator's to give). **Not granted. No frozen fixture
moves, so no check is relaxed.**

Question:

> An `hmm` learns how often its states follow each other. Where some transition is exactly impossible, a row that
> looks most like a state the chain cannot be in was read by the model but left out of those counts. The new build
> counts it. A model saved by 2.2.0 therefore learns such rows from its next one on, and its transition chances can
> then differ, as much as those rows say. Every other row keeps its bits. May saved models take the correction?

The Nth, **to be granted by the user** (PLAN 1059, `hmm`'s transition counts): a learned row adds its weight to the
counts, split as the filtered joint of consecutive states. The joint was formed about the largest density of all the
states. Where the chain cannot reach that state (a transition of exactly 0: a `transition` with zeros, or
`transition_prior=0`) and the row is some 708 nats or more likelier there, every reachable density falls out of the
doubles: from 708 the joint loses digits and from 745 it is 0, and the counts do not take the row, while the states,
the filter and `weight_sum` do. The joint is then read from the row's posterior, the same number by its definition.
Which released states: `hmm` states of 2.1.0 and 2.2.0 whose chain has a transition of exactly 0.
What continues, to the bit and to the byte: every state's load and save, and every row whose joint is a normal double,
whatever state is likeliest.
What moves, from the first such row after the load: the transition counts, and so `predicted_*`, the filter and what
is read from them. What restarts: nothing; rows lost before the save stay lost.
Seen on the 2.2.0 wheel beside this build: three states at 0, 1 and 1000 with unit variances, transitions 0.5, 0.5 and 0
from each, no decay, the counts alone learning (`params="t"`), and rows 0, 0.4, 1000, 1000, 0.7. The rows at 1000 are the
second state's. The chance of that state before each row, `predicted_state1`:

| row | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 2.2.0 | 0.5 | 0.4878 | 0.4845 | 0.4852 | 0.4852 |
| this build | 0.5 | 0.4878 | 0.4845 | 0.5424 | 0.6308 |

The first three are the same to the bit.
There is no bound on the move: it is what the rows teach.
The start of a Markov-switching `hmm` (`target`) had the same fault: it gave its fit up at such a row, and counted a
solve failure. A state saved while it waits to start can so start from another fit; one that has started does not
move by this.
The alternative: keep the old counts for old states, behind a mark in the file; they would go on losing the rows.
