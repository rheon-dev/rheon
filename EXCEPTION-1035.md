# 1035: what a saved 2.2.0 state does (not for merging)

No layout moves, and no fixture or golden. A saved `hoeffding_tree_classifier`
(`merit_preprune`, a naive Bayes leaf) goes on differently at a leaf with a
feature that mixes exact zeros and nonzeros: each nonzero value learned from
the load on is held to the span of the nonzero ones before it, where 2.2.0
took it as it came. What the leaf has already learned stays as it is, an
outlier included, and the span is read from it, so a state that holds one
clips little until the leaf splits or its later values bring the spread down.

By how much: 12 streams of 4,000 rows each, two classes, four features 60%
zero, two of them informative (nonzero values normal, unit sd, means 2 and 3),
states saved by 2.2.0 at row 1,000 and carried on by 2.2.0 and by this build,
at `leaf_prediction="naive_bayes"`. A gross value is uniform up to +-1000.

| gross values     | rows whose class differs | accuracy 2.2.0, now | log loss 2.2.0, now |
| ---------------- | ------------------------ | ------------------- | ------------------- |
| none             | 0.006%                   | 0.6242, 0.6242      | 0.6573, 0.6573      |
| 1 in 1,000 values | 9.2%                    | 0.595, 0.620        | 0.781, 0.693        |
| 1 in 100 values  | 26%                      | 0.533, 0.595        | 1.038, 0.921        |

From the first row, without a save: 0.624 and 0.624; 0.595 and 0.622; 0.533
and 0.613. With gross values the new form was at least as accurate on 47 of
48 streams (saved and not). At clean values a probability moves by 4e-5 in the
mean and 0.04 at most.
