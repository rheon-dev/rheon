# 1032: what a saved 2.2.0 state does (not for merging)

No layout moves; the guard is not saved. A saved state of the regression trees
goes on differently only where, since a leaf's last split attempt, rows have
come whose squared weights are each under half an ulp of the leaf's sum of
squares while their weights are not lost in its sum of weights (weights near
1e-8 beside weights of 1, some 200,000 rows of them at the default sizes'
rounding margin). Its next attempt then comes on the row it is due, where
2.2.0 without a save and load made it one row later. No fixture or golden
moves.
