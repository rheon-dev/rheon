"""M20 evidence: river 0.26.1 on the same rare-class streams as clf_checks (d):
does its root die too under max_share_to_split=0.99 (its default)?"""
import numpy as np
from river.tree import HoeffdingTreeClassifier
rng = np.random.default_rng(5); dead = 0; reps = 60
for rep in range(reps):
    t = HoeffdingTreeClassifier()   # defaults: info_gain, max_share_to_split=0.99, merit_preprune=True
    for i in range(1000):
        x = rng.standard_normal(2); y = int(x[0] > 2.576)
        t.learn_one({0: float(x[0]), 1: float(x[1])}, y)
    dead += (t.n_leaves == 1 and t.n_inactive_leaves == 1)
print(f"river defaults: root inactive and unsplit after 1000 rows in {dead}/{reps} streams of a separable 0.5% class")
