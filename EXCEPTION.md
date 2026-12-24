# For `docs/records/STATE-CONTINUATION.md`: the exception's text

**`ew_class` under its Gaussian likelihood (task 908).** A state saved before
goes on under the predictive densities: each class is scored by a Student t
over its own rows and the pooled matrix, in place of the Gaussian at its
moments, and a class not yet seen has `1/C` of one row's share in place of 0.
What moves: `class` and every `p_<class>`, on every row after the load.
What continues: every state's sums, to the bit and to the byte (the layout
does not change, and learning is not touched), so `coef`, `weight_sum` and the
withheld rows; every state under `reg_param` or `var_smoothing`, and every
discrete likelihood's, in every output.
A bagging or boosting classifier over an `ew_class` base goes on from its
saved members too, but learns from here by the new predictions: its drift
detectors, its members' votes and the weight a row is given by a member's error
all read them, so its sums after the load are not those the old build would
have reached.
What restarts: nothing. A prediction is a function of the saved sums alone, so
from its first row a loaded state predicts to the bit what a model that ran on
this build from the stream's start does.
Measured on 1,232 states written by the 2.2.0 wheel, at eleven rows from 0 to
399 of 112 specs (3 and 12 features; `"full"`, `"tied"`, `"diag"`; no decay, a
half-life of 20, that with a window of 40, with `shrinkage="oas"`, with
`reg_param=0.1`; classes steady, one late, one leaving, spreads of 0.5 to 2):
none refused, every one saved again to bytes that load and save the same, none
apart from the model that never stopped, no row null in one build only. The
first probability after the load moves by a median of 0.05 (`"full"`), 0.03
(`"tied"`) and 0.02 (`"diag"`) from row 80 on, and by at most 0.99, 0.49 and
0.77; before row 80 by a median of 0.10, 0.06 and 0.02 and at most 1.00, 0.89
and 0.34. Under `reg_param` by 0. The new probabilities have the lower log loss
in every cell of that table.
The real alternative, scoring a loaded state by its old Gaussians for its life,
would keep the fault in the models that have run longest, and needs a mark in
the saved state.
The relaxation: (the coordinator's, once the owner has answered; the frozen
checks that fail are listed in the last commit's message).

# For the owner, in plain words

`ew_class` gives each row a probability for every class. In the released
version those probabilities are badly overconfident while a class has few rows:
in the first 50 rows of a stream it often gives the class that then turns up
less than one chance in a million, and it gives a class it has not seen yet no
chance at all. With a short half-life or window a class never collects many
rows, so this never goes away. The change widens the probabilities by what the
few rows leave open, and settles to the old numbers as rows come.
In almost every stream measured the new probabilities score better,
often by a lot. The one corner where they do not: a short half-life, 1 to 3
features, and classes whose spreads differ by a hundredfold in variance. There
the class named is right about half a row in 100 less often, and stays so.
The price: every `ew_class` probability moves, also for models already
saved and running, whose first prediction after the update can differ a great
deal while their classes are small; and the default `"full"` shape takes about
2 to 3 times as long a row at 20 features. Nothing is lost or restarted in a
saved model, and `reg_param=0.0` brings the old numbers back. Shall it go in?
