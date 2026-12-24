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
(`"tied"`) and 0.02 (`"diag"`) from row 80 on, and by at most 1.00, 0.49 and
0.77; before row 80 by a median of 0.10, 0.06 and 0.02 and at most 1.00, 0.89
and 0.32. Under `reg_param` by 0. The new probabilities have the lower log loss
in every cell of that table.
Those medians mix the specs. The largest moves are under `"full"` at a
half-life of 20 with 12 features (rows 1,000 to 3,000 of four streams of three
classes, variances 0.5, 1 and 2, the features correlated at 0.3): the
probability moves by a median of 0.32 and the class named changes on 39% of the
rows; on classes half as far apart by 0.42 and on 46%. That is also where 2.2.0
was worst: a log loss of 2.89 and 57% right there, 0.77 and 67% now.
A saved state cannot be moved to `reg_param=0.0` to keep its old numbers: the
load refuses it, since its specs are not the bank's. Only a model started with
`reg_param=0.0` gives them.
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
In nearly every kind of stream measured the new probabilities score better by log
loss, often by a lot, and the class named is mostly right as often or more. It
is right less often in a few: naive Bayes (`"diag"`) on many correlated features
with one rare class (95.2% to 92.6%), the rows after one wild value until it
fades (55.7% to 53.4%), the first 50 rows of classes whose spreads differ a
hundredfold (73.4% to 71.1%), and a few very skewed features (58.8% to 57.7%).
A row far from every class now goes to the rarest class instead of the commonest.
The price: every `ew_class` probability moves, also for models already saved and
running. The largest change is at a half-life of 20 with 12 features and the
default `"full"` shape: the class named changes on about 4 rows in 10, and the
probability typically by 0.3. The old numbers were at their worst there: 57%
right against 67% now.
A row also takes longer. `"full"` takes 2 to 3 times as long at 20 features and
2.5 to 4 times at 50, the most where few rows are labelled or the classes are
many. `"diag"` takes 2.4 to 3.8 times as long, and stays the fastest. `"tied"`
hardly changes.
Nothing is lost or restarted in a saved model. The old numbers stay available to
a model started anew with `reg_param=0.0` (not together with `shrinkage`); a
model already saved cannot be switched to it. Shall it go in?
