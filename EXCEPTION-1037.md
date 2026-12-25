# 1037: what a saved 2.2.0 state does (not for merging)

No layout moves and no field changes meaning; a state loads and re-saves the
same bytes. What it does next differs only for a bank under `label_clock` and
`window_size`, on a call whose first released row is one whose label came past
the window: 2.2.0 failed there with `emit_metrics` ("index out of bounds"),
and otherwise left that row's residual out of the spread. Now it is folded, as
2.2.0 folds it wherever the row is not a call's first. So the state goes on as
2.2.0 would have on longer chunks. A residual 2.2.0 had already left out stays
out, and is forgotten with the window.

By how much: `sigma` reads only residuals inside the window, which such a row's
is not, so it moves in its last bits (1e-16 of itself on 8 streams of 300
rows); `resid_w` and `resid_var` in the state by one residual's share each.
