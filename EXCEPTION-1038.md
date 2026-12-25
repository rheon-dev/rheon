# 1038: what a saved 2.2.0 state does (not for merging)

No layout moves, and no fixture or golden. The change is at the row that
closes a first window longer than the warm-up buffer, with learned limits.

- Saved inside the first window: the second window's profile weighs exactly
  the weight learned, where 2.2.0's was off by some 1e-13 of itself. Its
  scores move by about that much, and where `window_rows` equals `min_weight`
  they are given where 2.2.0 withheld them (10,000, 12,000 and 20,000 rows at
  the defaults with two features).
- Saved inside the second window: the profile it holds stays as 2.2.0 built
  it, so a second window withheld so far stays withheld until it closes. The
  state does not keep the first window's weight apart from the second's.
- Saved later: nothing moves.
