"""refresh_time's state per group, from the struct layouts at 3d174eac1
(refresh.rs:73-92): SeriesState {f64, bool, u64} = 24 B; Option<Instant> = 16 B;
GridState = two Vec headers + usize = 56 B. No cap is read anywhere
(grep max_state_bytes|max_total_bytes|group_close refresh.rs -> nothing)."""
def group_bytes(m, pairs, age, key=10):
    grids, width = (m * (m - 1) // 2, 2) if pairs else (1, m)
    per_grid = 56 + width * 24 + (width * 16 if age else 0)
    return 48 + key + 24 + grids * per_grid + (48 + key + 16)  # states entry + last_time entry
for m, pairs in ((3, False), (30, False), (30, True), (100, True), (500, True)):
    for age in (False, True):
        b = group_bytes(m, pairs, age)
        print(f"m={m:4d} pairs={pairs!s:5} age={age!s:5}: {b:>12,d} B a group; "
              f"250 groups (a year of days) {250*b/2**20:10.2f} MiB; 2,500 groups {2500*b/2**30:8.2f} GiB")
