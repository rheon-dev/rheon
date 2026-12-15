#!/usr/bin/env bash
# Is the coordination state of this repository what the rules say it is?
# Read-only: it changes no ref, worktree or file (the one exception is the
# `git fetch rheon` that makes rheon/main current; --no-fetch skips it), and
# takes no index lock, so it is safe beside a running build or a worker.
# One line per finding on stdout, exit 1 if there is any, 0 if none. Notes
# (things to look at, not wrong) are printed too, and never change the exit
# status.
#
#   scripts/coord_check.sh [--no-fetch]
#
# Findings:
#   - the main checkout (the first worktree) is not on `main`, is not at
#     exactly rheon/main, or has tracked changes (untracked files are notes);
#   - one branch is checked out in two worktrees;
#   - a worktree has over $COORD_STAGED_LIMIT (default 200) staged changes:
#     the shape of a branch ref moved away from the commit its working tree
#     holds (a second worktree reset the branch, and this one's index is now
#     the old commit);
#   - a slot's record (scripts/slot.sh's registry) does not match the branch
#     checked out there, or a slot with no record has a branch checked out;
#   - a taken slot whose branch is not merged into rheon/main lacks the last
#     commit that changed rheon/main's CLAUDE.md ("behind on CLAUDE.md"); a
#     branch that changes CLAUDE.md itself, on top of that commit, is ahead;
#   - a taken slot has untracked files under crates/, python/, tests/,
#     scripts/ or docs/ (ignored files do not count; the first three are
#     named): scratch left there is compiled or collected by the next gate.
# Notes: a taken slot or other worktree whose HEAD is merged into rheon/main
# and that has no uncommitted work (a candidate to give back or remove), and
# the untracked files in the main checkout.
#
# Portable to macOS's bash 3.2 and Linux: no associative arrays, mapfile or
# GNU-only flags.
set -u
export GIT_OPTIONAL_LOCKS=0

remote="rheon"
fetch=1
for arg in "$@"; do
    case "$arg" in
        --no-fetch) fetch=0 ;;
        -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "usage: scripts/coord_check.sh [--no-fetch]" >&2; exit 2 ;;
    esac
done
limit="${COORD_STAGED_LIMIT:-200}"

findings=0
find_() { findings=$((findings + 1)); echo "finding: $*"; }
note_() { echo "note: $*"; }

git rev-parse --git-dir >/dev/null 2>&1 || { echo "coord_check: not in a git repository" >&2; exit 2; }
common="$(cd "$(git rev-parse --git-common-dir)" && pwd -P)"
locks="$common/slots"

# --- the worktrees, from `git worktree list --porcelain` (path, HEAD sha,
# branch name or empty when detached) -------------------------------------
wt_path=(); wt_sha=(); wt_branch=()
count=0
cur_path=""; cur_sha=""; cur_branch=""
flush() {
    if [ -n "$cur_path" ]; then
        wt_path[$count]="$cur_path"; wt_sha[$count]="$cur_sha"; wt_branch[$count]="$cur_branch"
        count=$((count + 1))
    fi
    cur_path=""; cur_sha=""; cur_branch=""
}
while IFS= read -r line; do
    case "$line" in
        "worktree "*) flush; cur_path="${line#worktree }" ;;
        "HEAD "*) cur_sha="${line#HEAD }" ;;
        "branch refs/heads/"*) cur_branch="${line#branch refs/heads/}" ;;
        "") flush ;;
    esac
done <<EOF
$(git worktree list --porcelain)
EOF
flush
[ "$count" -gt 0 ] || { echo "coord_check: no worktrees found" >&2; exit 2; }
main="${wt_path[0]}"

if [ "$fetch" = 1 ]; then
    git -C "$main" -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=30 fetch --quiet "$remote" 2>/dev/null \
        || find_ "git fetch $remote failed; $remote/main may be stale"
fi
upstream="$(git -C "$main" rev-parse --verify --quiet "refs/remotes/$remote/main^{commit}" || true)"
[ -n "$upstream" ] || find_ "no $remote/main ref; nothing can be compared with it"

# Is the worktree's HEAD merged into rheon/main?
merged() { [ -n "$upstream" ] && git -C "$1" merge-base --is-ancestor "$2" "$upstream" 2>/dev/null; }
dirty() { [ -n "$(git -C "$1" status --porcelain 2>/dev/null | head -n 1)" ]; }

# --- 1. the main checkout -------------------------------------------------
if [ "${wt_branch[0]}" != "main" ]; then
    find_ "main checkout $main is on ${wt_branch[0]:-a detached HEAD} (${wt_sha[0]:0:9}), not main"
fi
if [ -n "$upstream" ] && [ "${wt_sha[0]}" != "$upstream" ]; then
    counts="$(git -C "$main" rev-list --left-right --count "$upstream...${wt_sha[0]}" 2>/dev/null || echo "? ?")"
    behind="${counts%%[[:space:]]*}"; ahead="${counts##*[[:space:]]}"
    find_ "main checkout is at ${wt_sha[0]:0:9}, not $remote/main ${upstream:0:9} ($behind behind, $ahead ahead)"
fi
tracked="$(git -C "$main" status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')"
[ "$tracked" = 0 ] || find_ "main checkout has $tracked tracked change(s)"
untracked="$(git -C "$main" status --porcelain --untracked-files=normal 2>/dev/null | sed -n 's/^?? //p' | tr '\n' ' ')"
[ -z "$untracked" ] || note_ "main checkout has untracked: ${untracked% }"

# --- 2. a branch in two worktrees; a branch ref moved under a worktree -----
i=0
while [ "$i" -lt "$count" ]; do
    b="${wt_branch[$i]}"
    if [ -n "$b" ]; then
        j=$((i + 1))
        while [ "$j" -lt "$count" ]; do
            [ "${wt_branch[$j]}" = "$b" ] && find_ "branch $b is checked out in two worktrees: ${wt_path[$i]} and ${wt_path[$j]}"
            j=$((j + 1))
        done
    fi
    staged="$(git -C "${wt_path[$i]}" diff --cached --name-only 2>/dev/null | wc -l | tr -d ' ')"
    if [ "$staged" -gt "$limit" ]; then
        find_ "suspicious: ${wt_path[$i]} has $staged staged changes (over $limit); its branch ref ${b:-HEAD} may have been moved away from the commit its working tree holds"
    fi
    i=$((i + 1))
done

# --- 3. each slot's record against its checkout ----------------------------
slot_index() {  # worktree index of slot dir $1, or empty
    k=0
    while [ "$k" -lt "$count" ]; do
        [ "${wt_path[$k]}" = "$1" ] && { echo "$k"; return; }
        k=$((k + 1))
    done
}
taken_slots=" "
if [ -d "$locks" ]; then
    for f in "$locks"/*; do
        [ -f "$f" ] || continue
        n="${f##*/}"
        case "$n" in *[!0-9]*) continue ;; esac
        record="$(awk '{print $1; exit}' "$f")"
        idx="$(slot_index "$main/.claude/slots/$n")"
        if [ -z "$idx" ]; then
            find_ "slot $n is recorded as taken by $record but has no worktree at $main/.claude/slots/$n"
            continue
        fi
        taken_slots="$taken_slots$idx "
        actual="${wt_branch[$idx]}"
        if [ "$actual" != "$record" ]; then
            find_ "slot $n: record says $record, checked out is ${actual:-a detached HEAD at ${wt_sha[$idx]:0:9}}"
        fi
    done
fi
i=0
while [ "$i" -lt "$count" ]; do
    case "${wt_path[$i]}" in
        "$main/.claude/slots/"*)
            n="${wt_path[$i]##*/}"
            case "$taken_slots" in *" $i "*) ;; *)
                [ -z "${wt_branch[$i]}" ] || find_ "slot $n has no record (free) but ${wt_branch[$i]} is checked out"
            ;; esac ;;
    esac
    i=$((i + 1))
done

# --- 4. a taken slot behind on CLAUDE.md; 5. merged and idle ---------------
want=""
[ -z "$upstream" ] || want="$(git -C "$main" log -1 --format=%H "$upstream" -- CLAUDE.md 2>/dev/null || true)"
i=1
while [ "$i" -lt "$count" ]; do
    p="${wt_path[$i]}"
    label="${wt_branch[$i]:-detached ${wt_sha[$i]:0:9}}"
    case "$taken_slots" in *" $i "*) is_taken=1 ;; *) is_taken=0 ;; esac
    case "$p" in "$main/.claude/slots/"*) is_slot=1 ;; *) is_slot=0 ;; esac
    if [ -n "$upstream" ] && [ -n "$want" ]; then
        if [ "$is_taken" = 1 ] && ! merged "$p" "${wt_sha[$i]}"; then
            git -C "$main" merge-base --is-ancestor "$want" "${wt_sha[$i]}" 2>/dev/null \
                || find_ "slot ${p##*/} ($label) is behind on CLAUDE.md: it lacks $remote/main's last change to it (${want:0:9})"
        fi
    fi
    if [ "$is_taken" = 1 ]; then
        stray="$(git -C "$p" ls-files --others --exclude-standard -- crates python tests scripts docs 2>/dev/null)"
        if [ -n "$stray" ]; then
            n_stray="$(printf '%s\n' "$stray" | wc -l | tr -d ' ')"
            names="$(printf '%s\n' "$stray" | head -n 3 | tr '\n' ' ')"
            find_ "slot ${p##*/} ($label) has $n_stray untracked file(s) under crates/ python/ tests/ scripts/ docs/: ${names% }"
        fi
    fi
    # A free slot is meant to be idle; every other worktree is a candidate.
    if { [ "$is_slot" = 0 ] || [ "$is_taken" = 1 ]; } && merged "$p" "${wt_sha[$i]}" && ! dirty "$p"; then
        if [ "$is_slot" = 1 ]; then
            note_ "slot ${p##*/} ($label) is merged into $remote/main and clean: give it back if the task is done"
        else
            note_ "worktree $p ($label) is merged into $remote/main and clean: remove it if done"
        fi
    fi
    i=$((i + 1))
done

if [ "$findings" = 0 ]; then
    echo "coord_check: clean"
    exit 0
fi
echo "coord_check: $findings finding(s)"
exit 1
