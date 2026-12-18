#!/usr/bin/env bash
# SessionStart hook: keep the main checkout at rheon/main, so the CLAUDE.md a
# session loads is the live one (it fell 2,603 commits behind once). Only in
# the main checkout (the repository's first worktree); anywhere else it is
# silent. It fetches `rheon`, and fast-forwards `main` if that is checked out
# with no tracked changes; otherwise it prints one warning line. It never
# fails a session: exit 0 always, and silent when there is nothing to do.
cat >/dev/null 2>&1   # the hook's JSON input is not needed
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0
export GIT_OPTIONAL_LOCKS=0
top="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
first="$(git worktree list --porcelain 2>/dev/null | sed -n '1s/^worktree //p')"
[ -n "$top" ] && [ "$(cd "$top" && pwd -P)" = "$(cd "$first" 2>/dev/null && pwd -P)" ] || exit 0

warn() { echo "root_sync: $*"; exit 0; }

git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=15 fetch --quiet rheon >/dev/null 2>&1 \
    || warn "git fetch rheon failed; the main checkout may be behind rheon/main"
target="$(git rev-parse --verify --quiet refs/remotes/rheon/main 2>/dev/null)" || warn "no rheon/main ref"
head="$(git rev-parse HEAD 2>/dev/null)" || exit 0
[ "$head" = "$target" ] && exit 0
branch="$(git symbolic-ref --short --quiet HEAD 2>/dev/null)"
[ "$branch" = "main" ] || warn "the main checkout is on ${branch:-a detached HEAD}, not main; it was not updated to rheon/main"
[ -z "$(git status --porcelain --untracked-files=no 2>/dev/null | head -n 1)" ] \
    || warn "the main checkout has tracked changes; it was not fast-forwarded to rheon/main"
old_md="$(git rev-parse --verify --quiet HEAD:CLAUDE.md 2>/dev/null)"
if git merge --ff-only --quiet rheon/main >/dev/null 2>&1; then
    new_md="$(git rev-parse --verify --quiet HEAD:CLAUDE.md 2>/dev/null)"
    if [ "$old_md" != "$new_md" ]; then
        warn "fast-forwarded main to rheon/main and CLAUDE.md changed; start a new session to load it"
    fi
    exit 0
fi
# An untracked file at a path rheon/main adds blocks the fast-forward too
# (2026-12-17: an untracked copy of a hook before its commit held the main
# checkout 124 commits behind for three days): name such files.
blockers="$(git diff --name-only --diff-filter=A HEAD "$target" 2>/dev/null | while IFS= read -r f; do
    [ -e "$top/$f" ] && printf ' %s' "$f"; done)"
[ -n "$blockers" ] && warn "main cannot fast-forward to rheon/main: untracked files at paths it adds:$blockers (compare each with rheon/main's, move it aside, then fast-forward)"
git merge-base --is-ancestor HEAD "$target" 2>/dev/null \
    || warn "main cannot fast-forward to rheon/main (it has commits of its own)"
warn "main cannot fast-forward to rheon/main (git merge --ff-only failed; run it to see why)"
