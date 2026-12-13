#!/usr/bin/env bash
# main's wheel, built once per commit and shared by every slot, so a worker
# testing against main (the "before" side of a test written first, the
# control side of an ABBA timing) does not rebuild main in its own slot and
# then its branch again (docs/records/AGENT-WORKFLOW.md, "Worker rules").
#
#   scripts/main_wheel.sh <sha> [dev-wheel|release]          the wheel's path
#   scripts/main_wheel.sh <sha> [dev-wheel|release] --venv   a venv's python with
#                                                            the dev group and that wheel
#
#   "$(scripts/main_wheel.sh "$(git rev-parse rheon/main)" dev-wheel --venv)" -m pytest tests/test_x.py
#
# The wheel goes to .claude/coord/wheels/<sha>-<profile>/ in the main
# checkout (git-ignored), and is reused when it is there. It is built in a
# checkout of its own, .claude/coord/wheels/tree, kept warm between commits
# as a slot is: cargo's fingerprints rebuild only what the commits between
# changed. One build at a time: a caller that finds another building waits
# for its lock (a directory holding the builder's pid; a dead builder's lock
# is taken back), then reuses what it built. The venv holds the project's
# dev group (`uv sync --no-install-project`, from uv's cache) and the wheel,
# and nothing from the caller's checkout: its python imports main's package,
# while a pytest run from a slot reads the slot's tests.
set -euo pipefail

usage() { echo "usage: scripts/main_wheel.sh <sha> [dev-wheel|release] [--venv]" >&2; exit 2; }
[ $# -ge 1 ] || usage
ref="$1"; shift
profile=dev-wheel
venv=
for arg in "$@"; do
    case "$arg" in
        dev-wheel|release) profile="$arg" ;;
        --venv) venv=1 ;;
        *) usage ;;
    esac
done

here="$(git rev-parse --show-toplevel)"
common="$(cd "$here" && cd "$(git rev-parse --git-common-dir)" && pwd)"
main="$(dirname "$common")"
sha="$(git -C "$here" rev-parse --verify "$ref^{commit}")"
wheels="$main/.claude/coord/wheels"
out="$wheels/$sha-$profile"
tree="$wheels/tree"
lock="$wheels/build.lock"
mkdir -p "$wheels"

wheel() { ls "$out"/*.whl 2>/dev/null | head -1; }
env_dir="$out/venv"
ready() { [ -n "$(wheel)" ] && { [ -z "$venv" ] || [ -x "$env_dir/bin/python" ]; }; }

if ! ready; then
    # One builder at a time, machine-wide.
    waited=0
    until mkdir "$lock" 2>/dev/null; do
        pid="$(cat "$lock/pid" 2>/dev/null || true)"
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then rm -rf "$lock"; continue; fi
        [ "$waited" -eq 0 ] && echo "main_wheel: waiting for another build ($lock)" >&2
        sleep 5
        waited=$((waited + 5))
    done
    echo $$ >"$lock/pid"
    trap 'rm -rf "$lock"' EXIT
    if [ -z "$(wheel)" ]; then
        if [ ! -e "$tree/.git" ]; then
            git -C "$main" worktree add --detach "$tree" "$sha" >&2
        else
            git -C "$tree" checkout --quiet --detach "$sha"
        fi
        if [ "$profile" = release ]; then flags=(--release); else flags=(--profile dev-wheel); fi
        start=$SECONDS
        tmp="$out.tmp.$$"
        rm -rf "$tmp"
        # maturin and Python from the caller's environment: the tree has no
        # venv of its own, and syncing one would build the package again.
        (
            cd "$tree"
            source scripts/env.sh
            export PYO3_PYTHON="$here/.venv/bin/python"
            "$here/.venv/bin/maturin" build --locked "${flags[@]}" -m crates/rheon-py/Cargo.toml \
                -i "$here/.venv/bin/python" -o "$tmp" >&2
        )
        mv "$tmp" "$out"
        echo "main_wheel: built $profile at ${sha:0:9} in $((SECONDS - start)) s" >&2
    fi
    if [ -n "$venv" ] && [ ! -x "$env_dir/bin/python" ]; then
        start=$SECONDS
        # The dev group as the caller's lock pins it, from uv's cache, and
        # the wheel; built where it stays, since a venv does not move.
        rm -rf "$env_dir"
        (cd "$here" && UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --frozen --no-install-project --quiet >&2)
        uv pip install --python "$env_dir/bin/python" --no-deps --quiet "$(wheel)" >&2
        echo "main_wheel: made its venv in $((SECONDS - start)) s" >&2
    fi
fi
if [ -n "$venv" ]; then echo "$env_dir/bin/python"; else wheel; fi
