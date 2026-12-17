#!/bin/sh
# Formats the whole tree: every workspace package, plus the guest crates that
# are not workspace members (each has its own manifest and its own `[workspace]`
# table: `games/*`, `client/*`, `spikes/parallel_guest/guest*`,
# `crates/ae_sim/tests/guest`). `rustfmt.toml` and the pinned toolchain
# (`rust-toolchain.toml`) decide the result.
#
#   tools/fmt.sh            format in place
#   tools/fmt.sh --check    exit 1 and print the files that differ, changing
#                           nothing (what the pre-commit hook runs)
#
# `cargo fmt --all` would follow the `ae_ecs` path dependency into that
# checkout, so this script names the workspace packages (`cargo fmt -p ...`,
# which does not follow path dependencies) instead of using `--all`.
#
# `ae_ecs/` is a separate git repository with its own workspace; it is formatted there.
# `.claude/` holds other checkouts of this repository (Claude Code's worktrees), each formatted in its own place.
set -eu

# shellcheck disable=SC2086 # $members and $guests are word lists built below
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

case "${1:-}" in
    "") check=no ;;
    --check) check=yes ;;
    -h | --help)
        sed -n '2,9s/^# \{0,1\}//p' "$0"
        exit 0
        ;;
    *)
        echo "usage: tools/fmt.sh [--check]" >&2
        exit 2
        ;;
esac

# Workspace members are the manifests without their own `[workspace]` table
# (the root has one, and so does every guest). A member's package name is the
# first `name = "..."` line in its manifest. A manifest under a guest's
# directory (e.g. `games/skirmish/components`) belongs to that guest's
# workspace and is formatted with it.
manifests=$(find . -name Cargo.toml -not -path './vendor/*' -not -path './target/*' -not -path './ae_ecs/*' \
    -not -path './.claude/*' -print | sort)
members=""
guests=""
for manifest in $manifests; do
    if grep -q '^\[workspace\]' "$manifest" && [ "$manifest" != ./Cargo.toml ]; then
        guests="$guests $manifest"
    fi
done
for manifest in $manifests; do
    grep -q '^\[workspace\]' "$manifest" && continue
    nested=no
    for guest in $guests; do
        case "$manifest" in
            "$(dirname -- "$guest")"/*) nested=yes ;;
        esac
    done
    [ "$nested" = yes ] || members="$members -p $(sed -n 's/^name = "\(.*\)"$/\1/p' "$manifest" | head -n 1)"
done

status=0
if [ "$check" = yes ]; then
    cargo fmt $members -- --check || status=1
else
    cargo fmt $members || status=1
fi

for manifest in $guests; do
    if [ "$check" = yes ]; then
        cargo fmt --manifest-path "$manifest" -- --check || status=1
    else
        cargo fmt --manifest-path "$manifest" || status=1
    fi
done

exit "$status"
