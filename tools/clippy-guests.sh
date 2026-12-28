#!/bin/sh
# Lints the sim guests (crates that are not workspace members: `games/*` and
# the test guests under `crates/*/tests/`, each with its own `[workspace]`)
# for the sim's float rules: `clippy::disallowed_methods` with the `clippy.toml`
# clippy finds up from each guest (`games/clippy.toml`, a crate's own), and for
# `let _ = <future>`, a unit script's wait that is never awaited (a plain
# forgotten `.await` does not compile: `[lints]` in the guests' manifests).
# The guests' other lints are not this script's business.
#
#   tools/clippy-guests.sh
#
# A guest is a manifest with a `[workspace]` table that depends on `ae-sdk`.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

status=0
for manifest in games/*/Cargo.toml crates/*/tests/*/Cargo.toml; do
    grep -q '^\[workspace\]' "$manifest" || continue
    grep -q 'ae-sdk' "$manifest" || continue
    dir=$(dirname "$manifest")
    echo "clippy-guests: $dir"
    (cd "$dir" && cargo clippy --quiet --locked --workspace --target wasm32-wasip1-threads \
        --target-dir "$root/target/guest-clippy" -- -A warnings -A clippy::all -D clippy::disallowed_methods \
        -D clippy::let_underscore_future) || status=1
done
exit $status
