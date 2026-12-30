#!/bin/sh
# Lints the crates that are not workspace members, each with its own
# `[workspace]` table: the games and test guests, the client modules and the
# spikes' guests (the same crates `tools/fmt.sh` finds). Each is linted for
# the wasm target with clippy's defaults, and any warning fails, one in a
# crate it depends on by path (`ae-sdk` built with that guest's features) too:
# `build.warnings` covers those, `-- -D warnings` would not. A client module
# is linted for the host too, with its tests, which run there.
#
# Two of the defaults are named below because the sim depends on them:
# `clippy::disallowed_methods` is the sim's float rules, from the `clippy.toml`
# clippy finds up from each guest (`games/clippy.toml`, a crate's own; the
# client modules have none), and `clippy::let_underscore_future` is a unit
# script's wait that is never awaited (a plain forgotten `.await` does not
# compile: `[lints]` in the guests' manifests).
#
#   tools/clippy-guests.sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

manifests=$(find . -name Cargo.toml -not -path './vendor/*' -not -path '*/target/*' -not -path './ae_ecs/*' \
    -not -path './.claude/*' -not -path ./Cargo.toml -print | sort)

status=0
for manifest in $manifests; do
    grep -q '^\[workspace\]' "$manifest" || continue
    dir=$(dirname "$manifest")
    echo "clippy-guests: ${dir#./}"
    (cd "$dir" && CARGO_BUILD_WARNINGS=deny cargo clippy --quiet --locked --workspace \
        --target wasm32-wasip1-threads --target-dir "$root/target/guest-clippy" -- \
        -D clippy::disallowed_methods -D clippy::let_underscore_future) || status=1
    case "$dir" in
        ./client/*)
            echo "clippy-guests: ${dir#./} (host, with its tests)"
            (cd "$dir" && CARGO_BUILD_WARNINGS=deny cargo clippy --quiet --locked --workspace --all-targets \
                --target-dir "$root/target/guest-clippy") || status=1
            ;;
    esac
done
exit $status
