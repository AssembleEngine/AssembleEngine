#!/usr/bin/env bash
# Launch Skirmish with the game's WASM HUD in a temporary loose package.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

CARGO_PROFILE_RELEASE_STRIP=symbols cargo build --locked --release --target wasm32-unknown-unknown \
    --target-dir "$root/target/ui-widgets" \
    -p ae-hud-widget -p ae-ui-controller-demo -p ae-ui-details-widget

stage=$(mktemp -d "${TMPDIR:-/tmp}/assemble-skirmish-ui.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp -R games/skirmish/content/. "$stage/"
mkdir -p "$stage/ui"
built="$root/target/ui-widgets/wasm32-unknown-unknown/release"
cp "$built/ae_hud_widget.wasm" "$stage/ui/hud.wasm"
cp "$built/ae_ui_details_widget.wasm" "$stage/ui/details.wasm"
cp "$built/ae_ui_controller_demo.wasm" "$stage/ui/controller.wasm"
cat > "$stage/manifest.json" <<'JSON'
{"name":"skirmish","version":"0.1.0","kind":"game","ui_controller":"ui/controller.wasm"}
JSON

printf 'Skirmish UI development package at %s\n' "$stage"
cargo run --locked -p ae-client -- --package "$stage" --package games/skirmish/maps/crossing "$@"
