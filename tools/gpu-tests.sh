#!/usr/bin/env bash
# The scene's GPU tests (`ae_render --test skirmish`), in several processes:
#
#   tools/gpu-tests.sh [PROCESSES]
#
# A process runs its tests one at a time (at once they fail spuriously), and
# most of a test is the validation layer checking pipelines on one thread, so
# processes side by side share the machine well. 3 by default: each has a
# device of its own, and the GPU's memory is what they may run out of. Their
# output is in target/gpu-tests/.
set -euo pipefail
cd "$(dirname "$0")/.."
processes=${1:-3}
test=(cargo test --quiet -p ae_render --test skirmish)
"${test[@]}" --no-run
mapfile -t names < <("${test[@]}" -- --ignored --list 2> /dev/null | sed -n 's/: test$//p')
[ ${#names[@]} -gt 0 ] || { echo "gpu-tests: no tests listed" >&2; exit 1; }
out=target/gpu-tests
mkdir -p "$out"
pids=()
for ((p = 0; p < processes; p++)); do
    # Every PROCESSES-th name: the slow ones stand together in the list.
    mine=()
    for ((i = p; i < ${#names[@]}; i += processes)); do mine+=("${names[i]}"); done
    [ ${#mine[@]} -gt 0 ] || continue
    "${test[@]}" -- --ignored --exact --test-threads=1 "${mine[@]}" > "$out/$p.log" 2>&1 &
    pids+=($!)
done
failed=0
for p in "${!pids[@]}"; do
    wait "${pids[p]}" || failed=1
    grep -h 'test result' "$out/$p.log" || { echo "process $p ended early: $out/$p.log" && failed=1; }
done
[ $failed = 0 ] || sed -n '/^failures:$/,$p' "$out"/*.log
exit $failed
