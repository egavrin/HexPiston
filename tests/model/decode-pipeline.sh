#!/usr/bin/env bash
# Exercise the actual host plan, readers and slot pins against scripted DSP
# replies, then the DSP state transition with simulated extended mappings.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-O2 -Iinclude -Ihx -Imodel -ffunction-sections -fdata-sections)
clang++ -std=c++17 "$@" "${flags[@]}" -c weights/qx_weights.cpp -o "$work/weights.o"
clang -std=gnu11 "$@" "${flags[@]}" -c weights/q5_head.c -o "$work/head.o"
for check in decode-calls expert-prefetch decode-resume routed-cache; do
    clang -std=gnu11 "$@" "${flags[@]}" -c "tests/model/$check.c" -o "$work/check.o"
    clang++ "$@" -Wl,--gc-sections "$work/check.o" "$work/weights.o" "$work/head.o" -lm -pthread -o "$work/check"
    "$work/check"
    echo "PASS $check"
done
clang -std=gnu11 "$@" "${flags[@]}" tests/model/cache-budget.c -Wl,--gc-sections -lm -pthread -o "$work/budget"
"$work/budget"
clang -std=gnu11 "$@" "${flags[@]}" tests/model/slab-prefetch.c -Wl,--gc-sections -lm -pthread -o "$work/slab"
"$work/slab"
