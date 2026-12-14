#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [[ ${1:-} == yield ]]; then
    set -- -DQX_TEST_RESIDUAL_YIELD
else
    set --
fi
clang -std=gnu11 -O2 "$@" -Iinclude -Ihx tests/model/residual-rms.c -lm -o "$work/host"
if [[ $# -ne 0 ]]; then
    "$work/host" yield
else
    "$work/host"
fi
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    ubuntu:24.04 bash -euo pipefail -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        sdk=/job/Hexagon_SDK/6.4.0.2
        /job/Tools/bin/hexagon-clang -std=gnu11 -O2 -mv81 -mhvx -mhvx-length=128B -mhmx \
            -I"$sdk/incs" -I"$sdk/incs/stddef" -I"$sdk/rtos/qurt/computev81/include/qurt" \
            "$@" -I/src/include -I/src/hx /src/tests/model/residual-rms.c -lm -o check
        if [[ $# -ne 0 ]]; then
            /job/Tools/bin/hexagon-sim -mv81 --plimit 10000000 --simulated_returnval check -- yield | tee yield.log
            grep -q "^PASS yield at PC=2" yield.log
            exit
        fi
        /job/Tools/bin/hexagon-sim -mv81 --plimit 230000000 --simulated_returnval check | tee parity.log
        grep -q "^PASS full row bits" parity.log
        /job/Tools/bin/hexagon-sim -mv81 --timing --plimit 200000000 --simulated_returnval check -- bench | tee bench.log
        grep -q "^boundaries=128 rows=1 final_bank_clock=128$" bench.log' bash "$@"
