#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon tools directory}"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -w /tmp \
    ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        for test in hx/prefill-io model/qsa-hvx model/qsa-index model/vocab-scan model/router-batch; do
            /job/Tools/bin/hexagon-clang -O2 -mv81 -mhvx -mhvx-length=128B -mhmx -I/src/include -I/src/hx -I/src/model \
                /src/tests/$test.c -lhexagon -lm -o check
            /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check
        done'
