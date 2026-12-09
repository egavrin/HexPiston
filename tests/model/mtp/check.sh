#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
fixture=${QX_TOOLS_ROOT:-/tmp/qwen4-v81-tools.qUAQRnbw}
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
inc=(-Iinclude -Imodel -Ihx -Ibuild/activation-panel/mock)
sources=(tests/model/mtp/fixture.c tests/model/mtp/observe.c build/direct-head-guarded-mtp/mock-banks.c weights/q5_head.c)
if [ "${QX_TEST_MTP_PUT_FAIL:-}" = 1 ]; then
    sources+=(tests/model/mtp/release.c)
    inc+=(-DQX_TEST_MTP_RELEASE_MAIN)
fi
for src in "${sources[@]}"; do
    clang -std=gnu11 -O2 "${inc[@]}" -c "$src" -o "$d/$(basename "$src").o"
done
clang++ -std=c++17 -O2 -ffp-contract=off "${inc[@]}" -include build/compact-first/host-check.hpp \
    "$d"/*.o build/prefill-slab/source/hx/compact.cpp weights/qx_weights.cpp weights/qx_pack.cpp -o "$d/check"
python3 - "$fixture/layer-fixture" "$d/ple.gguf" <<'PY'
import pathlib, re, sys
fixture = pathlib.Path(sys.argv[1])
raw = (fixture / "rows.bin").read_bytes()
with open(sys.argv[2], "wb") as out:
    out.write((fixture / "header.bin").read_bytes())
    out.truncate(21760487616)
    for skip, seek in re.findall(r"skip=(\d+) seek=(\d+)", (fixture / "prepare.sh").read_text()):
        out.seek(int(seek))
        out.write(raw[int(skip):int(skip) + 136])
PY
shasum -a 256 model/mtp_{host,dsp}.inc model/graph_{host,dsp}.c tests/model/mtp/{fixture,observe}.c
export QX_Q5_HEAD_LAYOUT=0 QX_DENSE_LAYOUT=0 QX_FIXED_WINDOWS=${QX_TEST_MTP_STAGE:-0}
if [ "$#" -eq 0 ]; then set -- first:2 middle:4 all:3 eos:4; fi
for spec do
    echo "fixture=$spec"
    if [ "$spec" = numerical:2 ]; then
        env -u ZERO_MATMUL -u SCENARIO WIDTH=2 "$d/check" "$fixture"/*.gguf "$d/ple.gguf"
        continue
    fi
    ZERO_MATMUL=1 SCENARIO=${spec%:*} WIDTH=${spec#*:} "$d/check" "$fixture"/*.gguf "$d/ple.gguf"
done
