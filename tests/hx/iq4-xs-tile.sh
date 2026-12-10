#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if [[ $# == 1 ]]; then
    mkdir "$work/parent"
    git archive "$1" hx include weights/vendor | tar -x -C "$work/parent"
    git show -s --format='parent=%H' "$1"
fi
if [[ -n ${QX_IQ4_PANEL:-} ]]; then
    cp "$QX_IQ4_PANEL" "$work/real-panel.bin"
fi
clang++ -O2 -std=c++14 -ffp-contract=off tests/hx/iq4-xs-tile.cpp -o "$work/golden"
"$work/golden" "$work/golden.bin"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    ubuntu:24.04 bash -euo pipefail -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        sdk=/job/Hexagon_SDK/6.4.0.2
        flags=(-std=c++14 -O2 -mv81 -mhvx -mhvx-length=128B -mhmx -ffp-contract=off -fno-exceptions -fno-rtti
               -I/src/include -I/src/hx -I"$sdk/incs" -I"$sdk/incs/stddef")
        for source in /out/parent /src; do
            [[ -d "$source" ]] || continue
            printf "source=%s\n" "$source"
            /job/Tools/bin/hexagon-clang++ "${flags[@]}" -ffunction-sections -fPIC \
                -c "$source/hx/compact.cpp" -o compact.o
            /job/Tools/bin/hexagon-clang++ "${flags[@]}" -Wl,--gc-sections /src/tests/hx/iq4-xs-tile.cpp compact.o -o check
            /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- golden.bin
            panel=()
            if [[ -f real-panel.bin ]]; then panel=(real-panel.bin); fi
            for offset in 0 1; do
                # Subtract the zero-round counters to exclude setup and warm-up.
                for rounds in 0 64; do
                    /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- "$offset" "$rounds" "${panel[@]}" 2>&1 |
                        sed -n "/measured_tiles=/p; /T0:/p; /Total:/p; /invalid IQ4_XS panel:/p"
                done
                if [[ -d /out/parent && -f real-panel.bin ]]; then
                    /job/Tools/bin/hexagon-sim -mv81 --simulated_returnval check -- "$offset" 0 \
                        real-panel.bin "${source##*/}-$offset.tiles" >/dev/null
                    if [[ "$source" == /src ]]; then
                        cmp "parent-$offset.tiles" "src-$offset.tiles"
                        printf "real_panel alignment=%u checked_words=8192 mismatches=0\n" "$offset"
                    fi
                fi
            done
        done'
