#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 pack | expert | bench | full [ANDROID_TOKENIZER_ARCHIVE]" >&2
    exit 2
}

mode=${1:-}
case "$mode" in
    pack|expert|bench) [[ $# == 1 ]] || usage ;;
    full) [[ $# -le 2 ]] || usage ;;
    *) usage ;;
esac
tokenizer=${2:-}
if [[ -n "$tokenizer" && "$tokenizer" != /* ]]; then tokenizer="$PWD/$tokenizer"; fi
cd "$(dirname "$0")/.."
export QX_HX_BUILD=${QX_HX_BUILD:-build/android-$mode}
out=$QX_HX_BUILD
case "$out" in /*|*..*) echo "QX_HX_BUILD must be a relative project path" >&2; exit 2;; esac

if [[ "$mode" == full ]]; then
    for program in qx-expert qx-hmx-check qx-bench; do
        if [[ -e "$out/$program" || -L "$out/$program" ]]; then
            echo "Production output contains $program. Set QX_HX_BUILD to a separate directory." >&2
            exit 2
        fi
    done
fi

if [[ "$mode" == full ]]; then
    tokenizer=${tokenizer:-tokenizer/target/aarch64-linux-android/release/libqx_tokenizer.a}
    for input in model/main.cpp model/graph_host.c model/graph_dsp.c "$tokenizer"; do
        [[ -f "$input" ]] || { echo "Missing $mode build input: $input" >&2; exit 1; }
    done
fi
: "${ANDROID_NDK_ROOT:?Set ANDROID_NDK_ROOT to the Android NDK installation}"
case "$(uname -s)" in
    Darwin) host=darwin-x86_64 ;;
    Linux) host=linux-x86_64 ;;
    *) echo "Use a macOS or Linux build host." >&2; exit 1 ;;
esac
bin="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/$host/bin"
cc="$bin/aarch64-linux-android31-clang"
cxx="$bin/aarch64-linux-android31-clang++"
mkdir -p "$out"
"$cxx" -std=c++17 -fexceptions -O2 -Iinclude -c weights/qx_weights.cpp -o "$out/weights.o"
if [[ "$mode" == pack || "$mode" == full ]]; then
    "$cxx" -std=c++17 -fexceptions -O2 -Iinclude -c weights/qx_pack.cpp -o "$out/pack.o"
    "$cc" -std=c11 -O2 -Iinclude -c weights/q5_head.c -o "$out/q5_head.o"
    "$cxx" -std=c++17 -O2 -Iinclude -static-libstdc++ weights/pack_cli.cpp weights/pack_export.cpp "$out/pack.o" "$out/weights.o" "$out/q5_head.o" -o "$out/qx-pack"
    if [[ "$mode" == pack ]]; then exit 0; fi
fi
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon build inputs directory}"
if [[ "$mode" == full ]]; then
    hx/build.sh --runtime-only model/graph_dsp.c
elif [[ "$mode" == bench ]]; then
    hx/build.sh --bench model/expert_dsp.c
else
    hx/build.sh model/expert_dsp.c
fi

libs=("$out/weights.o" "$out/libqx_hmx.a" -L"$QX_TOOLS_ROOT" -lcdsprpc -ldl -lm)
if [[ "$mode" != full ]]; then
    "$cc" -std=c11 -O2 -Iinclude -c model/expert_cli.c -o "$out/expert_cli.o"
    "$cxx" -static-libstdc++ "$out/expert_cli.o" "${libs[@]}" -o "$out/qx-expert"
fi

if [[ "$mode" == bench ]]; then
    sdk="$QX_TOOLS_ROOT/Hexagon_SDK/6.4.0.2"
    "$cxx" -std=c++17 -O2 -Wall -Wextra -Iinclude -I"$sdk/incs" -I"$sdk/incs/stddef" \
        -I"$sdk/ipc/fastrpc/rpcmem/inc" -static-libstdc++ hx/bench/main.cpp hx/bench/storage.cpp hx/bench/map.cpp "${libs[@]}" -o "$out/qx-bench"
fi

if [[ "$mode" == full ]]; then
    model_flags=(-O2 -Iinclude -Ihx)
    if [[ ${QX_PREFILL_PROFILE:-0} == 1 ]]; then model_flags+=(-DQX_PREFILL_PROFILE); fi
    "$cxx" -std=c++17 -fexceptions -O2 -Iinclude -c weights/qx_dflash.cpp -o "$out/dflash.o"
    "$cc" -std=c11 "${model_flags[@]}" -c model/graph_host.c -o "$out/graph_host.o"
    "$cxx" -std=c++17 "${model_flags[@]}" -static-libstdc++ model/main.cpp "$out/graph_host.o" "$out/dflash.o" "$out/q5_head.o" \
        "$tokenizer" "$out/pack.o" "${libs[@]}" -o "$out/qx-run"
fi
echo "Built Android $mode target in $out"
