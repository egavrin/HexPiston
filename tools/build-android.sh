#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 pack | expert | bench | {full|diagnostic} [ANDROID_TOKENIZER_ARCHIVE]" >&2
    exit 2
}

mode=${1:-}
case "$mode" in
    pack|expert|bench) [[ $# == 1 ]] || usage ;;
    full|diagnostic) [[ $# -le 2 ]] || usage ;;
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

if [[ "$mode" == full || "$mode" == diagnostic ]]; then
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
if [[ "$mode" == pack || "$mode" == full || "$mode" == diagnostic ]]; then
    "$cxx" -std=c++17 -fexceptions -O2 -Iinclude -c weights/qx_pack.cpp -o "$out/pack.o"
    "$cxx" -std=c++17 -O2 -Iinclude -static-libstdc++ weights/pack_cli.cpp "$out/pack.o" "$out/weights.o" -o "$out/qx-pack"
    if [[ "$mode" == pack ]]; then exit 0; fi
fi
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon build inputs directory}"
profile_flag=
if [[ "$mode" == full ]]; then
    profile_flag=-DQX_OPPO_PRODUCTION=1
    hx/build.sh --production model/graph_dsp.c
elif [[ "$mode" == diagnostic ]]; then
    QX_DENSE_Q8_HF_FAST=${QX_DENSE_Q8_HF_FAST:-1} QX_MOE_VTCM_PIPELINE=${QX_MOE_VTCM_PIPELINE:-1} \
        QX_GDN_HVX_ENABLE=${QX_GDN_HVX_ENABLE:-1} hx/build.sh model/graph_dsp.c
elif [[ "$mode" == bench ]]; then
    hx/build.sh --bench
else
    hx/build.sh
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

if [[ "$mode" == full || "$mode" == diagnostic ]]; then
    "$cc" -std=c11 -O2 -Iinclude -c weights/q5_head.c -o "$out/q5_head.o"
    "$cc" ${profile_flag:+"$profile_flag"} -std=c11 -O2 -Iinclude -Ihx -c model/graph_host.c -o "$out/graph_host.o"
    "$cxx" ${profile_flag:+"$profile_flag"} -std=c++17 -O2 -Iinclude -Ihx -static-libstdc++ model/main.cpp "$out/graph_host.o" "$out/q5_head.o" \
        "$tokenizer" "$out/pack.o" "${libs[@]}" -o "$out/qx-run"
fi
echo "Built Android $mode target in $out"
