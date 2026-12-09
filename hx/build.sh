#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the directory containing Hexagon_SDK, Tools, tool-deps and libcdsprpc.so}"
build=${QX_HX_BUILD:-build/hx}
case "$build" in /*|*..*) echo "QX_HX_BUILD must be a relative project path" >&2; exit 2;; esac
sdk=Hexagon_SDK/6.4.0.2
ndk=${ANDROID_NDK_ROOT:-/opt/homebrew/share/android-commandlinetools/ndk/28.2.13676358}
case "$(uname -s)" in Darwin) host=darwin-x86_64;; Linux) host=linux-x86_64;; *) exit 2;; esac
bin="$ndk/toolchains/llvm/prebuilt/$host/bin"
mkdir -p "$build/gen"
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src" -w /src \
    -e QX_MOE_VTCM_PIPELINE="${QX_MOE_VTCM_PIPELINE:-0}" -e QX_GDN_HVX_ENABLE="${QX_GDN_HVX_ENABLE:-0}" \
    -e QX_DENSE_Q8_HF_FAST="${QX_DENSE_Q8_HF_FAST:-0}" \
    -e LD_LIBRARY_PATH=/job/tool-deps/usr/lib/x86_64-linux-gnu ubuntu:24.04 \
    bash hx/build-dsp.sh "$build" "$@"
sdk="$QX_TOOLS_ROOT/$sdk"
includes=(-Iinclude -Ihx -I"$build/gen" -I"$sdk/incs" -I"$sdk/incs/stddef" -I"$sdk/ipc/fastrpc/rpcmem/inc")
if [[ ${1:-} == --bench ]]; then includes+=(-DQX_BUILD_BENCH); fi
cc="$bin/aarch64-linux-android31-clang"
"$cc" -O2 -Wall -Wextra "${includes[@]}" -c hx/host.c -o "$build/host.o"
"$cc" -O2 "${includes[@]}" -c "$build/gen/qx_rpc_stub.c" -o "$build/stub.o"
"$bin/llvm-ar" rcs "$build/libqx_hmx.a" "$build/host.o" "$build/stub.o"
if [[ ${1:-} != --production ]]; then
    "$cc" -O2 -Wall -Wextra "${includes[@]}" tests/hx/check.c tests/hx/faults.c "$build/libqx_hmx.a" \
        -Wl,--wrap=fastrpc_mmap,--wrap=fastrpc_munmap,--wrap=rpcmem_free \
        -L"$QX_TOOLS_ROOT" -lcdsprpc -lm -o "$build/qx-hmx-check"
fi
