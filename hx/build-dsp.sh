#!/usr/bin/env bash
set -euo pipefail
build=$1
shift
sdk=/job/Hexagon_SDK/6.4.0.2
bin=/job/Tools/bin
"$sdk/ipc/fastrpc/qaic/Ubuntu/qaic" -I "$sdk/incs" -I "$sdk/incs/stddef" -o "$build/gen" hx/qx_rpc.idl
compact_flags=()
dsp_c_flags=()
if [[ ${1:-} == --production ]]; then
    shift
    compact_flags=(-DQX_DENSE_Q8_HF_FAST=1)
    dsp_c_flags=(-DQX_OPPO_PRODUCTION=1 -DQX_MOE_VTCM_PIPELINE=1 -DQX_GDN_HVX_ENABLE=1)
else
    if [[ ${QX_DENSE_Q8_HF_FAST:-0} == 1 ]]; then compact_flags+=(-DQX_DENSE_Q8_HF_FAST=1); fi
    if [[ ${QX_MOE_VTCM_PIPELINE:-0} == 1 ]]; then dsp_c_flags+=(-DQX_MOE_VTCM_PIPELINE=1); fi
    if [[ ${QX_GDN_HVX_ENABLE:-0} == 1 ]]; then dsp_c_flags+=(-DQX_GDN_HVX_ENABLE=1); fi
fi
"$bin/hexagon-clang++" "${compact_flags[@]}" -std=c++14 -mv81 -mhvx -mhvx-length=128B -mhmx -O2 -ffp-contract=off -fPIC \
    -fno-exceptions -fno-rtti -Iinclude -Ihx -I"$sdk/incs" -I"$sdk/incs/stddef" \
    -c hx/compact.cpp -o "$build/compact.o"
if [[ ${1:-} == --bench ]]; then
    shift
    "$bin/hexagon-clang++" -std=c++14 -mv81 -mhvx -mhvx-length=128B -mhmx -O2 -ffp-contract=off -fPIC \
        -fno-exceptions -fno-rtti -Iinclude -Ihx -I"$sdk/incs" -I"$sdk/incs/stddef" \
        -I"$sdk/rtos/qurt/computev81/include/qurt" -c hx/bench/dsp.cpp -o "$build/bench-dsp.o"
    set -- -DQX_BUILD_BENCH hx/dma.c hx/bench/dma_probe.c "$build/bench-dsp.o" "$@"
fi
"$bin/hexagon-clang" "${dsp_c_flags[@]}" -mv81 -mhvx -mhvx-length=128B -mhmx -O2 -Wall -Wextra -fPIC -shared \
    -Iinclude -Ihx -I"$build/gen" -I"$sdk/incs" -I"$sdk/incs/stddef" \
    -I"$sdk/rtos/qurt/computev81/include/qurt" \
    hx/service.c hx/kernel.c hx/bank_dsp.c "$build/compact.o" "$build/gen/qx_rpc_skel.c" "$@" -lm -o "$build/libqx_rpc_skel.so"
"$bin/hexagon-llvm-readelf" -h -d "$build/libqx_rpc_skel.so" > "$build/dsp-elf.log"
"$bin/hexagon-llvm-objdump" -d --disassemble-symbols=hmx_mac,qx_dsp_panel_matmul,qx_dsp_matmul \
    "$build/libqx_rpc_skel.so" > "$build/dsp-kernel.asm"
grep -q 'activation.hf = mxmem' "$build/dsp-kernel.asm"
grep -q 'weight.hf = mxmem' "$build/dsp-kernel.asm"
grep -q ':after.hf = acc' "$build/dsp-kernel.asm"
