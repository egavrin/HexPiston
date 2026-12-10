#!/usr/bin/env bash
set -euo pipefail
build=$1
shift
sdk=/job/Hexagon_SDK/6.4.0.2
bin=/job/Tools/bin
"$sdk/ipc/fastrpc/qaic/Ubuntu/qaic" -I "$sdk/incs" -I "$sdk/incs/stddef" -o "$build/gen" hx/qx_rpc.idl
if [[ ${1:-} == --runtime-only ]]; then shift; fi
"$bin/hexagon-clang++" -std=c++14 -mv81 -mhvx -mhvx-length=128B -mhmx -O2 -ffp-contract=off -fPIC \
    -fno-exceptions -fno-rtti -Iinclude -Ihx -I"$sdk/incs" -I"$sdk/incs/stddef" \
    -c hx/compact.cpp -o "$build/compact.o"
if [[ ${1:-} == --bench ]]; then
    shift
    "$bin/hexagon-clang++" -std=c++14 -mv81 -mhvx -mhvx-length=128B -mhmx -O2 -ffp-contract=off -fPIC \
        -fno-exceptions -fno-rtti -Iinclude -Ihx -I"$sdk/incs" -I"$sdk/incs/stddef" \
        -I"$sdk/rtos/qurt/computev81/include/qurt" -c hx/bench/dsp.cpp -o "$build/bench-dsp.o"
    set -- -DQX_BUILD_BENCH hx/bench/dma_probe.c "$build/bench-dsp.o" "$@"
fi
"$bin/hexagon-clang" -mv81 -mhvx -mhvx-length=128B -mhmx -O2 -Wall -Wextra -fPIC -shared \
    -Iinclude -Ihx -I"$build/gen" -I"$sdk/incs" -I"$sdk/incs/stddef" \
    -I"$sdk/rtos/qurt/computev81/include/qurt" \
    hx/service.c hx/kernel.c hx/bank_dsp.c hx/dma.c "$build/compact.o" "$build/gen/qx_rpc_skel.c" "$@" -lm -o "$build/libqx_rpc_skel.so"
"$bin/hexagon-llvm-readelf" -h -d "$build/libqx_rpc_skel.so" > "$build/dsp-elf.log"
"$bin/hexagon-llvm-objdump" -d --disassemble-symbols=hmx_mac,qx_dsp_panel_matmul,qx_dsp_matmul \
    "$build/libqx_rpc_skel.so" > "$build/dsp-kernel.asm"
grep -q 'activation.hf = mxmem' "$build/dsp-kernel.asm"
grep -q 'weight.hf = mxmem' "$build/dsp-kernel.asm"
grep -q ':after.hf = acc' "$build/dsp-kernel.asm"
