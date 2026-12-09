#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=${QX_HX_BUILD:-build/hx}
evidence=${QX_HX_EVIDENCE:-$build/evidence}
if [[ $# != 0 && $# != 5 ]]; then echo "Usage: run.sh [x gate up down expected]" >&2; exit 2; fi
adb_cmd=(adb)
if [[ -n ${ANDROID_TRANSPORT_ID:-} ]]; then adb_cmd+=(-t "$ANDROID_TRANSPORT_ID"); fi
device=$("${adb_cmd[@]}" shell getprop ro.product.model | tr -d '\r')
[[ "$device" == CPH2765 ]]
remote=$("${adb_cmd[@]}" shell mktemp -d /data/local/tmp/qx_hmx.XXXXXX | tr -d '\r')
[[ "$remote" =~ ^/data/local/tmp/qx_hmx\.[A-Za-z0-9]+$ ]]
trap '"${adb_cmd[@]}" shell rm -rf "$remote" >/dev/null' EXIT
mkdir -p "$evidence"
{ printf 'device=%s\n' "$device"; printf 'command=%q' "$0"; printf ' %q' "$@"; printf '\n'
  printf 'limits: relative L2 < 0.002, missing module rejects open\n'
  shasum -a 256 hx/*.c hx/*.h hx/*.idl include/qx_hmx.h tests/hx/*.c \
     "$build/qx-hmx-check" "$build/libqx_rpc_skel.so" "$@"
} > "$evidence/inputs.log"
"${adb_cmd[@]}" push "$build/qx-hmx-check" "$build/libqx_rpc_skel.so" "$remote/" >/dev/null
"${adb_cmd[@]}" shell "cd '$remote' && chmod 700 qx-hmx-check && printf '0x1f' > qx-hmx-check.farf"
start=$("${adb_cmd[@]}" shell "date '+%m-%d %H:%M:%S.000'" | tr -d '\r')
run="cd '$remote' && ADSP_LIBRARY_PATH=\$PWD timeout 120 ./qx-hmx-check"
"${adb_cmd[@]}" shell "$run" 2>&1 | tee "$evidence/hmx.log"
grep -q '^QX_HMX_PASS' "$evidence/hmx.log"
if [[ $# == 5 ]]; then
    files=(x gate up down expected)
    for name in "${files[@]}"; do "${adb_cmd[@]}" push "$1" "$remote/$name" >/dev/null; shift; done
    "${adb_cmd[@]}" shell "$run x gate up down expected" 2>&1 | tee "$evidence/expert.log"
    grep -q '^QX_HMX_PASS' "$evidence/expert.log"
fi
"${adb_cmd[@]}" logcat -d -T "$start" -s adsprpc | grep -E 'CDSP0:.*(Module libqx_rpc_skel.so opened|QX_V81 cDSP session open)' > "$evidence/loader.log"
grep -q 'Module libqx_rpc_skel.so opened' "$evidence/loader.log"
"${adb_cmd[@]}" shell "mv '$remote/libqx_rpc_skel.so' '$remote/disabled.so'"
rc=0
"${adb_cmd[@]}" shell "$run" > "$evidence/missing.log" 2>&1 || rc=$?
[[ $rc == 1 ]]
grep -q 'open cDSP failed' "$evidence/missing.log"
