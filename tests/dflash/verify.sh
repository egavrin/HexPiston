#!/usr/bin/env bash
# Check real CLI framing, then replay scripted target and transport outcomes.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-O2 -Iinclude -Ihx -Imodel -ffunction-sections -fdata-sections)
clang++ -std=c++17 "$@" "${flags[@]}" tests/model/startup-overlap.cpp -pthread -o "$work/cli"
"$work/cli" 2>"$work/cli.log" || { cat "$work/cli.log" >&2; exit 1; }
python3 - "$work/cli.log" <<'PY'
import re
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text().splitlines()
rows = [line for line in lines if line.startswith("generated[")]
ids = [int(m[1]) for line in rows
       if (m := re.fullmatch(r"generated\[(\d+)\]=1 elapsed_s=\d+\.\d{6}", line))]
# Eleven fixed-count target runs, one verified batch, draft EOS, and draft EOS with the prompt from standard input.
expected = list(range(4)) * 12 + [0, 0]
if len(rows) != len(expected) or ids != expected:
    sys.exit(f"expected {len(expected)} separate token records, saw {len(rows)} lines and {len(ids)} valid records")
# The Q4_K header appears for the direct prompt and for the prompt from standard input.
if any(lines.count(f"draft=dflash2_{kind} max_verify_rows=24") != count for kind, count in (("q8", 1), ("q4k", 2))):
    sys.exit("missing draft header or merged records")
print("PASS CLI emitted 50 complete token records")
PY
python3 -B tests/dflash/rounds.py
clang++ -std=c++17 "$@" "${flags[@]}" -c weights/qx_weights.cpp -o "$work/weights.o"
clang -std=gnu11 "$@" "${flags[@]}" -c weights/q5_head.c -o "$work/head.o"
for src in tests/dflash/{target,resident}.c tests/model/head-dispatch.c tests/hx/gdn-verify.c; do
    clang -std=gnu11 "$@" "${flags[@]}" -c "$src" -o "$work/check.o"
    clang++ "$@" -Wl,--gc-sections "$work/check.o" "$work/weights.o" "$work/head.o" -lm -pthread -o "$work/check"
    "$work/check"
    echo "PASS $src"
done
