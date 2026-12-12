#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
test_name=qsa-prefill
clang -std=gnu11 -O2 -ffp-contract=off tests/hx/qsa-prefill.c -lm -o "$work/golden"
"$work/golden" "$work/cases.dat"
source tests/hx/hmx-test.inc
