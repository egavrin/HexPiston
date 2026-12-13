#!/usr/bin/env bash
# Arguments: converted draft, directory written by tests/dflash/core.py --sim-inputs.
set -euo pipefail
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
head -c 285086848 "$1" > "$work/weights"
for input in taps embeddings hidden feature; do cp "$2/$input" "$work/$input"; done
cd "$(dirname "$0")/../.."
test_name=dflash-core
source tests/hx/hmx-test.inc
# Identical inputs must produce the same bytes across scheduling changes.
(cd "$work" && sha256sum verified.bin)
