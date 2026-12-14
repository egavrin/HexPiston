#!/usr/bin/env bash
# Arguments: converted draft, directory written by tests/dflash/core.py --sim-inputs.
set -euo pipefail
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
case $(wc -c < "$1") in
    420172928) bytes=285086848 ;;
    296965248) bytes=161879168 ;;
    *) echo "Unknown draft pack size" >&2; exit 1 ;;
esac
head -c "$bytes" "$1" > "$work/weights"
for input in taps embeddings hidden feature; do cp "$2/$input" "$work/$input"; done
cd "$(dirname "$0")/../.."
test_name=dflash-core
source tests/hx/hmx-test.inc
# Identical inputs must produce the same bytes across scheduling changes.
(cd "$work" && sha256sum verified.bin)
