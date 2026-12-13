#!/usr/bin/env bash
# Rebuild from the pinned upstream checkpoint, check every tensor, test the
# native selector and causal blocks, and run the same blocks on simulated v81.
set -euo pipefail
if (( $# != 1 )); then
    echo "usage: $0 /path/to/RadixArk/model.safetensors" >&2
    exit 2
fi
: "${QX_TOOLS_ROOT:?Set QX_TOOLS_ROOT to the Hexagon SDK and tools directory}"
src=$(realpath "$1")
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
pack="$work/draft.qxdf"
python=${PYTHON:-python3}
"$python" tests/dflash/pack.py "$src" "$pack"
echo "e3a669c7bf594dc125c5971a3258260c3e34ff47af6fabde25be0b00c06a1406  $pack" | sha256sum -c -
"$python" tests/dflash/selector.py "$pack"
"$python" tests/dflash/core.py "$pack" --sim-inputs "$work/inputs"
bash tests/hx/dflash-core.sh "$pack" "$work/inputs"
