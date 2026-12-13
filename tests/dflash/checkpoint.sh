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
python=${PYTHON:-python3}
for kind in q8 q4-k; do
    pack="$work/$kind.qxdf"
    args=()
    if [[ "$kind" == q4-k ]]; then args+=(--q4-k); fi
    "$python" tests/dflash/pack.py "$src" "$pack" "${args[@]}"
    sha256sum "$pack"
    # The native reader rejects any bytes outside the pinned set.
    "$python" tests/dflash/selector.py "$pack"
    "$python" tests/dflash/core.py "$pack" --sim-inputs "$work/inputs"
    bash tests/hx/dflash-core.sh "$pack" "$work/inputs"
done
