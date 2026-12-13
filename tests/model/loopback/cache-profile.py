#!/usr/bin/env python3
"""Reproduce the two v5 cache allocations from target-only routing traces."""
import argparse
import hashlib
import json
from pathlib import Path

PROMPTS = json.loads(Path(__file__).with_name("cache-prompts.json").read_text(encoding="utf-8"))
LAYERS, EXPERTS, STEPS = 40, 256, 64
STRIDE = 1138688 + 4096  # v5 record and the aligned slot header


def trace(folder, hist):
    report = json.loads((folder / "result.json").read_text())
    raw = (folder / "routes.txt").read_bytes()
    if (not report["passed"] or report["mode"] != "target" or report["decode_tokens"] != STEPS
            or report["routes_sha256"] != hashlib.sha256(raw).hexdigest()):
        raise ValueError(f"incomplete target run in {folder}")
    # An unbounded LRU stack models all capacities at once. Prefill primes
    # the stack in request order. Count only the following decode accesses.
    stack = [[] for _ in range(LAYERS)]
    expected = report["prompt_tokens"]
    records = 0
    for line in raw.decode("ascii").splitlines():
        kind, *numbers = line.split()
        pos, layer, *ids = map(int, numbers)
        if not 0 <= layer < LAYERS or not 1 <= len(ids) <= 8 or any(not 0 <= e < EXPERTS for e in ids):
            raise ValueError(f"invalid expert demand in {folder}")
        if kind == "D":
            if (pos, layer, len(ids)) != (expected + records // LAYERS, records % LAYERS, 8):
                raise ValueError(f"incomplete or reordered layer in {folder}")
            records += 1
        elif kind != "P" or records:
            raise ValueError(f"unexpected prefill in {folder}")
        recent = stack[layer]
        for e in ids:
            distance = EXPERTS
            if e in recent:
                distance = len(recent) - 1 - recent.index(e)
                recent.remove(e)
            if kind == "D":
                hist[layer][distance] += 1
            recent.append(e)
    if records != LAYERS * STEPS:
        raise ValueError(f"missing decode steps in {folder}")


def allocate(hist, mean):
    # Greedily spend up to 4 MiB on the layer with the greatest marginal
    # decrease in misses per MiB. Break ties in layer order.
    sizes = [18] * LAYERS
    while sum(sizes) < LAYERS * mean:
        def score(i):
            lo = sizes[i]
            n = min(4, 144 - lo, LAYERS * mean - sum(sizes))
            if not n:
                return -1
            return sum(hist[i][(lo << 20) // STRIDE:((lo + n) << 20) // STRIDE]) / n

        i = max(range(LAYERS), key=score)
        sizes[i] += min(4, 144 - sizes[i], LAYERS * mean - sum(sizes))
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompts", type=Path, help="create the calibration input directory")
    mode.add_argument("--runs", type=Path, help="output from run.py --target-routes")
    args = parser.parse_args()
    if args.prompts:
        args.prompts.mkdir(parents=True, exist_ok=False)
        for name, text in PROMPTS.items():
            (args.prompts / (name + ".txt")).write_bytes(text.encode("utf-8"))
        return
    manifest = json.loads((args.runs / "manifest.json").read_text())
    if not manifest["passed"]:
        raise ValueError("incomplete run")
    hist = [[0] * (EXPERTS + 1) for _ in range(LAYERS)]
    remaining = {text.encode("utf-8") for text in PROMPTS.values()}
    for folder in sorted(args.runs.glob("*/target")):
        remaining.remove((folder / "prompt.txt").read_bytes())
        trace(folder, hist)
    if remaining:
        raise ValueError("missing calibration prompts")
    print("revision", manifest["revision"], "decode expert accesses", sum(map(sum, hist)))
    for mean in (72, 112):
        print(mean * LAYERS, "MiB", allocate(hist, mean))


if __name__ == "__main__":
    main()
