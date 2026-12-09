"""Generate real-block and real-expert numerical fixtures on the workstation."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from decode import decode
from shards import FORMATS, REV, TRUNK, Shard


def save_array(path, data):
    data = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))
    if not np.isfinite(data).all():
        raise ValueError(f"{path.name} contains a nonfinite value")
    payload = data.tobytes()
    path.write_bytes(payload)
    return dict(shape=list(data.shape), dtype=data.dtype.str, sha256=hashlib.sha256(payload).hexdigest())


def manifest(path, **entries):
    (path / "manifest.json").write_text(json.dumps(
        dict(shard_revision=REV, trunk_sha256=TRUNK[2], **entries), indent=2, allow_nan=False) + "\n")


def block_fixtures(shard, path):
    path.mkdir(parents=True, exist_ok=True)
    examples = {}
    for name, (_, kind, offset) in shard.tensors.items():
        examples.setdefault(kind, (name, offset))
    if set(examples) != FORMATS.keys():
        raise ValueError("unexpected set of quantization formats")

    def snapshot(kind):
        fmt, count, size = FORMATS[kind]
        name, start = examples[kind]
        data = shard.read(start, size)
        encoded, decoded = fmt + ".bin", fmt + ".f32"
        (path / encoded).write_bytes(data)
        spec = save_array(path / decoded, decode(data, kind))
        return dict(format=fmt, type_id=kind, tensor=name, absolute_offset=start, count=count,
                    encoded=encoded, encoded_sha256=hashlib.sha256(data).hexdigest(),
                    decoded=decoded, decoded_sha256=spec["sha256"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        blocks = list(pool.map(snapshot, sorted(examples)))
    manifest(path, blocks=blocks)


def expert_fixtures(shard, root):
    root.mkdir(exist_ok=True, parents=True)
    weights = {}
    weight_specs = {}
    for key in ("gate", "up", "down"):
        name = f"blk.0.ffn_{key}_exps.weight"
        shape, kind, offset = shard.tensors[name]
        data = shard.packed(name, 0, shape[1])
        decoded = decode(data, kind).reshape(shape[1:])
        weights[key] = decoded.astype(np.float16)
        with_name = key + ".fp16"
        weight_specs[with_name] = dict(tensor=name, absolute_offset=offset,
                                       packed_sha256=hashlib.sha256(data).hexdigest(),
                                       **save_array(root / with_name, weights[key]))
    manifest(root, layer=0, expert=0, weights=weight_specs)
    for count in (1, 3):
        case = root.parent / f"expert-{count}"
        case.mkdir(exist_ok=True)
        i = np.arange(count * 2048, dtype=np.int32).reshape(count, 2048)
        x = (((i * 37 + (i // 2048) * 11) % 257 - 128) / 128).astype(np.float16)
        # Each row uses an independent F32 reduction, also for the multi-token case.
        def project(inputs, weight):
            w = weight.astype(np.float32)
            return np.stack([np.sum(w * row.astype(np.float32), axis=-1, dtype=np.float32) for row in inputs])
        gate = project(x, weights["gate"])
        up = project(x, weights["up"])
        swiglu = gate / (1 + np.exp(-gate)) * up
        output = project(swiglu, weights["down"])
        arrays = {name: save_array(case / name, array) for name, array in
                  (("input.f16", x), ("gate.f32", gate), ("up.f32", up), ("swiglu.f32", swiglu), ("output.f32", output))}
        manifest(case, layer=0, expert=0, weights="../expert-weights/manifest.json",
                 precision="binary16 operands, F32 row sums, F32 SwiGLU, F32 output", arrays=arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trunk", type=Path, help="Local verified shard. Default uses Hub HTTP ranges.")
    p.add_argument("--cache", type=Path, help="Optional verified byte-range cache.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    shard = Shard(TRUNK, args.trunk, args.cache)
    if len(shard.tensors) != 911:
        raise ValueError("unexpected trunk tensor count")
    block_fixtures(shard, args.out / "blocks")
    expert_fixtures(shard, args.out / "expert-weights")


if __name__ == "__main__":
    main()
