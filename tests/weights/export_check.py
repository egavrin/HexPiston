"""Check a qx-pack export directory: safetensors headers, offsets, alignment and manifest.json.

python3 -I tests/weights/export_check.py EXPORT_DIR [TENSOR ...]
Each named tensor also prints its shape, mean and root mean square.
"""
import json
import os
import struct
import sys

SIZES = {"F32": 4, "F16": 2, "BF16": 2}


def shard(path):
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    assert (8 + length) % 8 == 0, f"{path}: data start not 8-byte aligned"
    data = os.path.getsize(path) - 8 - length
    header.pop("__metadata__", None)
    end = 0
    for name, t in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
        a, b = t["data_offsets"]
        size = SIZES[t["dtype"]]
        count = 1
        for d in t["shape"]:
            count *= d
        assert a == end, f"{path}: {name} not contiguous ({a} != {end})"
        assert a % size == 0, f"{path}: {name} not aligned"
        assert b - a == count * size, f"{path}: {name} size does not match shape"
        end = b
    assert end == data, f"{path}: data length {data} != {end}"
    return header, 8 + length


def main():
    root, names = sys.argv[1], sys.argv[2:]
    with open(os.path.join(root, "manifest.json")) as f:
        manifest = json.load(f)
    tensors = {}
    for file in sorted(os.listdir(root)):
        if file.endswith(".safetensors"):
            header, start = shard(os.path.join(root, file))
            for name, t in header.items():
                assert name not in tensors, f"{name} in two shards"
                tensors[name] = (file, start, t)
    assert len(manifest["tensors"]) == len(tensors), "manifest and shards differ"
    assert len(manifest["pack"]["sha256"]) == 64 and int(manifest["pack"]["sha256"], 16) >= 0, "pack SHA-256"
    for m in manifest["tensors"]:
        file, _, t = tensors[m["name"]]
        assert m["file"] == file and m["dtype"] == t["dtype"] and m["shape"] == t["shape"], m["name"]
        assert m["gguf_name"] and m["stored_kind"] and m["layout"], m["name"]
    print(f"PASS {len(tensors)} tensors in {len({v[0] for v in tensors.values()})} shards, pack version "
          f"{manifest['pack']['version']} record {manifest['pack']['integrity_record'][:16]}")
    for name in names:
        file, start, t = tensors[name]
        a, b = t["data_offsets"]
        code = {"F32": "<f", "F16": "<e", "BF16": "<H"}[t["dtype"]]
        total = square = 0.0
        with open(os.path.join(root, file), "rb") as f:
            f.seek(start + a)
            left = b - a
            while left:
                chunk = f.read(min(left, 1 << 24))
                left -= len(chunk)
                for (v,) in struct.iter_unpack(code, chunk):
                    if t["dtype"] == "BF16":
                        (v,) = struct.unpack("<f", struct.pack("<I", v << 16))
                    total += v
                    square += v * v
        count = (b - a) // SIZES[t["dtype"]]
        print(f"{name} {t['dtype']} shape={t['shape']} mean={total / count:.6g} rms={(square / count) ** 0.5:.6g}")


if __name__ == "__main__":
    main()
