#!/usr/bin/env python3
"""Convert RadixArk/Qwen4-35B-A3B-Dflash2 to the v81 companion pack.

The input SHA pins the optional model to one Safetensors file and schema.
Only NumPy is required. No model code is loaded or executed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

REVISION = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
SOURCE = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
HEADER = struct.Struct("<8sII32s32s48x")


def encode(rows, tiled):
    """One positive FP16 scale per 32 values, nearest-even signed codes."""
    n, k = rows.shape
    blocks = rows.reshape(n, k // 32, 32)
    step = np.max(np.abs(blocks), axis=-1, keepdims=True) / np.float32(127)
    scales = step.astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("non-finite scale")
    code = np.divide(blocks, step, out=np.zeros_like(blocks), where=step != 0)
    codes = np.clip(np.rint(code), -127, 127).astype(np.int8)
    packed = np.concatenate((scales.view("u1"), codes.view("u1")), axis=-1)
    if tiled:
        # Match qx_dense_reorder_panel(QX_DENSE_V1), 32 output rows per panel.
        packed = packed.reshape(n // 32, 32, k // 32, 34).transpose(0, 2, 3, 1)
    return packed.tobytes()


def convert(src, output):
    with src.open("rb") as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
        if h.hexdigest() != SOURCE:
            raise ValueError(f"expected model.safetensors from RadixArk/Qwen4-35B-A3B-Dflash2@{REVISION}")
        f.seek(0)
        length = int.from_bytes(f.read(8), "little")
        index = json.loads(f.read(length))
        mapped = np.memmap(f, mode="r", dtype="<u2", offset=length + 8)
    digest = hashlib.sha256()
    output.write(bytes(HEADER.size))

    def write(name, *, matrix=False, tile=True, tap=None):
        spec = index[name]
        lo, hi = spec["data_offsets"]
        if spec["dtype"] != "BF16":
            raise ValueError(f"unexpected dtype for {name}")
        raw = mapped[lo // 2:hi // 2].reshape(spec["shape"])
        if tap is not None:
            raw = raw[:, tap * 2048:(tap + 1) * 2048]
        for start in range(0, len(raw), 512):
            values = (raw[start:start + 512].astype("<u4") << 16).view("<f4")
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite source value in {name}")
            chunk = encode(values, tile) if matrix else values.tobytes()
            digest.update(chunk)
            output.write(chunk)

    write("hidden_norm.weight")
    write("norm.weight")
    # Each context feature is projected separately. K stays within the DSP
    # kernel limit and the five contributions are accumulated in FP32.
    for tap in range(5):
        write("fc.weight", matrix=True, tap=tap)
    write("candidate_selector.hidden_projection.weight", matrix=True)
    for layer in range(5):
        prefix = f"layers.{layer}."
        for key in ("input_layernorm.weight", "post_attention_layernorm.weight",
                    "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                    "attention_conv.base_kernel", "mlp_conv.base_kernel"):
            write(prefix + key)
        for key in ("attention_conv.kernel_projection", "self_attn.q_proj",
                    "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                    "mlp_conv.kernel_projection", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            write(prefix + key + ".weight", matrix=True)
    for side in ("predecessor", "successor"):
        write(f"candidate_selector.{side}_codebook", matrix=True, tile=False)
    size = output.tell()
    output.seek(0)
    output.write(HEADER.pack(b"QXDFL2\0\0", 1, size, bytes.fromhex(SOURCE), digest.digest()))
    return size, digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("safetensors", type=Path)
    ap.add_argument("output", type=Path, help="new file, destination must not exist")
    args = ap.parse_args()
    if args.output.exists():
        ap.error(f"file already exists: {args.output}")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "draft"
        with path.open("wb") as out:
            try:
                size, checksum = convert(args.safetensors, out)
            except ValueError as exc:
                ap.error(str(exc))
        # Publish complete bytes atomically without replacing an existing file.
        os.link(path, args.output)
    print(f"version=1 bytes={size} payload_sha256={checksum}")


if __name__ == "__main__":
    main()
