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


def encode_q4_k(rows):
    """Affine groups of 32 sharing two FP16 factors per 256 weights."""
    n, k = rows.shape
    x = rows.reshape(n, k // 256, 8, 32)
    lo = np.minimum(x.min(axis=-1), 0)
    hi = np.maximum(x.max(axis=-1), 0)

    def factors(values):
        d = values.max(axis=-1, keepdims=True) / np.float32(63)
        ratio = np.divide(values, d, out=np.zeros_like(values), where=d != 0)
        codes = np.rint(ratio).astype(np.uint8)
        scale = d.astype("<f2")
        if not np.isfinite(scale).all():
            raise ValueError("non-finite Q4_K scale")
        return scale, codes, (scale.astype(np.float32) * codes)[..., None]

    d, scales, step = factors((hi - lo) / np.float32(15))
    dmin, mins, bias = factors(-lo)
    values = np.divide(x + bias, step, out=np.zeros_like(x), where=step != 0)
    q = np.clip(np.rint(values), 0, 15).astype(np.uint8)
    # Put the high two bits of groups 4..7 above groups 0..3.
    meta = np.concatenate((scales[..., :4] | ((scales[..., 4:] >> 4) << 6),
                           mins[..., :4] | ((mins[..., 4:] >> 4) << 6),
                           (scales[..., 4:] & 15) | ((mins[..., 4:] & 15) << 4)), axis=-1)
    low_high = q[..., 0::2, :] | (q[..., 1::2, :] << 4)
    # qx_k_panel.h: 32 output channels per tile. The first vector has
    # all d and dmin halves, then 3 metadata vectors and 32 code vectors.
    shape = (n // 32, 32, k // 256)
    tiles = np.empty((n // 32, k // 256, 4608), dtype="u1")
    for start, field in ((0, d), (64, dmin)):
        tiles[..., start:start+64] = field.view("u1").reshape(*shape, 2).transpose(0, 2, 1, 3).reshape(
            n // 32, k // 256, 64)
    for start, size, field in ((128, 384, meta), (512, 4096, low_high)):
        tiles[..., start:start+size] = field.reshape(*shape, -1, 4).transpose(0, 2, 3, 1, 4).reshape(
            n // 32, k // 256, size)
    return tiles.tobytes()


def convert(src, output, q4):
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
            if matrix and q4 and name.startswith("layers."):
                chunk = encode_q4_k(values)
            else:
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
    output.write(HEADER.pack(b"QXDFL2\0\0", 2 if q4 else 1, size, bytes.fromhex(SOURCE), digest.digest()))
    return size, digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("safetensors", type=Path)
    ap.add_argument("output", type=Path, help="new file, destination must not exist")
    ap.add_argument("--q4-k", action="store_true",
                    help="use tiled Q4_K for the five draft layers (v2), preserving Q8 context and selector")
    args = ap.parse_args()
    if args.output.exists():
        ap.error(f"file already exists: {args.output}")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "draft"
        with path.open("wb") as out:
            try:
                size, checksum = convert(args.safetensors, out, args.q4_k)
            except ValueError as exc:
                ap.error(str(exc))
        # Publish complete bytes atomically without replacing an existing file.
        os.link(path, args.output)
    print(f"version={2 if args.q4_k else 1} bytes={size} payload_sha256={checksum}")


if __name__ == "__main__":
    main()
