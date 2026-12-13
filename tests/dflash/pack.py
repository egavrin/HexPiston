#!/usr/bin/env python3
"""Black-box packer check on the original RadixArk model, no network access.

Bad input, truncated files, an existing destination, incorrect tensor order,
wrong plane stride or endianness, activation scales and non-finite values can
all leave a plausible-looking pack. Check all 81 tensors independently.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from q4 import decode_q4_k

SOURCE = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
ROOT = Path(__file__).resolve().parents[2]


def convert(src, dest, succeeds, q4):
    cmd = [sys.executable, str(ROOT / "tools/pack-dflash.py"), str(src), str(dest)]
    if q4:
        cmd.append("--q4-k")
    p = subprocess.run(cmd, capture_output=True, text=True)
    if (p.returncode == 0) != succeeds:
        raise RuntimeError(f"{cmd} returned {p.returncode}\n{p.stdout}\n{p.stderr}")
    if succeeds:
        print(p.stdout, end="")


def inspect(src, dest, q4):
    with src.open("rb") as f:
        offset = int.from_bytes(f.read(8), "little")
        ref = json.loads(f.read(offset))
        ref.pop("__metadata__", None)
        offset += 8
    source = np.memmap(src, dtype="<u2", mode="r", offset=offset)
    data = np.memmap(dest, dtype="u1", mode="r")
    magic, version, size, provenance, checksum, reserved = struct.unpack_from("<8sII32s32s48s", data)
    assert magic == b"QXDFL2\0\0" and version == (2 if q4 else 1) and size == data.size and not any(reserved)
    assert provenance.hex() == SOURCE and hashlib.sha256(data[128:]).digest() == checksum
    assert size == (296965248 if q4 else 420172928)
    cursor = 128
    worst = 0.0
    names = set()
    errors = []

    def check(name, kind, tap=None):
        nonlocal cursor, worst
        item = ref[name]
        names.add(name)
        a, b = item["data_offsets"]
        assert item["dtype"] == "BF16"
        raw = source[a // 2:b // 2].reshape(item["shape"])
        if tap is not None:
            raw = raw[:, tap * 2048:(tap + 1) * 2048]
        if kind == "float":
            value = (raw.astype("<u4") << 16).view("<f4")
            assert np.array_equal(data[cursor:cursor + value.nbytes].view("<f4"), value.ravel()), name
            cursor += value.nbytes
            return
        n, k = raw.shape
        if q4 and name.startswith("layers."):
            assert kind == "tiled" and cursor % 128 == 0
            length = n * k // 256 * 144
            restored = decode_q4_k(data[cursor:cursor+length], n, k)
            value = (raw.astype("<u4") << 16).view("<f4")
            rel = float(np.sqrt(np.sum((value-restored)**2, dtype=np.float64) /
                                np.sum(value**2, dtype=np.float64)))
            assert rel < 0.10, (name, rel)
            errors.append(rel)
            cursor += length
            return
        length = n * k // 32 * 34
        encoded = data[cursor:cursor + length]
        cursor += length
        if kind == "tiled":
            encoded = encoded.reshape(n // 32, k // 32, 34, 32).transpose(0, 3, 1, 2)
        for start in range(0, n, 512):
            stop = min(start + 512, n)
            if kind == "tiled":
                rows = encoded[start // 32:stop // 32].reshape(-1, 34)
            else:
                rows = encoded.reshape(n, -1, 34)[start:stop].reshape(-1, 34)
            values = (raw[start:stop].astype("<u4") << 16).view("<f4").reshape(-1, 32)
            scale = np.ascontiguousarray(rows[:, :2]).view("<f2").astype(np.float32)
            assert np.all(np.isfinite(scale)) and np.all(scale >= 0)
            codes = rows[:, 2:].view(np.int8)
            assert not np.any(codes == -128)
            restored = codes.astype(np.float32) * scale
            err = np.max(abs(restored - values), axis=1)
            peak = np.max(abs(values), axis=1)
            assert np.all(err <= peak * 0.0045 + 4e-6), (name, start, err.max())
            worst = max(worst, float(np.max(err / np.maximum(peak, 0.01))))

    check("hidden_norm.weight", "float")
    check("norm.weight", "float")
    for i in range(5):
        check("fc.weight", "tiled", i)
    check("candidate_selector.hidden_projection.weight", "tiled")
    for i in range(5):
        for item in ("input_layernorm.weight", "post_attention_layernorm.weight",
                     "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                     "attention_conv.base_kernel", "mlp_conv.base_kernel"):
            check(f"layers.{i}.{item}", "float")
        for item in ("attention_conv.kernel_projection", "self_attn.q_proj", "self_attn.k_proj",
                     "self_attn.v_proj", "self_attn.o_proj", "mlp_conv.kernel_projection",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            check(f"layers.{i}.{item}.weight", "tiled")
    for side in ("predecessor", "successor"):
        check(f"candidate_selector.{side}_codebook", "rows")
    assert cursor == data.size and len(names) == 81 and names == set(ref)
    assert len(errors) == (45 if q4 else 0)
    print(f"PASS {len(names)} tensors, {cursor} bytes, worst Q8 normalized block error {worst:.7f}, "
          f"worst Q4_K relative L2 {max(errors, default=0):.7f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--q4-k", action="store_true")
    args = ap.parse_args()
    src, dest = args.src, args.dest
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "invalid.safetensors"
        bad.write_bytes(b"\0" * 1024)
        out = Path(d) / "invalid.pack"
        convert(bad, out, False, args.q4_k)
        assert not out.exists()
        out.write_bytes(b"user data")
        convert(src, out, False, args.q4_k)
        assert out.read_bytes() == b"user data"
        print("PASS corrupt source refused and existing destination unchanged")
    convert(src, dest, True, args.q4_k)
    inspect(src, dest, args.q4_k)


if __name__ == "__main__":
    main()
