"""Read pinned model byte ranges and parse GGUFv3 tensor descriptors."""
import functools
import hashlib
import io
import math
import os
import struct
import tempfile
from pathlib import Path

import requests


REV = "5ad37d0645bfce69cab202c1077fad1243e25bed"
BASE = f"https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/{REV}"
TRUNK = ("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13386391840,
         "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11")
PLE = ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616,
       "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")
# Type id, name, elements per block, packed bytes.
FORMATS = {i: (name, elements, size) for i, name, elements, size in [
    (0, "F32", 1, 4), (30, "BF16", 1, 2), (8, "Q8_0", 32, 34), (2, "Q4_0", 32, 18), (20, "IQ4_NL", 32, 18),
    (12, "Q4_K", 256, 144), (13, "Q5_K", 256, 176), (14, "Q6_K", 256, 210),
    (16, "IQ2_XXS", 256, 66), (17, "IQ2_XS", 256, 74), (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50), (21, "IQ3_S", 256, 110), (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136), (29, "IQ1_M", 256, 56)]}


def descriptors(header, constants=None):
    stream = io.BytesIO(header)

    def number(fmt):
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, stream.read(size))[0]

    def string():
        length = number("Q")
        data = stream.read(length)
        if len(data) != length:
            raise EOFError("short GGUF string")
        return data

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(kind, count):
        if kind == 8:
            for _ in range(count):
                length = number("Q")
                stream.seek(length, io.SEEK_CUR)
        elif kind == 9:
            for _ in range(count):
                skip(number("I"), number("Q"))
        else:
            stream.seek(count * sizes[kind], io.SEEK_CUR)

    if stream.read(4) != b"GGUF" or number("I") != 3:
        raise ValueError("expected little-endian GGUFv3")
    count, pairs = number("Q"), number("Q")
    alignment = 32
    for _ in range(pairs):
        key, kind = string(), number("I")
        if key == b"general.alignment":
            if kind != 4:
                raise ValueError("invalid alignment field")
            alignment = number("I")
        elif constants is not None and key in (b"qwen4exp.ple.layer_multipliers", b"qwen4exp.ple.head_offsets",
                                                b"qwen4exp.ple.head_vocab_sizes"):
            if kind != 9:
                raise ValueError("invalid PLE constants")
            item, length = number("I"), number("Q")
            fmt = {4: "I", 5: "i", 10: "Q", 11: "q"}[item]
            constants[key.decode().split(".")[-1]] = [number(fmt) for _ in range(length)]
        else:
            skip(kind, 1)
    tensors = {}
    for _ in range(count):
        name = string().decode()
        shape = tuple(reversed([number("Q") for _ in range(number("I"))]))
        kind, offset = number("I"), number("Q")
        tensors[name] = (shape, kind, offset)
    start = math.ceil(stream.tell() / alignment) * alignment
    return {name: (shape, kind, start + offset) for name, (shape, kind, offset) in tensors.items()}


class Shard:
    def __init__(self, spec, path=None, cache=None):
        self.name, self.size, self.digest = spec
        self.file = Path(path).open("rb") if path else None
        self.cache = Path(cache) / self.digest if cache else None
        if self.file:
            if os.fstat(self.file.fileno()).st_size != self.size:
                raise ValueError("local shard length mismatch")
            digest = hashlib.sha256()
            for chunk in iter(functools.partial(self.file.read, 8 << 20), b""):
                digest.update(chunk)
            if digest.hexdigest() != self.digest:
                raise ValueError("local shard SHA-256 mismatch")
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        for size in (1 << 20, 8 << 20, 16 << 20, 32 << 20):
            try:
                self.constants = {}
                self.tensors = descriptors(self.read(0, size), self.constants)
                break
            except (struct.error, EOFError):
                if size == 32 << 20:
                    raise

    def read(self, offset, length):
        if offset < 0 or length <= 0 or offset + length > self.size:
            raise ValueError(f"invalid range {offset}+{length} for {self.name}")
        if self.file:
            data = os.pread(self.file.fileno(), length, offset)
            if len(data) != length:
                raise IOError("short local shard")
            return data
        key = self.cache / f"{offset}-{length}" if self.cache else None
        if key and key.exists():
            data = key.read_bytes()
            if len(data) != length + 32 or hashlib.sha256(data[32:]).digest() != data[:32]:
                raise ValueError(f"corrupt range cache {key}")
            return data[32:]
        end = offset + length - 1
        url = f"{BASE}/{self.name}?range={offset}-{end}"
        for attempt in range(3):
            try:
                with requests.get(url, headers={"Range": f"bytes={offset}-{end}"}, stream=True, timeout=(15, 120)) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {offset}-{end}/{self.size}":
                        raise IOError("server returned a different byte range")
                    if not any(h.headers.get("X-Linked-Etag", "").strip('"') == self.digest for h in r.history):
                        raise IOError("Hub did not attest the pinned shard digest")
                    data = r.content
                if len(data) != length:
                    raise IOError("short HTTP range")
                break
            except (requests.RequestException, IOError):
                if attempt == 2:
                    raise
        if key:
            with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as f:
                f.write(hashlib.sha256(data).digest())
                f.write(data)
            os.replace(f.name, key)
        return data

    def packed(self, name, first=0, rows=None):
        shape, kind, offset = self.tensors[name]
        count = math.prod(shape[:-1])
        rows = count - first if rows is None else rows
        _, elements, size = FORMATS[kind]
        if shape[-1] % elements or first < 0 or rows < 1 or first + rows > count:
            raise ValueError(f"invalid row range for {name}")
        stride = shape[-1] // elements * size
        return self.read(offset + first * stride, rows * stride)
