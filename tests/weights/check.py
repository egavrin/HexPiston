"""Public ABI check. Run from any directory with Python 3 and a C++17 compiler."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
U = C.c_uint64
P = C.c_void_p
N = C.c_size_t
S = C.c_char_p
I = C.c_uint32

def pack(fmt, *items):
    return struct.pack("<" + fmt, *items)

def string(data):
    return pack("Q", len(data)) + data

def fixture(tensors, meta=b"", nmeta=0):
    header = pack("4sIQQ", b"GGUF", 3, len(tensors), nmeta) + meta
    body = bytearray()
    for name, dims, kind, value in tensors:
        body.extend(bytes(-len(body) % 32))
        header += string(name) + pack("I", len(dims)) + pack("Q" * len(dims), *dims)
        header += pack("IQ", kind, len(body))
        body.extend(value)
    return header + bytes(-len(header) % 32) + body

class Tensor(C.Structure):
    _fields_ = [("name", S), ("type", I), ("rank", I), ("dims", U * 4),
                ("offset", U), ("bytes", U), ("row_bytes", U), ("ordinal", N)]

class Stats(C.Structure):
    _fields_ = [("io_bytes", U), ("io_us", U), ("decode_us", U)]

def bind(lib, name, args, result=C.c_int):
    fn = getattr(lib, "qx_weights_" + name)
    fn.argtypes = args
    fn.restype = result
    return fn

def check(lib, tmp):
    op = bind(lib, "open", [S, C.POINTER(P), P, N])
    close = bind(lib, "close", [P], None)
    verify = bind(lib, "verify", [P, C.c_int, P, N])
    find = bind(lib, "find", [P, S], C.POINTER(Tensor))
    at = bind(lib, "at", [P, N], C.POINTER(Tensor))
    count = bind(lib, "count", [P], N)
    enable_stats = bind(lib, "enable_stats", [P, C.c_int], None)
    read_stats = bind(lib, "stats", [P, C.POINTER(Stats)], None)
    def snapshot(file):
        counters = Stats()
        read_stats(file, C.byref(counters))
        return counters.io_bytes, counters.io_us, counters.decode_us
    raw = bind(lib, "raw", [P, P, U, P, N])
    meta = bind(lib, "meta", [P, S, C.POINTER(I), C.POINTER(U)])
    meta_read = bind(lib, "meta_read", [P, S, U, P, N])
    decode = [bind(lib, k, [P, P, U, U, U, P, N]) for k in ("f32", "f16")]
    one = pack("e", 1.0)
    # (type, block width, encoded bytes, independent golden value for each lane)
    blocks = [
        (0, 1, pack("f", -1.25), -1.25), (30, 1, pack("H", 0x3f00), 0.5),
        (8, 32, one + bytes([0xfe]) * 32, -2),
        (12, 256, one + bytes(2) + bytes([1]) * 4 + bytes(4) + bytes([1]) * 4 + bytes([0x33]) * 128, 3),
        (13, 256, one + bytes(2) + bytes([1]) * 4 + bytes(4) + bytes([1]) * 4 + bytes([255]) * 32 + bytes([0x33]) * 128, 19),
        (14, 256, bytes(192) + bytes([2]) * 16 + one, -64),
        (10, 256, bytes([0x13]) * 16 + bytes([0xaa]) * 64 + one + one, 5),
        (20, 32, one + bytes(16), -127),
        (16, 256, one + bytes(64), 1), (17, 256, one + bytes(72), 1),
        (18, 256, one + bytes(96), 1), (19, 256, one + bytes(48), -0.875),
        (21, 256, one + bytes(108), 1), (22, 256, one + bytes(80), 1),
        (23, 256, one + bytes(134), 4064),
        (29, 256, bytes(48) + pack("4H", 0, 0, 0xc000, 0x3000), -0.875),
    ]
    rows = [(str(i).encode(), [w, 1], i, block) for i, w, block, _ in blocks]
    rows.append((b"experts", [1, 2, 2, 2], 0, pack("8f", *range(8))))
    key = b"tokens"
    payload = pack("IQ", 8, 2) + string(b"ab") + string(b"cd")
    data = fixture(rows, string(key) + pack("I", 9) + payload, 1)
    path = tmp / "weights.gguf"
    path.write_bytes(data)
    h = P()
    err = C.create_string_buffer(256)
    def open_path():
        return op(os.fsencode(path), C.byref(h), err, len(err))
    assert open_path() == 0, err.value
    assert count(h) == len(rows) and not at(h, len(rows)) and not find(h, b"missing")
    for idx, (kind, width, block, expected) in enumerate(blocks):
        t = find(h, str(kind).encode())
        assert C.addressof(t.contents) == C.addressof(at(h, idx).contents)
        assert tuple(t.contents.dims) == (width, 1, 1, 1) and t.contents.row_bytes == len(block)
        for func, dtype in zip(decode, (C.c_float, C.c_uint16)):
            out = (dtype * width)()
            assert func(h, t, 0, 0, 1, out, width) == 0
            want = expected if dtype == C.c_float else int.from_bytes(pack("e", expected), "little")
            assert all(x == want for x in out), (kind, expected, out[0])
    h2 = P()
    assert op(os.fsencode(path), C.byref(h2), err, len(err)) == 0
    t = find(h, b"experts")
    out = (C.c_float * 2)()
    assert decode[0](h, t, 3, 0, 2, out, 2) == 0 and list(out) == [6, 7]
    assert decode[0](h, t, 1, 1, 1, out, 2) == 0 and out[0] == 3
    assert decode[0](h, t, 4, 0, 1, out, 2) and decode[0](h, t, 3, 1, 2, out, 2)
    assert decode[0](h, t, 0, 0, 2, out, 1) and decode[0](h2, t, 0, 0, 1, out, 2)
    assert raw(h, t, 28, out, 4) == 0 and out[0] == 7 and raw(h, t, 29, out, 4)
    assert snapshot(h) == (0, 0, 0)
    enable_stats(h, 1)
    profiled = find(h, b"23")
    fp16_row = (C.c_uint16 * 256)()
    for _ in range(256):
        assert decode[1](h, profiled, 0, 0, 1, fp16_row, 256) == 0
    before = snapshot(h)
    assert before[0] == 256 * profiled.contents.row_bytes and before[1] > 0 and before[2] > 0
    assert decode[0](h, t, 3, 0, 2, out, 2) == 0
    assert decode[0](h, t, 4, 0, 2, out, 2)
    assert raw(h, t, 28, out, 4) == 0
    after = snapshot(h)
    assert after[0] - before[0] == 8 and after[1] >= before[1] and after[2] >= before[2]
    enable_stats(h, 0)
    assert decode[0](h, t, 3, 0, 2, out, 2) == 0
    assert snapshot(h) == after and snapshot(h2) == (0, 0, 0)
    typ, size = I(), U()
    assert meta(h, key, C.byref(typ), C.byref(size)) == 0 and (typ.value, size.value) == (9, len(payload))
    buf = C.create_string_buffer(2)
    assert meta_read(h, key, size.value - 2, buf, 2) == 0 and buf.raw == b"cd"
    assert meta_read(h, key, size.value - 1, buf, 2)
    assert all(verify(h, role, err, len(err)) for role in range(6))
    close(h2)
    close(h)
    # Cases cover truncation, hostile lengths, offset overlap, invalid type, width, rank and alignment.
    bad_rows = [[(b"x", ds, ty, bytes(8))] for ds, ty in
                [([0], 0), ([31], 8), ([1], 255), ([1] * 5, 0), ([2**63, 2**63], 0)]]
    invalid = [data[:-1], data[:32], fixture([rows[0], rows[0]]),
               fixture([rows[0]], string(b"general.alignment") + pack("II", 4, 3), 1)]
    invalid += [fixture(items) for items in bad_rows]
    overlap = bytearray(fixture([(b"a", [1], 0, bytes(4)), (b"b", [1], 0, bytes(4))]))
    field = 24 + 2 * (8 + 1 + 4 + 8 + 4 + 8) - 8
    for offset in (0, 1, 2**64 - 32):
        overlap[field:field + 8] = pack("Q", offset)
        invalid.append(bytes(overlap))
    for sample in invalid:
        path.write_bytes(sample)
        assert open_path() != 0 and not h and err.value
    return {"types": len(blocks), "rejected_inputs": len(invalid), "fixture_sha256": hashlib.sha256(data).hexdigest(),
            "rejected_split_sets": check_split(lib, tmp)}

def check_split(lib, tmp):
    open_split = bind(lib, "open_split", [C.POINTER(S), N, C.POINTER(P), P, N])
    find_split = bind(lib, "find_split", [C.POINTER(P), N, S, C.POINTER(P)], C.POINTER(Tensor))
    close = bind(lib, "close", [P], None)
    def shard(no, count, total, tensors, no_type=2):
        meta = (string(b"split.no") + pack("I", no_type) + (pack("H", no) if no_type == 2 else pack("I", no)) +
                string(b"split.count") + pack("IH", 2, count) + string(b"split.tensors.count") + pack("Ii", 5, total))
        return fixture([(name, [1], 0, pack("f", value)) for name, value in tensors], meta, 3)
    good = [shard(0, 3, 3, []), shard(1, 3, 3, [(b"a", 1), (b"b", 2)]), shard(2, 3, 3, [(b"c", 3)])]
    def attempt(samples):
        paths = []
        for i, data in enumerate(samples):
            path = tmp / f"split-{i}.gguf"
            path.write_bytes(data)
            paths.append(os.fsencode(path))
        handles, err = (P * len(paths))(), C.create_string_buffer(256)
        rc = open_split((S * len(paths))(*paths), len(paths), handles, err, len(err))
        assert rc == 0 or (not any(handles) and err.value)
        return rc, handles
    rc, shards = attempt(good)
    assert rc == 0
    owner = P()
    for name, index, value in ((b"a", 1, 1), (b"b", 1, 2), (b"c", 2, 3)):
        t = find_split(shards, 3, name, C.byref(owner))
        assert t and owner.value == shards[index] and t.contents.bytes == 4
    assert not find_split(shards, 3, b"missing", C.byref(owner)) and not find_split(shards, 1, b"a", None)
    for h in shards:
        close(h)
    bad = [good[:2], [good[1], good[0], good[2]], good[:2] + [shard(2, 3, 4, [(b"c", 3)])],
           good[:2] + [shard(2, 3, 3, [(b"a", 3)])], good[:2] + [shard(2, 3, 3, [(b"c", 3)], no_type=4)],
           good[:2] + [shard(2, 3, 2, [])]]
    for samples in bad:
        assert attempt(samples)[0] != 0
    return len(bad)

def main():
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        lib = tmp / "weights.so"
        cmd = [os.getenv("CXX", "c++"), "-std=c++17", "-O2", "-shared", "-fPIC",
               "-I" + str(ROOT / "include"), str(ROOT / "weights/qx_weights.cpp"), "-o", str(lib)]
        subprocess.run(cmd, check=True)
        record = check(C.CDLL(str(lib)), tmp)
        files = sorted((ROOT / "weights").rglob("*")) + [ROOT / "include/qx_weights.h", Path(__file__)]
        state = hashlib.sha256()
        for path in files:
            if path.is_file():
                state.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
        print(json.dumps(dict(command="python3 tests/weights/check.py", source_sha256=state.hexdigest(),
                              expected="all assertions pass", observed="PASS", **record)))

if __name__ == "__main__":
    main()
