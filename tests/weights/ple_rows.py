"""Check the batch reader through its public ABI against individual GGUF raw reads."""
import ctypes as C
import os
from pathlib import Path
import tempfile
import subprocess

from check import ROOT, P, S, I, N, U, Tensor, fixture, bind


class IO(C.Structure):
    _fields_ = [("ranges", I), ("bytes", I)]


def check(tmp):
    lib = tmp / "weights.so"
    subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC", "-Iinclude",
                    "weights/qx_weights.cpp", "-o", str(lib)], cwd=ROOT, check=True)
    lib = C.CDLL(str(lib))
    op = bind(lib, "open", [S, C.POINTER(P), P, N])
    at = bind(lib, "at", [P, N], C.POINTER(Tensor))
    raw = bind(lib, "raw", [P, P, U, P, N])
    batch = bind(lib, "ple_rows", [P, P, P, N, P, N, C.POINTER(IO)])
    close = bind(lib, "close", [P], None)
    stride, rows = 136, 8193
    source = bytes((i*71 + i//251) & 255 for i in range(stride*rows))
    path = tmp / "ple.gguf"
    path.write_bytes(fixture([(b"ple", [128, rows], 8, source)]))
    h, err = P(), C.create_string_buffer(256)
    assert not op(os.fsencode(path), C.byref(h), err, len(err)), err.value
    t = at(h, 0)
    physical = t.contents.offset
    crossing = next(i for i in range(rows) if (physical+i*stride)%4096 + stride > 4096)
    def read(reader, indices):
        out = C.create_string_buffer(len(indices)*stride)
        ids = (I*len(indices))(*indices)
        io = IO()
        assert reader(h, t, ids, len(ids), out, len(out), C.byref(io)) == 0
        return out.raw, (io.ranges, io.bytes)

    def compare(indices, ranges, size):
        out, io = read(batch, indices)
        assert io == (ranges, size), (io, indices)
        for k,i in enumerate(indices):
            one = C.create_string_buffer(stride)
            assert not raw(h,t,i*stride,one,stride)
            assert out[k*stride:(k+1)*stride] == one.raw == source[i*stride:(i+1)*stride]
    compare([], 0, 0)
    compare([rows-1], 1, stride)
    compare([130,0,60], 3, 3*stride)
    compare([7]*16, 1, stride)
    compare([4,1,1,3], 1, 4*stride)
    compare([crossing+1,crossing-1,crossing,crossing], 1, 3*stride)
    compare([rows-1,rows-2,rows-1], 1, 2*stride)

    def reject(reader, indices, capacity):
        out = C.create_string_buffer(b'!'*capacity,capacity)
        ids = (I*len(indices))(*indices)
        io = IO(99, 99)
        assert reader(h,t,ids,len(ids),out,capacity,C.byref(io)) != 0
        assert out.raw == b'!'*capacity and (io.ranges,io.bytes) == (0,0)

    for indices, capacity in [([1,rows],272), ([1]*17,17*stride), ([1,2],271)]:
        reject(batch, indices, capacity)

    panel = bind(lib, "ple_panel", [P, P, P, N, P, N, C.POINTER(IO)])

    def compare_panel(indices, ranges, size):
        out, io = read(panel, indices)
        reference = [read(batch, indices[i:i+16]) for i in range(0, len(indices), 16)]
        assert out == b"".join(data for data, _ in reference)
        assert out == b"".join(source[i*stride:(i+1)*stride] for i in indices)
        assert io == (ranges, size), (io, ranges, size)
        assert io[1] == len(set(indices))*stride
        return tuple(sum(counts) for counts in zip(*(counts for _, counts in reference)))

    compare_panel([], 0, 0)
    baseline = compare_panel(list(range(22, 6, -1))*32, 1, 16*stride)
    assert baseline == (32, 512*stride), baseline
    compare_panel(([crossing+1, 60, crossing-1, 130, crossing]*103)[:512], 3, 5*stride)
    compare_panel(list(range(511, -1, -1)), 16, 512*stride)
    # Each token requests one row in each of 16 disjoint Engram head regions.
    heads = [512*k for k in range(16)]
    baseline = compare_panel(heads+[i+28 for i in heads], 32, 32*stride)
    assert baseline == (32, 32*stride), baseline
    baseline = compare_panel(heads*32, 16, 16*stride)
    assert baseline == (512, 512*stride), baseline
    for indices, capacity in [([1]*511+[rows],512*stride), ([1]*513,513*stride), ([1]*512,512*stride-1)]:
        reject(panel, indices, capacity)

    # Inject a short read in the second range after the first range succeeds.
    os.truncate(path, physical+(rows-1)*stride+stride//2)
    ids = (I*32)(*([0]*16+[rows-1]*16))
    out = C.create_string_buffer(b'!'*(32*stride), 32*stride)
    io = IO(99, 99)
    assert panel(h, t, ids, len(ids), out, len(out), C.byref(io)) != 0
    assert (io.ranges, io.bytes) == (0, 0)
    assert out.raw[:16*stride] == source[:stride]*16 and out.raw[16*stride:] == b'!'*(16*stride)
    close(h)
    check_iq4_nl(tmp, op, at, raw, batch, panel, close)
    print("PASS Q8_0 row and panel parity, order, duplicates, range bounds, straddling, invalid batches and short read")
    print("512 requests for 16 contiguous rows: 32 ranges / 69632 bytes by token, 1 range / 2176 bytes by panel")
    print("512 requests for 16 disjoint head rows: 512 ranges / 69632 bytes by token, 16 ranges / 2176 bytes by panel")
    print("32 unique requests across 16 pages: 32 ranges / 4352 bytes by token and by panel")


IQ4_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def q8_of_iq4_nl(row):
    """Independent reference: each 18-byte IQ4_NL block becomes a 34-byte Q8_0 block."""
    out = bytearray()
    for b in range(0, len(row), 18):
        qs = row[b+2:b+18]
        out += row[b:b+2] + bytes((IQ4_VALUES[q & 15] & 255) for q in qs) + bytes((IQ4_VALUES[q >> 4] & 255) for q in qs)
    return bytes(out)


def check_iq4_nl(tmp, op, at, raw, batch, panel, close):
    """An IQ4_NL table reads as exact Q8_0 rows. I/O totals count the 72-byte file rows."""
    stride, rows = 72, 1031
    source = bytes((i*37 + i//97) & 255 for i in range(stride*rows))
    path = tmp / "ple-iq4.gguf"
    path.write_bytes(fixture([(b"ple", [128, rows], 20, source)]))
    h, err = P(), C.create_string_buffer(256)
    assert not op(os.fsencode(path), C.byref(h), err, len(err)), err.value
    t = at(h, 0)
    assert (t.contents.type, t.contents.row_bytes, t.contents.bytes) == (8, 136, 136*rows)
    for reader, indices, ranges in ((batch, [rows-1, 3, 3, 0], 2), (panel, list(range(40, 0, -1))*12, 1)):
        ids = (I*len(indices))(*indices)
        out, io = C.create_string_buffer(len(indices)*136), IO()
        assert reader(h, t, ids, len(ids), out, len(out), C.byref(io)) == 0
        assert io.ranges == ranges and (reader is not panel or io.bytes == len(set(indices))*stride)
        for k, i in enumerate(indices):
            one = C.create_string_buffer(136)
            assert not raw(h, t, i*136, one, 136)
            assert out.raw[k*136:(k+1)*136] == one.raw == q8_of_iq4_nl(source[i*stride:(i+1)*stride])
    assert raw(h, t, 1, C.create_string_buffer(136), 34) != 0
    close(h)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        check(Path(name))
