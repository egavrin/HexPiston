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
    stride, rows = 136, 131
    source = bytes((i*71 + i//251) & 255 for i in range(stride*rows))
    path = tmp / "ple.gguf"
    path.write_bytes(fixture([(b"ple", [128, rows], 8, source)]))
    h, err = P(), C.create_string_buffer(256)
    assert not op(os.fsencode(path), C.byref(h), err, len(err)), err.value
    t = at(h, 0)
    physical = t.contents.offset
    crossing = next(i for i in range(rows) if (physical+i*stride)%4096 + stride > 4096)
    def compare(indices, ranges, size):
        out = C.create_string_buffer(len(indices)*stride)
        ids = (I*len(indices))(*indices)
        io = IO()
        assert batch(h, t, ids, len(ids), out, len(out), C.byref(io)) == 0
        assert (io.ranges, io.bytes) == (ranges, size), ((io.ranges,io.bytes),indices)
        for k,i in enumerate(indices):
            one = C.create_string_buffer(stride)
            assert not raw(h,t,i*stride,one,stride)
            assert out.raw[k*stride:(k+1)*stride] == one.raw == source[i*stride:(i+1)*stride]
    compare([], 0, 0)
    compare([130], 1, stride)
    compare([130,0,60], 3, 3*stride)
    compare([7]*16, 1, stride)
    compare([4,1,1,3], 1, 4*stride)
    compare([crossing+1,crossing-1,crossing,crossing], 1, 3*stride)
    compare([130,129,130], 1, 2*stride)
    for indices, capacity in [([1,131],272), ([1]*17,17*stride), ([1,2],271)]:
        out = C.create_string_buffer(b'!'*capacity,capacity)
        ids = (I*len(indices))(*indices)
        io = IO()
        assert batch(h,t,ids,len(ids),out,capacity,C.byref(io)) != 0
        assert out.raw == b'!'*capacity and (io.ranges,io.bytes) == (0,0)
    close(h)
    print("PASS Q8_0 raw parity, logical order, duplicates, sparse/adjacent ranges, straddling and final page, invalid batches")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        check(Path(name))
