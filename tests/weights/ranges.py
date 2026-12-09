"""Verify real trunk and PLE rows with HTTP range reads and sparse local files."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from urllib.request import Request, urlopen

from check import ROOT, P, S, N, U, Tensor, bind

def fetch(url, start, size, total):
    last = start + size - 1
    req = Request(url + f"?qx_range={start}-{last}", headers={"Range": f"bytes={start}-{last}"})
    with urlopen(req, timeout=180) as r:
        assert r.status == 206 and r.headers["Content-Range"] == f"bytes {start}-{last}/{total}"
        data = r.read(size + 1)
        assert len(data) == size
        return data

def q8(row):
    values = []
    for pos in range(0, len(row), 34):
        scale, *codes = struct.unpack_from("<e32b", row, pos)
        values.extend(scale * v for v in codes)
    return values

def q5(row):
    values = []
    for pos in range(0, len(row), 176):
        d, m, scales, hi, lo = struct.unpack_from("<ee12s32s128s", row, pos)
        for group in range(8):
            if group < 4:
                scale, minimum = scales[group] & 63, scales[group + 4] & 63
            else:
                scale = ((scales[group - 4] >> 6) << 4) + (scales[group + 4] & 15)
                minimum = ((scales[group] >> 6) << 4) + (scales[group + 4] >> 4)
            for i in range(32):
                digit = ((lo[(group // 2) * 32 + i] >> (4 * (group % 2))) & 15) + 16 * ((hi[i] >> group) & 1)
                values.append(d * scale * digit - m * minimum)
    return values

def main():
    manifest = json.loads((ROOT / "weights/manifest.json").read_text())
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        lib = tmp / "weights.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-shared", "-fPIC",
                        "-I" + str(ROOT / "include"), str(ROOT / "weights/qx_weights.cpp"), "-o", str(lib)], check=True)
        api = C.CDLL(str(lib))
        op = bind(api, "open", [S, C.POINTER(P), P, N])
        at = bind(api, "at", [P, N], C.POINTER(Tensor))
        count = bind(api, "count", [P], N)
        decode = bind(api, "f32", [P, P, U, U, U, P, N])
        close = bind(api, "close", [P], None)
        results = []
        for f, header_size, num, tensor, row, reference in zip(
                manifest["files"], [11006752, 192], [911, 1],
                [b"output.weight", b"per_layer_token_embd.weight"], [731, 160003583], [q5, q8]):
            size = f["bytes"]
            url = "https://huggingface.co/{}/resolve/{}/{}".format(manifest["repository"], manifest["revision"], f["path"])
            path = tmp / f["role"]
            header = fetch(url, 0, header_size, size)
            width, row_bytes = (2048, 1408) if f["role"] == "trunk" else (128, 136)
            offset = header_size + row * row_bytes
            block = fetch(url, offset, row_bytes, size)
            with path.open("wb") as stream:
                stream.write(header)
                stream.seek(offset)
                stream.write(block)
                stream.truncate(size)
            h, error = P(), C.create_string_buffer(256)
            assert op(os.fsencode(path), C.byref(h), error, len(error)) == 0, error.value
            try:
                assert count(h) == num
                t = at(h, 0)
                assert t.contents.name == tensor and t.contents.offset == header_size
                assert t.contents.dims[0] == width and t.contents.row_bytes == row_bytes
                out = (C.c_float * t.contents.dims[0])()
                assert decode(h, t, 0, row, 1, out, len(out)) == 0
                expected = reference(block)
                assert any(expected) and list(out) == expected
                results.append(dict(role=f["role"], tensors=num, header_sha256=hashlib.sha256(header).hexdigest(),
                                    tensor=tensor.decode(), offset=offset, row=row, values=len(out),
                                    encoded_sha256=hashlib.sha256(block).hexdigest(),
                                    decoded_sha256=hashlib.sha256(bytes(out)).hexdigest()))
            finally:
                close(h)
        print(json.dumps(dict(command="python3 tests/weights/ranges.py", revision=manifest["revision"],
                              expected="all F32 values equal independent row decode", observed="PASS", samples=results)))

if __name__ == "__main__":
    main()
