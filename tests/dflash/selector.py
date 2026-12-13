#!/usr/bin/env python3
"""Generate selector oracles independently of the native table reader."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[2]
pack = Path(sys.argv[1])
vocab, rank = 248320, 256
rng = np.random.default_rng(3500081)
tables = np.memmap(pack, mode="r", dtype="u1", offset=pack.stat().st_size - 2 * vocab * 272,
                   shape=(2, vocab, 8, 34))


def lookup(which, idx):
    blocks = tables[which, idx]
    d = np.ascontiguousarray(blocks[..., :2]).view("<f2").astype(np.float32)
    values = blocks[..., 2:].view(np.int8) * d
    return values.reshape(*np.shape(idx), rank)


with tempfile.TemporaryDirectory() as work:
    work = Path(work)
    bad = work / "bad.qxdf"
    with bad.open("wb") as f, pack.open("rb") as good:
        f.write(good.read(128))
        f.truncate(pack.stat().st_size)
    data = work / "inputs"
    with data.open("wb") as f:
        for n in range(1, 8):
            for trial, token in enumerate((0, 248319, 8343)):
                path = []
                survival = 1.0
                width = 1
                f.write(np.array([token, n], "<u4").tobytes())
                for i in range(n):
                    ids = rng.choice(vocab, 16, replace=False).astype("<u4")
                    ids[0] = 0
                    ids[-1] = vocab - 1
                    feature = rng.standard_normal(rank).astype("<f4") * 16
                    scores = rng.standard_normal(16).astype("<f4") * 0.03
                    if trial == 2:
                        feature.fill(0)
                        scores.fill(1)
                    f.write(feature.tobytes() + ids.tobytes() + scores.tobytes())
                    transition = lookup(1, ids) @ (lookup(0, token) * feature)
                    logits = scores + 0.75 * transition
                    token = int(ids[np.argmax(logits)])
                    survival /= float(np.exp(logits - logits.max()).sum())
                    if survival >= 0.50:
                        width = i + 2
                    path.append(token)
                f.write(np.array(path + [width], "<u4").tobytes())
    binary = work / "selector"
    subprocess.run([os.getenv("CXX", "c++"), "-O2", "-std=c++17", "-Iinclude",
                    "tests/dflash/selector.cpp", "weights/qx_dflash.cpp", "-o", binary],
                   cwd=root, check=True)
    subprocess.run([binary, pack, bad, data], check=True)
