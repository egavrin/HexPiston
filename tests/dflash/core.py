#!/usr/bin/env python3
"""Compare the five native draft layers to independent tensor operations.

The input is a real converted QXDFL2 file. Poisoned suffixes detect accidental
visibility of rejected rows, an excluded prefix checks sliding attention,
and reversed workers catch cross-head writes. Exercise matrix failure, RoPE,
both dynamic convolution sides, RMS gains, residuals, K/V and selector outputs.
"""
import argparse
import ctypes as C
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from q4 import decode_q4_k

ROOT = Path(__file__).resolve().parents[2]
PTR = C.c_void_p
U = C.c_uint
GEMM = C.CFUNCTYPE(C.c_int, U, U, U, PTR, PTR, PTR)
H, FF, KV, D = 2048, 6144, 256, 128


def read_pack(file):
    data = np.memmap(file, dtype="u1", mode="c")
    weights = {}
    cursor = 128
    q4 = False

    def take(n, k=None):
        nonlocal cursor
        if k is None:
            x = torch.from_numpy(data[cursor:cursor + n*4].view("<f4"))
            cursor += n*4
            return x
        if q4:
            nbytes = n*k//256*144
            w = torch.from_numpy(decode_q4_k(data[cursor:cursor+nbytes], n, k))
            weights[data.ctypes.data+cursor] = (w, nbytes)
            cursor += nbytes
            return w
        nbytes = n*k//32*34
        tiles = torch.from_numpy(data[cursor:cursor + nbytes]).view(n//32, k//32, 34, 32)
        planes = tiles.permute(0, 3, 1, 2).contiguous().view(n, k//32, 34)
        scales = planes[:, :, :2].contiguous().view(torch.float16).float()
        w = (planes[:, :, 2:].view(torch.int8).float() * scales).reshape(n, k)
        weights[data.ctypes.data+cursor] = (w, nbytes)
        cursor += nbytes
        return w

    norm, final = take(H), take(H)
    fc = [take(H, H) for _ in range(5)]
    selector = take(256, H)
    assert data[8] in (1, 2)
    q4 = data[8] == 2
    layers = []
    for _ in range(5):
        layer = [take(n) for n in (H, H, D, D, 4*H, 4*H)]
        layer += [take(n, H) for n in (512, H, KV, KV, H, 512, FF, FF)]
        layers.append(layer + [take(H, FF)])
    assert cursor + 248320*272*2 == data.size
    return data, weights, (norm, final, fc, selector, layers)


def linear(x, w):
    return F.linear(x.half().float(), w)


def rms(x, scale):
    return F.rms_norm(x, (x.size(-1),), scale, 1e-6)


def rope(x, gain, pos):
    u, v = rms(x.view(len(x), -1, D), gain).chunk(2, -1)
    freq = 1e7 ** (-torch.arange(64).float()/64)
    angles = pos[:, None, None] * freq
    c, s = angles.cos(), angles.sin()
    return torch.cat((u*c-v*s, u*s+v*c), -1)


def convolve(x, coeff):
    delayed = F.pad(x[:-1], (0, 0, 1, 0))
    return x * coeff[:, 0] + delayed * coeff[:, 1]


def prepare(x, norm, base, proj):
    y = rms(x, norm)
    delta = linear(y, proj).view(len(x), 2, 2, 128).repeat_interleave(16, -1)
    kernel = delta + base.view(2, 2, H)
    return convolve(y, kernel[:, 0]), kernel[:, 1]


def reference(model, start, taps, embeds, kv, n):
    norm, final, fc, selector, layers = model
    ctx = rms(sum(linear(x, w) for x, w in zip(taps, fc)), norm)
    base = start + len(ctx)
    x = torch.cat((embeds[:1], embeds[1:].expand(n-1, H)))
    pos = torch.arange(base, base+n)
    for l, layer in enumerate(layers):
        rn, fn, qn, kn, ab, fb, ap, qw, kw, vw, ow, fp, gw, uw, dw = layer
        inp, kernel = prepare(x, rn, ab, ap)
        q = rope(linear(inp, qw), qn, pos)
        for source, index in ((ctx, torch.arange(start, base)), (inp, pos)):
            kv[l, index, 0] = rope(linear(source, kw), kn, index).half()
            kv[l, index, 1] = linear(source, vw).view(-1, 2, D).half()
        k, v = [t.float().repeat_interleave(8, 1) for t in kv[l, :base+n].unbind(1)]
        scores = torch.einsum("ihd,jhd->ihj", q, k) / (D ** 0.5)
        history = pos[:, None] - torch.arange(base+n)
        mask = (history < 0) | (history >= 2048)
        p = scores.masked_fill(mask[:, None], -torch.inf).softmax(-1)
        a = torch.einsum("ihj,jhd->ihd", p, v).reshape(n, H)
        x = x + convolve(linear(a, ow), kernel)
        inp, kernel = prepare(x, fn, fb, fp)
        mlp = F.silu(linear(inp, gw)) * linear(inp, uw)
        x = x + convolve(linear(mlp, dw), kernel)
    hidden = rms(x[1:], final)
    return hidden, linear(hidden, selector)


def compare(tag, actual, expected, limit=0.012):
    e = float((actual.float()-expected.float()).norm() / expected.float().norm().clamp_min(1e-8))
    print(f"{tag} rel_l2={e:.9g}")
    assert e < limit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", type=Path)
    ap.add_argument("--sim-inputs", type=Path)
    args = ap.parse_args()
    torch.manual_seed(81013)
    torch.set_num_threads(4)
    data, weights, model = read_pack(args.pack)
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "draft.so"
        subprocess.run([os.getenv("CC", "clang"), "-shared", "-fPIC", "-O2", "-std=gnu11",
                        "-Iinclude", "-Ihx", "-Imodel", "tests/dflash/core.c", "-lm", "-o", lib],
                       cwd=ROOT, check=True)
        native = C.CDLL(str(lib)).exercise
        native.argtypes = [GEMM, PTR, U, U, U, PTR, PTR, PTR, PTR, PTR]
        for start, count, n in ((0, 3, 6), (0, 32, 8), (2046, 5, 5), (4087, 7, 2)):
            base = start+count
            taps = (torch.randn(5, count, H)*0.27).half()
            embeds = torch.randn(2, H)*0.06
            kv = (torch.randn(5, 4096, 2, 2, D)*0.07).half()
            # Keep the reference finite at masked positions and poison the
            # corresponding native storage. An excluded key must never leak.
            expected = kv.clone()
            kv[:, base+n:] = float("nan")
            kv[:, :max(0, base-2047)] = float("nan")
            hidden = torch.full((n-1, H), float("nan"))
            feature = torch.full((n-1, 256), float("nan"))

            calls = []

            @GEMM
            def project(m, out, k, a, w, y):
                # Follow complete matrices in the actual pack. Evaluate
                # the components separately to catch any wrong join or split.
                parts = []
                left = out
                while left:
                    if w not in weights or weights[w][0].shape[1] != k or weights[w][0].shape[0] > left:
                        return -87
                    t, nbytes = weights[w]
                    parts.append(t)
                    w += nbytes
                    left -= t.shape[0]
                calls.append(tuple(t.shape[0] for t in parts))
                x = np.ctypeslib.as_array((C.c_uint16 * (m*k)).from_address(a)).view(np.float16)
                z = np.ctypeslib.as_array((C.c_float * (m*out)).from_address(y))
                x = torch.from_numpy(x).reshape(m, k)
                z[:] = torch.cat([linear(x, t) for t in parts], dim=1).numpy().ravel()
                return 0

            inputs = [data.ctypes.data, start, count, n, taps.data_ptr(), embeds.data_ptr(),
                      kv.data_ptr(), hidden.data_ptr(), feature.data_ptr()]
            assert native(GEMM(lambda *a: -9), *inputs) != 0
            assert native(project, *inputs) == 0
            expected_calls = ([(H,)] * 5 + [(KV, KV)] * 5
                              + [(512,), (H, KV, KV), (H,), (512,), (FF, FF), (H,)] * 5
                              + [(256,)])
            assert calls == expected_calls, f"expected 41 projections, got {len(calls)}"
            ref_h, ref_p = reference(model, start, taps, embeds, expected, n)
            compare("KV", kv[:, start:base+n], expected[:, start:base+n])
            compare("hidden", hidden, ref_h)
            compare("selector", feature, ref_p)
            if args.sim_inputs and start == 0 and count == 3:
                args.sim_inputs.mkdir(parents=True, exist_ok=True)
                for name, v in (("taps", taps), ("embeddings", embeds), ("hidden", ref_h), ("feature", ref_p)):
                    v.numpy().tofile(args.sim_inputs / name)
            print(f"PASS draft context={base} append={count} rows={n} projections={len(calls)}")


if __name__ == "__main__":
    main()
