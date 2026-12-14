"""DFlash2 draft model in PyTorch, with the tensor names and layout of the RadixArk checkpoint.

The forward pass follows tests/dflash/core.py (`reference`), which follows the
native draft graph. A block has one anchor row and n-1 mask rows. Attention and
both convolutions are causal inside the block, so the rows that a six-row
device call uses are identical to the first six rows of a longer block.
"""
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
H, FF, KV, D, RANK, LAYERS, TAPS, WINDOW = 2048, 6144, 256, 128, 256, 5, 5, 2048
VOCAB, MASK_ID = 248320, 248077
SOURCE_SHA256 = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_safetensors(path):
    """Return (header bytes, {name: (dtype, shape, numpy memmap)}). No code in the file runs."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        raw = f.read(length)
    header = json.loads(raw)
    header.pop("__metadata__", None)
    codes = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "I32": "<i4"}
    out = {}
    for name, t in header.items():
        a, b = t["data_offsets"]
        count = int(np.prod(t["shape"], dtype=np.int64))
        dtype = np.dtype(codes[t["dtype"]])
        if b - a != count * dtype.itemsize:
            raise ValueError(f"{path}: {name} size does not match its shape")
        out[name] = (t["dtype"], t["shape"], np.memmap(path, dtype, "r", 8 + length + a, (count,)).reshape(t["shape"]))
    return raw, out


def to_torch(dtype, array):
    """Copy a memmap into a float32 tensor. BF16 is stored as uint16."""
    if dtype == "BF16":
        return torch.from_numpy(np.array(array, dtype=np.uint16).view(np.int16)).view(torch.bfloat16).float()
    return torch.from_numpy(np.array(array, dtype=np.float32))


class Weight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(*shape))


class Conv(nn.Module):
    """Dynamic two-tap causal convolution: a fixed kernel plus a per-row projection."""
    def __init__(self):
        super().__init__()
        self.base_kernel = nn.Parameter(torch.zeros(2, 2, H))
        self.kernel_projection = Weight(512, H)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = Weight(H, H), Weight(KV, H), Weight(KV, H), Weight(H, H)
        self.q_norm, self.k_norm = Weight(D), Weight(D)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = Weight(FF, H), Weight(FF, H), Weight(H, FF)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = Weight(H), Weight(H)
        self.self_attn, self.mlp = Attention(), MLP()
        self.attention_conv, self.mlp_conv = Conv(), Conv()


class Selector(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.hidden_projection = Weight(RANK, H)
        self.predecessor_codebook = nn.Parameter(torch.zeros(vocab, RANK))
        self.successor_codebook = nn.Parameter(torch.zeros(vocab, RANK))


class Drafter(nn.Module):
    """state_dict() keys and shapes equal the 81 tensors of the RadixArk model.safetensors."""
    def __init__(self, vocab=VOCAB):
        super().__init__()
        self.fc = Weight(H, TAPS * H)
        self.hidden_norm, self.norm = Weight(H), Weight(H)
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))
        self.candidate_selector = Selector(vocab)
        # exact=True reproduces the device: FP16 matrix inputs and an FP16 draft KV cache.
        self.exact = False

    def linear(self, x, w):
        return F.linear(x.half().float() if self.exact else x, w)

    def half(self, x):
        return x.half().float() if self.exact else x

    @staticmethod
    def rms(x, w):
        return F.rms_norm(x, (x.size(-1),), w, 1e-6)

    def rope(self, x, gain, pos):
        u, v = self.rms(x.unflatten(-1, (-1, D)), gain).chunk(2, -1)
        freq = 1e7 ** (-torch.arange(D // 2, device=x.device, dtype=torch.float32) / (D // 2))
        angles = pos.float()[..., None, None] * freq
        c, s = angles.cos(), angles.sin()
        return torch.cat((u * c - v * s, u * s + v * c), -1)

    @staticmethod
    def convolve(x, coeff):
        # Rows are dimension -2. The first row of each block has no predecessor.
        delayed = F.pad(x[..., :-1, :], (0, 0, 1, 0))
        return x * coeff[..., 0, :] + delayed * coeff[..., 1, :]

    def prepare(self, x, norm, conv):
        y = self.rms(x, norm)
        delta = self.linear(y, conv.kernel_projection.weight).unflatten(-1, (2, 2, D)).repeat_interleave(H // D, -1)
        kernel = delta + conv.base_kernel
        return self.convolve(y, kernel[..., 0, :, :]), kernel[..., 1, :, :]

    def context(self, taps):
        """taps [T, 5, H] in FP16 -> the per-layer context keys and values [T, 2, D] at positions 0..T-1."""
        ctx = self.rms(self.linear(taps.float().flatten(-2), self.fc.weight), self.hidden_norm.weight)
        pos = torch.arange(len(taps), device=taps.device)
        out = []
        for layer in self.layers:
            a = layer.self_attn
            k = self.half(self.rope(self.linear(ctx, a.k_proj.weight), a.k_norm.weight, pos))
            v = self.half(self.linear(ctx, a.v_proj.weight).unflatten(-1, (2, D)))
            out.append((k, v))
        return out

    def forward(self, context, anchors, embeds, n):
        """Draft blocks at the anchor positions.

        context: from context(). Keys at position j are visible to an anchor at p only for j < p.
        anchors: [A] positions of the anchor tokens. embeds: [A, H] anchor embeddings and [H] mask embedding.
        Return the normalized hidden rows [A, n-1, H] and the selector features [A, n-1, RANK].
        """
        anchor_embed, mask_embed = embeds
        A = len(anchors)
        x = torch.cat((anchor_embed[:, None], mask_embed.expand(A, n - 1, H)), 1)
        rows = torch.arange(n, device=x.device)
        pos = anchors[:, None] + rows
        T = len(context[0][0])
        history = pos[:, :, None] - torch.arange(T, device=x.device)
        ctx_mask = (history > rows[None, :, None]) & (history < WINDOW)  # j < anchor, inside the window
        blk_mask = rows[:, None] >= rows[None, :]
        for layer, (ck, cv) in zip(self.layers, context):
            a = layer.self_attn
            inp, kernel = self.prepare(x, layer.input_layernorm.weight, layer.attention_conv)
            q = self.rope(self.linear(inp, a.q_proj.weight), a.q_norm.weight, pos)
            bk = self.half(self.rope(self.linear(inp, a.k_proj.weight), a.k_norm.weight, pos))
            bv = self.half(self.linear(inp, a.v_proj.weight).unflatten(-1, (2, D)))
            qg = q.unflatten(-2, (2, 8))  # [A, n, 2 kv heads, 8, D]
            s_ctx = torch.einsum("arghd,jgd->arghj", qg, ck) / D ** 0.5
            s_blk = torch.einsum("arghd,asgd->arghs", qg, bk) / D ** 0.5
            s_ctx = s_ctx.masked_fill(~ctx_mask[:, :, None, None], -torch.inf)
            s_blk = s_blk.masked_fill(~blk_mask[None, :, None, None], -torch.inf)
            p = torch.cat((s_ctx, s_blk), -1).softmax(-1)
            att = (torch.einsum("arghj,jgd->arghd", p[..., :T], cv)
                   + torch.einsum("arghs,asgd->arghd", p[..., T:], bv)).flatten(-3)
            x = x + self.convolve(self.linear(att, a.o_proj.weight), kernel)
            inp, kernel = self.prepare(x, layer.post_attention_layernorm.weight, layer.mlp_conv)
            m = layer.mlp
            h = F.silu(self.linear(inp, m.gate_proj.weight)) * self.linear(inp, m.up_proj.weight)
            x = x + self.convolve(self.linear(h, m.down_proj.weight), kernel)
        hidden = self.rms(x[:, 1:], self.norm.weight)
        return hidden, self.linear(hidden, self.candidate_selector.hidden_projection.weight)


def load(path, vocab=VOCAB):
    """Load a RadixArk-layout safetensors file. Return the module and the header to write back."""
    raw, tensors = read_safetensors(path)
    model = Drafter(vocab)
    state = model.state_dict()
    if set(tensors) != set(state):
        raise ValueError(f"{path}: tensor names differ from the RadixArk schema")
    for name, (dtype, shape, array) in tensors.items():
        if dtype != "BF16" or list(shape) != list(state[name].shape):
            raise ValueError(f"{path}: {name} is {dtype} {shape}, expected BF16 {list(state[name].shape)}")
        state[name].copy_(to_torch(dtype, array))
    return model, raw


def save(model, header, path):
    """Write BF16 values into the original header and offsets, so the file layout stays identical."""
    meta = json.loads(header)
    meta.pop("__metadata__", None)
    state = model.state_dict()
    path = Path(path)
    tmp = path.with_suffix(".partial")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header)
        start = f.tell()
        for name, t in sorted(meta.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            value = state[name].detach().to("cpu", torch.bfloat16).contiguous()
            if list(value.shape) != t["shape"] or f.tell() - start != t["data_offsets"][0]:
                raise ValueError(f"layout mismatch at {name}")
            f.write(value.view(torch.int16).numpy().tobytes())
    tmp.replace(path)


def quantized(model, q4=True):
    """Return a copy with the values that the device pack holds (tools/pack-dflash.py).

    Every value is rounded to BF16 first, as in the saved checkpoint. Layer matrices
    take Q4_K (v2 pack) or Q8_0 (v1). fc, the selector projection and both codebooks
    take Q8_0. Norms and convolution base kernels stay exact.
    """
    pack = _load("pack_dflash", ROOT / "tools/pack-dflash.py")
    sys.path.insert(0, str(ROOT / "tests/dflash"))
    from q4 import decode_q4_k

    def q8(rows):
        n, k = rows.shape
        blocks = np.frombuffer(pack.encode(rows, False), np.uint8).reshape(n, k // 32, 34)
        scale = np.ascontiguousarray(blocks[..., :2]).view("<f2").astype(np.float32)
        return (blocks[..., 2:].view(np.int8).astype(np.float32) * scale).reshape(n, k)

    out = Drafter(model.candidate_selector.successor_codebook.shape[0])
    state = out.state_dict()
    for name, value in model.state_dict().items():
        v = value.detach().to("cpu", torch.bfloat16).float()
        if v.dim() == 2:
            rows = v.numpy()
            if q4 and name.startswith("layers."):
                n, k = rows.shape
                q = decode_q4_k(np.frombuffer(pack.encode_q4_k(rows), np.uint8), n, k)
            else:
                q = q8(rows)
            v = torch.from_numpy(np.ascontiguousarray(q, np.float32))
        state[name].copy_(v)
    out.exact = True
    return out.to(next(model.parameters()).device)
