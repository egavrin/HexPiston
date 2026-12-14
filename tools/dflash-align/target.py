#!/usr/bin/env python3
"""Run the quantized target on the GPU and record greedy traces with the five draft taps.

The target is the pinned Transformers eager text model (see reference/eager.py) with the
values that `qx-pack export` writes: the values that the device kernels use.

Memory plan (Qwen4-35B-A3B, 40 layers, 256 routed experts of 512 x 2048):
- Routed experts stay F16 on the GPU: 40 x 256 x 3 x 512 x 2048 = 32.2 G values = 64.4 GB.
- Other matrices stay F16 on the GPU: about 2.3 G values = 4.6 GB (30 GDN layers of 34 M,
  10 attention layers of 27 M, hyperconnections 0.34 G, shared experts 0.13 G, head 0.51 G).
- token_embd stays BF16 on the GPU: 0.51 G values = 1.0 GB. Norms, router and other vectors
  are F32 and below 0.1 GB.
- The 41 GB PLE table (per_layer_token_embd) stays memory-mapped on the host. A token reads
  16 rows of 128 values, and the page cache holds the rows in use.
- Total weights: about 70 GB (65 GiB). A batch keeps at most 64 K positions (B x (L + N)):
  F32 attention cache 40 KB per position (2.6 GB at 64 K), GDN state 63 MB per sequence
  (4 GB at B = 64), and transient MoE buffers below 4 GB. An 80 GB GPU (79 GiB) leaves about
  5 GiB of margin, a 94 or 96 GB GPU about 20 GiB.

Precision: every F16 matrix runs as the device HMX path does (reference/prefill_precision.py,
mode hmx): the input and the result round to F16, the product accumulates in F32. The router
and the shared-expert gate run in F32. The attention cache keeps F16-rounded values.

Taps: the device captures the 2048-wide attention input of layers 20, 24, 28, 32 and 36 after
the hyperconnection mix (mixer() in model/graph_host.c, df_capture in model/dflash_dsp.inc)
and stores it in F16. Here that is output 0 of attn_hyper_connection of the same layers.
"""
import argparse
import contextlib
import ctypes
import csv
import gzip
import hashlib
import inspect
import json
import os
import random
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # The Transformers kernel hub must not download code.

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter as dr  # noqa: E402

ROOT = dr.ROOT
# Pinned in reference/eager.py.
HF_SHA = "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce"
CONFIG_SHA = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
TAP_LAYERS = (20, 24, 28, 32, 36)
# qg_ple_keys in model/graph_wire.h: the device hashes with these for the single PLE layer.
PLE_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
PLE_SIZES = (10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
             10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339)
MAX_BATCH_POSITIONS = 64 * 1024
MAX_FORWARD_TOKENS = 2048


class Export:
    """Tensors of a `qx-pack export` directory, memory-mapped."""
    def __init__(self, root):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        self.tensors = {}
        for file in sorted({t["file"] for t in manifest["tensors"]}):
            self.tensors.update(dr.read_safetensors(root / file)[1])
        if len(self.tensors) != len(manifest["tensors"]):
            raise ValueError("manifest and shards differ")
        self.used = set()

    def get(self, name, device="cpu"):
        dtype, _, array = self.tensors[name]
        self.used.add(name)
        if dtype == "BF16":
            t = torch.from_numpy(np.array(array).view(np.int16)).view(torch.bfloat16)
        else:
            t = torch.from_numpy(np.array(array))
        return t.to(device)

    def draft_inputs(self, device):
        """The anchor and mask embeddings and the vocabulary head that the draft shares."""
        table = self.get("token_embd.weight", device)
        return (lambda ids: table[ids].float()), self.get("output.weight", device)


class Tokenizer:
    """The repository tokenizer (tokenizer/src/lib.rs) through its C API."""
    def __init__(self, library, vocab):
        lib = ctypes.CDLL(str(Path(library).resolve()))
        lib.qx_tokenizer_open.restype = ctypes.c_void_p
        lib.qx_tokenizer_open.argtypes = [ctypes.c_char_p]
        lib.qx_tokenizer_encode.restype = ctypes.c_int64
        lib.qx_tokenizer_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int,
                                            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
        self.lib, self.handle = lib, lib.qx_tokenizer_open(str(vocab).encode())
        if not self.handle:
            raise ValueError("tokenizer: wrong vocabulary file or checksum")

    def encode(self, text):
        data = text.encode("utf-8")
        n = self.lib.qx_tokenizer_encode(self.handle, data, len(data), 0, None, 0)
        if n < 0:
            raise ValueError("tokenizer rejected the input")
        out = (ctypes.c_uint32 * max(1, n))()
        if self.lib.qx_tokenizer_encode(self.handle, data, len(data), 0, out, n) != n:
            raise ValueError("tokenizer length changed")
        return list(out[:n])


def write_safetensors(path, arrays, metadata):
    """Write a new file atomically. arrays: {name: numpy array}."""
    codes = {np.dtype("int32"): "I32", np.dtype("float16"): "F16", np.dtype("float32"): "F32"}
    header, offset = {"__metadata__": metadata}, 0
    for name, a in arrays.items():
        header[name] = dict(dtype=codes[a.dtype], shape=list(a.shape), data_offsets=[offset, offset + a.nbytes])
        offset += a.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-(len(raw) + 8) % 8)
    tmp = Path(str(path) + ".partial")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for a in arrays.values():
            f.write(np.ascontiguousarray(a).tobytes())
    tmp.replace(path)


@contextlib.contextmanager
def hmx_projections():
    """F16 matrices: F16 input and result, F32 accumulation. Other matrices: F32."""
    original = F.linear
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    def linear(x, w, bias=None):
        if w.dtype == torch.float16:
            return original(x.half(), w, None if bias is None else bias.half()).float()
        if w.dtype != x.dtype:  # BF16 values: exact in F32, accumulated in F32 as on the device.
            return original(x.float(), w.float(), None if bias is None else bias.float())
        return original(x, w, bias)

    F.linear = linear
    try:
        yield
    finally:
        F.linear = original


class Experts(nn.Module):
    """Routed experts as one batched product over all 256 experts per projection.

    Each expert reads its rows from a padded [256, capacity, 2048] buffer. A decode step reads
    every expert matrix once, so its cost is the 64 GB weight read, not 2,000 kernel launches.
    Rounding follows the HMX path: F16 inputs and results, the SwiGLU input rounded to F16.
    """
    def __init__(self, gate, up, down):
        super().__init__()
        self.register_buffer("gate", gate, persistent=False)
        self.register_buffer("up", up, persistent=False)
        self.register_buffer("down", down, persistent=False)

    def forward(self, x, top_k_index, top_k_weights):
        n, k = top_k_index.shape
        experts = self.gate.shape[0]
        flat = top_k_index.reshape(-1)
        order = flat.argsort(stable=True)
        expert = flat[order]
        counts = torch.bincount(flat, minlength=experts)
        slot = torch.arange(n * k, device=x.device) - (counts.cumsum(0) - counts)[expert]
        rows = order // k
        buf = x.new_zeros(experts, int(counts.max()), x.shape[-1], dtype=torch.float16)
        buf[expert, slot] = x[rows].half()
        g = torch.bmm(buf, self.gate.transpose(1, 2)).float()
        u = torch.bmm(buf, self.up.transpose(1, 2)).float()
        y = torch.bmm((F.silu(g) * u).half(), self.down.transpose(1, 2))
        out = y[expert, slot].float() * top_k_weights.reshape(-1)[order, None]
        return torch.zeros_like(x).index_add_(0, rows, out)


class PLERows(nn.Module):
    """Gather rows of the memory-mapped PLE table, once per forward for all PLE layers."""
    def __init__(self, table, device):
        super().__init__()
        self.table = table
        self.register_buffer("weight", torch.empty(0, device=device))  # HF reads weight.device.

    def forward(self, indices):
        flat = indices.flatten()
        unique, inverse = flat.unique(return_inverse=True)
        rows = torch.from_numpy(np.asarray(self.table[unique.cpu().numpy()], np.float32)).to(self.weight.device)
        return rows[inverse].reshape(*indices.shape, -1)


def hf_heads(value, width):
    """reference/eager.py: GGUF tiles 16 key heads twice. HF groups each pair of value heads."""
    return value.reshape(2, 16, width, *value.shape[1:]).transpose(0, 1).reshape_as(value)


def bind(module, name, value, device):
    old = module.get_parameter(name)
    if old.shape != value.shape:
        raise ValueError(f"{name} expects {tuple(old.shape)}, received {tuple(value.shape)}")
    parent, _, attr = name.rpartition(".")
    setattr(module.get_submodule(parent), attr, nn.Parameter(value.to(device), requires_grad=False))


class Target:
    def __init__(self, export, device="cuda"):
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        config_file = ROOT / "reference/config.json"
        for path, digest in ((config_file, CONFIG_SHA), (Path(inspect.getsourcefile(hf)), HF_SHA)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"source digest mismatch: {path}")
        config = Qwen4MoeTextConfig(**json.loads(config_file.read_text())["text_config"])
        config._attn_implementation = "eager"
        config._experts_implementation = "eager"

        class HalfKVCache(DynamicCache):
            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                half = lambda v: v.half().float()  # noqa: E731
                return super().update(half(key_states), half(value_states), layer_idx, *args, **kwargs)

        self.hf, self.config, self.cache_type, self.device = hf, config, HalfKVCache, device
        self.export = export
        self.layers = [self.layer(i) for i in range(config.num_hidden_layers)]
        self.taps = []
        for i in TAP_LAYERS:
            self.layers[i].attn_hyper_connection.register_forward_hook(
                lambda _m, _i, out: self.taps.append(out[0].half()))
        with torch.device("meta"):
            self.mixer = hf.Qwen4MoeTextGatedResidual(config, use_combine=False)
        for attr, name in (("input_mix_weight_down", "down"), ("input_mix_weight_up", "up")):
            bind(self.mixer, attr + ".weight", export.get(f"output_hc_{name}.weight"), device)
        bind(self.mixer, "hc_norm.weight", export.get("output_hc_norm.weight").float() - 1, device)
        self.embed, self.head = export.draft_inputs(device)
        self.rotary = hf.Qwen4MoeTextRotaryEmbedding(config).to(device)
        unused = set(export.tensors) - export.used
        if any(not n.startswith("blk.40.") for n in unused):
            raise ValueError(f"export tensors without a binding: {sorted(unused)[:8]}")

    def layer(self, idx):
        """The mapping of reference/eager.py layer(), reading exported device values."""
        hf, config, device, export = self.hf, self.config, self.device, self.export
        with torch.device("meta"):
            module = hf.Qwen4MoeTextDecoderLayer(config, idx)
        get = lambda name: export.get(f"blk.{idx}.{name}")  # noqa: E731
        f32 = ("mlp.gate.weight", "mlp.shared_expert_gate.weight")

        def put(name, value):
            # F16 matrices keep F16 for the HMX path. Everything else is F32.
            keep = value.dim() == 2 and value.dtype == torch.float16 and name not in f32
            bind(module, name, value if keep else value.float(), device)

        for block, target in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            down, inject = get(f"hc_{block}_down_inject.weight").split([256, 4])
            put(target + ".input_mix_weight_down.weight", down)
            put(target + ".block_inject_weight.weight", inject)
            put(target + ".input_mix_weight_up.weight", get(f"hc_{block}_up.weight"))
            put(target + ".hc_norm.weight", get(f"hc_{block}_norm.weight").float() - 1)
        put("mlp.gate.weight", get("ffn_gate_inp.weight"))
        put("mlp.shared_expert_gate.weight", get("ffn_gate_inp_shexp.weight").reshape(1, -1))
        for part in ("gate", "up", "down"):
            put(f"mlp.shared_expert.{part}_proj.weight", get(f"ffn_{part}_shexp.weight"))
        module.mlp.experts = Experts(*(get(f"ffn_{p}_exps.weight").to(device) for p in ("gate", "up", "down")))
        if module.layer_type == "linear_attention":
            qk, v, z = get("attn_qkv_gate.weight").split([4096, 4096, 4096])
            put("linear_attn.in_proj_qkv.weight", torch.cat([qk, hf_heads(v, 128)]))
            put("linear_attn.in_proj_z.weight", hf_heads(z, 128))
            b, a = get("ssm_beta_alpha.weight").chunk(2)
            put("linear_attn.in_proj_b.weight", hf_heads(b, 1))
            put("linear_attn.in_proj_a.weight", hf_heads(a, 1))
            qk, v = get("ssm_conv1d.weight").chunk(2)
            put("linear_attn.conv1d.weight", torch.cat([qk, hf_heads(v, 128)]).unsqueeze(1))
            put("linear_attn.out_proj.weight", hf_heads(get("ssm_out.weight").T, 128).T.contiguous())
            put("linear_attn.A_log", (-hf_heads(get("ssm_a").float(), 1)).log())
            put("linear_attn.dt_bias", hf_heads(get("ssm_dt.bias"), 1))
            put("linear_attn.norm.weight", get("ssm_norm.weight"))
        else:
            for part, dest in (("q", "q"), ("k", "k"), ("v", "v"), ("output", "o")):
                put(f"self_attn.{dest}_proj.weight", get(f"attn_{part}.weight"))
            for part in ("q", "k"):
                put(f"self_attn.{part}_norm.weight", get(f"attn_{part}_norm.weight").float() - 1)
                put(f"self_attn.indexer.{part}_layernorm.weight", get(f"indexer.{part}_norm.weight").float() - 1)
            put("self_attn.indexer.index_qk_proj.weight",
                torch.cat([get("indexer.q_proj.weight"), get("indexer.k_proj.weight")]))
        if module.ple is not None:
            for part in ("key", "value"):
                put(f"ple.{part}_proj.weight", get(f"ple_{part}.weight"))
            for part in ("query", "key", "conv"):
                put(f"ple.norm_{part}.weight", get(f"ple_norm_{part}.weight").float() - 1)
            put("ple.conv1d.weight", get("ple_conv1d.weight").unsqueeze(1))
            emb = module.ple.ple_embedding
            emb.layer_multipliers = torch.tensor(PLE_MULTIPLIERS, device=device)
            emb.ngram_heads_vocab_sizes = torch.tensor(PLE_SIZES, device=device)
            emb.ngram_heads_offsets = torch.tensor(np.cumsum((0,) + PLE_SIZES[:-1]).tolist(), device=device)
            dtype, shape, table = export.tensors["per_layer_token_embd.weight"]
            export.used.add("per_layer_token_embd.weight")
            if shape[0] < sum(PLE_SIZES) or shape[1] * len(PLE_SIZES) != config.ple_embed_dim:
                raise ValueError(f"unexpected PLE table {dtype} {shape}")
            emb.ngram_embedding = PLERows(table, device)
        meta = [n for n, t in list(module.named_parameters()) + list(module.named_buffers()) if t.is_meta]
        if meta:
            raise ValueError(f"layer {idx}: unbound {meta}")
        return module.eval()

    @torch.inference_mode()
    def forward(self, ids, cache, position, logit_rows):
        """ids [B, S] on the GPU. Return the logits of the last logit_rows positions and the taps."""
        x = self.embed(ids)
        pos = torch.arange(position, position + ids.shape[1], device=ids.device)[None, None, :]
        rope = self.rotary(x, pos)
        mask = self.hf.create_compression_mask(self.config, x, attention_mask=None, cache=cache)
        h = x.repeat(1, 1, self.config.hc_count)
        self.taps.clear()
        with hmx_projections():
            for layer in self.layers:
                h = layer(h, position_embeddings=rope, attention_mask=mask, cache=cache, ple_input_ids=ids)
            logits = F.linear(self.mixer(h[:, -logit_rows:]), self.head)
        return logits, torch.stack(self.taps, 2)

    def run(self, ids, count):
        """Greedy generation of count predictions after equal-length prompts [B, L].

        Return the prompt with the predictions [B, L + count] and the taps of the
        L + count - 1 positions that the target read, [B, L + count - 1, 5, 2048] F16.
        """
        B, L = ids.shape
        chunk = max(1, MAX_FORWARD_TOKENS // B)
        cache, taps = self.cache_type(config=self.config), []
        for s in range(0, L, chunk):
            logits, t = self.forward(ids[:, s:s + chunk], cache, s, 1)
            taps.append(t.cpu())
        out = [logits[:, -1].argmax(-1)]
        for i in range(count - 1):
            logits, t = self.forward(out[-1][:, None], cache, L + i, 1)
            taps.append(t.cpu())
            out.append(logits[:, -1].argmax(-1))
        return torch.cat([ids, torch.stack(out, 1)], 1).cpu(), torch.cat(taps, 1)

    def force(self, ids):
        """Teacher-forced pass over one given sequence [1, T]. Return the greedy argmax per position and taps."""
        cache, taps, picks = self.cache_type(config=self.config), [], []
        for s in range(0, ids.shape[1], MAX_FORWARD_TOKENS):
            part = ids[:, s:s + MAX_FORWARD_TOKENS]
            logits, t = self.forward(part, cache, s, part.shape[1])
            taps.append(t.cpu())
            picks.append(logits.argmax(-1).cpu())
        return torch.cat(picks, 1), torch.cat(taps, 1)


def oasst_prompts(path, tokenizer, short, long_count, long_length, seed=81013):
    """Initial prompts of OpenAssistant/oasst2 (Apache-2.0) as raw text, plus long-context prompts.

    A long prompt is a document of assistant replies in the language of a question, cut to
    exactly long_length tokens with the question at the end, as in the p3340-city task.
    """
    rng = random.Random(seed)
    first, replies = [], {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m.get("deleted") or not m.get("text"):
                continue
            if m["role"] == "prompter" and m.get("parent_id") is None:
                first.append(m)
            elif m["role"] == "assistant":
                replies.setdefault(m.get("lang"), []).append(m["text"])
    rng.shuffle(first)
    split = lambda m: "heldout" if int(hashlib.sha256(m["message_id"].encode()).hexdigest(), 16) % 20 == 0 else "train"  # noqa: E731
    by_length = {}
    for m in first:
        ids = tokenizer.encode(m["text"].strip() + "\n\n")
        if 8 <= len(ids) <= 512:
            by_length.setdefault(len(ids), []).append(dict(name=f"oasst/{m['message_id']}", split=split(m), ids=ids))
    # Equal lengths batch without padding. Keep the lengths that fill a batch of 16 or more.
    pool = [p for group in by_length.values() if len(group) >= 16 for p in group]
    rng.shuffle(pool)
    prompts = pool[:short]
    for m in first:
        if len(prompts) >= short + long_count:
            break
        docs = replies.get(m.get("lang")) or []
        if len(docs) < 20:
            continue
        question = tokenizer.encode("\n\n" + m["text"].strip() + "\n\n")
        doc = []
        while len(doc) < long_length:
            doc += tokenizer.encode(rng.choice(docs).strip() + "\n\n")
        need = long_length - len(question)
        if need < long_length // 2:
            continue
        prompts.append(dict(name=f"long/{m['message_id']}", split=split(m), ids=doc[-need:] + question))
    return prompts


def gate_prompts(directory, tokenizer):
    """The throughput prompts of tests/model/throughput-prompts.py. Check the token IDs against
    tests/model/results/loopback-v5.csv and p3340-city against its 3,340-token length."""
    with open(ROOT / "tests/model/results/loopback-v5.csv", newline="") as f:
        expected = {r["case"]: r["prompt_ids_sha256"] for r in csv.DictReader(f)}
    out = []
    for path in sorted(Path(directory).glob("*.txt")):
        ids = tokenizer.encode(path.read_bytes().decode("utf-8"))
        digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
        if path.stem in expected and expected[path.stem] != digest:
            raise ValueError(f"{path.stem}: token IDs differ from the device run")
        if path.stem == "p3340-city" and len(ids) != 3340:
            raise ValueError(f"p3340-city has {len(ids)} tokens, expected 3,340")
        out.append(dict(name=f"gate/{path.stem}", split="gate", ids=ids))
    if not any(p["name"] == "gate/p3340-city" for p in out):
        raise ValueError("p3340-city.txt is missing")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts", help="tokenize the training, held-out and gate prompts")
    p.add_argument("--tokenizer-lib", type=Path, required=True)
    p.add_argument("--vocab", type=Path, required=True)
    p.add_argument("--oasst", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True, help="directory from tests/model/throughput-prompts.py")
    p.add_argument("--short", type=int, default=6144)
    p.add_argument("--long", type=int, default=1024)
    p.add_argument("--long-length", type=int, default=2048)
    p.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("generate", help="greedy traces of one split; resumes after the last complete file")
    g.add_argument("--export", type=Path, required=True)
    g.add_argument("--prompts", type=Path, required=True)
    g.add_argument("--split", required=True, choices=("train", "heldout", "gate"))
    g.add_argument("--count", type=int, required=True, help="predictions per prompt, including the prefill one")
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("force", help="trace of a given phone run (result.json of tests/model/oppo-bench.py)")
    f.add_argument("--export", type=Path, required=True)
    f.add_argument("--result", type=Path, required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.command == "prompts":
        tok = Tokenizer(args.tokenizer_lib, args.vocab)
        prompts = gate_prompts(args.gate, tok) + oasst_prompts(args.oasst, tok, args.short, args.long, args.long_length)
        tmp = Path(str(args.out) + ".partial")
        tmp.write_text("".join(json.dumps(p) + "\n" for p in prompts))
        tmp.replace(args.out)
        for s in ("gate", "train", "heldout"):
            sel = [len(p["ids"]) for p in prompts if p["split"] == s]
            print(f"{s}: {len(sel)} prompts, {sum(sel)} prompt tokens")
        return

    target = Target(Export(args.export))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "force":
        record = json.loads(args.result.read_text())
        prompt, output = record["prompt_ids"], record["output_ids"]
        ids = torch.tensor([prompt + output[:-1]], device="cuda")
        picks, taps = target.force(ids)
        agree = int((picks[0, len(prompt) - 1:] == torch.tensor(output)).sum())
        print(f"{args.name}: the GPU greedy choice equals the phone output at {agree} of {len(output)} predictions")
        meta = dict(prompt_len=str(len(prompt)), count=str(len(output)), names=json.dumps([args.name]), split="gate")
        write_safetensors(args.out / f"{args.name}.safetensors",
                          dict(ids=np.array([prompt + output], np.int32), taps=taps.numpy()), meta)
        return

    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    groups = {}
    for p in prompts:
        if p["split"] == args.split:
            groups.setdefault(len(p["ids"]), []).append(p)
    batches = []
    for L in sorted(groups):
        size = max(1, min(args.batch, MAX_BATCH_POSITIONS // (L + args.count)))
        batches += [groups[L][i:i + size] for i in range(0, len(groups[L]), size)]
    todo = sum(len(b) for b in batches) * args.count
    done = 0
    start = time.time()
    for k, batch in enumerate(batches):
        path = args.out / f"{k:05d}.safetensors"
        if path.exists():
            todo -= len(batch) * args.count
            continue
        ids = torch.tensor([p["ids"] for p in batch], device="cuda")
        seq, taps = target.run(ids, args.count)
        meta = dict(prompt_len=str(ids.shape[1]), count=str(args.count),
                    names=json.dumps([p["name"] for p in batch]), split=args.split)
        write_safetensors(path, dict(ids=seq.numpy().astype(np.int32), taps=taps.numpy()), meta)
        done += len(batch) * args.count
        rate = done / (time.time() - start)
        print(f"batch {k + 1}/{len(batches)} B={len(batch)} L={ids.shape[1]} {rate:.0f} predictions/s, "
              f"{(todo - done) / rate / 3600:.2f} h left", flush=True)


if __name__ == "__main__":
    main()
