"""Run pinned Transformers eager with the released GGUF weights, one layer at a time."""
import argparse
import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from decode import decode
from generate import manifest, save_array
from shards import FORMATS, PLE, TRUNK, Shard

MODEL_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HF_REV = "99072df78023800debf516bf7f37b92ba39ebfeb"
HF_SHA = "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce"
GENERATION_SHA = "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"
CONFIG_SHA = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"


def tensor(shard, name, first=0, rows=None, packed=None):
    shape, kind, _ = shard.tensors[name]
    if packed is None:
        packed = shard.packed(name, first, rows)
    _, n, size = FORMATS[kind]
    buf = memoryview(packed)
    out = np.empty(len(buf) // size * n, np.float32)
    batch = 1 << 19
    stride = max(1, batch // n) * size
    for pos in range(0, len(buf), stride):
        values = decode(buf[pos:pos + stride], kind)
        begin = pos // size * n
        out[begin:begin + len(values)] = values
    return torch.from_numpy(out.reshape(shape if rows is None else (rows, shape[-1])))


class EmbeddingRows(nn.Module):
    def __init__(self, shard, name, pool):
        super().__init__()
        self.shard, self.name, self.pool = shard, name, pool
        # The eager PLE checks this device before passing indices to the embedding.
        self.register_buffer("weight", torch.empty(0))

    def forward(self, indices):
        ids = indices.flatten().tolist()
        unique = sorted(set(ids))
        rows = self.pool.map(lambda i: tensor(self.shard, self.name, i, 1)[0], unique)
        lookup = dict(zip(unique, rows))
        return torch.stack([lookup[i] for i in ids]).reshape(*indices.shape, -1)


class ExpertRows:
    """Supply the indexed slices that the upstream eager expert loop requests."""
    def __init__(self, shard, layer_idx, parts):
        self.shard = shard
        self.names = [f"blk.{layer_idx}.ffn_{part}_exps.weight" for part in parts]
        self.packed = {}

    def fetch(self, key):
        expert, name = key
        rows = self.shard.tensors[name][0][1]
        return self.shard.packed(name, expert * rows, rows)

    def __getitem__(self, index):
        weights = []
        for name in self.names:
            key = int(index), name
            rows = self.shard.tensors[name][0][1]
            weights.append(tensor(self.shard, name, rows=rows, packed=self.packed.pop(key)))
        return weights[0] if len(weights) == 1 else torch.cat(weights)


def bind(module, name, value):
    old = module.get_parameter(name)
    if old.shape != value.shape:
        raise ValueError(f"{name} expects {old.shape}, received {value.shape}")
    parent, _, attr = name.rpartition(".")
    setattr(module.get_submodule(parent), attr, nn.Parameter(value, requires_grad=False))


def hf_heads(value, width):
    """GGUF tiles 16 key heads twice. HF groups each pair of value heads."""
    return value.reshape(2, 16, width, *value.shape[1:]).transpose(0, 1).reshape_as(value)


def layer(config, idx, trunk, ple, pool):
    with torch.device("meta"):
        module = hf.Qwen4MoeTextDecoderLayer(config, idx)
    prefix = f"blk.{idx}."
    names = [name for name in trunk.tensors if name.startswith(prefix) and "_exps." not in name]
    packed = dict(zip(names, pool.map(trunk.packed, names)))

    def get(name):
        key = prefix + name
        return tensor(trunk, key, packed=packed.pop(key))

    def put(name, value):
        bind(module, name, value)

    for block, target in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        down, inject = get(f"hc_{block}_down_inject.weight").split([256, 4])
        put(target + ".input_mix_weight_down.weight", down)
        put(target + ".block_inject_weight.weight", inject)
        put(target + ".input_mix_weight_up.weight", get(f"hc_{block}_up.weight"))
        put(target + ".hc_norm.weight", get(f"hc_{block}_norm.weight") - 1)
    put("mlp.gate.weight", get("ffn_gate_inp.weight"))
    put("mlp.shared_expert_gate.weight", get("ffn_gate_inp_shexp.weight").reshape(1,-1))
    for part in ("gate", "up", "down"):
        put(f"mlp.shared_expert.{part}_proj.weight", get(f"ffn_{part}_shexp.weight"))
    accessors = []
    for field, parts in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))):
        tables = ExpertRows(trunk, idx, parts)
        delattr(module.mlp.experts, field)
        setattr(module.mlp.experts, field, tables)
        accessors.append(tables)

    def prefetch(_module, args):
        ids = args[1].unique().tolist()
        for table in accessors:
            keys = [(i, n) for i in ids for n in table.names]
            table.packed = dict(zip(keys, pool.map(table.fetch, keys)))
    module.mlp.experts.register_forward_pre_hook(prefetch)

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
        put("linear_attn.A_log", (-hf_heads(get("ssm_a"), 1)).log())
        put("linear_attn.dt_bias", hf_heads(get("ssm_dt.bias"), 1))
        put("linear_attn.norm.weight", get("ssm_norm.weight"))
    else:
        for part, dest in (("q","q"), ("k","k"), ("v","v"), ("output","o")):
            put(f"self_attn.{dest}_proj.weight", get(f"attn_{part}.weight"))
        for part in ("q","k"):
            put(f"self_attn.{part}_norm.weight", get(f"attn_{part}_norm.weight") - 1)
            put(f"self_attn.indexer.{part}_layernorm.weight", get(f"indexer.{part}_norm.weight") - 1)
        put("self_attn.indexer.index_qk_proj.weight", torch.cat([
            get("indexer.q_proj.weight"), get("indexer.k_proj.weight")]))
    if module.ple is not None:
        for part in ("key","value"):
            put(f"ple.{part}_proj.weight", get(f"ple_{part}.weight"))
        for part in ("query","key","conv"):
            put(f"ple.norm_{part}.weight", get(f"ple_norm_{part}.weight") - 1)
        put("ple.conv1d.weight", get("ple_conv1d.weight").unsqueeze(1))
        embedding = module.ple.ple_embedding
        # Read the released integer metadata exactly. Some constants exceed F32 precision.
        for attr, key in (("layer_multipliers","layer_multipliers"), ("ngram_heads_vocab_sizes","head_vocab_sizes"),
                          ("ngram_heads_offsets","head_offsets")):
            setattr(embedding, attr, torch.tensor(trunk.constants[key], dtype=torch.long))
        if len(ple.tensors) != 1:
            raise ValueError("unexpected PLE shard layout")
        embedding.ngram_embedding = EmbeddingRows(ple, next(iter(ple.tensors)), pool)
    if packed or any(p.is_meta for p in module.parameters()):
        raise ValueError(f"incomplete layer {idx} mapping")
    return module.eval()


def output_head(config, trunk, hidden):
    with torch.device("meta"):
        mixer = hf.Qwen4MoeTextGatedResidual(config, use_combine=False)
    for attr, name in (("input_mix_weight_down", "down"), ("input_mix_weight_up", "up"), ("hc_norm", "norm")):
        value = tensor(trunk, f"output_hc_{name}.weight")
        bind(mixer, attr + ".weight", value - 1 if name == "norm" else value)
    hidden = mixer(hidden)
    chunks = []
    count = trunk.tensors["output.weight"][0][0]
    for i in range(0, count, 4096):
        w = tensor(trunk, "output.weight", i, min(4096, count - i))
        chunks.append(nn.functional.linear(hidden, w))
    return torch.cat(chunks, dim=-1)


class Capture:
    def __init__(self, path, selected):
        self.path, self.selected = path, set(selected)
        self.arrays = {}
        path.mkdir(parents=True, exist_ok=True)
        (path / "manifest.json").unlink(missing_ok=True)

    def store(self, key, value):
        array = value.detach().contiguous().cpu().numpy()
        suffix = {np.dtype("int64"): ".i64", np.dtype("int32"): ".i32", np.dtype("float32"): ".f32"}[array.dtype]
        name = key + suffix
        self.arrays[name] = save_array(self.path / name, array)

    def hooks(self, module, layer_idx, phase):
        if layer_idx not in self.selected:
            return
        base = f"{phase}.layer{layer_idx}."
        for name in ("attn_hyper_connection", "mlp_hyper_connection", "mlp.gate", "mlp", "linear_attn",
                     "self_attn", "self_attn.indexer", "ple", "ple.ple_embedding.ngram_embedding"):
            try:
                target = module.get_submodule(name)
            except AttributeError:
                continue
            if target is None:
                continue

            def record(_mod, inputs, outputs, name=name):
                self.store(base + name + ".input", inputs[0])
                for i, out in enumerate(outputs if isinstance(outputs, tuple) else (outputs,)):
                    if out is not None:
                        self.store(base + name + f".{i}", out)
            # The indexer receives hidden_states as a keyword. Its indices and cached states are sufficient.
            if name == "self_attn.indexer":
                target.register_forward_hook(lambda m,a,o: self.store(base + "indices", o))
            else:
                target.register_forward_hook(record)

    def state(self, cache, layer_idx, phase):
        if layer_idx not in self.selected:
            return
        base = f"{phase}.layer{layer_idx}."
        cache_layer = cache.layers[layer_idx]
        for attr in ("conv_states","recurrent_states","compression_tails","compressed_states"):
            for key, value in getattr(cache_layer, attr, {}).items():
                if value is not None:
                    self.store(base + attr + "." + str(key), value)
        for attr in ("keys","values"):
            value = getattr(cache_layer, attr, None)
            if value is not None:
                self.store(base + attr, value)


def run(args):
    config_file = Path(__file__).with_name("config.json")
    generation_file = Path(__file__).with_name("generation_config.json")
    for path, digest in ((config_file, CONFIG_SHA), (generation_file, GENERATION_SHA),
                         (Path(inspect.getsourcefile(hf)), HF_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source digest mismatch: {path}")
    config = Qwen4MoeTextConfig(**json.loads(config_file.read_text())["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    if not 1 <= args.layers <= config.num_hidden_layers or (args.layers < 40 and args.new_tokens):
        raise ValueError("greedy decoding requires all 40 layers")
    if not args.ids or any(not 0 <= t < config.vocab_size for t in args.ids):
        raise ValueError("token outside the vocabulary")
    torch.set_num_threads(2)
    trunk = Shard(TRUNK, args.trunk, args.cache)
    ple = Shard(PLE, args.ple, args.cache) if args.layers >= 2 else None
    capture = Capture(args.out, args.capture)
    cache = DynamicCache(config=config)
    rotary = hf.Qwen4MoeTextRotaryEmbedding(config)
    generated = []
    stop_ids = json.loads(generation_file.read_text())["eos_token_id"]
    position = 0
    chunk_size = args.prompt_chunk_size or len(args.ids)
    prompt = [args.ids[i:i + chunk_size] for i in range(0, len(args.ids), chunk_size)]
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as pool:
        for step in range(len(prompt) - 1 + max(args.new_tokens, 1)):
            tokens = prompt[step] if step < len(prompt) else generated[-1:]
            phase = f"step{step}"
            ids = torch.tensor([tokens])
            embedded = EmbeddingRows(trunk, "token_embd.weight", pool)(ids)
            rope = rotary(embedded, torch.arange(position, position+len(tokens))[None, None, :])
            mask = hf.create_compression_mask(config, embedded, attention_mask=None, cache=cache)
            hidden = embedded.repeat(1, 1, config.hc_count)
            for i in range(args.layers):
                mod = layer(config, i, trunk, ple, pool)
                capture.hooks(mod, i, phase)
                if i in capture.selected:
                    capture.store(f"{phase}.layer{i}.input", hidden)
                hidden = mod(hidden, position_embeddings=rope, attention_mask=mask, cache=cache, ple_input_ids=ids)
                capture.state(cache, i, phase)
                if i in capture.selected:
                    capture.store(f"{phase}.layer{i}.output", hidden)
                print(f"{phase} layer {i} complete", flush=True)
                del mod
            position += len(tokens)
            if args.layers == 40 and step >= len(prompt) - 1:
                logits = output_head(config, trunk, hidden[:, -1:, :])
                capture.store(f"{phase}.logits", logits)
                if args.new_tokens:
                    generated.append(int(logits.argmax(-1).item()))
                    print("generated IDs", generated, flush=True)
                    if generated[-1] in stop_ids:
                        break
        manifest(args.out, transformers_revision=HF_REV, config_revision=MODEL_REV,
                 ple_sha256=PLE[2], torch_version=str(torch.__version__), precision="decoded F32, CPU eager",
                 prompt_ids=args.ids, prompt_chunk_size=chunk_size, generated_ids=generated, layers=args.layers, eos_token_ids=stop_ids,
                 stop_reason="eos" if generated and generated[-1] in stop_ids else "requested_count",
                 arrays=capture.arrays)
    print("generated IDs", generated, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trunk", type=Path)
    p.add_argument("--ple", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--capture", type=int, nargs="*", default=[0,1,3])
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--prompt-chunk-size", type=int, help="Number of prompt tokens per cached forward call.")
    p.add_argument("--new-tokens", type=int, default=0)
    args = p.parse_args()
    if args.new_tokens < 0:
        p.error("--new-tokens must be nonnegative")
    if args.prompt_chunk_size is not None and args.prompt_chunk_size <= 0:
        p.error("--prompt-chunk-size must be positive")
    run(args)
