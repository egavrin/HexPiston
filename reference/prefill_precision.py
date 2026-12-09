"""Measure one raw prompt with eager F32 or with the HMX graph's binary16 boundaries."""
import argparse
import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache

from eager import (CONFIG_SHA, HF_REV, HF_SHA, MODEL_REV, Capture, EmbeddingRows,
                   Qwen4MoeTextConfig, hf, layer, output_head)
from generate import manifest
from shards import PLE, TRUNK, Shard


def half_store(value):
    return value.to(torch.float16).to(torch.float32)


class HalfKVCache(DynamicCache):
    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # The DSP caches the rotated, normalized QSA key and raw projected value in binary16.
        return super().update(half_store(key_states), half_store(value_states), layer_idx, *args, **kwargs)


@contextmanager
def projections(precision, float_weights=(), observe=None):
    original_linear = F.linear

    def linear(x, w, bias=None):
        if observe is not None:
            observe(x, w)
        if precision == "f32" or any(w is v for v in float_weights):
            return original_linear(x, w, bias)
        # The next expert projection rounds its SwiGLU input through this same boundary.
        return half_store(original_linear(half_store(x), half_store(w), bias))

    with patch.object(F, "linear", linear):
        yield


def main(args):
    config_file = Path(__file__).with_name("config.json")
    for p, digest in ((config_file, CONFIG_SHA), (Path(inspect.getsourcefile(hf)), HF_SHA)):
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source digest mismatch: {p}")
    config = Qwen4MoeTextConfig(**json.loads(config_file.read_text())["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    source = json.loads(args.prompt_manifest.read_text())
    ids = torch.tensor([source["prompt_ids"]])
    if ids.shape[1] > 32 or ids.numel() == 0:
        raise ValueError("the single-chunk diagnostic requires 1 to 32 prompt IDs")
    if args.out.resolve() == args.prompt_manifest.parent.resolve():
        raise ValueError("diagnostic requires a separate output directory")
    trace = Capture(args.out, [])
    torch.set_num_threads(2)
    trunk = Shard(TRUNK, args.trunk, args.cache)
    ple = Shard(PLE, args.ple, args.cache)
    cache = HalfKVCache(config=config) if args.precision == "hmx" else DynamicCache(config=config)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as pool:
        embedded = EmbeddingRows(trunk, "token_embd.weight", pool)(ids)
        rope = hf.Qwen4MoeTextRotaryEmbedding(config)(embedded, torch.arange(ids.shape[1])[None, None, :])
        mask = hf.create_compression_mask(config, embedded, attention_mask=None, cache=cache)
        hidden = embedded.repeat(1, 1, config.hc_count)
        for i in range(config.num_hidden_layers):
            mod = layer(config, i, trunk, ple, pool)
            def capture_routes(_module, _args, outputs):
                trace.store(f"layer{i}.routes", outputs[2])
            mod.mlp.gate.register_forward_hook(capture_routes)
            # Routing and the shared-expert sigmoid gate run on the DSP vector path in F32.
            float_weights = (mod.mlp.gate.weight, mod.mlp.shared_expert_gate.weight)
            with projections(args.precision, float_weights):
                hidden = mod(hidden, position_embeddings=rope, attention_mask=mask, cache=cache, ple_input_ids=ids)
            trace.store(f"layer{i}.last", hidden[0, -1])
            print(f"{args.precision} layer {i} complete", flush=True)
            del mod
        def final_mixed(x, w):
            if w.shape[-1] == config.hidden_size and "final_mixed.f32" not in trace.arrays:
                trace.store("final_mixed", x[0, -1])
        with projections(args.precision, observe=final_mixed):
            logits = output_head(config, trunk, hidden[:, -1:, :])
    trace.store("step0.logits", logits)
    top = torch.topk(logits.flatten(), 5)
    result = dict(ids=top.indices.tolist(), logits=top.values.tolist(),
                  margin=float(top.values[0] - top.values[1]))
    manifest(args.out, transformers_revision=HF_REV, config_revision=MODEL_REV,
             ple_sha256=PLE[2], torch_version=str(torch.__version__), precision=args.precision,
             prompt_ids=source["prompt_ids"], prefill_top5=result, arrays=trace.arrays)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trunk", type=Path)
    p.add_argument("--ple", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--precision", choices=("f32", "hmx"), required=True)
    p.add_argument("--prompt-manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
