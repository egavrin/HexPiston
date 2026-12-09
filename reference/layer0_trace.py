"""Capture per-operator English layer 0 reference values for a single prefill."""
import argparse
import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

from eager import (CONFIG_SHA, HF_REV, HF_SHA, MODEL_REV, Capture, EmbeddingRows,
                   Qwen4MoeTextConfig, hf, layer)
from generate import manifest
from prefill_precision import HalfKVCache, projections
from shards import TRUNK, Shard


def main(args):
    config_file = Path(__file__).with_name("config.json")
    for p, digest in ((config_file, CONFIG_SHA), (Path(inspect.getsourcefile(hf)), HF_SHA)):
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source digest mismatch: {p}")
    config = Qwen4MoeTextConfig(**json.loads(config_file.read_text())["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    prompt = json.loads(args.prompt_manifest.read_text())["prompt_ids"]
    if len(prompt) != 10 or args.prompt_manifest.parent.resolve() == args.out.resolve():
        raise ValueError("use a 10-token source fixture and a separate output directory")
    trace = Capture(args.out, [0])
    torch.set_num_threads(2)
    trunk = Shard(TRUNK, args.trunk)
    cache = HalfKVCache(config=config)
    ids = torch.tensor([prompt])
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as pool:
        mod = layer(config, 0, trunk, None, pool)
        hidden = EmbeddingRows(trunk, "token_embd.weight", pool)(ids).repeat(1,1,config.hc_count)
        trace.store("step0.layer0.input", hidden)
        trace.hooks(mod, 0, "step0")
        def observe(name):
            def hook(_module, inputs, output):
                trace.store("step0.layer0." + name, output)
                if name == "linear_attn.norm":
                    trace.store("step0.layer0.gdn.before_norm", inputs[0].reshape(1,len(prompt),32,128))
                    trace.store("step0.layer0.gdn.z", inputs[1].reshape(1,len(prompt),32,128))
            return hook
        for name in (
            "attn_hyper_connection.hc_norm", "attn_hyper_connection.input_mix_weight_down",
            "attn_hyper_connection.input_mix_weight_up", "attn_hyper_connection.block_inject_weight",
            "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
            "linear_attn.norm", "linear_attn.out_proj",
            "mlp_hyper_connection.hc_norm", "mlp_hyper_connection.input_mix_weight_down",
            "mlp_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.block_inject_weight",
            "mlp.shared_expert_gate", "mlp.shared_expert", "mlp.experts"
        ):
            mod.get_submodule(name).register_forward_hook(observe(name))
        selection = {}
        def router(_module, _inputs, outputs):
            logits, _, picked = outputs
            scores = torch.softmax(logits.float(), dim=-1)
            trace.store("step0.layer0.router.selection", scores)
            selection["token6"] = {
                "expert_ids":picked[6].tolist(),
                "logit_22":float(logits[6,22]), "logit_139":float(logits[6,139]),
                "margin_139_minus_22":float(logits[6,139]-logits[6,22]),
                "prob_22":float(scores[6,22]), "prob_139":float(scores[6,139])}
        mod.mlp.gate.register_forward_hook(router)
        original_conv = hf.causal_conv1d_forward
        def conv(*values, **kwargs):
            output = original_conv(*values, **kwargs)
            trace.store("step0.layer0.gdn.conv_silu", output.transpose(1,2))
            return output
        rope = hf.Qwen4MoeTextRotaryEmbedding(config)(hidden, torch.arange(len(prompt))[None,None,:])
        mask = hf.create_compression_mask(config, hidden, attention_mask=None, cache=cache)
        float_weights = (mod.mlp.gate.weight, mod.mlp.shared_expert_gate.weight)
        with projections("hmx", float_weights), patch.object(hf, "causal_conv1d_forward", conv):
            result = mod(hidden, position_embeddings=rope, attention_mask=mask, cache=cache, ple_input_ids=ids)
        trace.store("step0.layer0.output", result)
        trace.state(cache, 0, "step0")
    manifest(args.out, transformers_revision=HF_REV, config_revision=MODEL_REV,
             precision="workstation HMX boundary simulation", prompt_ids=prompt, router_bias=None,
             router_selection="softmax of unbiased F32 logits, top 8, then renormalize",
             arrays=trace.arrays, **selection)
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trunk", type=Path, required=True)
    p.add_argument("--prompt-manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
