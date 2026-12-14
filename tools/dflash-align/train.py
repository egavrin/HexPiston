#!/usr/bin/env python3
"""Fine-tune the RadixArk DFlash2 drafter on the quantized target's own greedy traces.

Loss: for every generated position p (the anchor) the draft block predicts the target's
greedy tokens p+1..p+5, the five rows that the device can verify. Each row k has weight
exp(-(k-1)/4), because a row counts only when all earlier rows were accepted.
- Head loss: cross-entropy of the frozen target head on the draft hidden row against the
  target's greedy token (on-policy labels, the same argmax that verification checks).
- Selector loss: cross-entropy over the top-16 candidates of that head, rescored as in
  qx_df_select with the previous greedy token. A row whose label is not in the top 16 has none.
Positions after the first end-of-sequence token are ignored: generation stops there.

Every eval-every optimizer steps: evaluate.py on the held-out traces with the Q4_K pack
values and the device constants, then save a checkpoint. Stop after `patience` evaluations
without a gain in tokens per round, or after the last epoch. Then calibrate the two
selector constants on the held-out traces and report the gate traces.
"""
import argparse
import json
import resource
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter as dr  # noqa: E402
import evaluate as ev  # noqa: E402
from target import Export, write_safetensors  # noqa: E402

ROWS, GAMMA, EOS = 5, 4.0, (248044, 248046)


def sequences(directory):
    """(path, row) for every trace in a directory, with the memory-mapped shards."""
    files, items = {}, []
    for path in sorted(Path(directory).glob("*.safetensors")):
        files[path] = ev.read_trace(path)
        items += [(path, b) for b in range(len(files[path][1]))]
    return files, items


def sequence_loss(model, embed, mask_embed, head, seq, taps, L, count):
    """Weighted head and selector cross-entropy of all anchors in one trace."""
    device = head.device
    seq = torch.as_tensor(np.asarray(seq, np.int64), device=device)
    eos = torch.isin(seq[L:], torch.tensor(EOS, device=device)).nonzero()
    end = L + int(eos[0]) + 1 if len(eos) else len(seq)  # labels may include the first EOS
    anchors = torch.arange(L, end - 1, device=device)
    if not len(anchors):
        return None
    context = model.context(torch.as_tensor(np.array(taps[:end - 1]), device=device))
    hidden, feature = model(context, anchors, (embed(seq[anchors]), mask_embed), ROWS + 1)
    index = anchors[:, None] + torch.arange(1, ROWS + 1, device=device)
    valid = index < end
    labels = seq[index.clamp(max=len(seq) - 1)]
    weight = torch.exp(-torch.arange(ROWS, device=device) / GAMMA).expand_as(labels) * valid
    logits = F.linear(hidden.float(), head)
    head_loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    top = logits.detach().topk(ev.TOP, -1)
    sel = model.candidate_selector
    previous = torch.cat([seq[anchors][:, None], labels[:, :-1]], 1)
    context_code = sel.predecessor_codebook[previous] * feature.float()
    scores = top.values + ev.SCALE * torch.einsum("arkd,ard->ark", sel.successor_codebook[top.indices], context_code)
    hit = top.indices == labels[..., None]
    found = hit.any(-1)
    sel_loss = F.cross_entropy(scores.flatten(0, 1), hit.float().argmax(-1).flatten(), reduction="none").view_as(labels)
    total = (weight * head_loss).sum() + (weight * found * sel_loss).sum()
    return total / weight.sum()


def evaluate(model, embed, head, directory):
    q = dr.quantized(model)
    cases = ev.precompute(q, embed, head, ev.traces([directory]))
    before, after = ev.codebooks(q)
    del q
    return cases, before, after


def save_state(path, model, opt):
    arrays = {}
    for name, p in model.named_parameters():
        arrays[name] = p.detach().float().cpu().numpy()
        state = opt.state.get(p)
        if state:
            arrays[name + ".exp_avg"] = state["exp_avg"].float().cpu().numpy()
            arrays[name + ".exp_avg_sq"] = state["exp_avg_sq"].float().cpu().numpy()
    step = max((int(s["step"]) for s in opt.state.values()), default=0)
    write_safetensors(path, arrays, dict(step=str(step)))


def load_state(path, model, opt):
    raw, tensors = dr.read_safetensors(path)
    step = int(json.loads(raw)["__metadata__"]["step"])
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(torch.from_numpy(np.array(tensors[name][2])))
            if name + ".exp_avg" in tensors:
                opt.state[p] = dict(step=torch.tensor(float(step)),
                                    exp_avg=torch.from_numpy(np.array(tensors[name + ".exp_avg"][2])).to(p.device),
                                    exp_avg_sq=torch.from_numpy(np.array(tensors[name + ".exp_avg_sq"][2])).to(p.device))


def main():
    # Each trace tensor is one memory map; the default limit of 1,024 open files is too low.
    resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drafter", type=Path, required=True, help="RadixArk model.safetensors (the start)")
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True, help="trace directory of the train split")
    ap.add_argument("--heldout", type=Path, required=True, help="trace directory of the held-out split")
    ap.add_argument("--gate", type=Path, required=True, help="trace directory of the gate prompts")
    ap.add_argument("--out", type=Path, required=True, help="checkpoint directory; an existing one resumes")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--accum", type=int, default=8, help="sequences per optimizer step")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=81013)
    args = ap.parse_args()
    device = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)

    model, header = dr.load(args.drafter)
    model = model.to(device).train()
    export = Export(args.export)
    embed, head = export.draft_inputs(device)
    head32 = head.float()
    mask_embed = embed(torch.tensor([dr.MASK_ID], device=device))[0]
    files, items = sequences(args.train)
    steps_per_epoch = len(items) // args.accum
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    schedule = lambda s: min(1.0, (s + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    progress_file = args.out / "progress.json"
    progress = dict(step=0, best=None, bad=0, history=[])
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())
        load_state(args.out / "last.safetensors", model, opt)
        for _ in range(progress["step"]):
            sched.step()
        print(f"resumed at step {progress['step']}", flush=True)

    def checkpoint(step):
        model.eval()
        cases, before, after = evaluate(model, embed, head, args.heldout)
        result = ev.run(cases, before, after)[0]
        model.train()
        better = progress["best"] is None or result["tokens_per_round"] > progress["best"] + 0.005
        if better:
            progress.update(best=result["tokens_per_round"], bad=0, best_step=step)
            dr.save(model, header, args.out / "best.safetensors")
        else:
            progress["bad"] += 1
        save_state(args.out / "last.safetensors", model, opt)
        progress["step"] = step
        progress["history"].append(dict(step=step, **result))
        tmp = args.out / "progress.json.partial"
        tmp.write_text(json.dumps(progress, indent=1))
        tmp.replace(progress_file)
        print(f"eval step {step}: tokens/round {result['tokens_per_round']:.3f} acceptance {result['acceptance']:.3f} "
              f"modeled {result['modeled_tokens_per_s']:.2f} tokens/s{' (best)' if better else ''}", flush=True)

    if progress["step"] == 0 and not progress["history"]:
        checkpoint(0)  # the unmodified RadixArk weights are the first best
    step = first = progress["step"]
    start = time.time()
    while step < total_steps and progress["bad"] < args.patience:
        epoch, k = divmod(step, steps_per_epoch)
        order = np.random.default_rng(args.seed + epoch).permutation(len(items))
        batch = order[k * args.accum:(k + 1) * args.accum]
        losses = []
        for i in batch:
            path, b = items[i]
            meta, ids, taps = files[path]
            # F32 without autocast: the batched BF16 product failed inside cuBLAS in the backward pass.
            loss = sequence_loss(model, embed, mask_embed, head32, ids[b], taps[b],
                                 int(meta["prompt_len"]), int(meta["count"]))
            if loss is not None:
                (loss / len(batch)).backward()
                losses.append(float(loss))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % 25 == 0:
            print(f"step {step}/{total_steps} loss {np.mean(losses):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - start) / (step - first):.2f} s/step", flush=True)
        if step % args.eval_every == 0 or step == total_steps:
            checkpoint(step)

    best, _ = dr.load(args.out / "best.safetensors")
    best = best.to(device).eval()
    cases, before, after = evaluate(best, embed, head, args.heldout)
    (cal, scale, keep), grid = ev.calibrate(cases, before, after)
    device_constants = ev.run(cases, before, after)[0]
    gate, gb, ga = evaluate(best, embed, head, args.gate)
    report = dict(best_step=progress.get("best_step"), heldout_device_constants=device_constants,
                  heldout_calibrated=dict(scale=scale, keep=keep, **cal),
                  gate_device_constants=ev.run(gate, gb, ga)[0],
                  gate_calibrated=ev.run(gate, gb, ga, scale, keep)[0],
                  gate_cases={c[0]: s for c, s in zip(gate, ev.run(gate, gb, ga)[1])},
                  grid=[dict(scale=s, keep=k, **g) for g, s, k in grid])
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("grid", "gate_cases")}, indent=1))


if __name__ == "__main__":
    main()
