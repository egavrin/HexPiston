#!/usr/bin/env python3
"""Replay the device DFlash2 rounds on recorded greedy target traces and count acceptance.

Each trace holds the prompt, the target's greedy predictions and the five FP16 taps for
every position that the target has read. The rounds follow df_round in
model/dflash_host.inc: the history lookup (df_complete), the draft with its vocabulary
bands (df_head_mask), the top-16 candidates (df_top), qx_df_select in
weights/qx_dflash.cpp, the verified prefix and the single-token tail. The target is
greedy, so a verified row equals the next recorded token while the proposal agrees.

The draft output at a base position depends only on the recorded history, so it is
computed once for every position. A replay with other selector constants then needs
no GPU work.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter as dr  # noqa: E402

ROOT = dr.ROOT
CONTEXT, PROPOSE, VERIFY, TOP, BAND = 4096, 6, 24, 16, 8192
BANDS = (dr.VOCAB + BAND - 1) // BAND
SCALE, KEEP = 0.75, 0.50  # The constants in qx_df_select.
# Assumption: round time = A + B * verified rows (+ DRAFT_MS when the network runs), fitted to the
# p3340-city phone runs in tests/model/throughput.md: target alone 10.17 tokens/s (98.3 ms per
# row) and Q4_K 13.12 tokens/s over 128 tokens in 63 rounds with 152 verified rows, 62 drafts
# of 12 ms. Test it with a phone run of the calibrated constants.
A_MS, B_MS, DRAFT_MS = 66.6, 31.7, 12.0


def read_trace(path):
    """Return the metadata and the arrays of one trace shard written by target.py."""
    raw, tensors = dr.read_safetensors(path)
    meta = json.loads(raw)["__metadata__"]
    return meta, tensors["ids"][2], tensors["taps"][2]


def traces(dirs):
    for d in dirs:
        for path in sorted(Path(d).glob("*.safetensors")):
            meta, ids, taps = read_trace(path)
            names = json.loads(meta["names"])
            for b in range(len(ids)):
                yield names[b], int(meta["prompt_len"]), int(meta["count"]), ids[b], taps[b]


def band_mask(seq, p):
    """df_head_mask: the low 64K rows, the last band, the anchor and the last 95 inputs."""
    bands = set(range(8)) | {BANDS - 1, int(seq[p]) // BAND}
    bands.update(int(t) // BAND for t in seq[max(0, p - 95):p])
    return bands


def band_rows(bands):
    return sum(min(BAND, dr.VOCAB - b * BAND) for b in bands)


@torch.no_grad()
def draft_rows(model, embed, head, seq, taps, first, last, chunk=128):
    """Draft output for every base position in [first, last).

    model: drafter on the device of the head. embed: callable(ids) -> [*, H] float32.
    head: target vocabulary matrix [V, H]. seq: int array. taps: [>= last, 5, H] FP16.
    Return ids [P, 5, 16], logits [P, 5, 16], features [P, 5, 256] and the head rows [P].
    """
    device = head.device
    context = model.context(torch.as_tensor(np.array(taps[:last]), device=device))
    mask_embed = embed(torch.tensor([dr.MASK_ID], device=device))[0]
    band_of = torch.arange(head.shape[0], device=device) // BAND
    out_ids, out_logits, out_feat, out_rows = [], [], [], []
    for start in range(first, last, chunk):
        anchors = torch.arange(start, min(last, start + chunk), device=device)
        tokens = torch.as_tensor(np.asarray(seq[start:start + len(anchors)], np.int64), device=device)
        hidden, feature = model(context, anchors, (embed(tokens), mask_embed), PROPOSE)
        logits = F.linear(hidden.to(head.dtype), head).float()
        allowed = torch.zeros(len(anchors), BANDS, dtype=torch.bool, device=device)
        for i, p in enumerate(anchors.tolist()):
            bands = band_mask(seq, p)
            allowed[i, list(bands)] = True
            out_rows.append(band_rows(bands))
        logits = logits.masked_fill(~allowed[:, None, band_of], -torch.inf)
        top = logits.topk(TOP, -1)
        out_ids.append(top.indices.cpu())
        out_logits.append(top.values.cpu())
        out_feat.append(feature.float().cpu())
    return (torch.cat(out_ids).numpy(), torch.cat(out_logits).numpy(),
            torch.cat(out_feat).numpy(), np.array(out_rows))


def select(anchor, ids, logits, feature, before, after, count, scale=SCALE, keep=KEEP):
    """qx_df_select: re-rank each top-16 with the low-rank transition and choose a width."""
    path, survival, width = [], np.float32(1), 1
    scale, keep = np.float32(scale), np.float32(keep)
    for j in range(count):
        context = before[anchor] * feature[j]
        scores = (logits[j] + scale * (after[ids[j]] @ context)).astype(np.float32)
        if not np.isfinite(scores).all():
            raise ValueError("non-finite selector score")
        k = int(np.argmax(scores))  # the first maximum, as the strict comparison in C
        anchor = int(ids[j][k])
        path.append(anchor)
        if survival >= keep:
            survival = np.float32(survival / np.exp(scores - scores[k]).sum(dtype=np.float32))
            if survival >= keep:
                width = j + 2
    return path, width


def complete(hist, path, n, known, span):
    """df_complete: find the anchor and the preceding span-1 inputs earlier in the history."""
    past, P = span - 1, len(hist)
    if P < past + n:
        return False
    tail = hist[P - past:]
    for i in np.flatnonzero(hist[past:P - n + 1] == path[0])[::-1] + past:
        if np.array_equal(hist[i:i + known], path[:known]) and np.array_equal(hist[i - past:i], tail):
            path[known:n] = hist[i + known:i + n].tolist()
            return True
    return False


def replay(seq, L, count, rows, before, after, scale=SCALE, keep=KEEP, log=None):
    """Run the rounds of one fixed-count generation (stop at EOS off, as the benchmark).

    seq: prompt and the count greedy predictions. rows: (ids, logits, features, head rows)
    indexed by base - L. Return the counters. Append dflash_round records to log if given.
    """
    seq = np.asarray(seq, np.int64)
    s = dict(rounds=0, proposed=0, accepted=0, lookup=0, anchor_only=0, tail=0, ms=0.0)
    pos, total = L, 1
    while total < count:
        n = min(CONTEXT - pos, count - total, VERIFY)
        if n == 1:
            s["tail"] += 1
            s["ms"] += A_MS + B_MS
            pos, total = pos + 1, total + 1
            continue
        hist, inputs = seq[:pos], [int(seq[pos])] + [0] * (n - 1)
        lookup = n > PROPOSE and complete(hist, inputs, n, 1, VERIFY)
        if not lookup:
            n = min(n, PROPOSE)
            lookup = complete(hist, inputs, n, 1, 2 * PROPOSE)
        width, vocab = n, 0
        if not lookup:
            ids, logits, feature, vocab = (r[pos - L] for r in rows)
            inputs[1:], width = select(inputs[0], ids, logits, feature, before, after, n - 1, scale, keep)
            if width < n and complete(hist, inputs, n, max(width, 2), PROPOSE):
                lookup, width = True, n
        s["rounds"] += 1
        s["ms"] += DRAFT_MS if vocab else 0.0
        if width == 1:
            s["anchor_only"] += 1
            s["ms"] += A_MS + B_MS
            if log is not None:
                log.append(f"dflash_round base={pos} proposed=0 verified=1 accepted_draft=0 emitted=1 "
                           f"prefix_commit=0 replay_rows=0 draft_rows={n} draft_vocab={vocab} "
                           f"target_logits={dr.VOCAB} anchor_only=1")
            pos, total = pos + 1, total + 1
            continue
        drafted, n = (n if vocab else 0), width
        used = 1
        while used < n and seq[pos + used] == inputs[used]:
            used += 1
        s["proposed"] += n - 1
        s["accepted"] += used - 1
        s["lookup"] += int(lookup)
        s["ms"] += A_MS + B_MS * n
        if log is not None:
            log.append(f"dflash_round base={pos} proposed={n - 1} verified={n} accepted_draft={used - 1} "
                       f"emitted={used} prefix_commit={int(used < n)} replay_rows=0 draft_rows={drafted} "
                       f"draft_vocab={vocab} target_logits={n * dr.VOCAB} lookup={int(lookup)}")
        pos, total = pos + used, total + used
    return s


def summary(stats):
    if not stats:
        return {}
    tot = {k: sum(s[k] for s in stats) for k in stats[0]}
    emitted = sum(s["count"] - 1 for s in stats)
    tot.update(tokens=emitted, tokens_per_round=emitted / max(1, tot["rounds"]),
               acceptance=tot["accepted"] / max(1, tot["proposed"]),
               modeled_tokens_per_s=1000 * emitted / max(1e-9, tot["ms"]))
    return tot


def codebooks(model):
    sel = model.candidate_selector
    return (sel.predecessor_codebook.detach().float().cpu().numpy(),
            sel.successor_codebook.detach().float().cpu().numpy())


def precompute(model, embed, head, trace_iter):
    """Draft rows for every base position of every trace. Keep only the small outputs."""
    cases = []
    for name, L, count, ids, taps in trace_iter:
        seq = np.asarray(ids, np.int64)
        cases.append((name, L, count, seq, draft_rows(model, embed, head, seq, taps, L, L + count - 1)))
    return cases


def run(cases, before, after, scale=SCALE, keep=KEEP, logs=None):
    stats = []
    for name, L, count, seq, rows in cases:
        log = [] if logs is not None else None
        s = replay(seq, L, count, rows, before, after, scale, keep, log)
        s["count"] = count
        stats.append(s)
        if logs is not None:
            logs[name] = ("draft=dflash2_q4k max_verify_rows=24\n" + "\n".join(log) + "\n", L, count - 1)
    return summary(stats), stats


def calibrate(cases, before, after, scales=(0.5, 0.625, 0.75, 0.875, 1.0, 1.25),
              keeps=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Choose the selector constants for the highest modeled rate. Tokens per round alone
    always prefers the widest verification, so it cannot choose the width cutoff."""
    grid = []
    for scale in scales:
        for keep in keeps:
            grid.append((run(cases, before, after, scale, keep)[0], scale, keep))
    return max(grid, key=lambda g: g[0]["modeled_tokens_per_s"]), grid


def check_logs(logs):
    """Count the records with the parser of tests/model/oppo-bench.py, as tests/dflash/rounds.py does."""
    spec = importlib.util.spec_from_file_location("bench", ROOT / "tests/model/oppo-bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return {name: bench.draft_stats(log, dict(prompt_tokens=L, decode_tokens=decode))
            for name, (log, L, decode) in logs.items()}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from target import Export  # noqa: E402
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drafter", type=Path, required=True, help="RadixArk-layout safetensors")
    ap.add_argument("--export", type=Path, required=True, help="qx-pack export directory")
    ap.add_argument("--traces", type=Path, nargs="+", required=True)
    ap.add_argument("--q8", action="store_true", help="evaluate the Q8 v1 pack instead of Q4_K v2")
    ap.add_argument("--scale", type=float, default=SCALE)
    ap.add_argument("--keep", type=float, default=KEEP)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--log", type=Path, help="new directory for dflash_round records per case")
    args = ap.parse_args()
    device = "cuda"
    model = dr.quantized(dr.load(args.drafter)[0], q4=not args.q8).to(device)
    embed, head = Export(args.export).draft_inputs(device)
    cases = precompute(model, embed, head, traces(args.traces))
    before, after = codebooks(model)
    logs = {}
    total, stats = run(cases, before, after, args.scale, args.keep, logs)
    counted = check_logs(logs)
    for (name, *_), s in zip(cases, stats):
        c = counted[name]
        print(f"{name}: rounds={c['draft_rounds']} proposed={c['draft_proposals']} accepted={c['draft_accepted']} "
              f"lookup={c['lookup_rounds']} anchor_only={c['anchor_only']} tail={c['single_tail']} "
              f"tokens_per_round={(s['count'] - 1) / max(1, s['rounds']):.3f}")
    print("total", json.dumps(total))
    if args.log:
        args.log.mkdir(parents=True)
        for name, (log, _, _) in logs.items():
            path = args.log / f"{name}.log"  # A trace name can hold a directory.
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(log)
    if args.calibrate:
        (best, scale, keep), grid = calibrate(cases, before, after)
        for g, s, k in grid:
            print(f"scale={s} keep={k} tokens_per_round={g['tokens_per_round']:.3f} "
                  f"modeled_tokens_per_s={g['modeled_tokens_per_s']:.2f}")
        print(f"best scale={scale} keep={keep}", json.dumps(best))
    if not all(math.isfinite(v) for v in total.values()):
        sys.exit("non-finite result")


if __name__ == "__main__":
    main()
