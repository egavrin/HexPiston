#!/usr/bin/env python3
"""Check tools/dflash-align without a GPU or downloaded weights.

- The PyTorch drafter equals tests/dflash/core.py `reference` for several anchors of one
  sequence, including the 2,048-position window, with random weights at full size.
- A RadixArk-layout file loads and saves back byte for byte.
- The selector equals an independent transcription of qx_df_select.
- Scripted rounds give known counts, and tests/model/oppo-bench.py counts the same records.
"""
import contextlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools/dflash-align")]
import core  # noqa: E402
import drafter as dr  # noqa: E402
import evaluate as ev  # noqa: E402

H, D = dr.H, dr.D


def random_drafter(vocab):
    torch.manual_seed(2048)
    m = dr.Drafter(vocab)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith(("norm.weight", "layernorm.weight")):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif name.endswith("base_kernel"):
                p.copy_(0.5 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    return m


def core_model(m):
    s = m.state_dict()
    layers = []
    for i in range(dr.LAYERS):
        g = lambda k: s[f"layers.{i}.{k}"]  # noqa: E731
        layers.append([g("input_layernorm.weight"), g("post_attention_layernorm.weight"),
                       g("self_attn.q_norm.weight"), g("self_attn.k_norm.weight"),
                       g("attention_conv.base_kernel").flatten(), g("mlp_conv.base_kernel").flatten(),
                       g("attention_conv.kernel_projection.weight"), g("self_attn.q_proj.weight"),
                       g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight"), g("self_attn.o_proj.weight"),
                       g("mlp_conv.kernel_projection.weight"), g("mlp.gate_proj.weight"),
                       g("mlp.up_proj.weight"), g("mlp.down_proj.weight")])
    fc = [s["fc.weight"][:, t * H:(t + 1) * H] for t in range(dr.TAPS)]
    return s["hidden_norm.weight"], s["norm.weight"], fc, s["candidate_selector.hidden_projection.weight"], layers


def rel(a, b):
    return float((a - b).norm() / b.norm())


@contextlib.contextmanager
def no_rounding():
    """Remove the F16 rounding points from both sides. With them, a weight change of one part in
    a million already moves core.reference by about 3e-3, so only this mode can show equal math."""
    linear, half = core.linear, torch.Tensor.half
    core.linear = lambda x, w: F.linear(x.float(), w)
    torch.Tensor.half = lambda self: self
    try:
        yield
    finally:
        core.linear, torch.Tensor.half = linear, half


def compare(m, ref, T, anchors, shift=0):
    torch.manual_seed(T)
    taps = (torch.randn(dr.TAPS, T, H) * 0.27).half().float()
    embeds = torch.randn(len(anchors) + 1, H) * 0.06
    with torch.no_grad():
        hidden, feature = m(m.context(taps.permute(1, 0, 2)), torch.tensor(anchors) + shift, (embeds[:-1], embeds[-1]), 6)
        worst = 0.0
        for a, P in enumerate(anchors):
            kv = torch.zeros(dr.LAYERS, 4096, 2, 2, D, dtype=torch.float16 if m.exact else torch.float32)
            ref_h, ref_f = core.reference(ref, 0, taps[:, :P], embeds[[a, -1]], kv, 6)
            worst = max(worst, rel(hidden[a], ref_h), rel(feature[a], ref_f))
    return worst


def test_forward():
    m = random_drafter(64)
    ref = core_model(m)
    for T, anchors in ((40, (3, 17, 40)), (2100, (2100,))):
        with no_rounding():
            e = compare(m, ref, T, anchors)
            wrong = compare(m, ref, T, anchors, shift=1)
        assert e < 1e-4 and wrong > 1e-2, (T, e, wrong)
        m.exact = True
        device = compare(m, ref, T, anchors)
        m.exact = False
        assert device < 1e-2, (T, device)
        print(f"PASS drafter equals core.reference at contexts {anchors}: rel_l2={e:.1e} without rounding, "
              f"{device:.1e} with the device F16 rounding, {wrong:.1e} at a wrong position")


def test_layout():
    m = random_drafter(512)
    names = sorted(m.state_dict())
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for n in names:
        shape = list(m.state_dict()[n].shape)
        size = int(np.prod(shape)) * 2
        header[n] = dict(dtype="BF16", shape=shape, data_offsets=[offset, offset + size])
        offset += size
    raw = json.dumps(header).encode()
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "src.safetensors", Path(d) / "out.safetensors"
        with open(src, "wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)
            for n in names:
                f.write(m.state_dict()[n].to(torch.bfloat16).view(torch.int16).numpy().tobytes())
        loaded, head = dr.load(src, 512)
        dr.save(loaded, head, out)
        assert src.read_bytes() == out.read_bytes()
        with torch.no_grad():
            loaded.layers[2].mlp.up_proj.weight.mul_(1.5)
        dr.save(loaded, head, out)
        again, _ = dr.load(out, 512)
        assert torch.equal(again.layers[2].mlp.up_proj.weight, loaded.layers[2].mlp.up_proj.weight.bfloat16().float())
        q = dr.quantized(again)
        for name, tol in (("layers.0.mlp.down_proj.weight", 0.1), ("fc.weight", 0.01),
                          ("candidate_selector.successor_codebook", 0.01)):
            e = rel(q.state_dict()[name], again.state_dict()[name])
            assert 0 < e < tol, (name, e)
        assert torch.equal(q.norm.weight, again.norm.weight) and q.exact
    print(f"PASS {len(names)} RadixArk tensors load and save byte for byte, Q4_K and Q8 copies are close")


def oracle(anchor, ids, logits, feature, before, after, count, scale=0.75, keep=0.5):
    """qx_df_select line by line (weights/qx_dflash.cpp)."""
    path, survival, width = [], np.float32(1), 1
    for j in range(count):
        context = before[anchor] * feature[j]
        best, scores = -np.inf, []
        for i in range(16):
            s = np.float32(logits[j][i] + np.float32(scale) * np.float32(np.dot(after[ids[j][i]], context)))
            scores.append(s)
            if s > best:
                best, anchor = s, int(ids[j][i])
        path.append(anchor)
        if survival >= np.float32(keep):
            mass = np.float32(sum(np.exp(np.float32(s - best)) for s in scores))
            survival = np.float32(survival / mass)
            if survival >= np.float32(keep):
                width = j + 2
    return path, width


def test_select():
    rng = np.random.default_rng(3500081)
    before = rng.standard_normal((300, 256)).astype(np.float32) * 0.1
    after = rng.standard_normal((300, 256)).astype(np.float32) * 0.1
    widths = set()
    for trial in range(400):
        n = 1 + trial % 5
        ids = np.stack([rng.choice(300, 16, replace=False) for _ in range(n)])
        logits = np.sort(rng.standard_normal((n, 16)).astype(np.float32) * (0.3 + trial % 7), -1)[:, ::-1]
        feature = rng.standard_normal((n, 256)).astype(np.float32) * 4
        anchor = int(rng.integers(300))
        got = ev.select(anchor, ids, logits, feature, before, after, n)
        assert got == oracle(anchor, ids, logits, feature, before, after, n), trial
        widths.add(got[1])
    assert widths == {1, 2, 3, 4, 5, 6}
    print("PASS selector paths and widths equal qx_df_select in 400 cases")


def rows_for(seq, L, count, plan):
    """plan[base - L] = list of (proposal, confident) per row. Zero codebooks: logits decide."""
    P = count - 1
    ids = np.zeros((P, 5, 16), np.int64)
    logits = np.zeros((P, 5, 16), np.float32)
    for b in range(P):
        right = [(int(seq[L + b + j + 1]) if L + b + j + 1 < len(seq) else 1999, True) for j in range(5)]
        for j, (token, confident) in enumerate(plan.get(b, right)):
            ids[b, j] = 1900 + np.arange(16)
            ids[b, j, 0] = token
            logits[b, j, 0] = 20 if confident else 0
    return ids, logits, np.zeros((P, 5, 256), np.float32), np.full(P, 68096 + 8192)


def check(seq, L, count, plan, expected):
    zeros = np.zeros((2000, 256), np.float32)
    log = []
    s = ev.replay(seq, L, count, rows_for(seq, L, count, plan), zeros, zeros, log=log)
    got = {k: s[k] for k in expected}
    assert got == expected, (got, expected)
    logs = {"case": ("draft=dflash2_q4k max_verify_rows=24\n" + "\n".join(log) + "\n", L, count - 1)}
    c = ev.check_logs(logs)["case"]
    assert (c["draft_rounds"], c["draft_proposals"], c["draft_accepted"], c["anchor_only"], c["single_tail"],
            c["lookup_rounds"]) == tuple(s[k] for k in ("rounds", "proposed", "accepted", "anchor_only",
                                                        "tail", "lookup")), (c, s)
    return s


def test_rounds():
    L = 20
    seq = np.array(list(range(1000, 1000 + L)) + list(range(1100, 1114)))  # 14 predictions, no repeats
    wrong = [(1500, True)]
    # Base L: all five right. L+6: the second proposal is wrong. L+8: an uncertain first proposal.
    # L+9: four rows remain and all are right.
    plan = {6: [(int(seq[L + 7]), True)] + wrong * 4, 8: [(1501, False)] * 5}
    check(seq, L, 14, plan, dict(rounds=4, proposed=13, accepted=9, anchor_only=1, tail=0, lookup=0))
    # Fifteen predictions: the last round rejects its fourth proposal and leaves a one-token tail.
    seq15 = np.append(seq, 1114)
    plan[9] = [(int(seq15[L + 10 + j]), True) for j in range(3)] + wrong * 2
    check(seq15, L, 15, plan, dict(rounds=4, proposed=14, accepted=9, anchor_only=1, tail=1, lookup=0))
    # A repeated passage: a 24-row lookup, then a 6-row lookup with a 12-token match. No draft runs.
    X = list(range(1200, 1260))
    seq = np.array(X + X[:30] + X[30:60])
    check(seq, 90, 30, {}, dict(rounds=2, proposed=23 + 4, accepted=27, anchor_only=0, tail=0, lookup=2))
    print("PASS scripted rounds: full accept, rejection, anchor only, tail, 24-row and 6-row lookup")


def test_pipeline():
    """Trace file, draft rows, replay and one training step on a small vocabulary, on the CPU."""
    import target
    import train
    vocab, L, count = 512, 10, 21
    m = random_drafter(vocab)
    rng = np.random.default_rng(7)
    table = torch.randn(vocab, H) * 0.06
    embed = lambda ids: table[ids % vocab]  # noqa: E731 (the mask ID wraps into the small table)
    head = torch.randn(vocab, H) * 0.5
    seq = rng.integers(0, vocab, (2, L + count)).astype(np.int32)
    taps = (rng.standard_normal((2, L + count - 1, dr.TAPS, H)) * 0.27).astype(np.float16)
    with tempfile.TemporaryDirectory() as d:
        target.write_safetensors(Path(d) / "00000.safetensors", dict(ids=seq, taps=taps),
                                 dict(prompt_len=str(L), count=str(count), names=json.dumps(["a", "b"]), split="train"))
        cases = list(ev.traces([d]))
        assert [c[0] for c in cases] == ["a", "b"] and np.array_equal(cases[1][3], seq[1])
        m.exact = True
        pre = ev.precompute(m, embed, head, cases)
        before, after = ev.codebooks(m)
        total, _ = ev.run(pre, before, after)
        assert total["tokens"] == 2 * (count - 1) and total["rounds"] > 0
        m.exact = False
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        losses = []
        train.EOS = (300, 301)  # small-vocabulary stand-ins for the two stop IDs
        seq[1, L + 12] = 300  # labels stop at the first end-of-sequence token
        for _ in range(3):
            loss = train.sequence_loss(m, embed, embed(torch.tensor([dr.MASK_ID]))[0], head, seq[1], taps[1], L, count)
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(float(loss))
        assert all(np.isfinite(losses)) and losses[-1] < losses[0], losses
    print(f"PASS trace files, draft rows, replay and training loss {losses[0]:.3f} -> {losses[-1]:.3f}")


def test_experts():
    """The batched expert product equals a loop over the hit experts with the HMX rounding."""
    import target
    torch.manual_seed(5)
    E, hidden, inner, n, k = 8, 64, 32, 11, 3
    gate, up = (torch.randn(E, inner, hidden) * 0.1).half(), (torch.randn(E, inner, hidden) * 0.1).half()
    down = (torch.randn(E, hidden, inner) * 0.1).half()
    x = torch.randn(n, hidden)
    index = torch.stack([torch.randperm(E)[:k] for _ in range(n)])
    index[:, 0] = 2  # one expert takes every token: the widest padding
    weight = torch.rand(n, k)
    got = target.Experts(gate, up, down)(x, index, weight)
    half = lambda v: v.half().float()  # noqa: E731
    want = torch.zeros_like(x)
    for t in range(n):
        for j in range(k):
            e = int(index[t, j])
            g, u = half(half(x[t]) @ gate[e].float().T), half(half(x[t]) @ up[e].float().T)
            want[t] += half(half(F.silu(g) * u) @ down[e].float().T) * weight[t, j]
    e = rel(got, want)
    assert e < 1e-3, e
    print(f"PASS batched experts equal the per-expert loop, rel_l2={e:.1e}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_experts()
    test_pipeline()
    test_select()
    test_rounds()
    test_layout()
    test_forward()
