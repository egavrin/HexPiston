# DFlash2 alignment to the quantized target

These scripts fine-tune the RadixArk DFlash2 draft model against the HexPiston target: the v5 device pack values, not the full-precision model that RadixArk trained against. Everything runs on one rented GPU pod. The result is a RadixArk-layout `model.safetensors` that `tools/pack-dflash.py` packs after its pinned source hash changes.

| File | Purpose |
|---|---|
| `setup.sh` | Clone a revision, install hash-locked packages, download and check the sources, build the tokenizer and `qx-pack`, build and export the device pack, tokenize the prompts |
| `target.py` | The pinned Transformers eager target with the exported device values on the GPU. Greedy traces with the five F16 draft taps |
| `drafter.py` | The draft model in PyTorch. Loads and writes the RadixArk file layout. Makes the Q4_K and Q8_0 pack values |
| `evaluate.py` | Replays the device rounds on traces: rounds, proposals, acceptance, tokens per round, a modeled rate |
| `train.py` | On-policy fine-tuning with held-out early stopping, checkpoints, resume and selector calibration |
| `requirements.txt` | Hash-locked packages for CPython 3.12 on x86-64 Linux |

`tests/dflash/align.py` checks the draft model against `tests/dflash/core.py`, the selector against `qx_df_select`, scripted rounds against `tests/model/oppo-bench.py`, the file layout, the expert kernel and one training step. It needs no GPU: `python3 -B tests/dflash/align.py`.

## Pod requirements

- One NVIDIA GPU with 80 GB or more. 94 or 96 GB gives more margin. The driver must support CUDA 13 (torch 2.15.0 from PyPI).
- Ubuntu 24.04 on x86-64, root, `python3.12`, `git`, `curl`. `setup.sh` installs GCC 14 and Rust 1.93.1.
- 300 GB of disk. No Hugging Face token. All sources are public.

## Commands

The pod needs a commit of `https://github.com/egavrin/HexPiston.git` that contains this directory. Set `REV` to its full hash.

```bash
W=/workspace/dflash-align
bash setup.sh "$REV" "$W"            # copy setup.sh to the pod first, or fetch it from the same commit
T=$W/HexPiston/tools/dflash-align
py="$W/venv/bin/python -I"

# 1. Gate traces: the 20 throughput prompts, 129 predictions each, as the phone benchmark.
$py $T/target.py generate --export $W/export --prompts $W/prompts.jsonl --split gate --count 129 --out $W/traces/gate

# 2. Gate: the unmodified RadixArk weights, Q4_K pack values, device constants.
$py $T/evaluate.py --drafter $W/src/radixark.safetensors --export $W/export --traces $W/traces/gate --log $W/gate-logs

# 3. Held-out and training traces, 256 predictions each. Both resume after the last complete file.
$py $T/target.py generate --export $W/export --prompts $W/prompts.jsonl --split heldout --count 256 --out $W/traces/heldout
$py $T/target.py generate --export $W/export --prompts $W/prompts.jsonl --split train --count 256 --out $W/traces/train

# 4. Training, calibration and the final gate report. An existing --out directory resumes.
$py $T/train.py --drafter $W/src/radixark.safetensors --export $W/export --train $W/traces/train \
    --heldout $W/traces/heldout --gate $W/traces/gate --out $W/run
```

If a phone run of `p3340-city` with `tests/model/oppo-bench.py` is available, copy its `result.json` to the pod. This makes a gate on the phone's own token path:

```bash
$py $T/target.py force --export $W/export --result result.json --name p3340-city-phone --out $W/traces/phone
$py $T/evaluate.py --drafter $W/src/radixark.safetensors --export $W/export --traces $W/traces/phone
```

The first command also reports at how many of the 129 positions the GPU target chooses the phone's token.

## What to copy back

- `$W/run/best.safetensors` (790 MB): the new draft in the RadixArk layout.
- `$W/run/report.json` and `$W/run/progress.json`: every evaluation, the calibration grid, the gate per prompt.
- `$W/gate-logs/` and `$W/traces/gate/` (about 0.22 GB): the gate records and traces for local checks.

## Time and disk

These are estimates. Step 1 prints the measured predictions per second. Size the run from it.

| Step | Time | Disk after the step | Arithmetic |
|---|---|---|---|
| `setup.sh` downloads | 2 to 10 min | 31 GB | 28.9 GB GGUF, 1.1 GB MTP, 0.79 GB draft, 0.05 GB data, at 50 to 250 MB/s |
| `qx-pack build` and `export` | not measured, budget 60 min | 169 GB peak, then 113 GB | 25.9 GB pack, 113 GB export. The GGUF files and the pack are deleted after the export |
| Python packages, Rust, tokenizer | 5 to 10 min | +10 GB | torch with CUDA 13 libraries |
| Gate traces | 5 min | +0.22 GB | 20 prompts at batch 1, 129 steps of about 80 ms each, 8,563 prompt positions |
| Train and held-out traces | 1 to 1.5 h | +83 GB | 6,144 short prompts (24 tokens on average) and 1,024 prompts of 2,048 tokens, 256 predictions each: 1.83 M predictions. A decode step reads the 70 GB of weights once: 21 ms at 3.35 TB/s, about 80 ms with launch overhead. Batch 64 gives about 800 predictions/s, batch 28 (long prompts) about 350/s. Taps: 5 x 2,048 x 2 bytes = 20 KB per position, 1.72 M + 2.36 M positions |
| Training | 1 to 1.5 h | +5.3 GB | 7,168 sequences x 3 epochs at about 0.15 s each, plus about 10 evaluations of 3 min |
| Calibration and report | 10 min | | 30 replays of the held-out draft rows, no GPU work |

The total is about 4 GPU hours with the setup time. The peak disk use is 169 GB during the export and 211 GB at the end.

## Stop conditions

1. `setup.sh` stops at any SHA-256 mismatch, a missing `_Float16`, a pack digest other than `6cd51471...` or an export with an unbound or unknown tensor.
2. The gate in step 2. The phone measured `p3340-city` at 63 rounds, 89 proposals, 65 accepted: 2.03 tokens per round, acceptance 0.73. The GPU target makes a different greedy path after a few tokens, so only a statistical match is possible. Stop if `p3340-city` gives fewer than 1.75 or more than 2.35 tokens per round, or an acceptance outside 0.60 to 0.86. The band is about two standard errors of a 63-round mean with a per-round standard deviation of 1.2 tokens. With a phone `result.json`, the path is the same, and the counts must be within 5 rounds of the phone.
3. Step 3 reports predictions per second after each file. If the estimate exceeds 3 hours, stop, delete `prompts.jsonl` and run `target.py prompts` again with smaller `--short` and `--long`.
4. `train.py` stops after 3 evaluations without a held-out gain of 0.005 tokens per round, or after 3 epochs. The evaluation at step 0 is the RadixArk baseline. `best.safetensors` is the best evaluation, never worse than the baseline.

## Design decisions

- Data: the first user messages of OpenAssistant/oasst2 (Apache-2.0, revision `179dd21`) in many languages, some of them programming questions. Raw text plus two newlines, as the device prompts. 15 % of the prompts are long-context tasks: 2,048 tokens of assistant replies in the language of the question, then the question. The continuations are the target's own greedy output, so the context and the labels are on-policy. 5 % of the message IDs form the held-out split.
- Loss: weighted cross-entropy of the frozen target head on the draft rows against the target's greedy tokens, plus the selector cross-entropy over the top 16 candidates. Row k of 5 has weight exp(-(k-1)/4). See `train.py`.
- Evaluation always uses the Q4_K v2 pack values (`--q8` for v1) with F16 matrix inputs and an F16 draft cache, as `tests/dflash/core.py`.
- Selector constants: the device uses 0.75 and 0.50 in `qx_df_select`. Tokens per round always prefers the widest verification, so calibration maximizes a modeled rate: 66.6 ms + 31.7 ms per verified row + 12 ms per draft. The fit uses the phone's `p3340-city` runs in `tests/model/throughput.md`. `report.json` gives both numbers for each pair.

## After the pod

The main session packs and deploys the result:

1. Update `SOURCE` in `tools/pack-dflash.py` and `tests/dflash/pack.py` to the SHA-256 of `best.safetensors`.
2. Pack with `--q4-k`, then update the pinned pack digest in `weights/qx_dflash.cpp` and the README.
3. If the calibrated constants differ from 0.75 and 0.50, change them in `qx_df_select` and in `tests/dflash/selector.py`.
4. Measure `p3340-city` on the phone.
