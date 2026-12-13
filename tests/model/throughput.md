# Qwen4-35B-A3B on Hexagon v81

The goals are 30 committed decode tokens/s and 500 prompt tokens/s. **Both remain open.** Compare complete runs on the same phone, input, output length and cache budget. The CPU tests check behavior and the simulator measures individual kernels.

## OPPO Find N6 measurements

These are individual runs on a CPH2765 (SM8850, Hexagon v81) using the existing v5 target pack and the optional Q4_K draft. The [run records](results/oppo-v81.json) include commit IDs, binary digests, prompt digests, elapsed microseconds, token IDs, output digests and thermal snapshots. For the target pack the phone check covers the size and the first 120 bytes. The [complete local rebuild](../../README.md#export-the-device-weights) has a separate full-file digest. Android reported thermal status 0 before and after these runs. No page-cache flush was performed.

| Revision | Prompt tokens | Predictions | Expert cache MiB | Mode | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---|---:|---:|
| `8738cd4` (master) | 77 | 33 | 2,040 | Target | 0.59 | 6.52 |
| `cfa49da` | 77 | 33 | 2,040 | Target | 23.41 | 7.96 |
| `cfa49da` | 77 | 33 | 2,040 | DFlash2 | 23.29 | 6.97 |
| `cfa49da` | 1,224 | 33 | 2,040 | Target | 92.01 | 7.71 |
| `cfa49da` | 1,224 | 33 | 2,040 | DFlash2 | 88.06 | 9.85 |
| `cfa49da` | 3,340 | 33 | 2,040 | Target | 104.53 | 7.17 |
| `cfa49da` | 3,340 | 33 | 2,040 | DFlash2 | 104.43 | 8.54 |
| `cfa49da` | 30 (counting) | 65 | 2,880 | Target | 12.67 | 9.01 |
| `cfa49da` | 30 (counting) | 65 | 2,880 | DFlash2 | 11.05 | 17.90 |
| `0b7e9cc` | 77 | 129 | 2,040 | Target | 21.10 | 7.98 |
| `0b7e9cc` | 77 | 129 | 2,040 | DFlash2 | 20.79 | 7.61 |
| `afb85dc` | 77 | 33 | 2,040 | Target | 23.49 | 8.15 |

Each draft run matched the target of the same build on all predicted IDs and output bytes. DFlash2 lost time on the short prompt. The counting input is unusually predictable and used a larger cache. Reproduce its exact text with `printf '%s' '1, 2, 3, 4, 5, 6, 7, 8, 9, 10,'`. The other inputs come from `throughput-prompts.py`. Only the 77-token case has a measured on-device baseline. On this input `cfa49da` and master diverged at prediction 9 (IDs 539 and 383 respectively) and output byte 45, counting from one. Changes to the target arithmetic require separate quality evaluation. These numbers apply only to the listed revisions.

### What the other implementations measure

[MobiInfer's Android releases](https://github.com/IPADS-SAI/Mobiinfer-Android/releases) use different expert packing and draft calibration. Its [expert loader](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/50485b2845b19a5317c88fd65a39500beb52fd57/src/llama-moe-slot.cpp#L16596-L16647) overlaps expert reads with computation on ready groups. HexPiston keeps the reduction order fixed, pins a prefix of available records and prefetches later records while the DSP consumes that prefix.

[TensorFold for Android](https://github.com/ThinkOffApp/tensorfold-android#measured-numbers) reports 13.69 and 15.12 decode tokens/s on the Galaxy Z Fold8 story prompt in Fast mode. Its [Vulkan engine](https://github.com/ThinkOffApp/TensorFold/tree/e0150fd557c4902a767e429ef53cc2d96cf357ea/vulkan_m1) combines expert requests for two rows and verifies one MTP proposal. HexPiston batches the union for up to six target rows and validates DFlash2 proposals against the target vocabulary. Different inputs, storage, memory budgets and compute backends limit direct comparisons.

## Real-device comparison

Use the [build, deployment and benchmark instructions](../../README.md#build-and-run-the-text-graph). Deploy the baseline (`8738cd4`) and the candidate in separate directories. Use the same v5 pack and tokenizer throughout. Keep each executable with its own DSP library. The fixed-count driver also accepts `--revision 8738cd4` for a deployed baseline.

Run the following from a checkout with the baseline in its history. Set `base_dir` and `adir` to the **remote** directories containing the two pairs and their tokenizers. Set `draft` to the filename copied into `adir`. The driver reads the device and writes local evidence. It does not install software or purge caches.

```bash
python3 tests/model/oppo-compare.py --transport "$ANDROID_TRANSPORT_ID" \
  --baseline "$base_dir" --candidate "$adir" --draft "$adir/$draft" \
  --pack /data/local/tmp/qwen4-hexagon-weights/Qwen4-35B-A3B-device-v5-q3k.qxpack \
  --count 33 --repeat 2 --out /tmp/qx-oppo-33
```

The first pass runs the baseline, the new target alone and the new target with the draft on 77, 1,224 and 3,340 tokens. The second pass reverses the mode order. Repeat with `--count 129` and a fresh directory. For a quick check use `--lengths 77 --repeat 1`. The default budget matches the baseline's 2,040 MiB. An explicit `--cache-mib 4480` changes only the two candidate runs and marks the comparison as unequal. An allocation below the requested budget fails that run.

`comparison.json` records raw rates, repeat numbers and speedups over the baseline. Each subdirectory holds the exact command, device and binary details, raw bytes, logs, timestamps, IDs and battery and thermal snapshots when available. A successful comparison requires matching output IDs and bytes between the **new target** and its speculative run. Baseline differences are recorded separately because attention arithmetic can change an argmax near a tie. The pass flag covers correctness and capture integrity. Check the two throughput flags separately.

For individual runs, create the same inputs with `python3 tests/model/throughput-prompts.py /tmp/qx-inputs`. The longer prompts use a byte range from the baseline README so that later edits do not change the task. These are local prompts with fixed lengths. They do not reproduce another runtime's input text.

The first prediction follows prefill. Count it once. For 33 predictions, decode throughput is `32 / (time[32] - time[0])`. This charges the engine for rejected work, read misses, draft inference and prefix recovery. Report prefill as `prompt_tokens / prefill_wall_s` together with startup and time to first prediction. Record failed runs and mismatches. A matched run below either threshold still reports its measured rates and separate goal flags in `result.json`.

## Full graph with real weights on Linux

This path runs the production CLI, pack readers, tokenizer, host scheduling, graph, draft and verification logic. [The local transport](loopback/transport.cpp) substitutes CPU arithmetic and a synchronous transport for the hardware matrix operations and FastRPC. It cannot check cDSP memory mappings, instruction timing or rounding on a device.

Use Linux x86-64, Clang, G++ with OpenMP and Rust 1.93.1. Build the [target pack](../../README.md#export-the-device-weights) and [draft pack](../../README.md#optional-dflash2-decoding) first. Set `pack` and `draft` to their paths. Use a machine with sufficient memory for a 4,480 MiB expert cache, the resident weights, states, prompt slabs and the file cache.

```bash
cargo +1.93.1 build --release --locked --manifest-path tokenizer/Cargo.toml
python3 tests/model/loopback/run.py --pack "$pack" --draft "$draft" \
  --tokenizer tokenizer/assets/tiktoken.model \
  --tokenizer-lib "${CARGO_TARGET_DIR:-tokenizer/target}/release/libqx_tokenizer.a" \
  --prompt /tmp/qx-inputs/p77.txt --prompt /tmp/qx-inputs/val-ru.txt \
  --cache-mib 4480 --count 33 --compare --out /tmp/qx-compare
```

The output directory must be new. `manifest.json` records the revision, build, command and input digests. Each case keeps the UTF-8 prompt, output bytes, log, token IDs, counters and a pass flag. `--compare` runs four modes in order. Each draft run must match the target's prompt IDs, output IDs, output bytes and cache size. A missing draft fails the check. Run with `--count 65` and repeat `--prompt` for each `val-*.txt` or `mtest-*.txt` for longer comparisons.

On `c127d24` all eight runs above passed. The two prompts had 77 and 40 input tokens respectively. Every mode produced 33 predictions per prompt. Verified rows below exclude any one-token tail. Bytes are logical expert records read during decode, including read-ahead. A hit in the operating system's page cache may satisfy a read.

| Prompt | Draft policy | Verification rounds | Verified rows | Draft vocabulary rows | Expert bytes |
|---|---|---:|---:|---:|---:|
| p77 | Off | — | — | — | 792,526,848 |
| p77 | Fixed, full head | 15 | 89 | 3,724,800 | 1,431,330,816 |
| p77 | Adaptive, full head | 15 | 54 | 3,724,800 | 1,013,432,320 |
| p77 | Adaptive, shortlist | 15 | 54 | 1,144,320 | 1,013,432,320 |
| val-ru | Off | — | — | — | 868,818,944 |
| val-ru | Fixed, full head | 18 | 104 | 4,469,760 | 1,958,543,360 |
| val-ru | Adaptive, full head | 18 | 63 | 4,469,760 | 1,390,338,048 |
| val-ru | Adaptive, shortlist | 20 | 69 | 3,139,584 | 1,485,987,840 |

A draft amortizes a target pass over multiple outputs but can require more expert reads than ordinary greedy decoding. On the Russian translation the shortlist cost two extra rounds. Compare policies on the actual workload before selecting one.

### Calibrating proposal scores

The Q8 draft uses three quarters of its rank-256 transition score when it selects a candidate and estimates the probability of keeping the prefix. This is a heuristic for these weights. It leaves the target scores unchanged. To repeat the comparison, use the 16 `val-*` and `mtest-*` prompts, 65 predictions, a 4,480 MiB cache and the default shortlist. Build `6afc3ba` and a second copy with just the selector change from `e576f09`.

All 1,040 output IDs and the corresponding bytes matched. The number of verification rounds fell from 410 to 403, verified rows from 1,558 to 1,520, and logical expert records from 33,911 to 33,097. These totals are workload dependent.

### Expert cache calibration

The v5 cache gives more space to layers where additional slots avoided the most misses in 32 calibration prompts. These prompts are separate from the 16 comparison prompts. To reproduce the two allocation tables in `model/graph_host.c`, run the target alone with 65 predictions per prompt.

```bash
python3 tests/model/loopback/cache-profile.py --prompts /tmp/qx-cal-input
inputs=()
for f in /tmp/qx-cal-input/*.txt; do inputs+=(--prompt "$f"); done
python3 tests/model/loopback/run.py --target-routes --pack "$pack" \
  --tokenizer tokenizer/assets/tiktoken.model \
  --tokenizer-lib "${CARGO_TARGET_DIR:-tokenizer/target}/release/libqx_tokenizer.a" \
  --cache-mib 4480 --count 65 "${inputs[@]}" --out /tmp/qx-cal
python3 tests/model/loopback/cache-profile.py --runs /tmp/qx-cal
```

The script primes a per-layer LRU stack with prefill and counts reuse distances for 655,360 decode accesses (32 × 64 × 40 × 8). It allocates 2,880 and 4,480 MiB in increments of up to 4 MiB. At runtime the host interpolates between these tables and equal shares at 1,040 and 5,760 MiB. Smaller budgets use equal shares. Each total is exact. This method estimates reuse under LRU. The actual host can also issue read-ahead or pin several experts together.

### Embedding reads

The first slab can derive every bigram and trigram key from the prompt. The host deduplicates the keys, then uses idle expert readers to fetch them while the fixed weights and the first layer are being prepared. The DSP requests missing rows in its own order. An unknown key, failed read, unavailable pool or missing scratch buffer leaves ordinary demand reads available. The temporary host index and rows take at most 9.3 MiB at 4,096 tokens.

On `464a509`, the three `--count 33` draft runs with a 4,480 MiB cache matched all 99 output IDs and bytes of `7ddee6a`. The `prefill_ple` line reports logical rows supplied to the DSP after DSP cache hits and the file ranges read by the host. No panel required a retry.

| Prompt tokens | Rows supplied | File ranges | Repeated rows served from memory |
|---:|---:|---:|---:|
| 77 | 1,216 | 1,208 | 8 |
| 1,224 | 19,008 | 15,005 | 4,003 |
| 3,340 | 49,952 | 37,171 | 12,781 |

During decode, the DSP can request every missing bigram and trigram row for the entire verification block in one host round trip. The host reproduces the keys from the preceding tokens, reads each distinct row once and returns the rows in DSP order. The six-token test repeats a sequence after EOS and supplies all 96 rows from 48 reads.

Run `bash tests/model/decode-pipeline.sh` to exercise all 127 cache budgets, recovery from rejected mappings, the reader pool, EOS resets, failed and reordered requests, cancellation and cleanup.

### Skipping rejected suffixes

On `6afc3ba` the same eight runs reproduced every output ID, output byte, verification width, draft vocabulary count and expert byte count from `6561bf4`. Across the six speculative runs the target evaluated 61,492,736 logits in verification, down from 110,254,080. These counts exclude prefill and the final ordinary one-token tail. Each committed prediction still competes against the complete vocabulary.

While the target scans windows in increasing token order it can prove a mismatch as soon as the proposed ID's own window has passed and a different token leads. A later window may change the winner but can never make that proposal win. The engine finishes that row and all earlier rows. It skips the remaining windows only for later positions in the rejected suffix. The host accepts a shorter result only if the last returned winner really differs from the next proposal.

## v81 simulator checks

Use the [pinned Hexagon tools](../../README.md#build-the-expert-target) and run the shell scripts below from the project root. The recorded values are simulator pcycles for individual test regions with their own input shapes. They do not include the rest of the model, real storage, host transfers or throttling. Do not add up the speedups.

| Test command | Case | Earlier revision and pcycles | Later revision and pcycles |
|---|---|---:|---:|
| `bash tests/hx/qsa-decode.sh` | 6 rows, position 29 | `2540870` 3,701,715 | `d73a427` 304,566 |
| `bash tests/hx/qsa-decode.sh` | 6 rows, position 2,046 | `2540870` 5,791,332 | `d73a427` 1,962,066 |
| `bash tests/hx/gdn-chunk.sh` | 64 rows, 32 heads | `996f5b9` 81,314,019 | `c523e42` 14,198,361 |
| `bash tests/hx/prefill-projection.sh` | Routed expert, 137 rows | `f48e1a1` 2,204,577 | `1c3b629` 2,129,925 |
| `bash tests/hx/prefill-projection.sh` | Shared expert, 256 rows | `f48e1a1` 1,911,234 | `1c3b629` 1,749,612 |
| `bash tests/hx/expert-schedule.sh` | 2,048 PLE misses, insertions and hits | `7706e2a` 15,954,240 | `5a21e11` 1,651,608 |
| `bash tests/hx/prefill-tiles.sh` | Q2_K gate and up, depth 2,048, aligned | `2a57c65` 25,284 | `bc34ba6` 16,347 |
| `bash tests/hx/prefill-tiles.sh` | Q3_K down, depth 512, aligned | `2a57c65` 7,497 | `bc34ba6` 4,173 |
| `bash tests/hx/prefill-projection.sh` | Routed expert, 137 rows, wide scratch | `e8e979c` 2,129,994 | `bc34ba6` 1,784,730 |
| `bash tests/hx/prefill-projection.sh` | Shared expert, 256 rows, wide scratch | `e8e979c` 1,749,681 | `bc34ba6` 1,767,681 |
| `QX_DENSE_INT_K=2048 bash tests/model/dense-int.sh` | Q8_0, 1 row, 64 outputs | `dd8917f` 16,416 | `20c0032` 10,821 |
| `QX_DENSE_INT_K=2048 bash tests/model/dense-int.sh` | Q8_0, 6 rows, 64 outputs | `dd8917f` 35,955 | `20c0032` 24,816 |
| `tests/dflash/checkpoint.sh` (see below) | Five-layer draft, 3 context tokens, 6 rows | `e576f09` 75,262,194 | `20c0032` 65,897,682 |

The wide-scratch tests time the complete projection and SwiGLU sequence. The routed expert improved by 16.2%. The shared expert took 1.0% more cycles in this build. The tile test compares the expanded half-precision values with the GGUF decoders, including cancellation, signed zero, subnormals and unaligned input. The packed weights are unchanged.

Scheduling the eight independent Q8_0 dot products together reduced the draft region by 12.4%. Preparing its three context tokens took 5,266,581 pcycles, down from 6,425,931. The dense test covers one to six rows, three pointer alignments and a partial final block. Repeat it with `QX_DENSE_INT_K` set to 256, 512, 2,048, 6,144 and 8,192 (without commas).

The `bash tests/hx/gdn-verify.sh` case starts at position 4,090 with nonzero states in all 30 recurrent layers, verifies six tokens and commits three. It compares every state element and convolution slot with a serial run. During verification the first row writes into a shadow buffer. On partial acceptance a single pass applies the saved rank-one updates in order. The test on `6561bf4` also discards the parameter banks before commit.

| Simulator region | `dd1001f` | `6561bf4` | `b3b29d6` |
|---|---:|---:|---:|
| Mark | 37,783,983 | 2,389,089 | 2,388,906 |
| Verify | 90,816,840 | 108,989,820 | 88,838,802 |
| Commit three rows | 83,515,101 | 20,566,617 | 19,086,801 |
| Total pcycles | 212,115,924 | 131,945,526 | 110,314,509 |

The final column uses aligned live and shadow matrices and starts the next key reduction while updating the current row. A full acceptance avoids the partial commit cost on every path. The standalone worker fixture runs worker partitions sequentially.

### Packed expert transfers

Run `bash tests/hx/expert-stream.sh` on `27d56a2`. The DMA stub copies a record only at wait. It checks that work started with a transfer outstanding, compares every result with direct execution and injects transfer errors. The simulator cannot establish memory bandwidth or wall-time overlap.

* Four routed experts with one input row and 8 MiB of VTCM took 4 DMA transfers, down from 128 on `c127d24`. With 3 MiB the panel path still used 128 transfers.
* A prefill group of 33, 71, 137 and 257 routed rows took 4 transfers and 4,554,752 bytes, down from 68 transfers and 6,832,128 bytes on `dd6cce4`. Holding a packed record across the final integer row avoids reading the same weights again.
* The test also covers a missing expert between references, interrupted DMA and a 4 MiB grant with the wide scratch buffer disabled. The earlier revisions stop at the corresponding transfer-count assertion.

The attention test checks a shorter committed prefix after overwriting a rejected suffix. The chunk test compares outputs and recurrent state. The expert test checks the fused result byte for byte against separately materialized projections and reports temporary heap use.

For an independent check of the draft parameters, selector, causal attention and real five-layer projections, run `CC=clang CXX=clang++ PYTHON=python3 bash tests/dflash/checkpoint.sh /path/to/model.safetensors` with NumPy, PyTorch and the original RadixArk source. Run `bash tests/dflash/verify.sh` for prefix, rollback, EOS, clipping and CLI coverage.
