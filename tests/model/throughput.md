# Qwen4-35B-A3B on Hexagon v81

The goals are 30 committed decode tokens/s and 500 prompt tokens/s. **Both remain open.** Compare complete runs on the same phone, input, output length and cache budget. The CPU tests check behavior and the simulator measures individual kernels.

## OPPO Find N6 measurements

The [phone records](results/oppo-v81.json) contain all 51 measured cases listed here. In the latest session `case` identifies the run, `matches_case` names its reference and `emitted_per_round` counts committed tokens per speculative round. A final single-token tail is recorded separately.

### Final device build `5594f3a`

The third OPPO session ran the matched Android client and v81 library at `5594f3a`. The table shows prompt and committed decode tokens/s. Time to the last prediction starts on entry to `generate`, including model and tokenizer setup. The 33-prediction pairs ran in both orders. Other rows ran once. Cache size was 2,040 MiB except for the counting control at 2,880 MiB. The battery varied from 32.9 to 44.2 °C. Android reported thermal status 0 at every snapshot. File cache and temperature varied across runs.

| Input | Predictions | Order | Target prefill | Q4_K prefill | Target decode | Q4_K decode | Decode ratio | Time to last, target / Q4_K |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 77 | 33 | target first | 14.21 | 25.78 | 8.47 | 8.08 | 0.95× | 9.91 / 7.76 s |
| 77 | 33 | draft first | 21.03 | 21.82 | 8.04 | 8.17 | 1.02× | 8.30 / 8.56 s |
| 1,224 | 33 | target first | 130.50 | 127.35 | 7.99 | 11.09 | 1.39× | 13.84 / 13.33 s |
| 1,224 | 33 | draft first | 123.42 | 119.95 | 7.63 | 10.55 | 1.38× | 14.78 / 14.38 s |
| 3,340 | 33 | target first | 158.22 | 154.70 | 7.33 | 8.32 | 1.14× | 26.03 / 26.43 s |
| 3,340 | 33 | draft first | 152.03 | 153.40 | 6.88 | 8.29 | 1.20× | 27.45 / 26.77 s |
| 77 | 129 | target first | 19.46 | 17.87 | 6.17 | 7.72 | 1.25× | 25.57 / 22.38 s |
| 1,224 | 129 | target first | 119.61 | 122.18 | 7.23 | 12.52 | 1.73× | 28.65 / 21.33 s |
| 3,340 | 129 | target first | 142.78 | 145.01 | 6.63 | 8.51 | 1.28× | 43.63 / 39.53 s |
| 30 counting | 65 | target first | 11.02 | 14.04 | 9.23 | 16.72 | 1.81× | 10.33 / 7.07 s |

All 14 new draft runs matched the same-build target on all 814 predictions and exact output bytes. The 33-prediction targets also matched `aa197c7` for all three prompts, including the 3,340-token case. The divergence from the earlier `cfa49da` build at that length persisted after the CPU fix. The 77-token target still differed from master at prediction 9. On 3,340 tokens the final output began with a benchmark heading despite the request for a summary. No master measurements exist for the two longer inputs.

With 1,224 input tokens and 33 predictions, the adaptive Q4_K runs gave 11.09 and 10.55 decode tok/s. Forcing the full Q4_K block with `--fixed-draft` gave 7.54 tok/s. Using the Q8_0 draft gave 10.10 tok/s. Target alone at 2,880 MiB gave 7.86 tok/s. Adaptive Q4_K at 2,880 MiB gave 11.11 tok/s. These one-off comparisons used the same prompt and produced the same IDs and bytes.

On the separate `val-x` algebra prompt (30 input tokens, 65 predictions, 2,040 MiB), decode measured 8.08 tok/s without the draft and 10.41 with adaptive Q4_K (1.29×). The battery was at 44.1 °C before the pair. This is a single raw prompt, not a math benchmark suite.

### Why DFlash2 has not reached 2–3× here

For 1,224 input tokens and 128 decode steps the target alone took 17.703 s, or 138.31 ms/token. DFlash2 took 10.224 s. It committed 128 tokens in 30 rounds, accepting 98 of 102 proposals. The average round emitted 4.27 tokens and took 340.79 ms. Verification accounted for 327.91 ms/round and the draft for 12.25 ms/round. The resulting speedup was 1.73×. Keeping the same outputs per round, 2× requires 295.06 ms/round, 3× requires 196.70 ms/round and 30 tok/s requires 142.22 ms/round. Even eliminating the draft cost alone would miss 2× on this trace.

The [RadixArk model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/README.md) reports 4.664 tokens per greedy step across six tasks on GB300, with eight verification positions. HexPiston uses at most six. [FastFlowLM on XDNA2](https://fastflowlm.com/docs/benchmarks/qwen4_results/) reports 2.70× on five prompts, about 1.93× across 27, and about 127 ms for its eight-position step. [TensorFold on DGX Spark](https://joshuawarren.com/blog/qwen4-35b-day0-multi-hardware-benchmarks/) reports 86.59 versus 34.03 tok/s on code. The costs of a batched target pass differ by backend and workload.

### Latest profile and priorities

On 3,340 tokens, uninstrumented prefill took 21.11 and 21.97 s against a 6.68 s budget. Both instrumented runs reproduced the plain outputs on their respective prompts. The 3,340-token profile recorded 21.694 s total, 19.588 s of DSP service and 2.106 s outside it. Holding the latter fixed leaves 4.574 s for DSP service. The 1,224-token profile measured 7.287 s of DSP service, down from 8.44 s on `aa197c7`.

1. **Expert execution and batched verification.** The long prefill profile spent 7.873 s in expert work, exceeding the whole prompt budget. During the 128-token decode, experts accounted for 4.736 s and dense work for 1.836 s. Reducing verifier time per committed row is the first priority. Test the full vocabulary decision and exact state rollback after each change.
2. **Dense and recurrent work.** The long profile spent 4.141 s in dense projections, 3.761 s in Gated DeltaNet and 1.575 s in sparse attention. Worker waits of 4.251 s overlap these inclusive counters. Of 3.291 s of reader time, 2.963 s overlapped graph calls. DMA wait was 0.050 s.
3. **Quantization and draft policy.** Compare the same target and output count first. Test any new target quantization with its own reference and evaluate answer quality separately. Select a draft policy on a mix of natural and structured requests. Exact replay alone does not establish answer quality.

### Earlier OPPO sessions through `aa197c7`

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
| `aa197c7` | 77 | 33 | 2,040 | Target | 14.12 | 8.05 |
| `aa197c7` | 77 | 33 | 2,040 | DFlash2 | 19.58 | 7.76 |
| `aa197c7` | 1,224 | 33 | 2,040 | Target | 113.51 | 7.61 |
| `aa197c7` | 1,224 | 33 | 2,040 | DFlash2 | 109.57 | 9.58 |
| `aa197c7` | 3,340 | 33 | 2,040 | Target | 138.88 | 6.98 |
| `aa197c7` | 3,340 | 33 | 2,040 | DFlash2 | 135.58 | 7.88 |
| `aa197c7` | 30 (counting) | 65 | 2,880 | Target | 8.60 | 8.81 |
| `aa197c7` | 30 (counting) | 65 | 2,880 | DFlash2 | 11.83 | 15.42 |
| `aa197c7` | 1,224 | 65 | 2,880 | Target | 105.90 | 7.54 |
| `aa197c7` | 1,224 | 9 | 2,040 | Target with profiling | 109.36 | 6.94 |
| `aa197c7` | 3,340 | 33 | 2,040 | Target with profiling | 136.82 | 7.12 |

Each draft run matched the target of the same build on all predicted IDs and output bytes. DFlash2 lost time on the short prompt. The counting input is unusually predictable and used a larger cache. Reproduce its exact text with `printf '%s' '1, 2, 3, 4, 5, 6, 7, 8, 9, 10,'`. The other inputs come from `throughput-prompts.py`. Only the 77-token case has a measured on-device baseline. On this input master and `cfa49da` diverged at prediction 9 (IDs 539 and 383 respectively) and output byte 45, counting from one. Changes to the target arithmetic require separate quality evaluation. These numbers apply only to the listed revisions.

The second phone session (`aa197c7`) matched the earlier target (`cfa49da`) on all 33 predictions and output bytes for 77 and 1,224 tokens. On 3,340 tokens the first prediction changed from 198 to 271. Both speculative runs matched their own target. The 2,048-row split in routed experts affects the last few activation rows and therefore can change later routing. On the CPU the intermediate build `baaf477` changed 32 of 33 predictions at this length. Preserving the integer tails at `1183fc4` restored all 33 CPU predictions. The later phone build `5594f3a` still produced 271. The cause of the phone difference remains open. The instrumented 3,340-token run reproduced all 33 plain target predictions and bytes.

### Time to the first and last predictions

The following pairs use `aa197c7`, a 2,040 MiB cache and 33 predictions. Each cell shows **target alone / target with DFlash2**. The [runner](../../model/main.cpp) starts the clock at entry to `generate`. The `elapsed_us` timestamps in the run records include tokenizer and model setup. The last column is the largest gap between consecutive logged predictions. The UI and ADB are outside this interval.

| Prompt tokens | First prediction, s | Prediction 33, s | Longest gap, ms |
|---:|---:|---:|---:|
| 77 | 7.631 / 4.693 | 11.608 / 8.816 | 141 / 334 |
| 1,224 | 11.240 / 12.132 | 15.444 / 15.472 | 158 / 408 |
| 3,340 | 24.751 / 25.833 | 29.338 / 29.895 | 179 / 303 |

On 1,224 tokens the draft saved 0.864 s over the 32 decode steps but the first prediction arrived 0.892 s later. On 3,340 tokens the corresponding values were 0.524 s and 1.081 s. These short generations did not recover the initial delay. The 77-token pair had much more variability before the first prediction. Compare repeat runs in both orders before choosing a default.

The long inputs combine field notes and excerpts from a fixed README. They exercise routing and context size. They are weak tests of instruction following. For example, the 3,340-token prompt asked for a summary. The `aa197c7` output started with a benchmark heading, and `cfa49da` continued the field notes. Exact speculative replay can reproduce either behavior.

## Implementation and earlier latency budget at `aa197c7`

The 3,340-token budget is 6.68 s. `aa197c7` took 24.05 s for an ordinary target run. The separate instrumented run took 24.41 s, with 22.32 s of DSP service. Reader wall time was 3.24 s, of which 3.03 s overlapped graph calls. The table uses inclusive durations within the DSP. Do not add them to the worker wait time or to the I/O counters.

| Subsystem in order of measured cost | Time on 3,340 tokens | Data path and review entry points |
|---|---:|---|
| Routed and shared experts | 8.66 s | [Slab grouping](../../model/slab_dsp.inc) builds ordered member lists once. Up to 512 selected rows share an expansion. Materialized scratch is capped at 256 rows. The last one to six rows retain the earlier integer path on both sides of the 2,048-token boundary. [Record streaming](../../model/routed_dsp.inc) keeps a source pinned until its complete 40-bit DMA transfer drains. The [HMX path](../../hx/tiled_prefill.inc) gathers selected row pairs, runs gate/up, applies SwiGLU in VTCM and adds scaled down tiles to FP32 destinations in expert-ID order. |
| Dense projections | 4.98 s | [Grouped panels](../../model/slab_graph_dsp.inc) share each weight stripe over as many as 512 rows. The 8,192-wide input is split at 256 rows to leave space for weights. HVX expands one bank and writes completed results while HMX consumes another. [Hyper-connection](../../model/graph_dsp.c) combines four matched output stripes before discarding the raw expansion, only when all live consumers are covered. |
| Gated DeltaNet | 4.04 s | A worker owns a head across all full panels and retains its 64 KiB FP32 state in VTCM. The [recurrent traversal](../../model/graph_dsp.c) keeps convolution and update order. Small grants use the existing chunked or serial paths. |
| Sparse attention | 1.60 s | [QSA](../../hx/qsa_prefill.inc) shares index and key/value work between rows. HMX scores the current panel and applies probabilities from two panels earlier. HVX normalizes the previous scores and gates the result from three panels earlier. Each query retains its own causal prefix. |

The same 1,224-token profile fell from 12.00 s of DSP service on `cfa49da` to 8.44 s on `aa197c7`. The largest changes were projection I/O (1.824 → 0.210 s), hyper-connection work (1.524 → 0.571 s), slab activation handling (1.098 → 0.433 s) and reduction (0.424 → 0.021 s). Worker waits increased from 1.111 to 1.898 s. These are measurements across several changes. On 77 tokens the target read the same 6,350,369,856 bytes in both sessions. The I/O counter rose from 2.88 to 4.27 s while DSP service fell from 1.59 to 1.39 s. Cache state was uncontrolled.

### Verification and expert scheduling

The 30 tok/s decode budget is 33.33 ms per emitted token. On `aa197c7` the 1,224-token Q4_K run took 104.39 ms per token. Its inclusive expert counter alone was 34.56 ms, dense projections 22.29 ms and the draft 5.12 ms. It handled 236.94 expert records per emitted token. A final ordinary decode step is included in the elapsed rate even when no draft round was started. Counters in the [run records](results/oppo-v81.json) include rejected work. The `expert_kernel_full_run` fields cover prefill and decode together.

The most predictable control accepted all draft proposals. At the same 14,299,086,848 bytes processed by expert kernels, total slowest-worker time increased from 1.059 to 1.716 s between the two measured builds. That regression prompted a change after `aa197c7`. The [new verifier](../../hx/expert_union.inc) keeps up to four records in flight. For step `i` the DMA engine reads `i+1`, workers project gate/up for `i` and down for `i-2`, and the owner prepares middle activations for `i-1`. Ring slots, paired gates and prepared rows have separate lifetimes. The next stage sees published sums only after a successful drain. At 4 MiB, the ring has three slots. The fourth transfer waits for the old down projection to finish. The other stages continue, and a final activation can run without an empty worker submission. Below the three-slot threshold the runtime uses the individual record pipeline. The v81 fixture delays worker writes until join, delays DMA until wait, and injects errors after earlier contributions. A handset speedup from this new schedule still needs measurement.

The [host reader](../../model/routed_host.inc) and [DSP interpreter](../../model/routed_dsp.inc) use the same 96-byte reply. For verification and replay, the first wait can require just two records and list up to 36 exact later IDs. A full primary group can carry eight required keys and 36 optional IDs. The host pins a contiguous ready prefix, reads later misses in parallel, and stops at the first gap. While a cold read runs, the DSP may compute the independent shared contribution. It is added only after the last routed expert. Rebuild and deploy the host and DSP together because the suffix length and flag location are private to this revision.

Across the nine earlier speculative phone runs, the traces contain 182 draft rounds. In 25 full rounds the target accepted all five proposals and emitted six tokens. These intervals took 323–446 ms (median 373 ms). Sustaining 30 tokens/s at this width requires **200 ms per six tokens** on average, even with perfect acceptance. Twenty of the 25 intervals came from the counting control.

To reproduce the intervals, use `elapsed_us[i + 6] - elapsed_us[i]` from each [speculative run](results/oppo-v81.json). The index `i` points to the prediction immediately before a full round. The `dflash_round` logs with `emitted=6` give indices 18 and 26 on `cfa49da` at 1,224 tokens, 48 and 79 on `0b7e9cc` at 77 tokens, and 25 on `aa197c7` at 1,224 tokens. Both counting runs have indices 0 through 54 in steps of six.

### Earlier stage budgets at `aa197c7`

Use the [phone records](results/oppo-v81.json) from `aa197c7` at 2,040 MiB for the following calculation. The last two columns assume that all time outside the named region stays fixed. They are budgets for a new measurement. They do not predict a speedup.

| Workload and timed region | End to end | In region | Outside | Region budget at goal | Required reduction factor |
|---|---:|---:|---:|---:|---:|
| Profiled prefill, 3,340 tokens, DSP service | 24.411 s | 22.316 s | 2.095 s | 4.585 s | 4.87× |
| Q4_K decode after 77 tokens, verification | 128.82 ms/t | 115.55 ms/t | 13.27 ms/t | 20.06 ms/t | 5.76× |
| Q4_K decode after 1,224 tokens, verification | 104.39 ms/t | 94.90 ms/t | 9.49 ms/t | 23.84 ms/t | 3.98× |
| Q4_K decode after 3,340 tokens, verification | 126.94 ms/t | 113.98 ms/t | 12.97 ms/t | 20.37 ms/t | 5.60× |

Subtract the timed region from elapsed time, then subtract that difference from the end-to-end budget. Use `3,340 / 500` seconds for prefill and `1,000 / 30` milliseconds per additional prediction for decode. Divide `decode_counters.verify_us` by 32,000 to obtain ms/t. It includes anchor-only rounds. The time outside it includes the draft, commit, final single-token step and other overhead. On 1,224 tokens the target accepted 19 of 20 proposals across 12 rounds, including three anchor-only rounds. Perfect acceptance of the same proposals could add only one token.

### What the other implementations measure

[MobiInfer v0.4.9](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/50485b2845b19a5317c88fd65a39500beb52fd57/README_EN.md#performance) reports 34.1 decode tokens/s for 77 input tokens on a 16 GB vivo device using Q2_K and its m2v10 DFlash2 draft. It reports 253.1 prefill tokens/s at 1,224 and 462.9–509.0 at 3,340. Its [HMX kernel](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/50485b2845b19a5317c88fd65a39500beb52fd57/ggml/src/ggml-hexagon/htp/hmx-mm-kernels-tiled.h#L1032-L1105) batches matrix work in tiles. Its [expert loader](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/50485b2845b19a5317c88fd65a39500beb52fd57/src/llama-moe-slot.cpp#L16596-L16647) overlaps expert reads with computation on ready groups. HexPiston keeps the reduction order fixed, pins a prefix of available records and prefetches later records while the DSP consumes that prefix.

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

First [fetch and verify the tokenizer vocabulary](../../README.md#build-and-run-the-text-graph). This path runs the production CLI, pack readers, tokenizer, host scheduling, graph, draft and verification logic. [The local transport](loopback/transport.cpp) substitutes CPU arithmetic and a synchronous transport for the hardware matrix operations and FastRPC. It cannot check cDSP memory mappings, instruction timing or rounding on a device.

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

### Frozen comparison with master

The [CPU reference data](results/loopback-v5.json) contains the target, tokenizer, draft and binary hashes, the prediction counts, and four digests per input. The baseline used production sources from `8738cd4` and the loopback harness from `2a529e5` with `qx_dflash` omitted from its link list. The baseline used 2,040 MiB of expert cache. The comparison used 4,480 MiB. These runs test output identity only. The hardware and CPU can produce different IDs even for the same revision. For example, master first differs between the phone and CPU at prediction 5 on the 77-token input.

Generate the prompts once with `python3 tests/model/throughput-prompts.py /tmp/qx-inputs`. From a clean checkout with the target, draft and tokenizer above, run the following in Bash. Use new output paths for each draft.

```bash
common=(--pack "$pack" --draft "$draft" --threads 8 --cache-mib 4480
        --tokenizer tokenizer/assets/tiktoken.model
        --tokenizer-lib "${CARGO_TARGET_DIR:-tokenizer/target}/release/libqx_tokenizer.a")
short=()
for f in /tmp/qx-inputs/{val-,mtest-}*.txt; do short+=(--prompt "$f"); done
python3 tests/model/loopback/run.py "${common[@]}" "${short[@]}" --count 65 --out /tmp/qx-short
python3 tests/model/loopback/run.py "${common[@]}" --count 33 --out /tmp/qx-long \
  --prompt /tmp/qx-inputs/p77.txt --prompt /tmp/qx-inputs/p1224.txt --prompt /tmp/qx-inputs/p3340.txt
python3 tests/model/loopback/check-v5.py /tmp/qx-short /tmp/qx-long
```

Both draft formats on `3972dfb` and Q4_K on `fe016e9`, `4a5f0af`, `24574d5` and `9c2213c` reproduced the CPU master on all 1,139 predictions and output bytes for all 19 prompts. The CPU binaries built at `9c2213c` and `5594f3a` were byte-identical. The v81-specific changes were checked on the simulator and phone. The checker compares both modes to the frozen baseline so the same error in both modes cannot pass. The recorded reader counts can vary with the scheduling of background reads.

Increasing the advertised suffix from 24 to 36 IDs let the DSP name more future records at the first cold wait. On the 19 prompts at 4,480 MiB, routed requests changed from 29,937 to 29,957 and logical reads from 31,390 to 31,378 (`4a5f0af` → `24574d5`). At this budget these totals show no material reduction. Measure waiting time and overlap separately on the 2,040 MiB phone configuration.

### Earlier two-prompt comparison

On `c127d24` all eight runs of the two-prompt `--compare` command passed. The two prompts had 77 and 40 input tokens respectively. Every mode produced 33 predictions per prompt. Verified rows below exclude any one-token tail. Bytes are logical expert records read during decode, including read-ahead. A hit in the operating system's page cache may satisfy a read.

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

### Simulator coverage through the final device build

The callback fixture executes workers serially, postpones their writes until the join and copies each simulated DMA record only at completion. Use the same simulator, compiler options and measurement region for comparisons. These measurements exclude host scheduling and file reads.

| Command | Region | Observed on v81 |
|---|---|---|
| `bash tests/hx/prefill-projection.sh` | 512 routed rows with a full grant at `0dfbe0d` | Two 256-row calls took 4,661,370 pcycles. The single call took 3,685,629 and seven worker submissions. A 2 MiB grant declined before modifying any destination. |
| `bash tests/hx/expert-stream.sh` | Four records and a 515-row final expert with an integer tail | The same 4,554,752 bytes moved in four transfers at 4 and 8 MiB. Aligning the pages reduced the 8 MiB run from 9,839,298 to 9,166,410 pcycles in a matched subset (`ef48522` → `7e4b11e`). The complete test also matched separate materialized projections in the original FP32 addition order. |
| `bash tests/hx/expert-stream.sh` | Six rows, four records, 4 MiB | Submissions fell from nine to seven (`d50b208` → `5594f3a`). Serial time rose from 4,938,324 to 4,997,556 pcycles. The test also exercised 13 records with only three slots, poisoning each destination before DMA completion. |
| `bash tests/hx/qsa-group.sh` | 256 queries ending at position 4,096 at `76fea81` | All 258,560 tile operations and every output bit matched the independent 32-query calls. The grouped run took 69,688,506 pcycles and drained two final worker jobs. The earlier grouped path at `fe016e9` took 69,909,738. |
| `bash tests/hx/verify-dense.sh` | Seven projections on six verification rows at `5345c2e` | Borrowing the idle gate buffer cut temporary graph allocations from 14 to zero and row conversions from 42 to 24. The test also changes input across a missing bank. |
| `bash tests/hx/prefill-chain.sh` | Seven projections on 64 rows, eight workers | `2486773` needed 14 dispatches and 819,438 pcycles. `bec70c5` needed seven and 685,458. Aligning the dense registers at `9c2213c` brought that to 643,986. The chain reuses the packed activation only for adjacent projections with the same unchanged input. |
| `bash tests/hx/gdn-chunk.sh` | FP32 recurrent update on 64 rows, 32 heads | Separating even and odd reductions kept sums in registers. The per-head VTCM run fell from 30,518,043 to 27,840,987 pcycles at `18b2ef1`. The HMX fallback has a different work distribution. |

The input to a complete projection can span disjoint graph panels. The first worker submission now packs those activations while it expands the first weight bank. The following Q/K/V or beta/alpha projection can consume the same packed tiles. An in-place write, a new group, a different source, a partial projection or a resumed command requires a fresh pack. The simulator overwrites the workspace between commands to check this property.

### Packed expert transfers

Run `bash tests/hx/expert-stream.sh` on `27d56a2`. The DMA stub copies a record only at wait. It checks that work started with a transfer outstanding, compares every result with direct execution and injects transfer errors. The simulator cannot establish memory bandwidth or wall-time overlap.

* Four routed experts with one input row and 8 MiB of VTCM took 4 DMA transfers, down from 128 on `c127d24`. With 3 MiB the panel path still used 128 transfers.
* A prefill group of 33, 71, 137 and 257 routed rows took 4 transfers and 4,554,752 bytes, down from 68 transfers and 6,832,128 bytes on `dd6cce4`. Holding a packed record across the final integer row avoids reading the same weights again.
* The test also covers a missing expert between references, interrupted DMA and a 4 MiB grant with the wide scratch buffer disabled. The earlier revisions stop at the corresponding transfer-count assertion.

The attention test checks a shorter committed prefix after overwriting a rejected suffix. The chunk test compares outputs and recurrent state. The expert test checks the fused result byte for byte against separately materialized projections and reports temporary heap use.

For an independent check of the draft parameters, selector, causal attention and real five-layer projections, run `CC=clang CXX=clang++ PYTHON=python3 bash tests/dflash/checkpoint.sh /path/to/model.safetensors` with NumPy, PyTorch and the original RadixArk source. Run `bash tests/dflash/verify.sh` for prefix, rollback, EOS, clipping and CLI coverage.

At `5594f3a` this check reproduced both [published draft hashes](../../README.md#optional-dflash2-decoding) from the BF16 checkpoint. It checked 81 tensors per pack and 41 projections at context lengths 3, 32, 2,051 and 4,094. With three context tokens and six draft rows the v81 simulator measured 48,767,796 pcycles for Q4_K and 62,111,178 for Q8_0. The Q4_K hidden and feature cosine similarities to the reference were 0.999233 and 0.999032. These checks cover the draft subgraph. End-to-end acceptance depends on the target and the input.
