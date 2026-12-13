# Qwen4-35B-A3B on Hexagon v81

The acceptance targets on the OPPO Find N6 are 30 committed decode tokens/s and 500 prompt tokens/s. **Neither rate has been measured on the phone for this branch.** Kernel cycles and counts of logical reads cannot establish either rate. The tests below separate model correctness, the amount of work done, and elapsed time.

## Real-device comparison

Use the [build, deployment and benchmark instructions](../../README.md#build-and-run-the-text-graph). Deploy the baseline (`8738cd4`) and the candidate in separate directories. Use the same v5 pack and tokenizer throughout. Keep each executable with its own DSP library. The fixed-count driver also accepts `--revision 8738cd4` for a deployed baseline.

Run the following from a checkout with the baseline in its history. The longer prompts use a byte range from that revision's README so that later edits do not change the task. These are local prompts with fixed lengths. They do not reproduce another runtime's input text.

```bash
python3 tests/model/throughput-prompts.py /tmp/qx-inputs
```

For each of `p77.txt`, `p1224.txt` and `p3340.txt` use `--count 33`, then repeat with `--count 129`. Run the baseline, the new target alone and the new target with the draft. Pass the **new target** result as `--golden` to each speculative run. Also record any baseline-to-candidate token changes. Changes in attention arithmetic can change an argmax near a tie. Confirm reported prompt lengths of 77, 1,224 and 3,340. Compare the actually allocated cache size, report first-run and repeat results separately, and alternate run order. Capture battery and thermal state alongside repeated runs. No page-cache purge is performed.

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

On `2d1c5ca` all eight runs above passed. The two prompts had 77 and 40 input tokens respectively. Every mode produced 33 predictions per prompt. Verified rows below exclude any one-token tail. Bytes are logical expert records read during decode, including read-ahead. A hit in the operating system's page cache may satisfy a read.

| Prompt | Draft policy | Verification rounds | Verified rows | Draft vocabulary rows | Expert bytes |
|---|---|---:|---:|---:|---:|
| p77 | Off | — | — | — | 792,526,848 |
| p77 | Fixed, full head | 15 | 89 | 3,724,800 | 1,423,360,000 |
| p77 | Adaptive, full head | 15 | 55 | 3,724,800 | 1,055,563,776 |
| p77 | Adaptive, shortlist | 15 | 56 | 1,144,320 | 1,056,702,464 |
| val-ru | Off | — | — | — | 868,818,944 |
| val-ru | Fixed, full head | 18 | 104 | 4,469,760 | 1,942,601,728 |
| val-ru | Adaptive, full head | 18 | 67 | 4,469,760 | 1,452,965,888 |
| val-ru | Adaptive, shortlist | 20 | 73 | 3,139,584 | 1,536,090,112 |

A draft amortizes a target pass over multiple outputs but can require more expert reads than ordinary greedy decoding. On the Russian translation the shortlist cost two extra rounds. Compare policies on the actual workload before selecting one.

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

The `bash tests/hx/gdn-verify.sh` case starts at position 4,090 with nonzero states in all 30 recurrent layers, verifies six tokens and commits three. It compares every state element and convolution slot with a serial run. During verification the first row writes into a shadow buffer. On partial acceptance a single pass applies the saved rank-one updates in order. The test on `6561bf4` also discards the parameter banks before commit.

| Simulator region | `dd1001f` | `6561bf4` |
|---|---:|---:|
| Mark | 37,783,983 | 2,389,089 |
| Verify | 90,816,840 | 108,989,820 |
| Commit three rows | 83,515,101 | 20,566,617 |
| Total pcycles | 212,115,924 | 131,945,526 |

The added work during verification captures updates that avoid re-evaluating all gates on a partial commit. A full acceptance avoids the partial commit cost on both paths. The standalone worker fixture runs worker partitions sequentially.

The attention test checks a shorter committed prefix after overwriting a rejected suffix. The chunk test compares outputs and recurrent state. The expert test checks the fused result byte for byte against separately materialized projections and reports temporary heap use.

For an independent check of the draft parameters, selector, causal attention and real five-layer projections, run `CC=clang CXX=clang++ PYTHON=python3 bash tests/dflash/checkpoint.sh /path/to/model.safetensors` with NumPy, PyTorch and the original RadixArk source. Run `bash tests/dflash/verify.sh` for prefix, rollback, EOS, clipping and CLI coverage.
