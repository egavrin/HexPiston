# Qwen4-35B-A3B on Hexagon v81

The goals are 500 prompt tokens/s and 30 committed decode tokens/s. **Both remain open for general use.** On `8547f71` with 3,340 input tokens and 512 timed outputs, a Russian report measured **305.23 / 13.38** tokens/s. A repeated passage reached **292.05 / 33.26** at the automatic cache ceiling and **293.63 / 34.70** with an explicit 4,960 MiB budget. Compare the same phone, prompt, output count and cache budget. The CPU tests check behavior and the simulator measures individual kernels.

## OPPO Find N6 measurements

Each [run](results/oppo-prefill.csv) used the same CPH2765, v5 Q3_K pack, tokenizer and 2,040 MiB expert cache unless the case name includes `3440`, `4480`, `4800`, `4960` or `5200` for the corresponding cache size in MiB. The first prediction counts toward prefill. Time includes host reads, DSP work and the output head. It excludes process and model startup. Each process started fresh. Android reported thermal status 0 before and after each run. File cache and temperature varied.

### Long context with and without DFlash2

The phone ran each text with 3,340 input tokens and 129 predictions. Decode counts the 128 tokens after the first prediction and includes all draft, verification, rollback and I/O time. Each pair matched the target on all 129 IDs and output bytes. The table uses **4,480 MiB** for experts throughout.

| Input | Revision | Target prefill / decode | Q4_K with lookup prefill / decode | Decode speedup |
|---|---|---:|---:|---:|
| README | `8547f71` | 303.17 / 9.13 | 311.14 / 29.05 | 3.18× |
| Library log in Russian | `8547f71` | 312.13 / 10.17 | 300.28 / 13.12 | 1.29× |

All rates are tokens/s. The model continued the README, copying 122 of 129 predicted IDs from one passage. It needed 14 speculative rounds and a final unassisted step. The Russian task needed 63 rounds. The first prediction including startup took 11.86 and 12.44 s respectively with Q4_K. Time to the last prediction was 16.27 and 22.19 s. The fixed-count benchmark stops at the requested count. Neither response contained an EOS marker.

`8547f71` divides each 2,048-column mix across eight independent ranges for batches shorter than eight. Every output still accumulates the four residual channels in order. One to three positions used to run serially. On the library log, DSP time across 63 rounds fell from 8.55 and 8.54 s on `49434bd` to 8.20 s. The time outside RPCs varied from 0.96 to 1.30 s across the three runs. Storage variance can mask part of the gain.

A second clean Q4_K run on the same inputs gave **295.99 / 26.73** and **290.71 / 12.13**. The accepted prefixes were identical. Time outside RPCs grew from 0.64 to 0.94 s on the README and from 1.27 to 1.67 s on the library log. Battery temperature at the end of the second report was 39.3 °C. Each row is a complete run.

At 4,800 MiB, `8547f71` measured 287.36 / 29.38 and 307.03 / 13.16. Both runs left about 2.15 GiB available at the lowest sample. The automatic ceiling stays at 4,480 MiB.

<details>
<summary>Earlier 128-token runs and the changes behind them</summary>

| Input | Revision and mode | Prefill, tokens/s | Decode, tokens/s |
|---|---|---:|---:|
| README | `6b0dfd4` target alone | 293.89 | 9.30 |
| README | `6b0dfd4` Q4_K | 307.29 / 297.35 | 19.54 / 19.41 |
| README | `fa9c1af` Q4_K with lookup | 300.21 / 295.39 | 21.72 / 20.38 |
| README | `9409a17` Q4_K | 300.43 | 22.65 |
| README | `0efc936` Q4_K | 297.44 / 281.87 / 296.15 | 23.05 / 23.60 / 22.73 |
| README | `bd78c2c` target alone | 299.44 | 9.37 |
| README | `bd78c2c` Q4_K | 306.88 / 296.70 | 24.49 / 23.69 |
| README | `4ea1910` target alone | 296.93 | 8.81 |
| README | `4ea1910` Q4_K | 310.75 / 295.49 / 296.67 | 24.42 / 21.69 / 23.37 |
| README | `b21e858` target alone | 317.72 | 9.89 |
| README | `b21e858` Q4_K | 306.67 / 295.49 / 309.09 / 310.63 | 27.88 / 27.28 / 27.69 / 27.91 |
| README | `794d084` target alone | 310.81 | 9.54 |
| README | `794d084` Q4_K | 308.63 / 301.98 / 315.84 / 301.67 | 28.14 / 27.88 / 28.19 / 27.34 |
| README | `4775a6a` target alone | 316.26 | 9.02 |
| README | `4775a6a` Q4_K | 312.09 / 300.75 | 28.33 / 26.86 |
| README | `49434bd` target alone | 310.42 | 9.57 |
| README | `49434bd` Q4_K | 315.65 | 29.65 |
| Library log in Russian | `6b0dfd4` target alone | 292.32 | 9.31 |
| Library log in Russian | `6b0dfd4` Q4_K | 298.38 / 300.04 | 11.19 / 11.45 |
| Library log in Russian | `fa9c1af` Q4_K with lookup | 296.84 / 296.67 | 11.90 / 12.63 |
| Library log in Russian | `9409a17` Q4_K | 296.45 | 12.21 |
| Library log in Russian | `0efc936` Q4_K | 300.20 / 302.50 | 12.46 / 13.05 |
| Library log in Russian | `bd78c2c` target alone | 301.84 | 9.82 |
| Library log in Russian | `bd78c2c` Q4_K | 311.65 / 302.95 | 13.32 / 13.29 |
| Library log in Russian | `4ea1910` target alone | 301.69 | 9.72 |
| Library log in Russian | `4ea1910` Q4_K | 307.18 / 298.73 | 13.90 / 13.10 |
| Library log in Russian | `b21e858` target alone | 312.05 | 10.09 |
| Library log in Russian | `b21e858` Q4_K | 303.61 / 311.04 / 305.13 / 308.71 | 12.97 / 13.66 / 13.20 / 13.17 |
| Library log in Russian | `794d084` target alone | 306.53 | 9.32 |
| Library log in Russian | `794d084` Q4_K | 312.46 / 306.27 / 303.92 | 13.88 / 12.90 / 12.80 |
| Library log in Russian | `4775a6a` target alone | 311.18 | 9.60 |
| Library log in Russian | `4775a6a` Q4_K | 306.47 / 308.56 | 13.13 / 13.31 |
| Library log in Russian | `49434bd` target alone | 315.80 | 10.11 |
| Library log in Russian | `49434bd` Q4_K | 298.06 | 12.63 |

On `b21e858` the draft and lookup together sped up generation by **2.76–2.82× on the README** and **1.29–1.35× on the library log** relative to the target alone on that revision. The model continues the README instead of summarizing it. The last 122 predictions repeat a passage from the prompt. The library task produces an original report. Repeats are listed in chronological order. File cache and temperature varied.

- `6b0dfd4` copies each 2,048-value expert sum with HVX. At 4,480 MiB the mean six-position verification time on the README fell from 259.3 to 241.4 ms. The Russian task averaged 139.3 then 132.8 ms over all widths.
- `fa9c1af` proposes from committed tokens when the last 12 tokens match. With a six-token match it requires agreement with the draft before extending it. The target still verifies every proposal. The README went from 97 accepted out of 104 proposals in 30 rounds to 101 of 102 in 26, with one final unassisted step in both cases. It used lookup 19 times and skipped the draft network 18 times. The library log went from 58 of 78 in 70 rounds to 65 of 89 in 63. Four rounds used lookup and one skipped the network. On the 1,224-token case lookup never fired, with 216.35 / 15.35 tokens/s and the same 76 accepted out of 97 in 52 rounds.
- `9409a17` uses the same bounded HVX copy for the activation cache, the convolution ring and the PLE snapshots. `0efc936` broadcasts each FP16 scale of the four Q8 injection channels in HVX. On the README the 20 full-width rounds averaged 74.9 then 68.9 ms in dense projections and 234.0 then 229.3 ms in the complete target check. On the library log the 23 anchor-only rounds still pay for a draft and a regular decode.
- `bd78c2c` schedules four independent residual channels per position on the existing workers. Six-position target verification on the README averaged 214.6 and 222.6 ms, down from 225.2–232.8 ms across three runs on `0efc936`. All 129 predictions, output bytes, draft decisions and prefix lengths matched on both long prompts. The v81 simulator also checked exact residuals after a yield and resume.
- `4ea1910` runs the four final Q8 channels on the DSP caller while workers project the first 256. Average time in dense projections per step went from 59.95 to 58.97 ms on the README and from 46.32 to 42.65 ms on the library log compared with the first `bd78c2c` run. The README target-only control ran last and ended at a battery temperature of 39.1 °C. All runs started and ended at nominal thermal status.
- `b21e858` checks up to 24 positions in one target pass if 24 tokens including the anchor match committed history and the whole proposed continuation is available. Neural proposals still use at most six positions including the anchor. A partial commit restores the correct nine-entry PLE history even after several wraps. In each README run four such passes emitted 96 tokens, reducing the total target passes from 27 to 15. The Russian report used 63 passes, none wider than six.

At 5,200 MiB `b21e858` measured 286.44 / 28.50 on the README and 298.26 / 13.00 on the library log. The larger budget reduced expert reads during README generation from 5.95 GB to 4.54 GB and left less memory available for other apps. On 1,224 tokens at 4,480 MiB it measured 210.04 / 15.75, with 76 of 97 proposals accepted and no history match.

`794d084` folds the Q3_K code offset into a single integer accumulator per row and shares the unpack across aligned verifier rows. The dense projections averaged 218.72 and 216.52 ms per 24-row pass in the last two `b21e858` runs and 212.18 ms in the first `794d084` run. The four wide passes emitted the same 96 tokens. With 1,224 and 77 input tokens, `794d084` measured 211.06 / 16.01 and 32.21 / 13.25 at 4,480 MiB. All proposals, acceptance decisions and predictions matched `b21e858` on all four prompts.

At 5,200 MiB, `794d084` reached 281.12 / 29.84 on the README and 304.08 / 13.74 on the Russian report. On the README, the larger cache reduced reads from 5.95 to 4.53 GB and time outside DSP calls from 746 to 494 ms. Minimum sampled `MemAvailable` fell from 2.89 to 2.22 GiB. The automatic cache limit remains 4,480 MiB.

`4775a6a` schedules long BF16 dots in groups of four verifier rows. The 256-channel BF16 projection has a fixed inner loop. The reduction order stays the same. On the README, dense work per 24-row pass took 202.44 and 204.59 ms. The first two 128-token runs were 2.98–3.14× as fast as the target alone on the README and 1.37–1.39× as fast on the library log. The spread in I/O time exceeds the kernel gain. The 1,224-token case at 4,480 MiB measured 209.50 / 15.47. The short 77-token case at 2,040 MiB measured 33.15 / 11.39.

With 5,200 MiB, `4775a6a` measured **304.65 / 30.02** on the README and **307.41 / 13.34** on the library log. The README run took 4.263 s for 128 timed tokens. It read 4.53 GB during decode and left 2.14 GiB available at the lowest memory sample. That run used a manually increased cache and copied text.

`49434bd` reuses the free space in the 164-byte expert wait to announce up to 104 future records in execution order for batches wider than six. A resume still pins at most 44 references. The host reserves space for demand before protecting the nearest future hits. On the README the first run read 5.42 GB during decode, down from 5.95 GB on `4775a6a`. The four 24-row passes averaged 904 MB and 424.5 RPCs each. The Russian run used only one to six rows per pass, so the longer list never applied. It read 6.34 GB and spent 1.30 s outside RPCs. The [CSV](results/oppo-prefill.csv) includes additional control runs on `4775a6a` to show the spread between processes.

At `49434bd`, changing only the cache budget from 2,040 to 4,480 and 5,200 MiB gave 299.17 / 19.77, 315.65 / 29.65 and 277.71 / 30.54 tokens/s on the README. The same 15 rounds read 13.00, 5.42 and 4.25 GB during decode. The 5,200 MiB run left 2.02 GiB available at its lowest sample. On the library log that budget gave 308.41 / 13.82. The automatic ceiling remains 4,480 MiB.

The 1,224-token case measured 205.06 / 14.30 tokens/s at `0efc936`, 207.76 / 15.27 at `bd78c2c` and 214.01 / 16.30 at `4ea1910`. The same 52 rounds spent 32.4, 27.7 and 23.4 ms per round outside DSP calls. All three runs read about 130 MB per round. Comparisons between individual runs include storage variability.

A smaller cache can hide the kernel gain behind storage waits. At 3,440 MiB the README measured 299.32 / 17.13 tokens/s on `6b0dfd4` and 316.18 / 17.66, 305.63 / 17.49 and 301.63 / 17.26 on `5792ae3`. File-cache state and temperature varied. The change only affects decode.

A separate instrumented pass on the README at `5792ae3` with 3,440 MiB gave 296.95 / 17.26 tokens/s. Of 11.248 s through the first prediction, 2.952 s went to dense projections, 2.308 s to routing and experts, 1.425 s to GDN, 1.220 s to sparse attention and 2.059 s to other DSP work including the head. The remaining 1.284 s includes transport. Storage overlaps DSP work. At 500 tokens/s the entire pass must fit in 6.680 s.

</details>

Generate the inputs with `throughput-prompts.py`. Run `oppo-bench.py` on `p3340.txt` and `p3340-city.txt` with `--cache-mib 4480 --count 129`, using a fresh output directory for each invocation. Run the target first and pass its `result.json` as `--golden` with `--draft` for the paired comparison.

### 512 timed tokens

For each 3,340-token input, `8547f71` ran with 4,480 MiB of expert cache in a fresh process. All 513 predictions and output bytes agreed in each pair. Neither output contained EOS.

| Input | Target prefill / decode | Q4_K with lookup prefill / decode | Decode speedup | Time to first / last prediction with draft, including startup |
|---|---:|---:|---:|---:|
| README | 311.97 / 9.75 | **292.05 / 33.26** | 3.41× | 12.68 / 28.08 s |
| Library log in Russian | 320.27 / 10.08 | **305.23 / 13.38** | 1.33× | 12.18 / 50.45 s |

The model continued the README despite the summary instruction. Its last 506 predictions repeated a passage starting at zero-based prompt position 2,023. Twenty 24-row passes emitted 480 tokens. The median wait from the last prediction of one batch to the first of the next was 646 ms. The 95th percentile was 709 ms.

On the library log, the longest matching passage was 15 tokens. The verifier accepted 279 of 423 proposals in 232 rounds and finished with one unassisted step. The only 24-row pass emitted seven tokens. The median wait was 148 ms and the 95th percentile was 234 ms. These waits use the CLI timestamps, including the first batch after prefill. The benchmark measures throughput across all 512 tokens.

Verification took 33.97 of 38.27 s on the library log. At 30 tokens/s the entire decode budget is 17.07 s. With all decisions and other costs fixed, the verifier would need to run 2.66× as fast. Dense projections and experts used 10.83 and 8.10 s. Halving both times alone would give about 17.77 tokens/s. The budget for prefill is 6.680 s. With the draft enabled, DSP service alone took 9.64 s on the README and 9.73 s on the library log.

With a manual 4,960 MiB budget, Q4_K measured **293.63 / 34.70** on the README and **299.53 / 13.51** on the report. Both runs matched all 513 predictions and bytes of the 4,480 MiB controls. They followed the same acceptance decisions as Q4_K at 4,480 MiB. Logical reads during decode fell from 17.83 to 14.70 GB and from 18.86 to 14.75 GB respectively. The lowest available memory samples were 2.25 and 2.18 GiB. The 34.70 result is for copying text with extra memory.

The earlier pairs at `794d084` measured 315.18 / 9.55 and 294.89 / 32.35 on the README, then 304.62 / 10.14 and 312.55 / 13.66 on the library log. The [CSV](results/oppo-prefill.csv) records the raw rates, times, revision and hashes. Storage waits and temperature vary between processes.

Repeat the paired benchmark with `--count 513` to time 512 committed tokens. The CSV distinguishes these runs by `512` in the case name and `513` in the prediction count.

### Original phone build and current defaults

These runs used 33 predictions on identical prompt IDs with the same v5 pack and tokenizer. The original `master` (`8738cd4`) used 2,040 MiB for experts. With no cache override, `8547f71` selected 4,480 MiB on this phone. Both new modes produced identical IDs and bytes. The first difference from `master` was at prediction 6 on 77 input tokens and prediction 3 on 1,224, counting from one.

| Input tokens | Original target prefill / decode | New target prefill / decode | New Q4_K prefill / decode | Original to Q4_K decode gain | First prediction with startup, original → Q4_K |
|---:|---:|---:|---:|---:|---:|
| 77 | 0.59 / 6.52 | 26.16 / 11.06 | 32.60 / 14.16 | 2.17× | 132.15 → 3.41 s |
| 1,224 | 0.70 / 4.62 | 190.17 / 10.32 | 211.39 / 13.25 | 2.87× | 1,761.80 → 6.93 s |

These ratios compare the complete configurations, including different cache budgets and continuations. The draft alone improved decode by 1.28× over the new target in both pairs. For the two new modes, use `oppo-bench.py` with `--count 33` and omit `--cache-mib`. The CSV labels those rows with `auto`. The three-way comparison script below instead fixes the same cache size by default.

With 128 timed tokens and an explicit 4,480 MiB cache, Q4_K measured 31.03 / 13.19 on the 77-token input and 204.67 / 15.16 at 1,224. These longer outputs follow the original 33-token prefixes from the new target.

### Prefill cost on the two long inputs

Separate builds of `8547f71` with `QX_PREFILL_PROFILE=1` measured 293.30 / 27.30 on the README and 302.59 / 13.18 on the library log. Both matched the 129 predictions of the corresponding release run. These profiles are excluded from the CSV.

| Input | Dense | Experts | GDN | Sparse attention | Other DSP including head | Outside DSP | Total seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| README | 2.953 | 2.352 | 1.417 | 1.207 | 2.042 | 1.417 | 11.388 |
| Library log | 2.768 | 2.350 | 1.420 | 1.217 | 2.061 | 1.221 | 11.038 |

Halving only dense and expert time projects to 382 and 394 prompt tokens/s. On the report, readers were active for 4.83 s, overlapping graph RPCs for 3.37 s. The host spent 0.20 s explicitly waiting for readers. Worker and I/O times overlap the table entries.

### Earlier prefill measurements

Each run uses 33 predictions without a draft. The 3,340-token input makes 1,068,800 expert assignments, eight per token in each of 40 layers. The table reports prompt tokens/s.

| Prompt tokens | Short experts `456ec6e` | Fused normalization `da7ab67` | Layer lookahead `d025ed8` |
|---:|---:|---:|---:|
| 77 | 37.29 | 36.17 | 36.84 |
| 1,224 | 208.96 | 211.54 / 208.13 | 256.86 / 247.28 |
| 3,340 | 294.78 / 272.00 | 310.88 / 300.08 / 301.00 | 311.52 / 308.72 |

The lookahead runs on 1,224 tokens took 4.765 and 4.950 s. The previous build took 5.881 s between them. On 3,340 tokens they took 10.722 and 10.819 s, with the previous build at 11.096 s between them. The goal is 6.680 s. The DSP alone took 9.825 and 9.982 s.

For prompts of at least 1,024 tokens, idle readers stage the next layer during dense work. The first 36 records go directly into the existing cache. The rest use up to 239 MiB of temporary aligned storage on v5 Q3_K, released before decode. Only requested records move from there into cache slots. The prefill read counter rose from 12.07 to 13.29–13.30 GB on 1,224 tokens and from 12.73 to 13.31 GB on 3,340 tokens. The counter includes unused reads. The 32 decode steps read 8.15 GB versus 8.16 GB on the medium input and 7.92–7.96 GB versus 7.95 GB on the long input.

For an 8 MiB grant with large pages, the 8,192-to-260 projections keep all nine weight strips in VTCM. Workers normalize three 32-row panels at a time and write both FP32 values for mixing and FP16 pairs for HMX. The previous panels run concurrently. The 33 predictions and output bytes matched `456ec6e` at each length.

`4dab352` stores the existing FP16 outputs of eight routed experts and the shared expert in the idle dense buffers. Each worker sums a token in ascending expert order in FP32, adds the shared contribution last and updates all four residuals. On 3,340 tokens the slab grows by 2.58 MiB. A prototype with separate storage reached 329.27 and 316.98 tokens/s on the phone. The later `4d6f84f` build with buffer reuse ran at 316.73 tokens/s on the same prompt.

`79cfbe9` unpacks four Q3_K groups from each pair of packed vectors. In the v81 `hx/prefill-tiles` simulation, aligned Q3_K expansion fell from 6,135 to 3,237 cycles at K=512 and from 24,009 to 12,417 at K=2,048. All 40 cases passed. The phone measurement combines this change with buffer reuse and QSA selection.

[Earlier measurements](https://github.com/egavrin/HexPiston/blob/7bab4d8f480ba9e3416c1fac783f9bccf8693f7b/tests/model/throughput.md#earlier-prefill-results-on-3340-tokens) cover the changes from 152.12 to 250.00 prompt tokens/s on 3,340 tokens. All 33 IDs and bytes in those runs match the earlier `5594f3a` control.

### Target verification on 1,224 input tokens

`5792ae3` starts the DSP once the next pair of routed experts is ready. The host sends any additional consecutive hits and reads the remaining weights while the DSP works. For groups of at least three, eight workers load 142,336 bytes each per v5 expert. The fixed FP32 accumulation order is unchanged.

| Expert cache | Revision | Mean target check per round | Committed tokens/s |
|---:|---|---:|---:|
| 2,040 MiB | `4d6f84f` between repeats | 204.0 ms | 11.33 |
| 2,040 MiB | `5792ae3` | 192.4 / 194.7 ms | 11.97 / 11.83 |
| 3,440 MiB | `4d6f84f` | 175.3 ms | 13.06 |
| 3,440 MiB | `5792ae3` | 167.9 ms | 13.56 |
| 3,440 MiB | `6b0dfd4` | 156.0 ms | 14.56 |

The new 1,224-token run measured 225.04 prompt tokens/s. Each Q4_K run made the same decisions over 52 rounds and matched all 129 target IDs and output bytes. The check column averages `dflash_round verify_us` and excludes drafting and commit. The rate counts the 128 committed tokens after prefill and includes all work. At 2,040 MiB the eleven six-position checks fell from 356.9 to 338.2 / 339.9 ms. Without a draft, the two revisions ran at 8.19 and 8.52 tokens/s. Temperature and storage contention varied.

The exact QSA cutoff in `4d6f84f` compares 32 scores per HVX vector and keeps the lower group ID on ties. In the v81 simulator, the 1,024-group selection took 211,383 cycles versus 358,008 previously. The 1,224-token input stays below the 512-group cutoff.

### Earlier decode

For the 1,224-token prompt, 129 predictions included 128 timed decode steps. The drafts reproduced the corresponding target IDs and output bytes. We reversed the order of the two draft builds after the target-only run.

| Build | Draft | Decode, s | Committed tokens/s |
|---|---|---:|---:|
| `92efcc3` | Q4_K | 10.161 / 10.485 | 12.60 / 12.21 |
| `b3e8c54` | None | 16.004 | 8.00 |
| `b3e8c54` | Q4_K | 8.758 / 8.904 | 14.62 / 14.37 |

DFlash2 delivered 1.80–1.83× on this input. With the calibration switches removed, `2144108` and `48b41da` reproduced all 129 predictions at 14.39 and 14.46 tokens/s respectively. Both candidate runs accepted 98 of 102 proposals and emitted 4.27 tokens per round. Target verification took 279–284 ms per round and drafting took 12–13 ms. At this acceptance rate 30 tokens/s would require 142 ms total per round.

At `862da19`, the same input generated a different continuation. The target alone took 15.386 s for 128 timed steps (8.32 tokens/s). The draft took 9.716 s (13.17 tokens/s), accepted 88 of 91 proposals in 40 rounds and reproduced all 129 IDs and output bytes. It also reproduced all 33 predictions at each of the three input lengths.

At `456ec6e` the target ran at 7.90 and 8.02 tokens/s. The Q4_K draft accepted 76 of 97 proposals in 52 rounds, reaching 9.45 and 11.08 tokens/s. Both pairs produced identical 129 IDs and bytes. For comparison with short-context results, the 77-token prompt produced 9.00 and 9.88 tokens/s with the same output length. The draft accepted 60 of 112 proposals in 68 rounds. It matched all target IDs and bytes.

At `da7ab67`, the 1,224-token prompt reached 8.02 tokens/s without a draft and 10.94 with Q4_K. With `d025ed8`, the pair reached 6.24 and 10.49. All 129 predictions and output bytes matched `456ec6e` throughout. The lookahead buffer is released before these decode timings.

The `d025ed8` draft run committed 128 timed tokens in 52 rounds, or 2.46 per round. Drafting took 12.2 ms and target verification including commit took 221.1 ms per round. At this acceptance rate, 30 tokens/s allows 82.1 ms for the entire round. The measured DSP service time alone was 162.4 ms per round. Eleven of these rounds verified six positions each and committed 62 tokens in 4.21 s. Even 66 tokens in that time would yield 15.7 tokens/s. At six tokens per round the budget is 200 ms and DSP work averaged 259 ms.

### Output quality

The 8 MiB GDN path computes 32 rows at a time. It splits each matrix operand into two FP16 terms, corrects HMX rounding using the retained accumulator and solves the causal recurrence in FP32. The smaller 4 MiB path still runs the original FP32 recurrence. Changing the reduction order changes model outputs. Against `5594f3a` the first different predictions on 77, 1,224 and 3,340 tokens occur at positions 5, 9 and 3. With the longest input `862da19` continues the README with a tokenizer heading instead of following the summary instruction.

On 32 fixed 128-token prompts, both `ca389dc` and `862da19` matched the CPU's first choice in 30 cases and ranked it in the top five in all 32. Across the complete vocabulary mean KL divergence from the CPU changed from 0.0366 to 0.0399 nats and mean total variation from 0.0706 to 0.0683. Mean negative log likelihood for the 16 natural next tokens went from 2.268 to 2.284 nats. The cohort uses 16 survey-prefixed tasks and 16 windows from the original README and DSP source. This small diagnostic cannot establish equal model quality.

The grouped router reproduced all 33 predictions on each input. Keeping short experts on HMX first changed predictions 5 and 1 on the 77- and 1,224-token prompts, respectively. The 3,340-token output stayed identical. On the same 32-prompt test `456ec6e` agreed with the CPU's top choice 29 times and kept it in the top five 32 times. Mean KL was 0.0249 nats, total variation 0.0592 and negative log likelihood on 16 natural continuations 2.272 nats.

The two `master` rows in the CSV use `8738cd4`, the same phone, weights, cache, tokenizer and input IDs. That build took 129.728 s on 77 tokens and 1,761.111 s on 1,224. Its predictions first differ from `5594f3a` at positions 9 and 1 respectively. On 3,340 tokens the branch reference differs from `cfa49da` and starts with a benchmark heading despite a request for a summary. Agreement within the branch does not establish original-model quality. The [earlier 51 device records](https://github.com/egavrin/HexPiston/blob/81d6a78d051af994efb41e15c6cba9ada7f40e16/tests/model/results/oppo-v81.json) include Q8 and Q4_K draft comparisons.

The [RadixArk model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/README.md) reports 4.664 tokens per greedy step across six tasks on GB300, with eight verification positions. HexPiston uses at most six. [FastFlowLM on XDNA2](https://fastflowlm.com/docs/benchmarks/qwen4_results/) reports 2.70× on five prompts, about 1.93× across 27, and about 127 ms for its eight-position step. [TensorFold on DGX Spark](https://joshuawarren.com/blog/qwen4-35b-day0-multi-hardware-benchmarks/) reports 86.59 versus 34.03 tok/s on code. The costs of a batched target pass differ by backend and workload.

### What the other implementations measure

[MobiInfer v0.4.9](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/50485b2845b19a5317c88fd65a39500beb52fd57/README_EN.md#performance) reports 34.1 decode tokens/s for 77 input tokens on a 16 GB vivo device using Q2_K and its m2v10 DFlash2 draft. It reports 253.1 prefill tokens/s at 1,224 and 462.9–509.0 at 3,340. Its [HMX kernel](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/50485b2845b19a5317c88fd65a39500beb52fd57/ggml/src/ggml-hexagon/htp/hmx-mm-kernels-tiled.h#L1032-L1105) batches matrix work in tiles. Its [expert loader](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/50485b2845b19a5317c88fd65a39500beb52fd57/src/llama-moe-slot.cpp#L16596-L16647) overlaps expert reads with computation on ready groups. HexPiston keeps the reduction order fixed, pins a prefix of available records and prefetches later records while the DSP consumes that prefix.

[TensorFold for Android](https://github.com/ThinkOffApp/tensorfold-android#measured-numbers) reports 13.69 and 15.12 decode tokens/s on the Galaxy Z Fold8 story prompt in Fast mode. Its [Vulkan engine](https://github.com/ThinkOffApp/TensorFold/tree/e0150fd557c4902a767e429ef53cc2d96cf357ea/vulkan_m1) combines expert requests for two rows and verifies one MTP proposal. HexPiston batches the expert union for up to six rows with the neural draft and up to 24 on a long history match. The target validates both against its full vocabulary. Different inputs, storage, memory budgets and compute backends limit direct comparisons.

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

For individual runs, create the same inputs with `python3 tests/model/throughput-prompts.py /tmp/qx-inputs`. The original longer prompts use a byte range from the baseline README so that later edits do not change the task. These are local prompts with fixed lengths. They do not reproduce another runtime's input text.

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
  --cache-mib 4480 --count 33 --out /tmp/qx-compare
```

The output directory must be new. `manifest.json` records the revision, build, command and input digests. Each case keeps the UTF-8 prompt, output bytes, log, token IDs, counters and a pass flag. Each draft run must match the target's token IDs and output bytes. The [earlier comparison](https://github.com/egavrin/HexPiston/blob/67ccd951d2010bd0f8279124f97180e0b005487a/tests/model/throughput.md#full-graph-with-real-weights-on-linux) also covers the two experimental draft policies.

### Frozen comparison with master

The [reference outputs](results/loopback-v5.csv) contain the prediction count and four SHA-256 digests for each prompt. Hash each list of IDs as decimal integers separated by commas without a trailing newline. The [input hashes](results/loopback-v5.sha256) identify the packs and tokenizer. The [original record](https://github.com/egavrin/HexPiston/blob/67ccd951d2010bd0f8279124f97180e0b005487a/tests/model/results/loopback-v5.json) also lists historical binary hashes and failures. The baseline used production sources from `8738cd4` and the loopback harness from `2a529e5` with `qx_dflash` omitted from its link list. The baseline used 2,040 MiB of expert cache. The `48b41da` comparison used 4,480 MiB and the `2bd3c48` repeat used 2,040 MiB. These runs test output identity only. The hardware and CPU can produce different IDs even for the same revision. For example, master first differs between the phone and CPU at prediction 5 on the 77-token input.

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

The CPU target and Q4_K draft at `48b41da`, `2bd3c48`, `5792ae3`, `bd78c2c`, `b21e858`, `49434bd` and `8547f71` matched all 1,139 predictions and output bytes on the 19 prompts. The checker compares each mode independently with the frozen master. The [earlier report](https://github.com/egavrin/HexPiston/blob/81d6a78d051af994efb41e15c6cba9ada7f40e16/tests/model/throughput.md) includes draft calibration, expert cache experiments, embedding reads and individual simulator cycle counts.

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

## v81 simulator checks

Use the [pinned Hexagon tools](../../README.md#build-the-expert-target). Run these from the repository root.

```bash
for name in expert-stream int-stream prefill-tiles prefill-projection prefill-chain \
    hyper-prefill activation-table gdn-chunk gdn-verify qsa-prefill qsa-group qsa-decode; do
    bash "tests/hx/$name.sh" || exit 1
done
bash tests/model/hyper-rows.sh
bash tests/model/residual-rms.sh
bash tests/model/residual-rms.sh yield
```

`gdn-chunk` checks disjoint panels, every output row and all recurrent heads. Its eight-panel test matched the serial state and outputs byte for byte at 4 MiB. At 8 MiB the largest relative L2 errors were 4.93e-07 per output and 2.73e-05 per state head. The convolution ring matched exactly. `gdn-verify` checks a partial commit in the last six context slots. `expert-stream` compares ordered results against the materialized path under both 4 and 8 MiB grants and checks DMA failure ownership. `expert-stream` also checks the four residuals and router metadata for 65 tokens, including a switch to an untiled projection partway through one expert. The tests use simulated transfers. Only the phone runs measure end-to-end latency.

For an independent check of the draft parameters, selector, causal attention and real five-layer projections, run `CC=clang CXX=clang++ PYTHON=python3 bash tests/dflash/checkpoint.sh /path/to/model.safetensors` with NumPy, PyTorch and the original RadixArk source. Run `bash tests/dflash/verify.sh` for prefix, rollback, EOS, clipping and CLI coverage.

At `5594f3a` this check reproduced both [published draft hashes](../../README.md#optional-dflash2-decoding) from the BF16 checkpoint. It checked 81 tensors per pack and 41 projections at context lengths 3, 32, 2,051 and 4,094. With three context tokens and six draft rows the v81 simulator measured 48,767,796 pcycles for Q4_K and 62,111,178 for Q8_0. The Q4_K hidden and feature cosine similarities to the reference were 0.999233 and 0.999032. These checks cover the draft subgraph. End-to-end acceptance depends on the target and the input.
