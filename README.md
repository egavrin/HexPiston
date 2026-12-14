# HexPiston

HexPiston runs a 35-billion-parameter language model entirely on a phone. It is an experimental runtime for Qualcomm Hexagon NPUs that starts with one model and one device: Qwen4-35B-A3B on the OPPO Find N6 (Snapdragon SM8850, Hexagon v81). The compute kernels, the weight layout and the expert streaming are tuned together for that pair, and every result is measured on the real phone.

[![HexPiston demo: the phone reads 2,753 tokens at 322 tokens/s and writes an edited file at 35.8 tokens/s](docs/demo.jpg)](docs/demo.mp4)

The [demo video](docs/demo.mp4) is one live run in real time. The phone reads a palette guide and an SVG scene, writes the recolored scene, and then answers a short chat request.

## Results

OPPO Find N6, v5 Q3_K device pack, Q4_K DFlash2 draft, default settings, revision `4361bae`. Rates are tokens per second. Each row is one run.

| Task | Prompt tokens | Prefill | Decode |
|---|---:|---:|---:|
| Short question | 77 | 27.7 | 13.8 |
| Report on a long Russian text | 3,340 | 338 | 13.9 |
| Edit of an SVG file (the demo, 1,277 output tokens) | 2,753 | 322 | 35.8 |
| Continuation that repeats a long document (512 output tokens) | 3,340 | 325 | 39.2 |

The best single measurements are 343 tokens/s for prefill and 39.2 tokens/s for decode.

Read these numbers with their conditions:

- **Decode depends on the task.** Free text runs at 13–14 tokens/s. When the output repeats text from the context, as in an edit of a file, the engine verifies up to 24 tokens in one pass and reaches 35–39 tokens/s.
- **Prefill depends on the prompt length.** Long prompts amortize the fixed cost of the first pass.
- **Heat matters.** A hot phone throttles: at 65 °C the demo run dropped to 231 and 18 tokens/s.
- The first published build (`8738cd4`) measured 0.59 and 6.52 tokens/s on the 77-token prompt.

The [validation notes](tests/model/throughput.md) hold every measurement, the prompts, the CPU checks with real weights and the v81 simulator results.

## How it works

- The Android arm64 host loads a device pack and calls a cDSP module through FastRPC. The pack holds the weights in the layout that the DSP kernels read.
- **Prefill** runs on Hexagon Matrix Extensions (HMX) in 32-row panels, one layer at a time over the whole prompt.
- **Decode** runs on Hexagon Vector Extensions (HVX) with integer kernels on eight workers.
- **Experts** of the mixture-of-experts layers stay in a host cache. The DSP reads them by DMA, and the host reads ahead in execution order.
- **Speculative decoding** uses a small [DFlash2 draft model](#dflash2-draft-pack) and a lookup in the committed text. The target model verifies every proposed token, so the output is the target's own.

## Status and limits

This is a research runtime, not a product.

- It supports one model and one phone. Other Hexagon versions and other models need new kernels and a new pack layout.
- It is a command-line program that runs from `adb shell`. There is no Android app.
- The context is 4,096 tokens, including the output. Decoding is greedy.
- The phone build has not been shown equal to a reference implementation. Its output differs from the CPU build of the same code after a few tokens, because HMX changes the order of floating-point operations. The validation notes record the differences.
- The expert cache takes up to 5,760 MiB of memory, sized from the free memory at start.
- The weights and the tokenizer data are not in this repository. The sections below name their sources and hashes.

## Repository layout

| Path | Content |
|---|---|
| `hx/` | cDSP module: HVX and HMX kernels, DMA, FastRPC service |
| `model/` | The 40-layer text graph: host side, DSP side and the `qx-run` program |
| `weights/` | Device pack builder and reader, quantizers, DFlash2 pack reader |
| `tokenizer/` | Tokenizer library |
| `tools/` | Build script and the DFlash2 pack converter |
| `tests/` | Native tests, v81 simulator tests, phone benchmark driver, measurements |
| `reference/` | Python reference of the original model, used for checks |

## License

HexPiston is licensed under the [Apache License 2.0](LICENSE). The tokenizer and the reference files carry their own licenses in `tokenizer/` and `reference/`.

## Acknowledgements

The model weights come from `ggml-org/Qwen4-35B-A3B-GGUF`. The draft model comes from [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Each has its own license.

## Weights

Use revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` of `ggml-org/Qwen4-35B-A3B-GGUF`: the Q2_K split set and the Q4_0 multi-token prediction (MTP) file. [File manifest](weights/manifest.json)

| File in the release | Bytes | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf` | 10,948,256 | `6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1` |
| `Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf` | 23,459,811,904 | `71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f` |
| `Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf` | 4,393,913,760 | `92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f` |
| `mtp-Qwen4-35B-A3B-Q4_0.gguf` | 1,087,188,640 | `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57` |

The three shards contain 882 tensors. The MTP file supplies the 30 block-40 tensors required by the v5 pack builder. The runtime can reuse an existing `Qwen4-35B-A3B-device-v5-q3k.qxpack`. The full target needs the pack and the [tokenizer](tokenizer/README.md) on the phone. It leaves block 40 unloaded.

## Build the expert target

Use Bash on macOS or Linux, Android NDK r28c (`28.2.13676358`), and Docker with the `linux/amd64` image `ubuntu:24.04`. The host compiler targets Android API 31. The DSP compiler targets v81 with 128-byte HVX and HMX.

Set `QX_TOOLS_ROOT` to an absolute directory with these inputs.

| Path under `QX_TOOLS_ROOT` | Input |
|---|---|
| `Hexagon_SDK/6.4.0.2/` | Linux Hexagon SDK, including QAIC, FastRPC headers, and QuRT computev81 headers |
| `Tools/` | Hexagon Tools 19.0.02 for Linux x86-64 |
| `tool-deps/usr/lib/x86_64-linux-gnu/` | Ubuntu 24.04 amd64 runtime library `libatomic.so.1` and its target |
| `libcdsprpc.so` | Android arm64 FastRPC library from the target phone |

Run all build commands from the project root.

```sh
export ANDROID_NDK_ROOT=/absolute/path/to/ndk/28.2.13676358
export QX_TOOLS_ROOT=/absolute/path/to/hexagon-build-inputs
tools/build-android.sh expert
```

The script writes `qx-expert`, `qx-hmx-check`, and `libqx_rpc_skel.so` to `build/android-expert/`. Each target has its own output directory and DSP module.

## Verify HMX and a real expert

Connect the CPH2765 with ADB. Use its current `transport_id` from `adb devices -l`. The example uses transport 36. Run the signed matrix checks and the layer-0, expert-0 fixture. This check uses extracted weights and needs no full GGUF file on the phone.

```sh
fx=tests/reference/fixtures
export ANDROID_TRANSPORT_ID=36
QX_HX_BUILD=build/android-expert tests/hx/run.sh \
    "$fx/expert-1/input.f16" "$fx/expert-weights/gate.fp16" \
    "$fx/expert-weights/up.fp16" "$fx/expert-weights/down.fp16" "$fx/expert-1/output.f32"
```

The check requires relative L2 error below `0.002`, a positive HMX tile count, and a load failure after module removal. It saves logs in `build/android-expert/evidence/`. The recorded one-row expert run used 3,072 HMX tiles and had relative L2 error `0.000449156604`. [Device result](evidence/hmx-oppo/expert.log)

To read the expert directly from the trunk, place the verified trunk in `/data/local/tmp/qwen4-hexagon-weights/` under its release filename. Run these commands on the host.

```sh
adir=/data/local/tmp/qwen4-hexagon-runtime/expert
adb -t "$ANDROID_TRANSPORT_ID" shell mkdir -p "$adir"
adb -t "$ANDROID_TRANSPORT_ID" push build/android-expert/qx-expert build/android-expert/libqx_rpc_skel.so \
    tests/reference/fixtures/expert-1/input.f16 "$adir/"
adb -t "$ANDROID_TRANSPORT_ID" shell 'cd /data/local/tmp/qwen4-hexagon-runtime/expert && chmod 700 qx-expert &&
    ADSP_LIBRARY_PATH=$PWD ./qx-expert \
    /data/local/tmp/qwen4-hexagon-weights/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
    0 0 1 input.f16 output.f32'
```

The arguments after the trunk select the zero-based layer, expert, row count, input file, and output file. Each row has 2,048 little-endian FP16 input values and 2,048 FP32 output values.

For intermediate values, use `qx-expert` and its matching DSP module from `build/android-expert/`. Append an existing writable trace directory after the output filename. The command writes `gate.f32`, `up.f32`, and `swiglu.f32` there.

## Build and run the text graph

Fetch the [pinned Qwen4 vocabulary](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) from the project root. Git ignores this file. The Android binary and the Linux reference both check the same vocabulary.

```sh
tok=c93e56b88723044caa5fb44d752795e41f7a0cc8
vocab=tokenizer/assets/tiktoken.model
if [ ! -f "$vocab" ]; then
    curl -fL --retry 3 "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/$tok/tiktoken.model" -o "$vocab"
fi
printf '%s  %s\n' 0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315 "$vocab" | sha256sum -c -
```

Build the tokenizer with Rust 1.93.1 and its Android arm64 target. Cargo uses the locked dependencies. [Tokenizer build instructions](tokenizer/README.md)

```sh
rustup target add --toolchain 1.93.1 aarch64-linux-android
case "$(uname -s)" in
    Darwin) ndk_host=darwin-x86_64 ;;
    Linux) ndk_host=linux-x86_64 ;;
esac
ndk_bin="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/$ndk_host/bin"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ndk_bin/aarch64-linux-android31-clang"
cargo +1.93.1 build --release --locked --target aarch64-linux-android --manifest-path tokenizer/Cargo.toml
tools/build-android.sh full
```

For an existing Android tokenizer archive, run `tools/build-android.sh full /absolute/path/to/libqx_tokenizer.a`. The full build checks for all three graph sources and the archive before compilation.

The full build targets Android API 31 and cDSP v81. The context holds 4,096 tokens including the requested output. Prefill uses 32-row panels and tries to group each layer's experts across the whole prompt. If the larger slab allocation fails it retries with 2,048 rows. Eight reader threads service routed expert cache misses. Greedy decoding verifies DFlash2 drafts with the target. Only the fixed-count benchmark can run the target alone.

The cache budget uses `MemAvailable` less 2 GiB, rounded down in 40 MiB steps and clamped to 720–5,760 MiB. It starts at 2,040 MiB if the kernel does not report available memory. Generation has no setting for it. Only the fixed-count benchmark accepts a budget, as its last argument or through `--cache-mib` of the benchmark driver, so that two runs compare at one size.

The v5 runtime [divides the budget among layers](tests/model/throughput.md#expert-cache-calibration) according to measured reuse. If a mapping fails, it tries equal shares before reducing the total. Compare both `expert_cache_mib` and `split` in the logs.

Use `qx-run` and `libqx_rpc_skel.so` from the **same build**. The host and DSP exchange new message types, expert hints and prefix state. The example reuses an existing v5 pack. Otherwise, place the three Q2_K shards and the MTP file in `/data/local/tmp/qwen4-hexagon-weights/`. The converter checks the pinned source hashes, writes a new pack and verifies it against a fresh conversion. You can also [build it on a host](#export-the-device-weights).

```sh
adir=/data/local/tmp/hexpiston-v81
adb -t "$ANDROID_TRANSPORT_ID" shell mkdir -p "$adir"
adb -t "$ANDROID_TRANSPORT_ID" push build/android-full/qx-run build/android-full/qx-pack build/android-full/libqx_rpc_skel.so \
    tokenizer/assets/tiktoken.model "$adir/"
adb -t "$ANDROID_TRANSPORT_ID" shell 'cd /data/local/tmp/hexpiston-v81 && chmod 700 qx-run qx-pack &&
    w=/data/local/tmp/qwen4-hexagon-weights && s="$w/Qwen4-35B-A3B-Q2_K" &&
    pack="$w/Qwen4-35B-A3B-device-v5-q3k.qxpack" &&
    { test -f "$pack" || ./qx-pack build "$s-00001-of-00003.gguf" "$s-00002-of-00003.gguf" "$s-00003-of-00003.gguf" "$w/mtp-Qwen4-35B-A3B-Q4_0.gguf" "$pack"; } &&
    draft=$PWD/Qwen4-35B-A3B-DFlash2-Q4_K-v2.qxdf &&
    ADSP_LIBRARY_PATH=$PWD ./qx-run generate $pack $draft tiktoken.model 4096 32 8 "The capital of France is"'
```

The final arguments specify the required context and panel values, maximum new tokens, and raw prompt text. Normal generation stops at either end-of-sequence (EOS) token. The benchmark includes EOS IDs and continues through them. The first prediction follows prefill.

```text
qx-run benchmark PACK DRAFT_PACK|- TIKTOKEN_MODEL 4096 32 33 RAW_TEXT [CACHE_MIB]
```

Converting the four pinned sources on Linux produced a 25,869,839,232-byte pack with SHA-256 `6cd51471d4562d116d8e6525f9afe29b3086a7cecf05c672042f71e642a73174`. The dense v5 pack contains all 912 tensors. It keeps Q2_K gate and up projections, converts routed down projections from Q4_K to Q3_K, and stores them as 32-row tiles. It retains Q8_0 shared experts. Selected attention and GDN matrices use Q3_K, other eligible matrices use Q4_K, and the vocabulary head uses Q5_K. See `qxp_layout` in [weights/qx_pack.cpp](weights/qx_pack.cpp). These conversions can change predictions relative to the source GGUF. `qx-pack check` compares the entire pack against a fresh conversion.

### DFlash2 draft pack

The [published draft packs](https://huggingface.co/egavrin/HexPiston-Qwen4-35B-A3B/tree/3599b2cb214603c75dcf290d7d4646b69da05b7b) use the same five-layer model. The smaller pack quantizes its 45 transformer matrices to Q4_K and keeps feature projection and candidate selection in Q8_0. Norms and the convolution base kernels stay in FP32. The [OPPO measurements](tests/model/throughput.md#oppo-find-n6-measurements) use the smaller pack.

| File | Bytes | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-DFlash2-Q4_K-v2.qxdf` | 296,965,248 | `7587b40b64f8c69a0c107e793544dde9e51e87070700a0926cf56231c1606299` |
| `Qwen4-35B-A3B-DFlash2-Q8-v1.qxdf` | 420,172,928 | `e3a669c7bf594dc125c5971a3258260c3e34ff47af6fabde25be0b00c06a1406` |

Download on the host, verify the file and copy it into the remote directory containing the matched Android client and DSP library.

```sh
draft=Qwen4-35B-A3B-DFlash2-Q4_K-v2.qxdf
checksum=7587b40b64f8c69a0c107e793544dde9e51e87070700a0926cf56231c1606299
rev=3599b2cb214603c75dcf290d7d4646b69da05b7b
curl -fL --retry 3 "https://huggingface.co/egavrin/HexPiston-Qwen4-35B-A3B/resolve/$rev/$draft" -o "$draft" &&
printf '%s  %s\n' "$checksum" "$draft" | sha256sum -c - &&
adb -t "$ANDROID_TRANSPORT_ID" push "$draft" "$adir/"
```

To rebuild from the original [RadixArk BF16 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8), use Python 3.11+ and NumPy with a new output path. The converter checks the source digest. The runtime checks the pack before use.

```sh
src=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
curl -fL --retry 3 "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/$src/model.safetensors" -o draft.safetensors &&
python3 tools/pack-dflash.py --q4-k draft.safetensors rebuilt.qxdf &&
printf '%s  %s\n' 7587b40b64f8c69a0c107e793544dde9e51e87070700a0926cf56231c1606299 rebuilt.qxdf | sha256sum -c -
```

For the Q8_0 pack, omit `--q4-k` and use the second filename and checksum above.

`qx-run generate` takes the draft pack as its second argument and always uses speculative decoding. With `-` as the text, it loads the model, prints `ready` on standard error and then reads the prompt from standard input to its end. The reported times then count from the end of that input. The neural draft reads five intermediate target features and proposes up to five tokens after the anchor. The target verifies every proposal and emits only its own predictions. A mismatch commits the verified prefix or rewinds and replays the accepted input rows. A one-token tail uses ordinary decode.

When the last 24 tokens including the anchor match an earlier passage, the target can verify up to 24 rows at once. The earlier passage must contain the whole proposed continuation before the current position. A 12-token match can supply up to six rows. A six-token match can extend a short neural draft when the earlier passage agrees with the retained predictions, including at least the first one. Otherwise an uncertain first proposal triggers ordinary decode.

In stderr, `dflash_round` reports emitted tokens and `lookup=1` marks a history match. Zero draft rows mean the round skipped the draft network and still ran the target. `dflash_unavailable` reports a fallback if the head could not stay resident. Deploy `qx-run` and `libqx_rpc_skel.so` from the same build. The wider target reply changes the wire layout.

```sh
adb -t "$ANDROID_TRANSPORT_ID" shell 'cd /data/local/tmp/hexpiston-v81 &&
    export ADSP_LIBRARY_PATH=$PWD &&
    ./qx-run generate /data/local/tmp/qwen4-hexagon-weights/Qwen4-35B-A3B-device-v5-q3k.qxpack Qwen4-35B-A3B-DFlash2-Q4_K-v2.qxdf tiktoken.model 4096 32 64 "The capital of France is"'
```

The draft scores frequent tokens and vocabulary ranges seen in the recent context. Confidence determines how many proposals reach verification. The target scores its full vocabulary.

### OPPO benchmarking

Run from the checkout that built the deployed host and DSP, with the same tokenizer and v5 pack for each run. Use a new output directory every time. The runner checks the CPH2765 and SM8850 identifiers and records the binary hashes, revision, command, raw UTF-8 prompt, generated bytes, logs, timestamps and token IDs.

```bash
printf '%s' 'The capital of France is' > prompt.txt
common=(--transport "$ANDROID_TRANSPORT_ID" --remote "$adir"
        --pack /data/local/tmp/qwen4-hexagon-weights/Qwen4-35B-A3B-device-v5-q3k.qxpack
        --prompt prompt.txt --count 33)
python3 tests/model/oppo-bench.py "${common[@]}" --out evidence/target
python3 tests/model/oppo-bench.py "${common[@]}" --out evidence/draft \
    --draft "$adir/$draft" --golden evidence/target/result.json
```

The first prediction comes from prefill. Prefill speed divides the actual tokenized prompt length by `phase=prefill` wall time. Decode speed divides the remaining 32 predictions by the difference between the last and first prediction timestamps. This includes draft generation, verification, replay and storage waits. Startup and time to first prediction are separate. Repeat with short and long prompts, reporting their token counts and cache conditions. A run with `--golden` fails on any prompt or generated ID mismatch. An explicitly requested draft that falls back also fails the benchmark if there was room for a speculative step.

### Fixed weight windows

The runtime maps the non-routed weights into the cDSP in windows of at most 64 MiB. During the first ordinary prefill the host reads one window ahead in execution order. The DSP accepts a new window only at a matching weight request. MTP and an initial single-token forward load these weights synchronously. A window that the cDSP cannot map stops publication, and the remaining records use heap copies. Up to 64 windows cover the 32-bit cDSP address space. There is no other fixed-weight byte limit. Each window maps 128 bytes after its last record, because the HVX kernels can read up to 127 bytes past a record. Without this tail, the last Q8_0 record of a window gave a cDSP TLB miss in `dense_int_matmul`.

### Integer decode path

The integer decode kernels process up to six finite activation rows per group for the Q5_K vocabulary head, tiled Q8_0 and IQ4_XS matrices and tiled Q2_K, Q3_K and Q4_K projections. Verification and replay reuse each weight panel across as many as four groups. Aligned Q3_K projections unpack each code vector once for all 24 rows. F32 and BF16 kernels accumulate in float32. Prefill batches wider than six rows keep the HMX path for supported tiles. The integer and HMX paths can differ numerically. Use the same target path when checking draft acceptance.

`tests/model/q5-head-int.sh`, `tests/model/dense-int.sh`, `tests/model/k-int.sh`, `tests/model/k-tile.sh`, `tests/model/iq2-int.sh`, and `tests/model/float-dot.sh` check the kernels in the v81 simulator. They need `QX_TOOLS_ROOT` and Docker.

The v81 simulator provides kernel-level correctness and cycle counts. Compare end-to-end throughput on the phone with the benchmark above.

## Export the device weights

`qx-pack export PACK OUT_DIR` writes every tensor of a pack as the values that the device kernels use, for a PyTorch model of the original architecture. It needs only a C++17 compiler with `_Float16` on x86-64 (tested with GCC 14) or Clang on arm64, on Linux or macOS. Build it on a Linux x86-64 host from the repository root:

```bash
cc -std=c11 -O2 -Iinclude -c weights/q5_head.c -o /tmp/q5_head.o &&
c++ -std=c++17 -O2 -pthread -Iinclude weights/pack_cli.cpp weights/pack_export.cpp weights/qx_pack.cpp weights/qx_weights.cpp /tmp/q5_head.o -o qx-pack
s=Qwen4-35B-A3B-Q2_K
./qx-pack build $s-00001-of-00003.gguf $s-00002-of-00003.gguf $s-00003-of-00003.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf Qwen4-35B-A3B-device-v5-q3k.qxpack
./qx-pack export Qwen4-35B-A3B-device-v5-q3k.qxpack export
```

`qx-pack build` writes the same pack bytes on every host and compiler: the quantizers in `weights/k_quant.h` turn off fused multiply-add, and `tests/weights/pack-export.cpp` checks a golden SHA-256 of a synthetic pack. The pack integrity record covers only the header and the table. The manifest also records the SHA-256 of the whole pack file: compare it with `sha256sum` of the pack on the phone.

`OUT_DIR` must not exist. It receives `model-NNNNN-of-NNNNN.safetensors` shards of at most 4 GiB and then `manifest.json`. A tensor larger than 4 GiB (the 41 GB PLE table) gets a shard of its own. The manifest gives the pack version, variant, file SHA-256 and integrity record, and for each tensor its GGUF name, its PyTorch shape (the GGUF dims reversed), its stored kind, its dtype, its shard and the layout that the export undid. Routed experts are whole `[256, rows, columns]` tensors, as in the GGUF set. The pack holds no GGUF metadata. Read the architecture and the block count from the source GGUF set.

| Stored kind | Exported value | dtype |
| --- | --- | --- |
| Routed Q2_K and Q3_K tiles, tiled Q8_0, Q3_K and Q4_K tiles | tiles converted back to GGUF rows, then the reference decoder (`qx_q3_k_decode` for Q3_K) | F16 |
| Q5_K head | `qx_q5_head_decode`, then the reference decoder | F16 |
| `token_embd.weight` (Q8_0) | Q8_0 values rounded to BF16, as the runtime does before the DSP | BF16 |
| Other Q8_0, Q4_0 and IQ4_NL | `qx_weights_f32` (Q4_0 and IQ4_NL as the Q8_0 rows that the runtime reads) | F16 |
| F32 and BF16 | stored values | F32, BF16 |

F16 rounding changes a value by at most 2^-11 of its magnitude. The Q8_0 step is at least 2^-7 of the block maximum, so the rounding error stays at least 8 times below the Q8_0 quantization error, and further below for the K-quants. A value outside the F16 range or a stored kind that the exporter does not know stops the export. The full pack gives 56.4 G values, about 113 GB of output, and the export reads the pack once with bounded memory. With the pack (under 27.5 GB), the host needs about 150 GB of free space. `tests/weights/pack-export.cpp` and `tests/weights/export_check.py` check the export on a synthetic pack.
