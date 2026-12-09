# HexPiston

HexPiston is an experimental open-source runtime for running large language models locally on Qualcomm Hexagon NPUs. It starts with Qwen4-35B-A3B on the OPPO Find N6. The idea is to tune the compute kernels, weight layout, and expert streaming together for one model and one chip, then measure what that buys us in speed and memory on a real phone.

The Android arm64 host reads GGUF weights and calls a custom v81 compute DSP module through FastRPC. The module uses the Hexagon Matrix Extensions (HMX) for matrix products. The expert target runs one selected expert. The full target adds the tokenizer and the 40-layer text graph.

## Weights

Use revision `5ad37d0645bfce69cab202c1077fad1243e25bed` of `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`. The PLE sidecar supplies n-gram embeddings. [File manifest](weights/manifest.json)

| File in the release | Bytes | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | 13,386,391,840 | `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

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

For intermediate values, use `qx-expert` and its matching DSP module from `build/android-diagnostic/`. Append an existing writable trace directory after the output filename. The command writes `gate.f32`, `up.f32`, and `swiglu.f32` there.

## Build and run the text graph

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

The full build uses ARM64 Android API 31 and cDSP v81. It fixes context at 4,096 tokens, prefill panels at 32 rows, and slabs at up to 2,048 tokens. It uses greedy generation with legacy block-40 MTP width two, mapped expert staging, and a 1,024 MiB routed expert cache. It enables packed Q8_0 and IQ4_XS dense weights, the packed Q5_K head, `QX_DENSE_Q8_HF_FAST`, `QX_MOE_VTCM_PIPELINE`, and `QX_GDN_HVX_ENABLE`.

Place both GGUF files and the expert pack in `/data/local/tmp/qwen4-hexagon-weights/`. Use `qx-run` and its DSP module from the same build. Before timing, run `qx-run verify` to check the pinned GGUF hashes and `qx-pack check` to compare pack records with the trunk.

```sh
adir=/data/local/tmp/qwen4-hexagon-runtime
adb -t "$ANDROID_TRANSPORT_ID" shell mkdir -p "$adir"
adb -t "$ANDROID_TRANSPORT_ID" push build/android-full/qx-run build/android-full/qx-pack build/android-full/libqx_rpc_skel.so \
    tokenizer/assets/tiktoken.model "$adir/"
adb -t "$ANDROID_TRANSPORT_ID" shell 'cd /data/local/tmp/qwen4-hexagon-runtime && chmod 700 qx-run qx-pack &&
    w=/data/local/tmp/qwen4-hexagon-weights &&
    trunk="$w/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" &&
    ple="$w/Qwen4-35B-A3B-ngram-Q8_0.gguf" &&
    pack="$w/Qwen4-35B-A3B-GSQ-RCO-experts.qxpack" &&
    ./qx-run verify "$trunk" "$ple" > verified-shards.log &&
    ./qx-pack check "$trunk" "$pack" > verified-pack.log &&
    ADSP_LIBRARY_PATH=$PWD QX_EXPERT_PACK="$pack" \
        ./qx-run generate "$trunk" "$ple" tiktoken.model 4096 32 8 "The capital of France is"'
```

The final arguments specify the required context and panel values, maximum new tokens, and raw prompt text. Normal generation stops at either end-of-sequence (EOS) token. The benchmark reports `mode=fixed-count-benchmark` and `mtp_width=2`. It includes EOS IDs and continues through them. The first prediction follows prefill.

```text
QX_EXPERT_PACK=VERIFIED_PACK qx-run benchmark VERIFIED_TRUNK VERIFIED_PLE TIKTOKEN_MODEL 4096 32 33 RAW_TEXT
```

`qx-pack build VERIFIED_TRUNK EXPERT_PACK` writes lossless expert records. Both production commands require `QX_EXPERT_PACK` and use the original GGUF trunk and Q8_0 Engram shard.

## Diagnostic text graph

Run `tools/build-android.sh diagnostic [ANDROID_TOKENIZER_ARCHIVE]` for ordinary greedy generation, full logits, layer traces, MTP width experiments, and `qx-hmx-check` fault tests. This target writes to `build/android-diagnostic/`. Use its matched `qx-run` and `libqx_rpc_skel.so` pair. Its DSP defaults match the production kernels and support explicit build overrides.

For compact prompts longer than 32 tokens, the runtime processes a slab one layer at a time. A `CHUNK` from 1 to 32 selects the inner panel size with slabs of up to 2,048 tokens. A `CHUNK` from 33 to 2,048 selects the slab size with 32-token inner panels. Set `QX_PREFILL_SLAB=0` to measure the original panel schedule.

Set `QX_MTP_WIDTH` to `2`, `3`, or `4` to test embedded block 40 drafting with target verification. Ordinary greedy decode is the default. Each `mtp_round` reports how many draft IDs the target accepted, how many IDs it emitted, and how many input rows it replayed. Compare emitted IDs and elapsed time with the same runtime and `QX_MTP_WIDTH` unset.

Use `QX_MTP_MAP_STAGING=1` to stage expert reads in mapped memory. Use `QX_COMPACT=0` to exercise the expanded full-logit path. A diagnostic `generate` call accepts an optional final directory for a prefill trace.

For an inclusive layer range, supply little-endian token IDs. Use `-` for the real token embedding or supply 8,192 FP32 values per input token. For layer diagnostics, supply an existing writable trace directory as the last argument.

```text
qx-run layer TRUNK PLE FIRST_LAYER LAST_LAYER CHUNK IDS.u32 HYPER_IN.f32|- HYPER_OUT.f32 [TRACE_DIR]
```
