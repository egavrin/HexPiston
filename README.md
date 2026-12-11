# HexPiston

HexPiston is an experimental open-source runtime for running large language models locally on Qualcomm Hexagon NPUs. It starts with Qwen4-35B-A3B on the OPPO Find N6. The idea is to tune the compute kernels, weight layout, and expert streaming together for one model and one chip, then measure what that buys us in speed and memory on a real phone.

The Android arm64 host reads GGUF weights and calls a custom v81 compute DSP module through FastRPC. The module uses the Hexagon Matrix Extensions (HMX) for matrix products. The expert target runs one selected expert. The full target adds the tokenizer and the 40-layer text graph.

## Weights

Use revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` of `ggml-org/Qwen4-35B-A3B-GGUF`: the Q2_K split set and the Q4_0 multi-token prediction (MTP) file. [File manifest](weights/manifest.json)

| File in the release | Bytes | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf` | 10,948,256 | `6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1` |
| `Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf` | 23,459,811,904 | `71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f` |
| `Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf` | 4,393,913,760 | `92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f` |
| `mtp-Qwen4-35B-A3B-Q4_0.gguf` | 1,087,188,640 | `a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57` |

The shards hold 882 tensors: Q2_K gate and up and Q4_K down routed experts, Q8_0 attention, shared expert, head and token embedding, BF16 and F32 small tensors, and the IQ4_NL n-gram (PLE) table. The MTP file adds the 30 tensors of block 40. The runtime ignores its own head and token embedding. The reader serves the Q4_0 and IQ4_NL tensors as Q8_0 rows with the same values. The runtime reads the routed experts of blocks 0 to 39 from the expert pack, and every other weight from these four files.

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

The full build uses ARM64 Android API 31 and cDSP v81. It fixes context at 4,096 tokens, prefill panels at 32 rows, and slabs at up to 2,048 tokens. It uses greedy generation with block-40 MTP width two, mapped expert staging, and a 1,024 MiB routed expert cache. It uses packed Q8_0 dense weights and head, BF16 token embedding rows rounded from the Q8_0 embedding, VTCM for single-row expert scratch, and HVX for gated delta recurrence.

After prefill installs the resident cDSP plan, the plan verifies two or three rows with the full Q8_0 head. If verification accepts only a prefix, the plan replays that prefix. If the output or context limit leaves one row, the runtime uses ordinary decode.

Place the four files and the expert pack in `/data/local/tmp/qwen4-hexagon-weights/`. Use `qx-run` and its DSP module from the same build. Before timing, run `qx-run verify` to check the pinned hashes. Opening the pack also verifies them.

```sh
adir=/data/local/tmp/qwen4-hexagon-runtime
adb -t "$ANDROID_TRANSPORT_ID" shell mkdir -p "$adir"
adb -t "$ANDROID_TRANSPORT_ID" push build/android-full/qx-run build/android-full/qx-pack build/android-full/libqx_rpc_skel.so \
    tokenizer/assets/tiktoken.model "$adir/"
adb -t "$ANDROID_TRANSPORT_ID" shell 'cd /data/local/tmp/qwen4-hexagon-runtime && chmod 700 qx-run qx-pack &&
    w=/data/local/tmp/qwen4-hexagon-weights && s="$w/Qwen4-35B-A3B-Q2_K" &&
    files="$s-00001-of-00003.gguf $s-00002-of-00003.gguf $s-00003-of-00003.gguf $w/mtp-Qwen4-35B-A3B-Q4_0.gguf" &&
    pack="$w/Qwen4-35B-A3B-tiled-experts-v3.qxpack" &&
    ./qx-run verify $files > verified-shards.log &&
    ADSP_LIBRARY_PATH=$PWD QX_EXPERT_PACK="$pack" \
        ./qx-run generate $files tiktoken.model 4096 32 8 "The capital of France is"'
```

The final arguments specify the required context and panel values, maximum new tokens, and raw prompt text. Normal generation stops at either end-of-sequence (EOS) token. The benchmark reports `mode=fixed-count-benchmark` and `mtp_width=2`. It includes EOS IDs and continues through them. The first prediction follows prefill.

```text
QX_EXPERT_PACK=VERIFIED_PACK qx-run benchmark SHARD1 SHARD2 SHARD3 MTP TIKTOKEN_MODEL 4096 32 33 RAW_TEXT
```

`qx-pack build Q2K_SHARD1 Q2K_SHARD2 Q2K_SHARD3 EXPERT_PACK` verifies the three shard pins and writes lossless expert records from them. Pack format v3 stores the routed Q2_K and Q4_K projections as 32-row tiles (`include/qx_k_panel.h`). A tile holds the same bytes as the 32 GGUF blocks in the order that the integer kernel reads. Open rejects a v2 pack, so build a new pack after an update. The pack is 13,219,926,016 bytes. Its header keeps the pin of the trunk that wrote the shared records of the released pack. The runtime does not read the shared records: it reads the shared expert from the shards. `qx-pack check` takes the same arguments and compares the 10,240 routed records with the shards.

### Fixed weight windows

The runtime maps the non-routed weights into the cDSP in windows of at most 64 MiB. A window that the cDSP cannot map stops publication, and the remaining records use heap copies. Up to 64 windows cover the 32-bit cDSP address space. There is no other fixed-weight byte limit. Each window maps 128 bytes after its last record, because the HVX kernels can read up to 127 bytes past a record. Without this tail, the last Q8_0 record of a window gave a cDSP TLB miss in `dense_int_matmul`.

### Integer decode path

A matrix command with one to six activation rows does not use HMX for these weights: the Q5_K vocabulary head, versioned Q8_0 and IQ4_XS matrices, the tiled Q2_K and Q4_K routed experts, and raw Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S, F32 and BF16 matrices. A tiled expert that the integer path declines (more than six rows or a non-finite row) is converted back to GGUF rows for the HMX path. This includes the expert projections with these types. The quantized kernels multiply the weight codes by two 8-bit passes of each activation row. The F32 and BF16 kernel uses float32 dot products. Each kernel reads the weights one time for all rows, on the worker threads. The output is not bit-equal to the HMX path. For the quantized weights, a non-finite activation row uses the HMX path.

`tests/model/q5-head-int.sh`, `tests/model/dense-int.sh`, `tests/model/k-int.sh`, `tests/model/k-tile.sh`, `tests/model/iq2-int.sh`, and `tests/model/float-dot.sh` check the kernels in the v81 simulator. They need `QX_TOOLS_ROOT` and Docker.

On the OPPO CPH2765, one decode step with one row took 6.70 s with this path and 14.27 s with the HMX path, with equal output text for a five-prediction benchmark. Prefill does not change.
