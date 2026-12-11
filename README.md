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

The full build uses ARM64 Android API 31 and cDSP v81. It fixes context at 4,096 tokens, prefill panels at 32 rows, and slabs at up to 2,048 tokens. It uses greedy generation with block-40 MTP width two, mapped expert staging, and a 2,048 MiB routed expert cache. Eight reader threads read cache misses from the pack with direct I/O, and prefill expert reads fill the cache. It uses packed Q8_0 dense weights and head, BF16 token embedding rows rounded from the Q8_0 embedding, VTCM for single-row expert scratch, and HVX for gated delta recurrence.

After prefill installs the resident cDSP plan, the plan verifies two or three rows with the full Q8_0 head. If verification accepts only a prefix, the plan replays that prefix. If the output or context limit leaves one row, the runtime uses ordinary decode.

Place the three Q2_K shards and the MTP file in `/data/local/tmp/qwen4-hexagon-weights/`. `qx-pack build` verifies their pinned hashes and writes one device pack (format v4). `qx-run` reads only the pack and the tokenizer. Use `qx-run`, `qx-pack` and the DSP module from the same build.

```sh
adir=/data/local/tmp/qwen4-hexagon-runtime
adb -t "$ANDROID_TRANSPORT_ID" shell mkdir -p "$adir"
adb -t "$ANDROID_TRANSPORT_ID" push build/android-full/qx-run build/android-full/qx-pack build/android-full/libqx_rpc_skel.so \
    tokenizer/assets/tiktoken.model "$adir/"
adb -t "$ANDROID_TRANSPORT_ID" shell 'cd /data/local/tmp/qwen4-hexagon-runtime && chmod 700 qx-run qx-pack &&
    w=/data/local/tmp/qwen4-hexagon-weights && s="$w/Qwen4-35B-A3B-Q2_K" &&
    pack="$w/Qwen4-35B-A3B-device-v5-q3k.qxpack" &&
    ./qx-pack build $s-00001-of-00003.gguf $s-00002-of-00003.gguf $s-00003-of-00003.gguf $w/mtp-Qwen4-35B-A3B-Q4_0.gguf $pack &&
    ADSP_LIBRARY_PATH=$PWD ./qx-run generate $pack tiktoken.model 4096 32 8 "The capital of France is"'
```

The final arguments specify the required context and panel values, maximum new tokens, and raw prompt text. Normal generation stops at either end-of-sequence (EOS) token. The benchmark includes EOS IDs and continues through them. The first prediction follows prefill.

```text
qx-run benchmark PACK TIKTOKEN_MODEL 4096 32 33 RAW_TEXT
```

The pack holds all 912 tensors in set order with one SHA-256 integrity record. Routed Q2_K and Q4_K projections and the Q8_0 shared expert keep their source values as 32-row tiles (`include/qx_k_panel.h`). The other Q8_0 projections become Q4_K tiles and the head becomes Q5_K, so the text can differ from the source GGUF set. Open rejects a pack older than v4. `qx-pack check` compares a pack with a fresh conversion of the sources.

### Fixed weight windows

The runtime maps the non-routed weights into the cDSP in windows of at most 64 MiB. A window that the cDSP cannot map stops publication, and the remaining records use heap copies. Up to 64 windows cover the 32-bit cDSP address space. There is no other fixed-weight byte limit. Each window maps 128 bytes after its last record, because the HVX kernels can read up to 127 bytes past a record. Without this tail, the last Q8_0 record of a window gave a cDSP TLB miss in `dense_int_matmul`.

### Integer decode path

A matrix command with one to six activation rows does not use HMX for these weights: the Q5_K vocabulary head, versioned Q8_0 and IQ4_XS matrices, the tiled Q2_K and Q4_K routed experts, and raw Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S, F32 and BF16 matrices. A tiled expert that the integer path declines (more than six rows or a non-finite row) is converted back to GGUF rows for the HMX path. This includes the expert projections with these types. The quantized kernels multiply the weight codes by two 8-bit passes of each activation row. The F32 and BF16 kernel uses float32 dot products. Each kernel reads the weights one time for all rows, on the worker threads. The output is not bit-equal to the HMX path. For the quantized weights, a non-finite activation row uses the HMX path.

`tests/model/q5-head-int.sh`, `tests/model/dense-int.sh`, `tests/model/k-int.sh`, `tests/model/k-tile.sh`, `tests/model/iq2-int.sh`, and `tests/model/float-dot.sh` check the kernels in the v81 simulator. They need `QX_TOOLS_ROOT` and Docker.

On the OPPO CPH2765, one decode step with one row took 6.70 s with this path and 14.27 s with the HMX path, with equal output text for a five-prediction benchmark. Prefill does not change.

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
