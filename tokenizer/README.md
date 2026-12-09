# Qwen4 raw tokenizer

The C API in `include/qx_tokenizer.h` accepts a UTF-8 segment and returns token IDs.
Pass `allow_special=0` for raw text and `1` for a segment that contains explicit control markers.
Encoding adds no chat template, BOS, or EOS. Decode each output ID to bytes, concatenate the bytes, then interpret UTF-8.
Stop generation on either `248046` or `248044`, as specified in the released `generation_config.json`.

Qwen4 uses the OpenAI tiktoken core. This crate uses upstream version 0.14.0 at commit `4e71bbe0c078468e00fefbf94b39849389f346e5`.
Cargo locks the Rust dependencies. The tokenizer loads only the 4,827,458-byte `assets/tiktoken.model` file.
It checks SHA-256 `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` before it constructs the tokenizer.
The Qwen release supplies the vocabulary and control names under Apache-2.0. See `assets/LICENSE`.
OpenAI distributes tiktoken under MIT. See `LICENSE-tiktoken`.
[Qwen4 release](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
[tiktoken source](https://github.com/openai/tiktoken/tree/4e71bbe0c078468e00fefbf94b39849389f346e5).

Run these commands from the project root. Use Rust 1.93.1 and a C++17 compiler.

## Linux and macOS

```sh
cargo build --release --locked --manifest-path tokenizer/Cargo.toml
c++ -std=c++17 -Iinclude tests/tokenizer/check.cpp \
  tokenizer/target/release/libqx_tokenizer.a -ldl -lpthread -lm -o /tmp/qx-check
/tmp/qx-check tokenizer/assets/tiktoken.model
```

## Android ARM64

Set `ANDROID_NDK_ROOT` to the Android NDK r28c installation (28.2.13676358).
The build requires the Rust `aarch64-linux-android` standard library.
Install it in the chosen Rust toolchain with `rustup target add aarch64-linux-android`.
Use the following commands on a Linux or macOS build host.

```sh
case "$(uname -s)" in
  Darwin) ndk_host=darwin-x86_64 ;;
  Linux) ndk_host=linux-x86_64 ;;
esac
ndk_bin="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/$ndk_host/bin"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ndk_bin/aarch64-linux-android28-clang"
cargo build --release --locked --target aarch64-linux-android --manifest-path tokenizer/Cargo.toml
"$ndk_bin/aarch64-linux-android28-clang++" -std=c++17 -static-libstdc++ -Iinclude \
  tests/tokenizer/check.cpp tokenizer/target/aarch64-linux-android/release/libqx_tokenizer.a \
  -ldl -lm -o /tmp/qx-check-android
```

Link the same archive into the Android CLI and provide the vocabulary path to `qx_tokenizer_open`.
The fixture executable accepts the vocabulary path as its only argument.

## Reference fixtures

The generator calls the released Python `Qwen4Tokenizer.tokenize_segment` on fixed English, multilingual, whitespace, and control-marker inputs.
It downloads three files from the pinned Qwen revision and uses the bundled vocabulary.
Regenerate the fixtures and compare them byte for byte.

```sh
uv run --python 3.12 --script tests/tokenizer/reference.py > /tmp/qx-golden.inc
cmp tests/tokenizer/golden.inc /tmp/qx-golden.inc
```
