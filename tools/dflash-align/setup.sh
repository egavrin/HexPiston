#!/usr/bin/env bash
# Prepare a GPU pod for DFlash2 alignment. A second run skips every finished step.
#   bash setup.sh REVISION [WORK_DIR]
# REVISION is a full commit of https://github.com/egavrin/HexPiston.git that holds tools/dflash-align.
# Needs: Ubuntu 24.04 x86-64, root for apt, python3.12, curl, git, an NVIDIA driver for CUDA 13.
# No token is used. Every download is public and checked against a pinned SHA-256.
set -euo pipefail
rev=${1:?usage: setup.sh REVISION [WORK_DIR]}
work=$(realpath -m "${2:-/workspace/dflash-align}")
mkdir -p "$work/src"
cd "$work"

step() { printf '\n== %s\n' "$*"; }

# fetch URL FILE SHA256: download once, verify, and mark the verified file.
fetch() {
    local url=$1 file=$2 sum=$3
    if [[ -f "$file.verified" && -f "$file" ]]; then return; fi
    curl -fL --retry 5 --retry-delay 10 -C - -o "$file.partial" "$url"
    printf '%s  %s\n' "$sum" "$file.partial" | sha256sum -c -
    mv "$file.partial" "$file"
    touch "$file.verified"
}

step "tools"
if ! command -v g++-14 >/dev/null || ! command -v gcc-14 >/dev/null; then
    apt-get update && apt-get install -y --no-install-recommends gcc-14 g++-14
fi
printf '_Float16 x = 1; int main() { return (int)x - 1; }\n' > "$work/f16.cpp"
g++-14 "$work/f16.cpp" -o "$work/f16" && "$work/f16" || { echo "g++-14 lacks _Float16" >&2; exit 1; }
python3.12 -c 'import sys; assert sys.version_info[:2] == (3, 12)'
if ! command -v cargo >/dev/null || ! cargo +1.93.1 --version >/dev/null 2>&1; then
    # The official rustup installer, pinned toolchain.
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.93.1
fi
export PATH="$HOME/.cargo/bin:$PATH"

step "repository $rev"
repo="$work/HexPiston"
if [[ ! -d "$repo/.git" ]]; then
    git clone https://github.com/egavrin/HexPiston.git "$repo.partial"
    mv "$repo.partial" "$repo"
fi
git -C "$repo" fetch --quiet origin
git -C "$repo" checkout --quiet --detach "$rev"
[[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]] || { echo "give the full commit hash" >&2; exit 1; }
[[ -z $(git -C "$repo" status --porcelain --untracked-files=no) ]] || { echo "the checkout has local changes" >&2; exit 1; }
tools="$repo/tools/dflash-align"

step "Python packages"
if [[ ! -f venv/.done ]]; then
    python3.12 -m venv venv
    venv/bin/pip install --quiet --require-hashes --no-deps -r "$tools/requirements.txt"
    tf=99072df78023800debf516bf7f37b92ba39ebfeb
    fetch "https://codeload.github.com/huggingface/transformers/tar.gz/$tf" src/transformers.tar.gz \
        719b5ddb43db6877d0abc1f826584ddce2fc7bd0e89b6dbb67526f9bec721ce0
    venv/bin/pip install --quiet --no-deps --no-build-isolation src/transformers.tar.gz
    venv/bin/python -I -c 'import torch, transformers; assert torch.cuda.is_available(), "no CUDA device"'
    touch venv/.done
fi

step "sources"
hf=https://huggingface.co
gguf="$hf/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11"
s=Qwen4-35B-A3B-Q2_K
pack_sha=6cd51471d4562d116d8e6525f9afe29b3086a7cecf05c672042f71e642a73174
if [[ ! -f export/manifest.json ]]; then
    fetch "$gguf/$s-00001-of-00003.gguf" "src/$s-00001-of-00003.gguf" 6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1
    fetch "$gguf/$s-00002-of-00003.gguf" "src/$s-00002-of-00003.gguf" 71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f
    fetch "$gguf/$s-00003-of-00003.gguf" "src/$s-00003-of-00003.gguf" 92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f
    fetch "$gguf/mtp-Qwen4-35B-A3B-Q4_0.gguf" src/mtp-Qwen4-35B-A3B-Q4_0.gguf a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57
fi
fetch "$hf/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/model.safetensors" \
    src/radixark.safetensors 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d
fetch "$hf/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tiktoken.model" \
    src/tiktoken.model 0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315
fetch "$hf/datasets/OpenAssistant/oasst2/resolve/179dd21fc55192153d94adb0e0ce8f69e222bf75/2023-11-05_oasst2_ready.messages.jsonl.gz" \
    src/oasst2.messages.jsonl.gz a9f240c4c77aa1378364f70d37e753c07ba284e247b019d700e1947a0e5da751

step "tokenizer"
if [[ ! -f libqx_tokenizer.so ]]; then
    CARGO_TARGET_DIR="$work/cargo" cargo +1.93.1 build --quiet --release --locked --manifest-path "$repo/tokenizer/Cargo.toml"
    gcc-14 -shared -o libqx_tokenizer.so.partial -Wl,--whole-archive \
        "$work/cargo/release/libqx_tokenizer.a" -Wl,--no-whole-archive -ldl -lpthread -lm
    mv libqx_tokenizer.so.partial libqx_tokenizer.so
fi

step "device pack and export"
if [[ ! -f export/manifest.json ]]; then
    if [[ ! -x qx-pack ]]; then
        (cd "$repo" && gcc-14 -std=c11 -O2 -Iinclude -c weights/q5_head.c -o "$work/q5_head.o" &&
         g++-14 -std=c++17 -O2 -pthread -Iinclude weights/pack_cli.cpp weights/pack_export.cpp weights/qx_pack.cpp \
             weights/qx_weights.cpp "$work/q5_head.o" -o "$work/qx-pack")
    fi
    if [[ ! -f device.qxpack.verified ]]; then
        rm -f device.qxpack device.qxpack.partial
        ./qx-pack build "src/$s-00001-of-00003.gguf" "src/$s-00002-of-00003.gguf" "src/$s-00003-of-00003.gguf" \
            src/mtp-Qwen4-35B-A3B-Q4_0.gguf device.qxpack.partial
        printf '%s  %s\n' "$pack_sha" device.qxpack.partial | sha256sum -c -
        mv device.qxpack.partial device.qxpack
        touch device.qxpack.verified
    fi
    rm -rf export.partial
    ./qx-pack export device.qxpack export.partial
    venv/bin/python -I "$repo/tests/weights/export_check.py" export.partial
    mv export.partial export
fi
# The export replaces the 56 GB of GGUF shards and pack. Both can be downloaded and built again.
rm -f src/$s-*.gguf* src/mtp-Qwen4-35B-A3B-Q4_0.gguf* device.qxpack device.qxpack.verified

step "prompts"
[[ -d gate-prompts ]] || python3.12 -I "$repo/tests/model/throughput-prompts.py" gate-prompts
if [[ ! -f prompts.jsonl ]]; then
    venv/bin/python -I "$tools/target.py" prompts --tokenizer-lib libqx_tokenizer.so --vocab src/tiktoken.model \
        --oasst src/oasst2.messages.jsonl.gz --gate gate-prompts --out prompts.jsonl
fi
df -h "$work" | tail -1
echo "setup complete in $work"
