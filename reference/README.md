# Workstation reference

The reference runs on CPU. It reads the published GGUF files and uses the pinned Transformers eager text model. The device engine and its decoders have no role in this computation.

## Reproduce the fixtures

Use Python 3.12. Install the pinned Transformers source and the workstation dependencies in a virtual environment.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install 'torch==2.15.0' numpy requests 'transformers @ git+https://github.com/huggingface/transformers.git@99072df78023800debf516bf7f37b92ba39ebfeb'
python reference/generate.py --out tests/reference/fixtures --cache /tmp/qwen4-ranges
python tests/reference/check_fixtures.py tests/reference/fixtures
```

Set `--trunk FILE` and `--ple FILE` to use local shards. Each local reader checks the full SHA-256. With HTTP, the reader checks the Hub digest, HTTP status, returned byte interval, total length, and response length. HTTP verification trusts the pinned Hub and its redirect. A local range cache checks each saved range against its own digest.

The following commands run from the project root. Add the same optional local shard and cache arguments to each command.

```sh
python reference/eager.py --ids 9707 11 1917 0 --layers 4 --out tests/reference/fixtures/layers
python reference/eager.py --ids 9707 11 1917 0 --layers 4 --prompt-chunk-size 1 --out tests/reference/fixtures/incremental
python reference/eager.py --ids 9707 248044 1917 0 --layers 2 --capture 1 --out tests/reference/fixtures/eos
python reference/eager.py --ids 7734 264 12654 709 310 10562 1330 10300 11140 13 --new-tokens 8 --capture --out tests/reference/fixtures/english
python reference/eager.py --ids 51844 26125 7921 11 160202 0 220 108726 96003 99986 59720 102 9008 237 121 373 235 88995 119 378 52033 --new-tokens 8 --capture --out tests/reference/fixtures/unicode
```

English and Unicode use raw prompt IDs from the tokenizer fixtures. A generated stop ID terminates the run and remains in the output IDs. The generation configuration lists 248046 and 248044. PLE uses 248044 for sequence boundaries. An EOS token in a prompt resets PLE history for the next token.

## Binary interchange

All arrays use C order and little-endian storage. Each manifest gives array shapes, types and SHA-256 values. Entries under `blocks/` identify the source tensor and absolute byte offset. Each of the 14 formats has one packed block and its F32 output.

The real expert cases use layer 0, expert 0. Gate and up weights have shape `[512, 2048]`. Down weights have shape `[2048, 512]`. The expert fixtures round decoded weights and input to binary16. The reference computes each row sum, SwiGLU, and the final output in binary32. The output excludes routing and the shared expert. Cases use one and three tokens.

For graph fixtures, the reference decodes weights to binary32. It loads dense weights one layer at a time. It fetches packed weights for active experts and decodes each expert when the eager model indexes its weights. Each PLE token requests 16 rows from the Q8_0 table. The output projection reads 4,096 rows at a time.

`stepN.layerI.input` and `.output` have shape `[batch, tokens, 8192]`. The four HC streams occupy contiguous bands of 2048 features. HC outputs 0, 1 and 2 hold the mixed hidden vector, residual streams and injection weights. Router outputs 0, 1 and 2 hold all logits, eight selected weights and eight expert IDs. `ngram_embedding.input` holds actual row IDs. `conv_states` and `recurrent_states` use the Transformers cache layout. Indexed attention captures keys, values, group indices, compressed keys, and the compression tail. The manifest records each exact shape. `stepN.logits.f32` stores all 248,320 logits at the last position.

## Source and layout

- The graph uses the pinned implementation of `Qwen4MoeTextDecoderLayer`, its expert loop, PLE hash, cache, rotary embedding and output mixer. The runner checks the source file digest. [Transformers implementation](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
- The model and tokenizer release fixes text configuration, tokenizer assets and generation stop IDs. [Model revision](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
- The release contains the IQ2_S trunk and separate Q8_0 PLE table. `shards.py` records their exact names, lengths and digests. [GGUF revision](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed)
- The NumPy decoder evaluates the ONNX mathematical rules. The file `codebooks.json` contains the six normative IQ tables. The accompanying notices cover those tables. [ONNX specification at the pinned revision](https://github.com/onnx/onnx/blob/c81433bcfd2605873c4f306c91b3178b96baae0e/docs/DequantizePacked.md)

GGUF dimensions appear in reverse order in the eager weight tensors. GDN restores the value-head order from `[2,16,D]` to `[16,2,D]`. This applies to V/Z, V convolution channels, beta, alpha, A, dt, and the output columns. The GGUF projection order is Q, K, V, Z. The gate projection uses beta, then alpha. HC uses 256 down rows, then four injection rows. QSA joins the stored indexer Q and K projections. Eager RMSNorm uses stored weight minus one. The gated GDN norm uses the stored weight directly. GDN restores A_log with `log(-stored_A)`.

Run the complete saved-output check after both 40-layer runs finish.

```sh
python tests/reference/check_fixtures.py tests/reference/fixtures --full
```

The check compares 14 fixed reference hashes, expert shapes, numerical outputs, and every saved graph array digest. It compares cached layers and final states against joint prefill. It also checks the scalar PLE hash after EOS and the argmax for every saved full vocabulary vector. The 12 quantized block hashes come from the pinned ONNX scalar specification. F32 and BF16 hashes use the exact little-endian bit layout.

## HMX precision diagnostic

`prefill_precision.py` runs one short prompt through the same pinned eager model. The `hmx` option rounds projection operands and results to binary16 around F32 matrix products. This includes the shared and routed experts, the HC mixers and the vocabulary head. The down projection rounds its SwiGLU input to binary16. The QSA cache stores post-rotary keys and projected values at binary16 precision. F32 covers the router, the shared routing gate and other vector operations. The workstation uses CPU reductions. The DSP can use a different reduction order.

The `f32` option records the same checkpoints at full precision. Each mode saves all router IDs, the last prompt residual at each layer, the final mixed vector and all logits. Use a separate output directory for each run.

```sh
python reference/prefill_precision.py --precision hmx --prompt-manifest tests/reference/fixtures/english/manifest.json --trunk "$TRUNK" --cache /tmp/qwen4-ranges --out tests/reference/fixtures/hmx-english
python reference/prefill_precision.py --precision f32 --prompt-manifest tests/reference/fixtures/english/manifest.json --trunk "$TRUNK" --cache /tmp/qwen4-ranges --out tests/reference/fixtures/f32-english-diagnostic
cmp tests/reference/fixtures/f32-english-diagnostic/step0.logits.f32 tests/reference/fixtures/english/step0.logits.f32
```

Run the layer 0 diagnostic to compare individual operators on the ten-token English prompt.

```sh
python reference/layer0_trace.py --trunk "$TRUNK" --prompt-manifest tests/reference/fixtures/english/manifest.json --out tests/reference/fixtures/hmx-english-layer0
```

The manifest identifies all 41 arrays, their exact shapes and SHA-256 values. The ten-token residual contains 8192 values per token. GDN uses Transformers value-head order in these arrays. `gdn.conv_silu` contains post-convolution activations. `gdn.before_norm` contains the recurrent output before the gated norm. Router tensors include all 256 unbiased logits, all 256 softmax probabilities, eight normalized routing weights and eight expert IDs per token. The released router has no additive expert bias.
