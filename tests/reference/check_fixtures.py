"""Check the real-weight fixture contract after running the reference CLI."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main(root, full=False):
    blocks = json.loads((root / "blocks/manifest.json").read_text())
    assert len({b["format"] for b in blocks["blocks"]}) == 14
    gold = json.loads(Path(__file__).with_name("onnx-golden.json").read_text())
    for block in blocks["blocks"]:
        expected = root / "blocks" / block["decoded"]
        assert expected.stat().st_size == block["count"] * 4
        assert hashlib.sha256(expected.read_bytes()).hexdigest() == block["decoded_sha256"] == gold[block["format"]]
        packed = root / "blocks" / block["encoded"]
        assert hashlib.sha256(packed.read_bytes()).hexdigest() == block["encoded_sha256"]
    arrays = {}
    for count in (1, 3):
        case = root / f"expert-{count}"
        manifest = json.loads((case / "manifest.json").read_text())
        for name, spec in manifest["arrays"].items():
            data = (case / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == spec["sha256"]
            value = np.frombuffer(data, spec["dtype"]).reshape(spec["shape"])
            assert np.isfinite(value).all() and value.any(), name
            arrays[count, name] = value
        assert arrays[count, "output.f32"].shape == (count, 2048)
        gate, up = (arrays[count, name] for name in ("gate.f32", "up.f32"))
        np.testing.assert_allclose(gate / (1 + np.exp(-gate)) * up, arrays[count, "swiglu.f32"], atol=1e-6)
    for count, name in arrays:
        np.testing.assert_allclose(arrays[1, name][0], arrays[count, name][0], rtol=2e-5, atol=1e-5)
    if full:
        check_models(root)
    print("PASS 14 real formats, expert-0 with 1 and 3 tokens, finite nonzero arrays, checksums, SwiGLU, prefix agreement")


def check_models(root):
    def arrays(case):
        path = root / case
        manifest = json.loads((path / "manifest.json").read_text())
        result = {}
        for name, info in manifest["arrays"].items():
            data = (path / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == info["sha256"], name
            result[name] = np.frombuffer(data, info["dtype"]).reshape(info["shape"])
            assert np.isfinite(result[name]).all(), name
        return manifest, result

    _, prefill = arrays("layers")
    _, incremental = arrays("incremental")
    for layer in (0, 1, 3):
        prefix = f".layer{layer}.output.f32"
        sequential = np.concatenate([incremental[f"step{i}" + prefix] for i in range(4)], axis=1)
        np.testing.assert_allclose(prefill["step0" + prefix], sequential, rtol=2e-5, atol=1e-5)
    for name in prefill:
        if any(s in name for s in ("conv_states", "recurrent_states", "compressed_states",
                                   "compression_tails", ".keys.f32", ".values.f32")):
            np.testing.assert_allclose(prefill[name], incremental[name.replace("step0", "step3")],
                                       rtol=5e-5, atol=1e-4)

    _, eos = arrays("eos")
    rows = eos["step0.layer1.ple.ple_embedding.ngram_embedding.input.i64"][0]
    # The published PLE integer metadata and independent scalar arithmetic define each expected row.
    mult = [23703573157769, 20109073645365, 8052911324071]
    sizes = [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
             10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
    offsets = np.cumsum([0] + sizes[:-1])
    for position, (current, previous, older) in ((2, (1917,248044,248044)), (3, (0,1917,248044))):
        pair = current * mult[0] ^ previous * mult[1]
        triple = pair ^ older * mult[2]
        expected = [offsets[i] + (pair if i < 8 else triple) % size for i, size in enumerate(sizes)]
        np.testing.assert_array_equal(rows[position], expected)
    for case in ("english", "unicode"):
        manifest, logits = arrays(case)
        ids = manifest["generated_ids"]
        assert manifest["layers"] == 40
        assert len(ids) == 8 or ids[-1] in (248046, 248044)
        assert not any(t in (248046,248044) for t in ids[:-1])
        for i, token in enumerate(ids):
            row = logits[f"step{i}.logits.f32"]
            assert row.shape == (1,1,248320) and int(row.argmax()) == token
        print(f"PASS {case} 40-layer logits and greedy IDs {ids}")
    print("PASS cached decode vs prefill for layers 0,1,3 and 16 PLE row IDs after EOS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true", help="Also check all layer and 40-layer greedy fixtures.")
    options = parser.parse_args()
    main(options.root, options.full)
