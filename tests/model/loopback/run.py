#!/usr/bin/env python3
"""Build a Linux CPU loopback and compare every draft prediction with the target."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("oppo_bench", HERE.parent / "oppo-bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def run(args, binary, prompt, out, mode, golden, revision):
    out.mkdir()
    (out / "prompt.txt").write_bytes(prompt)
    cmd = [str(binary), "benchmark", str(args.pack), str(args.tokenizer),
           "4096", "32", str(args.count), prompt.decode("utf-8")]
    settings = dict(OMP_NUM_THREADS=str(args.threads), OMP_WAIT_POLICY="ACTIVE",
                    QX_EXPERT_CACHE_MIB=str(args.cache_mib))
    if args.target_routes:
        settings["QX_LOOPBACK_ROUTES"] = str(out / "routes.txt")
    fixed = mode == "fixed"
    full = fixed or mode == "full"
    if mode != "target":
        settings.update(QX_DFLASH_PACK=str(args.draft), QX_DFLASH_FIXED=str(int(fixed)),
                        QX_DFLASH_FULL_HEAD=str(int(full)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("QX_")}
    record = dict(revision=revision, mode=mode, command=shlex.join(cmd), environment=settings,
                  expected=dict(predictions=args.count, match=golden["mode"] if golden else None),
                  prompt_sha256=hashlib.sha256(prompt).hexdigest(), passed=False)
    report = out / "result.json"
    save(report, record)
    print(f"{out.name} on {out.parent.name}", flush=True)
    try:
        with (out / "stdout.bin").open("wb") as stdout, (out / "stderr.log").open("wb") as stderr:
            p = subprocess.run(cmd, cwd=ROOT, env={**env, **settings}, stdout=stdout, stderr=stderr)
        record["exit_code"] = p.returncode
        p.check_returncode()
        log = (out / "stderr.log").read_text()
        result = bench.capture(log, args.count)
        for key in ("prompt_tokens", "prompt_ids", "output_ids", "decode_tokens", "decode_expert_bytes",
                    "cache_mib"):
            if key in result:
                record[key] = result[key]
        record["output_sha256"] = digest(out / "stdout.bin")
        if args.target_routes:
            record["routes_sha256"] = digest(out / "routes.txt")
        if mode != "target":
            record.update(bench.draft_stats(log, result, fixed, full))
        if golden:
            for field in ("prompt_ids", "output_ids", "output_sha256", "cache_mib"):
                if record[field] != golden[field]:
                    raise ValueError(f"{field} differs from target")
        record["passed"] = True
    except Exception as exc:
        record["error"] = str(exc)
        raise
    finally:
        save(report, record)
    print(f"PASS {mode} prompt={result['prompt_tokens']} predictions={len(result['output_ids'])}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "tokenizer", "tokenizer-lib", "out"):
        parser.add_argument("--" + name, required=True, type=lambda p: Path(p).resolve())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--draft", type=lambda p: Path(p).resolve())
    mode.add_argument("--target-routes", action="store_true",
                      help="only run the target and record expert IDs to calibrate the cache")
    parser.add_argument("--prompt", action="append", required=True, type=Path,
                        help="UTF-8 file, repeat for additional prompts")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--count", type=int, default=33)
    parser.add_argument("--cache-mib", type=int, default=4480)
    parser.add_argument("--compare", action="store_true",
                        help="also test fixed verification and a full draft vocabulary")
    args = parser.parse_args()
    if args.compare and args.target_routes:
        parser.error("--compare needs --draft")
    if not 1 <= args.count <= 4095 or args.threads < 1:
        parser.error("use 1..4095 predictions and at least one thread")
    if not 720 <= args.cache_mib <= 5760 or args.cache_mib % 40:
        parser.error("use 720..5760 MiB, in steps of 40")
    args.out.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    metadata = dict(revision=revision, driver=shlex.join(sys.argv), cwd=str(Path.cwd()),
                    platform=platform.platform(), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    input_sha256={str(p): digest(p) for p in
                                  (args.pack, args.draft, args.tokenizer, args.tokenizer_lib) if p},
                    purpose="CPU graph correctness and logical reads only. No phone timing.",
                    expected="Every prompt ID, output ID and output byte matches target-only greedy decoding.")
    if args.target_routes:
        metadata["expected"] = "Target-only greedy decoding with one trace of expert requests per prompt."
    manifest = args.out / "manifest.json"
    save(manifest, metadata)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "qx-loopback"
        with (args.out / "build.log").open("wb") as log:
            subprocess.run(["bash", HERE / "build.sh", args.tokenizer_lib, binary], cwd=ROOT, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        metadata["binary_sha256"] = digest(binary)
        save(manifest, metadata)
        for i, path in enumerate(args.prompt):
            folder = args.out / f"{i:02d}-{path.stem}"
            folder.mkdir()
            prompt = path.read_bytes()
            golden = run(args, binary, prompt, folder / "target", "target", None, revision)
            if args.target_routes:
                continue
            for mode in (("fixed", "full", "draft") if args.compare else ("draft",)):
                run(args, binary, prompt, folder / mode, mode, golden, revision)
    metadata["passed"] = True
    save(manifest, metadata)


if __name__ == "__main__":
    main()
