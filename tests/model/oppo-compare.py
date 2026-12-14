#!/usr/bin/env python3
"""Compare three predeployed OPPO configurations on the same fixed prompts."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "8738cd4ce2faf0475d8ab71b2089c96e9e5ed5e9"
MODES = ("baseline", "target", "draft")


def snapshot(adb):
    command = ("dumpsys battery | grep -E 'level:|temperature:|powered:'; "
               "dumpsys thermalservice | grep -Ei 'thermal status|mStatus|throttling'")
    p = subprocess.run([*adb, "shell", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.stdout or b"Battery and thermal data unavailable\n"


def compare(cases):
    base, target, draft = (cases[k] for k in MODES)
    if base.get("cache_mib") != 2040:
        raise ValueError("the baseline did not report its fixed 2,040 MiB expert cache")
    for item in (base, draft):
        for key in ("prompt_ids", "prompt_sha256", "pack_info"):
            if item[key] != target[key]:
                raise ValueError(f"different inputs for {key}")
        if item["binaries"].splitlines()[-1] != target["binaries"].splitlines()[-1]:
            raise ValueError("different tokenizers")
    if draft["binaries"] != target["binaries"] or draft.get("cache_split") != target.get("cache_split"):
        raise ValueError("draft and target differ in executable, DSP module or cache allocation")
    if base["binaries"] == target["binaries"]:
        raise ValueError("baseline and candidate have identical binaries")

    def matches(other):
        return all(other[k] == target[k] for k in ("output_ids", "output_sha256"))

    return dict(matches_target=matches(draft), matches_baseline=matches(base),
                equal_budget=base["cache_mib"] == target["cache_mib"],
                speedup={k: {metric: cases[k][metric] / base[metric]
                             for metric in ("decode_tps", "prefill_tps")} for k in ("target", "draft")})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adb", default=os.environ.get("ADB", "adb"))
    ap.add_argument("--transport", type=int, required=True)
    ap.add_argument("--baseline", required=True, help="remote directory for " + BASE[:7])
    ap.add_argument("--candidate", required=True, help="remote directory for the candidate pair")
    ap.add_argument("--revision", default="HEAD", help="candidate git revision")
    ap.add_argument("--pack", required=True, help="remote v5 pack")
    ap.add_argument("--draft", required=True, help="remote QXDFL2 draft pack (Q8_0 v1 or Q4_K v2)")
    ap.add_argument("--cache-mib", type=int, default=2040, help="candidate budget, defaults to baseline size")
    ap.add_argument("--count", type=int, default=33)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--lengths", type=int, nargs="+", choices=(77, 1224, 3340), default=[77, 1224, 3340])
    ap.add_argument("--out", type=Path, required=True, help="new local evidence directory")
    args = ap.parse_args()
    if (args.repeat < 1 or not 2 <= args.count <= 4096 - max(args.lengths)
            or len(set(args.lengths)) != len(args.lengths)):
        ap.error("use a positive repeat count, unique lengths and at least two predictions within context")
    if not 720 <= args.cache_mib <= 5760 or args.cache_mib % 40:
        ap.error("cache budget must be 720..5760 MiB in steps of 40")
    if args.baseline == args.candidate:
        ap.error("deploy the baseline and candidate in different directories")
    args.out.mkdir(parents=True, exist_ok=False)
    report = args.out / "comparison.json"
    prompt_dir = args.out / "prompts"
    adb = [args.adb, "-t", str(args.transport)]
    record = dict(command=shlex.join(sys.argv), passed=False, runs=[], comparisons=[],
                  expected="Candidate and draft agree on all prompt and output IDs and bytes.",
                  targets=dict(decode_tps=30, prefill_tps=500))

    def save():
        report.write_text(json.dumps(record, indent=2) + "\n")

    save()
    subprocess.run([sys.executable, HERE / "throughput-prompts.py", prompt_dir], check=True)
    for rep in range(args.repeat):
        for length in args.lengths:
            cases = {}
            for mode in (MODES if rep % 2 == 0 else MODES[::-1]):
                path = args.out / f"r{rep + 1}-p{length}-{mode}"
                prompt = prompt_dir / f"p{length}.txt"
                cmd = [sys.executable, HERE / "oppo-bench.py", "--adb", args.adb,
                       "--transport", str(args.transport), "--pack", args.pack, "--out", path,
                       "--count", str(args.count), "--prompt", prompt]
                if mode == "baseline":
                    cmd += ["--remote", args.baseline, "--revision", BASE]
                else:
                    cmd += ["--remote", args.candidate, "--revision", args.revision,
                            "--cache-mib", str(args.cache_mib)]
                if mode == "draft":
                    cmd += ["--draft", args.draft]
                print(path.name, flush=True)
                row = dict(path=path.name, mode=mode, repeat=rep + 1, prompt_tokens=length, passed=False)
                record["runs"].append(row)
                save()
                before = snapshot(adb)
                p = subprocess.run(cmd)
                if path.is_dir():
                    (path / "before.txt").write_bytes(before)
                    (path / "after.txt").write_bytes(snapshot(adb))
                p.check_returncode()
                r = cases[mode] = json.loads((path / "result.json").read_text())
                if not r["passed"] or r["prompt_tokens"] != length:
                    raise ValueError(f"{path.name} failed or used a different prompt length")
                for k in ("revision", "cache_mib", "cache_split", "prefill_tps", "decode_tps",
                          "meets_prefill_target", "meets_decode_target", "first_prediction_s"):
                    row[k] = r.get(k)
                row["passed"] = True
                save()
            pair = dict(repeat=rep + 1, prompt_tokens=length, **compare(cases))
            record["comparisons"].append(pair)
            save()
            if not pair["matches_target"]:
                raise ValueError(f"verification changed the output for p{length} on repeat {rep + 1}")
    record["passed"] = True
    save()
    print(report)


if __name__ == "__main__":
    main()
