#!/usr/bin/env python3
"""Check two v5 loopback runs against frozen predictions from the CPU baseline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ids(values):
    return digest(",".join(map(str, values)).encode("ascii"))


def check(directory, case, revision, mode):
    record = json.loads((directory / "result.json").read_bytes())
    expected = dict(passed=True, exit_code=0, revision=revision, mode=mode,
                    prompt_tokens=case["prompt_tokens"], decode_tokens=case["predictions"] - 1,
                    prompt_sha256=case["prompt_sha256"], output_sha256=case["stdout_sha256"])
    observed = {key: record[key] for key in expected}
    observed.update(prompt_ids=ids(record["prompt_ids"]), output_ids=ids(record["output_ids"]),
                    prompt=digest((directory / "prompt.txt").read_bytes()),
                    stdout=digest((directory / "stdout.bin").read_bytes()))
    expected.update(prompt_ids=case["prompt_ids_sha256"], output_ids=case["output_ids_sha256"],
                    prompt=case["prompt_sha256"], stdout=case["stdout_sha256"])
    for name, value in expected.items():
        if observed[name] != value:
            raise SystemExit(f"{directory} {name} expected {value}, got {observed[name]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2, help="the 16 short and three long prompt directories")
    args = parser.parse_args()
    refs = Path(__file__).resolve().parents[1] / "results"
    with (refs / "loopback-v5.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    cases = {row["case"]: row for row in records}
    if len(cases) != 19 or len(records) != len(cases):
        raise SystemExit("expected 19 unique master results")
    for row in records:
        row["prompt_tokens"] = int(row["prompt_tokens"])
        row["predictions"] = int(row["predictions"])
    files = (refs / "loopback-v5.sha256").read_text().splitlines()
    digests = {name: sha for sha, name in map(str.split, files)}
    target = {digests["target-v5.qxpack"], digests["tiktoken.model"]}
    drafts = {sha for name, sha in digests.items() if name.endswith(".qxdf")}
    builds = set()
    for run in args.runs:
        manifest = json.loads((run / "manifest.json").read_bytes())
        inputs = set(manifest["input_sha256"].values())
        if not manifest.get("passed") or not target <= inputs or len(drafts & inputs) != 1:
            raise SystemExit(f"{run} requires a passing run with the v5 target, tokenizer and a published draft")
        builds.add((manifest["revision"], (drafts & inputs).pop()))
        for folder in sorted(run.glob("[0-9][0-9]-*")):
            name = folder.name.split("-", 1)[1]
            if name not in cases:
                raise SystemExit(f"{folder} unexpected or repeated prompt")
            case = cases.pop(name)
            for mode in ("target", "draft"):
                check(folder / mode, case, manifest["revision"], mode)
    if cases or len(builds) != 1:
        raise SystemExit(f"expected one revision and draft, got {len(builds)} combinations, missing {sorted(cases)}")
    revision, draft = builds.pop()
    count = sum(c["predictions"] for c in records)
    print(f"PASS {revision} draft {draft} matched {len(records)} prompts and {count} predictions per mode")


if __name__ == "__main__":
    main()
