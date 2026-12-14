#!/usr/bin/env python3
"""Record a fixed-count, real-device qx-run benchmark. No model or device setup."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def capture(log, count):
    def field(pattern):
        matches = re.findall(pattern, log, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"expected one {pattern!r} record, got {len(matches)}")
        return matches[0]

    prompt = list(map(int, field(r"^prompt_ids=([0-9,]+)\s*$").split(",")))
    startup = float(field(r"^model_open_s=[\d.]+ startup_s=([\d.]+)\s*$"))
    prefill = float(field(r"^phase=prefill step=0 wall_s=([\d.]+) "))
    rows = re.findall(r"^generated\[(\d+)\]=(\d+) elapsed_s=([\d.]+)", log, re.MULTILINE)
    if [int(i) for i, _, _ in rows] != list(range(count)):
        raise ValueError(f"expected {count} consecutive IDs, got {len(rows)}")
    ids = [int(i) for _, i, _ in rows]
    if len(prompt) + count > 4096 or max(prompt + ids) >= 248320:
        raise ValueError("invalid context length or token ID")
    times = [float(t) for _, _, t in rows]
    # Several committed IDs can legitimately share a timestamp.
    if (not all(map(math.isfinite, [startup, prefill, *times])) or prefill <= 0
            or times[0] < startup or any(t < s for s, t in zip(times, times[1:]))):
        raise ValueError("invalid phone timestamps")
    # ID 0 belongs to prefill. Include verification, rejected drafts, I/O and logging
    # between it and the final committed prediction in the measured decode interval.
    seconds = times[-1] - times[0]
    if count > 1 and seconds <= 0:
        raise ValueError("empty decode interval")
    metrics = {}
    caches = re.findall(r"^expert_cache_mib=(\d+) ", log, re.MULTILINE)
    if caches:
        metrics["cache_mib"] = int(field(r"^expert_cache_mib=(\d+) "))
    if re.search(r"^expert_cache_mib=.* split=", log, re.MULTILINE):
        metrics["cache_split"] = field(r"^expert_cache_mib=.* split=(profiled|equal)\s*$")
    # The original OPPO runtime logs only the budget of each decode step.
    budgets = {int(x) for x in re.findall(r"^expert_cache_pos=\d+ budget_bytes=(\d+) ", log, re.MULTILINE)}
    if budgets:
        budget = budgets.pop()
        if budgets or budget % (1 << 20) or metrics.setdefault("cache_mib", budget >> 20) != budget >> 20:
            raise ValueError("inconsistent expert cache allocation")
    reads = re.findall(r"^resident_profile .*? routed_source_bytes=(\d+)", log, re.MULTILINE)
    if reads:
        metrics["decode_expert_bytes"] = sum(map(int, reads))
    return dict(prompt_ids=prompt, prompt_tokens=len(prompt), startup_s=startup, prefill_s=prefill,
                prefill_tps=len(prompt) / prefill, first_prediction_s=times[0],
                output_ids=ids, decode_tokens=count - 1,
                decode_s=seconds, decode_tps=(count - 1) / seconds if seconds else None, **metrics)


def draft_stats(log, result, fixed=False, full_head=False):
    """Account for every verification and the optional single-token tail."""
    total = result["decode_tokens"]
    if "dflash_unavailable" in log:
        raise ValueError("draft was requested but unavailable")
    rows = verified = accepted = emitted = vocabulary = rounds = target_logits = anchors = 0
    lookups = skipped = 0
    wide = re.search(r"^draft=dflash2_\w+ max_verify_rows=24$", log, re.MULTILINE)
    for line in log.splitlines():
        if not line.startswith("dflash_round "):
            continue
        fields = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)(?= |$)", line)}
        try:
            base, proposed, n, used, chosen, prefix, replay, size, vocab = (
                fields[k] for k in ("base", "proposed", "verified", "emitted", "accepted_draft",
                                    "prefix_commit", "replay_rows", "draft_rows", "draft_vocab"))
        except KeyError as e:
            raise ValueError(f"incomplete verification record: {line}") from e
        # Only an independent history lookup can fill more than one group.
        limit = min(24 if wide and not size and n > 6 else 6, total - emitted)
        lookup = fields.get("lookup", 0)
        if (base != result["prompt_tokens"] + emitted or limit < 2
                or not 1 <= n <= limit or proposed != n - 1 or not 1 <= used <= n
                or fields.get("anchor_only", 0) != int(n == 1)
                or chosen != used - 1 or (fixed and n != limit)
                or lookup not in (0, 1) or (lookup and n != limit)):
            raise ValueError(f"invalid verification record: {line}")
        if size == 0 and lookup and vocab == 0:
            skipped += 1
        elif (size != limit or not 68096 <= vocab <= 248320 or (vocab - 2560) % 8192
              or (full_head and vocab != 248320)):
            raise ValueError(f"invalid draft work: {line}")
        lookups += lookup
        if (prefix, replay) not in ([(0, 0)] if used == n else [(1, 0), (0, used)]):
            raise ValueError(f"invalid prefix commit: {line}")
        # Older recordings predate suffix pruning and scored every row.
        work = fields.get("target_logits", n * 248320)
        if not used * 248320 <= work <= n * 248320:
            raise ValueError(f"invalid target vocabulary work: {line}")
        anchors += int(n == 1)
        target_logits += work
        rows += size
        verified += n
        accepted += chosen
        emitted += used
        vocabulary += vocab
        rounds += 1
    if total - emitted not in (0, 1):
        raise ValueError(f"draft rounds accounted for {emitted} of {total} decode steps")
    return dict(draft_rounds=rounds, draft_rows=rows, draft_proposals=verified-rounds,
                verified_rows=verified, draft_accepted=accepted, draft_vocab_rows=vocabulary,
                target_logits=target_logits, anchor_only=anchors, single_tail=total-emitted,
                lookup_rounds=lookups, lookup_only=skipped)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adb", default=os.environ.get("ADB", "adb"))
    ap.add_argument("--transport", required=True, type=int)
    ap.add_argument("--remote", required=True, help="directory containing the matching executable, skel and tokenizer")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--cache-mib", type=int, help="routed expert budget in MiB, from 720 to 5760 in steps of 40")
    ap.add_argument("--draft", help="remote QXDFL2 draft pack (Q8_0 v1 or Q4_K v2)")
    ap.add_argument("--prompt", required=True, type=Path, help="raw UTF-8 file, including any trailing newline")
    ap.add_argument("--count", type=int, default=33, help="total predictions, including the one from prefill")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--revision", help="git revision of the deployed pair, defaults to HEAD")
    ap.add_argument("--golden", type=Path, help="compare prompt and output IDs and bytes to an earlier result.json")
    args = ap.parse_args()
    if not 1 <= args.count <= 4095:
        ap.error("--count must be between 1 and 4095")
    if args.cache_mib is not None and (not 720 <= args.cache_mib <= 5760 or args.cache_mib % 40):
        ap.error("--cache-mib must be a multiple of 40 from 720 to 5760")
    adb = [args.adb, "-t", str(args.transport)]
    model = run(*adb, "shell", "getprop ro.product.model")
    if model != "CPH2765" or run(*adb, "shell", "getprop ro.soc.model") != "SM8850":
        sys.exit(f"expected the OPPO CPH2765 / SM8850, found {model}")
    prompt = args.prompt.read_bytes()
    cwd = shlex.quote(args.remote)
    draft = f"export QX_DFLASH_PACK={shlex.quote(args.draft)} && " if args.draft else ""
    cache = f"export QX_EXPERT_CACHE_MIB={args.cache_mib} && " if args.cache_mib else ""
    command = (f"cd {cwd} && export ADSP_LIBRARY_PATH=$PWD && {draft}{cache}exec " +
               shlex.join(["./qx-run", "benchmark", args.pack, "tiktoken.model",
                           "4096", "32", str(args.count), prompt.decode("utf-8")]))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "prompt.txt").write_bytes(prompt)
    (args.out / "run.sh").write_text(command + "\n")
    result = dict(revision=run("git", "rev-parse", "--verify", (args.revision or "HEAD") + "^{commit}"),
                  model=model, command=command, driver=shlex.join(sys.argv), passed=False,
                  expected=dict(predictions=args.count, decode_tps=30, prefill_tps=500,
                                cache_mib=args.cache_mib,
                                golden=str(args.golden) if args.golden else None),
                  prompt_sha256=hashlib.sha256(prompt).hexdigest(),
                  binaries=run(*adb, "shell", f"cd {cwd} && sha256sum qx-run libqx_rpc_skel.so tiktoken.model"),
                  pack_info=run(*adb, "shell", "stat -c %s " + shlex.quote(args.pack) +
                                " && head -c 120 " + shlex.quote(args.pack) + " | sha256sum"),
                  started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if args.draft:
        result["draft_sha256"] = run(*adb, "shell", "sha256sum " + shlex.quote(args.draft)).split()[0]
    report = args.out / "result.json"
    report.write_text(json.dumps(result, indent=2) + "\n")
    start = time.monotonic()
    with (args.out / "stdout.bin").open("wb") as out, (args.out / "stderr.log").open("wb") as err:
        # Avoid Android's short adb command-line limit on long prompts.
        p = subprocess.run([*adb, "shell", "-T", "sh"], input=(command + "\n").encode(), stdout=out, stderr=err)
    result.update(exit_code=p.returncode, host_wall_s=time.monotonic() - start,
                  output_sha256=hashlib.sha256((args.out / "stdout.bin").read_bytes()).hexdigest())
    try:
        if p.returncode:
            sys.exit(f"qx-run failed ({p.returncode}), see {args.out}/stderr.log")
        log = (args.out / "stderr.log").read_text()
        result.update(capture(log, args.count))
        if args.cache_mib and result.get("cache_mib") != args.cache_mib:
            sys.exit(f"requested {args.cache_mib} MiB cache, observed {result.get('cache_mib')} MiB")
        if args.draft:
            result.update(draft_stats(log, result))
        result["meets_prefill_target"] = result["prefill_tps"] >= 500
        result["meets_decode_target"] = (result["decode_tps"] >= 30
                                          if result["decode_tokens"] else None)
        if args.golden:
            expected = json.loads(args.golden.read_text())
            if not expected.get("passed", True) or expected.get("exit_code") != 0:
                sys.exit(f"failed or incomplete golden run in {args.golden}")
            if "output_sha256" not in expected:
                expected["output_sha256"] = hashlib.sha256(args.golden.with_name("stdout.bin").read_bytes()).hexdigest()
            result["matches_golden"] = all(result[k] == expected[k] for k in
                                           ("prompt_ids", "output_ids", "prompt_sha256", "output_sha256"))
            if not result["matches_golden"]:
                sys.exit(f"token or byte mismatch against {args.golden}")
        result["passed"] = True
    finally:
        report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k.endswith(("_tps", "_tokens", "_s"))}))


if __name__ == "__main__":
    main()
