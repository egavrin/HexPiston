"""Parse a complete adaptive run, including the anchor-only step and tail."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench", Path(__file__).parents[1] / "model/oppo-bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

# Budget 7. The first proposal is uncertain. The next round verifies a
# full prefix, then one proposal is rejected. The final token has no draft.
log = """dflash_round base=77 proposed=0 verified=1 accepted_draft=0 emitted=1 prefix_commit=0 replay_rows=0 draft_rows=6 draft_vocab=76288 target_logits=248320 anchor_only=1
dflash_round base=78 proposed=3 verified=4 accepted_draft=3 emitted=4 prefix_commit=0 replay_rows=0 draft_rows=6 draft_vocab=76288 target_logits=993280
dflash_round base=82 proposed=1 verified=2 accepted_draft=0 emitted=1 prefix_commit=1 replay_rows=0 draft_rows=2 draft_vocab=76288 target_logits=249344
"""
result = dict(prompt_tokens=77, decode_tokens=7)
record = bench.draft_stats(log, result, False, False)
assert record == dict(draft_rounds=3, draft_rows=14, draft_proposals=4, verified_rows=7,
                      draft_accepted=3, draft_vocab_rows=228864, target_logits=1490944,
                      anchor_only=1, single_tail=1)
for before, after in [("anchor_only=1", ""), ("anchor_only=1", "anchor_only=2"),
                      ("target_logits=993280", "target_logits=993280 anchor_only=1"),
                      ("verified=1", "verified=0"), ("proposed=0", "proposed=1"),
                      ("base=78", "base=77"), ("prefix_commit=0", "prefix_commit=1"),
                      ("target_logits=248320", "target_logits=248321"), ("draft_rows=6", "draft_rows=1"),
                      ("emitted=1", "emitted=2"), ("accepted_draft=0", "accepted_draft=1"),
                      ("replay_rows=0", "replay_rows=1"), ("draft_vocab=76288", "draft_vocab=0"),
                      ("", "")]:
    try:
        bench.draft_stats(log.replace(before, after, 1), result, not before, False)
    except ValueError:
        continue
    raise AssertionError((before, after))
print("PASS adaptive anchor, verified prefix, rejection, tail and malformed records")
