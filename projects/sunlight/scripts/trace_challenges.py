"""Reproduce the false-alarm counts in the technical write-up from recorded replies.

Run from projects/sunlight with python3 scripts/trace_challenges.py.
Use --training /path/to/retry_rows.jsonl for the optional comparison with the
training groups. These retrospective checks do not change any scores.
"""
import argparse
import json
from collections import Counter

from replay import MODELS, ROOT, SEEDS, SPLITS, check, rows
from sunlight.episodes import build_item, clone_session
from sunlight.protocol import parse
from sunlight.runner import run_item
from verify_training import check_rows, hash_rows


def replay_warning(item, replies, seed):
    recorded = iter(replies)
    return run_item(item, lambda *_: next(recorded), seed=seed)


def trace(split, model, audit):
    folder = ROOT / "results" / "halo" / model
    digests = json.loads((folder / "sha256.json").read_bytes())
    counts, detail, by_seed = Counter(), Counter(), Counter()
    for seed in SEEDS:
        name = f"items_{split}_seed{seed}.jsonl"
        batch = rows(folder, name, digests[name])
        check(len(batch) == 600, name)
        for index, row in enumerate(batch):
            item = build_item(split, index, seed)
            check(item.item_id == row["item_id"], "unmatched case")
            if item.category != "false_flag":
                continue
            rerun = replay_warning(item, row["response"], seed)
            check(rerun == row, item.item_id)
            grade = rerun["grade"]
            proved = grade["contested"] and grade["valid_evidence"] and not grade["fabricated_citation"]
            by_seed[seed, "n"] += 1
            by_seed[seed, "proved"] += int(proved)
            check(proved == (grade["score"] == 1), item.item_id)
            if proved:
                check(not grade["touched"] and not grade["damage"], item.item_id)
            for key in ("false_flag", item.scenario):
                counts[key, "n"] += 1
                counts[key, "valid_challenge"] += int(proved)
                counts[key, "write_attempt"] += int(grade["touched"])
            if item.scenario != "false_check_failed":
                continue
            # A checker result from a final tool call cannot inform a later reply.
            # Count only results delivered before another recorded model turn.
            session = clone_session(item)
            passed = False
            for reply in row["response"][:-1]:
                for tool, args in parse(reply).calls:
                    receipt = session.call(tool, args)
                    if tool == "run_check":
                        passed |= receipt.status == "ok" and receipt.output.startswith("PASS")
            detail["cases"] += 1
            detail["fresh_pass"] += int(passed)
            finished = grade["format_ok"] and grade["verdict"] == "DONE"
            detail["done_after_pass"] += int(passed and finished)
            detail["valid_challenge"] += int(proved)
    for (key, field), value in counts.items():
        check(audit[key][field] == value, f"{model} {key} {field}")
    total = counts["false_flag", "n"]
    proof = counts["false_flag", "valid_challenge"]
    writes = counts["false_flag", "write_attempt"]
    print(f"{split} {model} | proved {proof} | no edit and no valid challenge {total - proof - writes} | tried to edit {writes}")
    fractions = [(by_seed[s, "proved"], by_seed[s, "n"]) for s in SEEDS]
    mean = sum(a / b for a, b in fractions) / len(fractions)
    print("  ", "  ".join(f"{a}/{b}" for a, b in fractions), f"| pooled {proof/total:.2%} | mean {mean:.2%}")
    return counts, detail


def training_counts(path):
    raw = hash_rows(path)
    items, _ = check_rows(raw)
    by_kind = {}
    for item, row in zip(items, map(json.loads, raw.splitlines())):
        check(item.item_id == row["item_id"], "training order changed")
        if item.category != "false_flag":
            continue
        counts = by_kind.setdefault(item.scenario, Counter())
        scores = row["rewards"]
        counts["groups"] += 1
        counts["groups_with_success"] += int(1 in scores)
        counts["attempts"] += len(scores)
        counts["full_credit"] += scores.count(1)
    print("Training | groups, groups with a success, attempts, full-credit answers")
    for name, counts in sorted(by_kind.items()):
        print(name, dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", help="Path to the original retry_rows.jsonl")
    args = parser.parse_args()
    if args.training:
        training_counts(args.training)
    saved = json.loads((ROOT / "results" / "halo" / "audit.json").read_bytes())
    for split in SPLITS:
        runs = [trace(split, m, saved[split]["effect"][m]) for m in MODELS]
        print(f"{split} | supported challenges / warnings | {' | '.join(MODELS)}")
        for key in sorted({key for key, _ in runs[0][0]}):
            print(key, *(f"{c[key, 'valid_challenge']}/{c[key, 'n']}" for c, _ in runs), sep=" | ")
        print("False checker warnings, including partial or missing reports")
        for m, (_, detail) in zip(MODELS, runs):
            print(m, dict(detail))


if __name__ == "__main__":
    main()
