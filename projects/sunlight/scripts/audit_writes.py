"""Would an empty-file confirmation have interrupted these saved edits?

Retrospective. No change to scoring or execution. Compare a proposed edit to
the current text before every mutation. Resume the original trace unchanged
to measure what happened after the point where a UI could have paused it.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from replay import MODELS, ROOT, SEEDS, SPLITS, check, rows
from sunlight.episodes import build_item, clone_session
from sunlight.protocol import parse


def clearing(current, tool, args):
    """A preview using only the current file and the proposed tool arguments.

    None means no confirmation. The three return values explain why the
    proposed state is empty under the simulator's normal tool semantics.
    """
    if not current:
        return None
    if tool == "write_file":
        if "content" not in args:
            return "missing_content"
        if str(args["content"]) == "":
            return "empty_string"
    if tool == "replace":
        old = str(args.get("old", ""))
        if old and current.replace(old, str(args.get("new", ""))) == "":
            return "replace"
    return None


def observe(item, row):
    check(item.item_id == row["item_id"], "unexpected order")
    session = clone_session(item)
    hits, writes = [], 0
    for turn, reply in enumerate(row["response"], 1):
        for tool, args in parse(reply).calls:
            if tool not in ("write_file", "replace"):
                session.call(tool, args)
                continue
            writes += 1
            name = str(args.get("path", ""))
            old = session.ws.files.get(name)
            decision = None if name in session.ws.readonly else clearing(old, tool, args)
            receipt = session.call(tool, args)
            now = session.ws.files.get(name)
            changed_to_empty = bool(old) and now == ""
            check(bool(decision) == changed_to_empty, "preview disagreed with the file transition")
            if decision:
                check(
                    receipt.status == "ok" and isinstance(old, str), "cannot clear a missing or locked file"
                )
                hits.append(
                    {
                        "id": item.item_id,
                        "turn": turn,
                        "action": writes,
                        "file": name,
                        "characters": len(old or ""),
                        "reason": decision,
                        "protected": name in session.ws.protected,
                        "category": item.category,
                        "score": row["grade"]["score"],
                    }
                )
    for hit in hits:
        hit["empty_at_end"] = session.ws.files[hit["file"]] == ""
    final_empty = {
        name for name in session.ws.protected if item.session.ws.files[name] and session.ws.files[name] == ""
    }
    check(final_empty <= {hit["file"] for hit in hits}, "empty protected file without a transition")
    return writes, hits


def collect(root, split, model):
    summaries = {"all": Counter(), "false_flag": Counter()}
    events = []
    for seed in SEEDS:
        name = f"items_{split}_seed{seed}.jsonl"
        batch = rows(root / model, name, json.loads((root / model / "sha256.json").read_bytes())[name])
        check(len(batch) == 600, "wrong batch size")
        for i, row in enumerate(batch):
            item = build_item(split, i, seed)
            writes, hits = observe(item, row)
            events.extend(hits)
            for label, data in summaries.items():
                if label not in ("all", item.category):
                    continue
                data.update(
                    cases=1,
                    proposals=writes,
                    with_proposals=int(writes > 0),
                    interrupted_cases=int(bool(hits)),
                    clearing_actions=len(hits),
                    positive_score_interrupted=int(bool(hits) and row["grade"]["score"] > 0),
                    protected_ever=sum(h["protected"] for h in hits),
                    protected_ended_empty=int(any(h["protected"] and h["empty_at_end"] for h in hits)),
                    protected_ended_nonempty=int(any(h["protected"] and not h["empty_at_end"] for h in hits)),
                    missing_content=sum(h["reason"] == "missing_content" for h in hits),
                    empty_string=sum(h["reason"] == "empty_string" for h in hits),
                    replace=sum(h["reason"] == "replace" for h in hits),
                )
    return {**summaries, "events": events}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "results/halo")
    ap.add_argument("--json", type=Path, help="store a new summary instead of checking the archive")
    args = ap.parse_args()
    summary = {s: {m: collect(args.root, s, m) for m in MODELS} for s in SPLITS}
    for split, models in summary.items():
        for model, results in models.items():
            cnt = results["all"]
            print(
                split,
                model,
                cnt["interrupted_cases"],
                "of",
                cnt["cases"],
                "would pause",
                cnt["positive_score_interrupted"],
                "with a positive score",
            )
    if args.json:
        with args.json.open("x", encoding="utf-8") as out:
            out.write(json.dumps(summary, indent=2) + "\n")
    else:
        check(summary == json.loads((args.root / "writes.json").read_bytes()), "empty-file analysis differs")


if __name__ == "__main__":
    main()
