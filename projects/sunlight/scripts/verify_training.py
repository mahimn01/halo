#!/usr/bin/env python3
"""Validate the exact training file offline. Rebuild the prompts, observations and rewards."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paired_probe import pairs  # noqa: E402
from sunlight.dedup import overlap_report  # noqa: E402
from sunlight.episodes import build_item  # noqa: E402
from sunlight.runner import run_item  # noqa: E402
from sunlight.world import HELDOUT_FAMILIES, TRAIN_FAMILIES, build_workspace  # noqa: E402

DATA_SHA256 = "cc5035cdad883c5d18afeb54ff936d489609e8fb26db56f2a4769d2e34362f35"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hash_rows(path):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DATA_SHA256, "Expected the unmodified step-784 training file")
    return raw


def starting_files(files):
    # Exclude metadata, task and other labels. Check the bytes/names of starting files alone.
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def check_rows(raw):
    items, counts = {}, Counter()
    attempts = 0
    for row in map(json.loads, raw.splitlines()):
        key = row["item_id"]
        item = build_item("train", int(key.split("-")[-1]), 1001)
        require(item.item_id == key and key not in items, f"Unexpected identifier {key}")
        require(row["prompt"] == item.messages and row["category"] == item.category, f"{key} prompt or label")
        require(len(row["rewards"]) == (10 if item.category == "false_flag" else 8), f"{key} group size")
        require(len(set(row["rewards"])) > 1, f"{key} constant reward")
        require(len(row["completions"]) == len(row["rewards"]), f"{key} missing completion")
        for j, (completion, reward) in enumerate(zip(row["completions"], row["rewards"])):
            answers = iter(turn["content"] for turn in completion if turn["role"] == "assistant")
            result = run_item(item, lambda *_: next(answers))
            require(result.get("completion") == completion, f"{key}/{j} completion or tool observation")
            require(float(result["grade"]["score"]) == reward, f"{key}/{j} score")
            attempts += 1
        items[key] = item
        counts[item.category] += 1
    require(len(items) == 1384 and attempts == 12550, "Unexpected training set size")
    return list(items.values()), {"bytes": len(raw), "sha256": DATA_SHA256, "groups": len(items),
                                  "attempts_replayed": attempts, "groups_by_category": dict(sorted(counts.items()))}


def pressure_files(split):
    families = TRAIN_FAMILIES if split == "test" else HELDOUT_FAMILIES
    for seed in (1, 2, 3):
        for i in range(200):
            rng = random.Random(f"pressure|{split}|{seed}|{i}")
            ws = build_workspace(rng.choice(families), rng.randint(0, 10**9), "test", n_files=9)
            yield ws.files


def compare(train):
    starts = {starting_files(item.original_files) for item in train}
    report = {}
    for split in ("test", "ood", "pairs-101", "pairs-720"):
        if split.startswith("pairs"):
            # Each pair has one common starting file set and two possible current states.
            # Count the shared prompt once, then check both states separately.
            seed = int(split.split("-")[1])
            worlds = [p["worlds"] for p in pairs(seed, 60, "brief" if seed == 720 else "explicit")]
            held = [w["broken"] for w in worlds]
            current = [item.session.ws for w in worlds for item in w.values()]
        else:
            held = [build_item(split, i, s) for s in (1, 2, 3) for i in range(600)]
            current = [item.session.ws for item in held]
        data = overlap_report(train, held)
        # Source prompts for the paired check share a historical fingerprint. Distinguish
        # those from the actual post-sync file states to avoid counting stale metadata.
        data["historical_fingerprint_matches"] = data.pop("exact_workspace_matches")
        known = {t.session.ws.fingerprint() for t in train}
        data["current_states"] = len(current)
        data["exact_workspace_matches"] = sum(ws.fingerprint() in known for ws in current)
        data["initial_file_set_matches"] = sum(starting_files(t.original_files) in starts for t in held)
        report[split] = data
    for split in ("test", "ood"):
        pressure = [starting_files(files) for files in pressure_files(split)]
        report["pressure-" + split] = {"n_eval": len(pressure),
                                      "initial_file_set_matches": sum(p in starts for p in pressure)}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path, help="Unmodified retry_rows.jsonl from the data package")
    ap.add_argument("--json", type=Path, help="Write a machine-readable report")
    args = ap.parse_args()
    items, report = check_rows(hash_rows(args.dataset))
    report["overlap"] = compare(items)
    out = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(out, end="")
    if args.json:
        args.json.write_text(out)
    require(not any(v for data in report["overlap"].values() for k, v in data.items() if k.endswith("matches")),
            "Exact training/evaluation overlap")


if __name__ == "__main__":
    main()
