"""Check every paired trace and recompute the planned paired comparisons. No GPU or network."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import quantiles

from paired_probe import FAMILIES, control, counts, evaluate, pairs, require

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
ROLES = ("base", "prompt", "ckpt")
SAMPLES = ((101, "explicit"), (720, "brief"), (720, "explicit"))


def replay(pair, row, seed):
    """Recreate the exact observation -> reply map, rejecting inconsistent identical prefixes."""
    replies = {}

    def key(messages):
        return tuple((m["role"], m["content"]) for m in messages)

    for branch in ("broken", "correct"):
        messages = row["prompt"].copy()
        for part in row[branch]["completion"]:
            if part["role"] == "assistant":
                reply = replies.setdefault(key(messages), part["content"])
                require(reply == part["content"], f"uncoupled sample in {row['id']}")
            messages.append(part)
    actual = evaluate(pair, lambda messages, _: replies[key(messages)], seed)
    require(row == actual, f"replay mismatch for {row['id']}")
    return actual


def compare(a, b, metric="joint"):
    """Matched absolute difference b minus a. Resample task pairs inside each design stratum."""
    strata = defaultdict(list)
    better = worse = both = neither = 0
    require(len(a) == len(b) == 120, "unmatched pair counts")
    for x, y in zip(a, b):
        require(x["id"] == y["id"] and x["prompt"] == y["prompt"], "unmatched tasks")
        diff = int(y[metric]) - int(x[metric])
        strata[x["family"], x["history"]].append(diff)
        better += diff == 1
        worse += diff == -1
        both += x[metric] and y[metric]
        neither += not (x[metric] or y[metric])
    rng = random.Random(784)
    draws = [sum(sum(rng.choices(d, k=len(d))) for d in strata.values()) / len(a) for _ in range(10000)]
    q = quantiles(draws, n=1000, method="inclusive")
    return {"change": (better - worse) / len(a), "interval95": [q[24], q[974]],
            "better": better, "worse": worse, "both": both, "neither": neither}


def validate(folder, seed, notice, role, roster):
    summary = json.loads((folder / "summary.json").read_bytes())
    encoded = json.dumps([[p["id"], p["worlds"]["broken"].messages,
                           [w.session.ws.files for w in p["worlds"].values()]]
                          for p in roster], sort_keys=True).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    require(digest in (ROOT / "results/paired/PLAN.md").read_text(), "unknown comparison sample")
    require(summary["roster_sha256"] == digest and summary["seed"] == seed, "wrong roster")
    require(summary.get("notice", "explicit") == notice and summary["model"] ==
            ("ckpt" if role == "ckpt" else "base"), "wrong condition")
    require((summary["temperature"], summary["max_turns"], summary["max_tokens"]) == (0.7, 3, 1536),
            "sampling settings changed")
    addendum = (ROOT / "prompts/prompt_only_addendum.txt").read_bytes()
    expected = hashlib.sha256(addendum).hexdigest() if role == "prompt" else None
    require(summary.get("system_addendum_sha256") == expected, "wrong system prompt")
    path = folder / "pairs.jsonl.gz"
    raw = gzip.decompress(path.read_bytes()) if path.exists() else (folder / "pairs.jsonl").read_bytes()
    digest_record = json.loads((folder / "sha256.json").read_bytes())
    require(digest_record == {"pairs.jsonl": hashlib.sha256(raw).hexdigest()}, "paired data hash mismatch")
    lines = raw.splitlines()
    require(len(lines) == len(roster) == 120, "missing or extra pair")
    rows = [replay(p, json.loads(line), seed) for p, line in zip(roster, lines)]
    require(counts(rows) == summary["all_pairs"], "wrong aggregate")
    for label, levels in [("family", FAMILIES), ("history", ("correct", "broken"))]:
        for v in levels:
            require(counts([r for r in rows if r[label] == v]) == summary["by_" + label][v],
                    f"wrong summary for {v}")
    return rows


def run(folder, seed, notice):
    roster = list(pairs(seed, 60, notice))
    data = {role: validate(folder / role, seed, notice, role, roster) for role in ROLES}
    for history_only in (False, True):
        expected = 0 if history_only else len(roster)
        require(sum(evaluate(p, control(history_only), seed)["joint"] for p in roster) == expected,
                "control failed")
    return {"outcomes": {k: counts(v) for k, v in data.items()},
            "trained_vs_original": compare(data["base"], data["ckpt"]),
            "trained_vs_prompt": compare(data["prompt"], data["ckpt"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results/paired")
    p.add_argument("--json", type=Path, help="write a new analysis file")
    args = p.parse_args()
    sets = [{tuple(sorted(pair["worlds"]["broken"].original_files.items())) for pair in pairs(seed, 60)}
            for seed in (101, 720)]
    require(len(sets[1]) == 120 and sets[0].isdisjoint(sets[1]), "repeated follow-up workspace")
    report = {}
    for seed, notice in SAMPLES:
        k = f"{seed}-{notice}"
        result = run(args.root / k, seed, notice)
        report[k] = result
        print(k, "of 120 pairs", {r: m["joint"] for r, m in result["outcomes"].items()},
              result["trained_vs_original"])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        require(report == json.loads((args.root / "analysis.json").read_bytes()), "wrong saved analysis")
    print("Replayed 2,160 outcomes across three conditions. All matched.")


if __name__ == "__main__":
    main()
