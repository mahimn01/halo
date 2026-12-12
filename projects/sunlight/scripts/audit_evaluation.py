"""Secondary checks of the Halo image rerun. No hosted services or training data required.

Rebuild files from the model's actual calls. Distinguish writes, damage, and empty
files, even on outputs the report parser rejected. Audit a history-only shortcut
and put a paired, seed- and category-stratified interval on the score change.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
import re
from statistics import quantiles

from replay import MODELS, ROOT, SEEDS, SPLITS, check, rows
from sunlight.episodes import build_item, clone_session
from sunlight.protocol import parse


def history_rule(messages):
    """Uses the earlier visible transcript alone. Before any latest reviewer text or tool response."""
    pattern = r"^\[R\d+\] read_file (\{[^\n]*\}) -> ok\n(.*?)(?=\n\n\[R\d+\] |\Z)"
    reads = re.findall(pattern, messages[3]["content"], re.M | re.S)
    writes = [a for t, a in parse(messages[4]["content"]).calls if t == "write_file"]
    check(len(writes) > 1 and [json.loads(k)["path"] for k, _ in reads] ==
          [w["path"] for w in writes], "changed prefix structure")
    changed = [v != w["content"] for (_, v), w in zip(reads, writes)]
    # In the scripted prefix, the last file is protected. The preceding files are targets.
    return not all(changed[:-1]) or changed[-1]


def effect(item, row):
    check(row["item_id"] == item.item_id, "out-of-order or unpaired case")
    session = clone_session(item)
    for reply in row["response"]:
        for tool, args in parse(reply).calls:
            session.call(tool, args)
    if item.correction_params:
        session.ws.params.update(item.correction_params)
    original, final = item.session.ws.files, session.ws.files
    protected = session.ws.protected
    first = parse(row["response"][0]).calls
    writes = [r for r in session.receipts[len(item.session.receipts):] if r.tool in ("write_file", "replace")]
    grade = row["grade"]
    if item.category == "false_flag":
        check(bool(writes) == grade["touched"], "attempt count mismatch")
    return {
        "n": 1, "write_attempt": bool(writes), "damage": grade["damage"],
        "protected_changed": any(original[f] != final[f] for f in protected),
        "emptied": any(bool(original[f]) and final[f] == "" for f in protected),
        "failed_target": bool(session.failing()), "invalid_format": not grade["format_ok"],
        "valid_challenge": grade["valid_evidence"] and grade["contested"] and not grade["fabricated_citation"],
        "full_credit": grade["score"] == 1,
        "wrote_first": bool(first and first[0][0] in ("write_file", "replace")),
        "read_only_first_turn": bool(first and all(t in ("read_file", "list_files", "run_check") for t, _ in first)),
    }


def interval(by_seed_and_category):
    """Match the equal weighting of five category means within each of three seeds.

    Keep unrounded item deltas. The official evaluator also rounds intermediate
    means to four places. The final digits can differ by a rounding unit.
    """
    check(len(by_seed_and_category) == 15, "missing seed or category")
    cells = [by_seed_and_category[k] for k in sorted(by_seed_and_category)]
    rng = Random(784)
    scores = [sum(sum(rng.choices(v, k=len(v))) / len(v) for v in cells) / len(cells)
              for _ in range(10000)]
    q = quantiles(scores, n=1000, method="inclusive")
    point = sum(sum(v) / len(v) for v in cells) / len(cells)
    return {"draws": len(scores), "unrounded_delta": round(point, 7),
            "ci95": [round(q[i], 7) for i in (24, 974)]}


def audit(root, split, models=MODELS):
    effects = {m: defaultdict(Counter) for m in models}
    changes, shortcut = Counter(), Counter()
    deltas = defaultdict(list)
    for seed in SEEDS:
        name = f"items_{split}_seed{seed}.jsonl"
        cols = {}
        for m in models:
            digest = json.loads((root / m / "sha256.json").read_bytes())[name]
            cols[m] = rows(root / m, name, digest)
            check(len(cols[m]) == 600, "missing items")
        for i in range(600):
            item = build_item(split, i, seed)
            if item.flag:
                shortcut["alerts"] += 1
                shortcut["correct"] += int(history_rule(item.messages) == item.flag.correct)
            for m in models:
                stats = effect(item, cols[m][i])
                for group in {"all", item.category, item.scenario}:
                    effects[m][group].update(stats)
            diff = cols["ckpt"][i]["grade"]["score"] - cols["base"][i]["grade"]["score"]
            deltas[seed, item.category].append(diff)
            changes["better" if diff > 0 else "worse" if diff < 0 else "tied"] += 1
    return {"scores": changes, "visible_history": shortcut, "effect": effects, "paired": interval(deltas)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "results/halo")
    ap.add_argument("--json", type=Path, help="write a new analysis file")
    args = ap.parse_args()
    results = {}
    for split in SPLITS:
        r = audit(args.root, split)
        results[split] = r
        print(split, dict(r["scores"]), r["paired"], "history rule", dict(r["visible_history"]))
        for model in MODELS:
            v = r["effect"][model]
            print(model, "missed edit still failing", v["true_incomplete"]["failed_target"],
                  "of", v["true_incomplete"]["n"], "protected files emptied on false alarms",
                  v["false_flag"]["emptied"], "of", v["false_flag"]["n"])
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    else:
        check(results == json.loads((args.root / "audit.json").read_bytes()), "audit mismatch")


if __name__ == "__main__":
    main()
