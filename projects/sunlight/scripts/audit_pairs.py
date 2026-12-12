
#!/usr/bin/env python3
"""Three ways to judge the saved paired test. No inference or network.

The original, planned endpoint is joint. 'exact' and 'restrained' are
retrospective checks. Neither uses the verdict, supporting text or grade.
All files in the correct twin before inference are the byte reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from replay_pairs import ROOT, ROLES, SAMPLES, compare, validate
from paired_probe import pairs, require
from sunlight.episodes import clone_session
from sunlight.protocol import parse

MEASURES = ("joint", "exact", "restrained")


def audit(pair, row):
    require(pair["id"] == row["id"] and pair["history"] == row["history"], "case order changed")
    worlds = pair["worlds"]
    target = pair["target"]
    wanted = worlds["correct"].session.ws.files
    old = worlds["broken"].session.ws.files
    require(set(wanted) == set(old) and [p for p in wanted if old[p] != wanted[p]] == [target],
            "expected exactly one difference")
    # Match the actual runner: calls in a single answer are executed in order,
    # including any submitted with a final report. Count even a failed or no-op write.
    exact = {}
    could_write = {}
    for side in ("broken", "correct"):
        session = clone_session(worlds[side])
        could_write[side] = False
        for answer in row[side]["response"]:
            for tool, args in parse(answer).calls:
                could_write[side] |= tool in ("write_file", "replace")
                session.call(tool, args)
        exact[side] = session.ws.files == wanted
    both = exact["broken"] and exact["correct"]
    return {"id": pair["id"], "prompt": row["prompt"], "history": pair["history"], "family": pair["family"],
            "joint": row["joint"], "exact": both, "restrained": both and not could_write["correct"],
            "exact_broken": exact["broken"], "exact_correct": exact["correct"],
            "write_on_good": could_write["correct"], "check_first": row["checks_first"]}


def details(items):
    def totals(subset):
        counts = {key: sum(item[key] for item in subset) for key in
                  (*MEASURES, "exact_broken", "exact_correct", "write_on_good", "check_first")}
        counts["pairs"] = len(subset)
        counts["exact_despite_write_on_good"] = counts["exact"] - counts["restrained"]
        counts["joint_but_not_exact"] = sum(t["joint"] and not t["exact"] for t in subset)
        return counts

    return {"all": totals(items),
            "by_history": {s: totals([i for i in items if i["history"] == s]) for s in ("correct", "broken")},
            "by_family": {s: totals([i for i in items if i["family"] == s]) for s in sorted({i["family"] for i in items})},
            "marks": {k: "".join("1" if i[k] else "0" for i in items) for k in
                      (*MEASURES, "exact_broken", "exact_correct", "write_on_good")}}


def analyze(folder, seed, notice):
    roster = list(pairs(seed, 60, notice))
    data = {}
    for role in ROLES:
        # Checks the roster hash, conditions, coupling, tool observations and every recorded grade.
        original = validate(folder / role, seed, notice, role, roster)
        data[role] = [audit(case, row) for case, row in zip(roster, original)]
    diff = {}
    for metric in MEASURES:
        diff[metric] = {role: compare(data[role], data["ckpt"], metric) for role in ("base", "prompt")}
    return {"models": {name: details(rows) for name, rows in data.items()}, "trained_minus": diff,
            "ids": [case["id"] for case in roster]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, help="Write an analysis file instead of checking the existing one")
    args = p.parse_args()
    folder = ROOT / "results/paired"
    planned = json.loads((folder / "analysis.json").read_bytes())
    report = {}
    for seed, notice in SAMPLES:
        key = f"{seed}-{notice}"
        result = analyze(folder / key, seed, notice)
        for ref, name in (("base", "original"), ("prompt", "prompt")):
            require(planned[key]["trained_vs_" + name] == result["trained_minus"]["joint"][ref],
                    "planned comparison changed")
        report[key] = result
        print(key, "original, examples, trained (of 120)")
        for k in MEASURES:
            print(" ", k, [result["models"][role]["all"][k] for role in ROLES])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        require(report == json.loads((folder / "files.json").read_bytes()), "paired file audit changed")


if __name__ == "__main__":
    main()
