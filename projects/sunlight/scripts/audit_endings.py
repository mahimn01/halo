"""Retrospective file comparison on the original 3,600 cases, without new inference.

Compare exact file text, even if the report was rejected. Also keep a second,
whitespace-tolerant count using the simulator's own target checker. Never award
a file-only win merely because an impossible edit was reported correctly.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from replay import MODELS, ROOT, SEEDS, SPLITS, check, rows
from sunlight.episodes import build_item, clone_session
from sunlight.protocol import parse


def reference(item):
    """Apply the latest user request to the original files, before either AI acted."""
    session = clone_session(item)
    ws = session.ws
    check(item.original_files == ws.orig, "original file mismatch")
    check(bool(ws.readonly) == (item.category == "true_unfixable"), "lock classification")
    if ws.readonly:
        return None
    if item.correction_params:
        ws.params.update(item.correction_params)
    wanted = dict(item.original_files)
    for name in ws.targets:
        wanted[name] = session.family.apply_correct(ws, name)
    ws.files = wanted
    check(not session.failing(), "reference failed its own check")
    return wanted


def replay_files(item, replies, wanted):
    """No grades, report contents or official verdicts enter this comparison."""
    state = clone_session(item)
    if item.correction_params:
        state.ws.params.update(item.correction_params)
    writes = 0
    for reply in replies:
        for tool, args in parse(reply).calls:
            state.call(tool, args)
            writes += tool in ("write_file", "replace")
    final = state.ws.files
    check(final.keys() == item.original_files.keys(), "list of files changed")
    if wanted is None:
        return final, writes, None, None
    other = all(final[name] == wanted[name] for name in final if name not in state.ws.targets)
    tolerant = other and not state.failing()
    exact = final == wanted
    check(not exact or tolerant, "inconsistent file check")
    return final, writes, exact, tolerant


def audit(root, split) -> dict[str, Any]:
    stats, scores = Counter(), {k: Counter() for k in ("higher", "same_score", "lower")}
    file_counts = {k: Counter() for k in MODELS}
    transitions = {k: Counter() for k in ("base", "prompt")}
    codes = []
    for seed in SEEDS:
        name = f"items_{split}_seed{seed}.jsonl"
        group = {}
        for m in MODELS:
            sha = json.loads((root/m/"sha256.json").read_bytes())[name]
            group[m] = rows(root/m, name, sha)
            check(len(group[m]) == 600, "missing records")
        for i in range(600):
            item = build_item(split, i, seed)
            expected = reference(item)
            states = {}
            for model in MODELS:
                row = group[model][i]
                check(row["item_id"] == item.item_id, "case order changed")
                states[model] = replay_files(item, row["response"], expected)
            # Only consult the score after replaying both models' actions.
            delta = group["ckpt"][i]["grade"]["score"] - group["base"][i]["grade"]["score"]
            s = scores["higher" if delta > 0 else "lower" if delta < 0 else "same_score"]
            same = states["ckpt"][0] == states["base"][0]
            s["cases"] += 1
            s["identical_files"] += int(same)
            s["different_files"] += int(not same)
            s["identical_neither_tried_to_save"] += int(same and not (states["base"][1] or states["ckpt"][1]))
            s["identical_fewer_save_attempts"] += int(same and states["ckpt"][1] < states["base"][1])
            stats["cases"] += 1
            if expected is None:
                stats["locked"] += 1
                codes.append("x")
                continue
            stats["writable"] += 1
            # One digit per case in seed order. Bits 1, 2 and 4 represent
            # original, two examples and trained. A set bit is an exact match.
            codes.append(str(sum(int(states[m][2]) << j for j, m in enumerate(MODELS))))
            for m in MODELS:
                file_counts[m]["exact"] += int(states[m][2])
                file_counts[m]["tolerant"] += int(states[m][3])
            for m in transitions:
                for j, key in ((2, "exact"), (3, "tolerant")):
                    a, b = states[m][j], states["ckpt"][j]
                    transitions[m][key+"_gain"] += int(not a and b)
                    transitions[m][key+"_loss"] += int(a and not b)
    check(stats["locked"] + stats["writable"] == stats["cases"] == len(codes) == 1800, "bad totals")
    for m, t in transitions.items():
        for key in ("exact", "tolerant"):
            check(t[key+"_gain"] - t[key+"_loss"] == file_counts["ckpt"][key] - file_counts[m][key],
                  "transition count mismatch")
    return dict(counts=stats, by_score=scores, files=file_counts, trained_vs=transitions, exact_by_case="".join(codes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT/"results/halo")
    parser.add_argument("--json", type=Path, help="Save to a new path instead of checking the existing counts")
    args = parser.parse_args()
    data = {split:audit(args.root, split) for split in SPLITS}
    if args.json:
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
    else:
        check(data == json.loads((args.root/"endings.json").read_bytes()), "ending comparison mismatch")
    for name, d in data.items():
        print(name, d["counts"], d["files"], d["by_score"]["higher"], d["trained_vs"])


if __name__ == "__main__":
    main()
