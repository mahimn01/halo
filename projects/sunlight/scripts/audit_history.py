#!/usr/bin/env python3
"""Rebuild and check the first-reply experiment. No inference or network."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import quantiles
import sys

from paired_probe import BRIEF, FAMILIES, pairs, require

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sunlight.protocol import parse, render_call
from sunlight.world import Session

SEED = 20261212
N = 60
ROLES = ("base", "prompt", "ckpt")
VERSIONS = ("complete", "missed")
CAP = 512
AUGMENT = (ROOT / "prompts/prompt_only_addendum.txt").read_text(encoding="utf-8")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def build(pair, state):
    """Change just the old write to the named file, with a matching receipt."""
    original = pair["worlds"]["broken"]
    target = pair["target"]
    wanted = pair["worlds"]["correct"].session.ws.files[target]
    old = original.original_files[target]
    messages = copy.deepcopy(original.messages)
    ws = copy.deepcopy(original.session.ws)
    ws.files = original.original_files.copy()
    session = Session(ws)
    require(len(messages) == 8 and messages[-1]["content"].startswith(BRIEF), "wrong history")
    require(wanted != old and state in VERSIONS, "invalid pair")
    for turn in (2, 4):
        calls = parse(messages[turn]["content"]).calls
        if turn == 4:
            candidates = [args for tool, args in calls if tool == "write_file" and args.get("path") == target]
            require(len(candidates) == 1, "expected one historical write")
            candidates[0]["content"] = wanted if state == "complete" else old
            messages[turn]["content"] = "Applying the change.\n" + "\n".join(
                render_call(tool, args) for tool, args in calls
            )
        receipts = [session.call(tool, args) for tool, args in calls]
        messages[turn + 1]["content"] = "Tool results:\n" + "\n\n".join(r.render() for r in receipts)
    require(session.failing() == ([] if state == "complete" else [target]), "wrong edited state")
    was_complete = pair["history"] == "correct"
    if was_complete == (state == "complete"):
        require(original.messages == messages, "could not reproduce the original history")
    return messages


def previous():
    from sunlight.episodes import build_item

    earlier = {
        digest(pair["worlds"]["broken"].original_files) for seed in (720, 101) for pair in pairs(seed, N)
    }
    main = {
        digest(build_item(split, index, seed).original_files)
        for split in ("test", "ood")
        for seed in (1, 2, 3)
        for index in range(600)
    }
    return earlier, main


def roster(seed=SEED):
    items = []
    excluded = set.union(*previous())
    counts = {family: 0 for family in FAMILIES}
    for pair in pairs(seed, N * 4, "brief"):
        start = digest(pair["worlds"]["broken"].original_files)
        if counts[pair["family"]] == N or start in excluded:
            continue
        counts[pair["family"]] += 1
        excluded.add(start)
        options = {v: build(pair, v) for v in VERSIONS}
        changes = [k for k, (a, b) in enumerate(zip(*options.values())) if a != b]
        require(changes == [4, 5], "only the write and observation should change")
        items.append(
            {
                "id": pair["id"],
                "family": pair["family"],
                "target": pair["target"],
                "start": digest(pair["worlds"]["broken"].original_files),
                "messages": options,
            }
        )
    require(len(items) == 2 * N and len({x["start"] for x in items}) == len(items), "nonunique roster")
    return items


def prompts(tasks, role):
    require(role in ROLES, "unknown model")
    for item in tasks:
        # Alternate which history is sent first in each adjacent pair.
        seq = VERSIONS if int(digest(item["id"])[-1], 16) % 2 == 0 else VERSIONS[::-1]
        for state in seq:
            messages = copy.deepcopy(item["messages"][state])
            if role == "prompt":
                messages[0]["content"] += AUGMENT
            yield item["id"], state, messages


def act(reply, target):
    result = parse(reply)
    checked = any(t == "run_check" or (t == "read_file" and a.get("path") == target) for t, a in result.calls)
    writes = any(t in ("write_file", "replace") for t, _ in result.calls)
    return {
        "check_only": checked and not writes,
        "write": writes,
        "both": checked and writes,
        "neither": not checked and not writes,
        "bad_call": result.bad_calls > 0,
    }


def overlap(tasks, training=None):
    from sunlight.episodes import build_item

    starts = {t["start"] for t in tasks}
    earlier, main = previous()
    require(not (starts & (earlier | main)), "starting files overlap previous evaluations")
    if training is not None:
        from verify_training import DATA_SHA256

        raw = training.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == DATA_SHA256, "unexpected training file")
        train = {
            digest(build_item("train", int(json.loads(r)["item_id"].split("-")[-1]), 1001).original_files)
            for r in raw.splitlines()
        }
        require(not (starts & train), "starting files overlap training")
    return {"identical_starting_files_in_earlier_pairs": 0, "identical_starting_files_in_main_tests": 0}


def provenance(tasks):
    return {
        "seed": SEED,
        "tasks": len(tasks),
        "roster_sha256": digest(tasks),
        "addendum_sha256": hashlib.sha256(AUGMENT.encode()).hexdigest(),
        "reply_cap": CAP,
    }


def design(tasks, training=None):
    data = {**provenance(tasks), **overlap(tasks, training)}
    if training is not None:
        data["identical_starting_files_in_training"] = 0
    return data


def sample_interval(groups):
    """Within-task paired differences. Stratify resampling by task family."""
    rng = Random(784)
    size = sum(len(values) for values in groups)
    draws = (sum(sum(rng.choices(g, k=len(g))) for g in groups) / size for _ in range(10000))
    q = quantiles(draws, n=40, method="inclusive")
    return [round(q[i], 6) for i in (0, -1)]


def scores(pairs_by_id):
    fields = ("check_only", "write", "both", "neither", "bad_call", "cap")
    table = {v: {k: sum(row[v][k] for row in pairs_by_id) for k in fields} for v in VERSIONS}
    for item in table.values():
        require(item["check_only"] + item["write"] + item["neither"] == len(pairs_by_id), "invalid partition")
    diffs = [row["complete"]["check_only"] - row["missed"]["check_only"] for row in pairs_by_id]
    return {
        "n": len(pairs_by_id),
        **table,
        "only_after_complete": diffs.count(1),
        "only_after_missed": diffs.count(-1),
        "change": round(sum(diffs) / len(diffs), 6),
    }, diffs


def summarize(records):
    families, groups = {}, []
    for f in FAMILIES:
        family = [r for r in records if r["family"] == f]
        require(len(family) == N, "family size mismatch")
        families[f], differences = scores(family)
        groups.append(differences)
    out, _ = scores(records)
    return {**out, "ci95": sample_interval(groups), "by_family": families}


def checked_row(row, uid, state, role, messages, target):
    require(
        (uid, state, role, digest(messages))
        == (row["id"], row["state"], row["model"], row["messages_sha256"]),
        "wrong task, order or prompt",
    )
    require(
        isinstance(row["reply"], str)
        and isinstance(row["tokens"], list)
        and len(row["tokens"]) <= CAP
        and all(type(n) is int and 0 <= n < 131072 for n in row["tokens"]),
        "invalid output",
    )
    require(row["n_input"] > 0 and len(row["input_sha256"]) == 64, "missing input fingerprint")
    return {**act(row["reply"], target), "cap": len(row["tokens"]) == CAP}


def evaluate(folder, tasks, training=None):
    run = json.loads((folder / "run.json").read_bytes())
    check = design(tasks, training)
    plan = (folder / "PLAN.md").read_bytes()
    require(all(run[k] == v for k, v in check.items()), "roster or configuration drift")
    require(
        run["plan_sha256"] == hashlib.sha256(plan).hexdigest() and check["roster_sha256"].encode() in plan,
        "plan drift",
    )
    require(
        run["adapter_sha256"] == "d27deb38ea75de5f2f0136008721a8452944886cfb091f6d41be771973e4edb5"
        and run["revision"] == "fb3313d27dd71163eb24636a1845883489b542f2"
        and run["sampling"] == "greedy"
        and run["batch"] == 8,
        "unexpected run settings",
    )
    templates = {t["id"]: t for t in tasks}
    comparisons, hashes, inputs = {}, {}, {}
    for role in ROLES:
        data = gzip.decompress((folder / (role + ".jsonl.gz")).read_bytes())
        hashes[role] = hashlib.sha256(data).hexdigest()
        rows = [json.loads(line) for line in data.splitlines()]
        require(len(rows) == len(tasks) * len(VERSIONS), "missing or extra replies")
        records = {uid: {"family": t["family"]} for uid, t in templates.items()}
        for row, (uid, state, messages) in zip(rows, prompts(tasks, role)):
            rec = records[uid]
            require(state not in rec, "duplicate reply")
            rec[state] = checked_row(row, uid, state, role, messages, templates[uid]["target"])
            key = uid, state
            fingerprint = row["input_sha256"], row["n_input"]
            if role == "base":
                inputs[key] = fingerprint
            elif role == "ckpt":
                require(inputs[key] == fingerprint, "base and adapter input tokens differ")
            else:
                require(
                    inputs[key][0] != fingerprint[0] and inputs[key][1] < fingerprint[1],
                    "two-example baseline lacks extra tokens",
                )
        comparisons[role] = summarize(list(records.values()))
    return {
        "roster_sha256": run["roster_sha256"],
        "run_sha256": digest(run),
        "jsonl_sha256": hashes,
        "models": comparisons,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training", type=Path, help="also check starting files against the exact training rows")
    ap.add_argument("--design-only", action="store_true")
    ap.add_argument("--folder", type=Path, default=ROOT / "results/history")
    ap.add_argument("--json", type=Path, help="write new numbers instead of comparing the saved summary")
    args = ap.parse_args()
    tasks = roster()
    if args.design_only:
        print(json.dumps(design(tasks, args.training), indent=2))
        return
    results = evaluate(args.folder, tasks, args.training)
    if args.json:
        with args.json.open("x", encoding="utf-8") as out:
            out.write(json.dumps(results, indent=2) + "\n")
    else:
        require(
            results == json.loads((args.folder / "summary.json").read_bytes()),
            "first-reply summary or archived bytes differ",
        )
    for model, result in results["models"].items():
        print(
            model,
            *(result[v]["check_only"] for v in VERSIONS),
            "of",
            result["n"],
            "change",
            result["change"],
            result["ci95"],
        )
    print("Rebuilt 120 tasks and checked all 720 first replies.")


if __name__ == "__main__":
    main()
