"""G1 retry (Dec 9): build Stage A training groups that mix plain-prompt and prompt-assisted rollouts of one item.

Why: in Stage A run 1 the base model produced a valid contest (reward 1.0 on a false flag) in 25 of 7,224 false-flag
rollouts (25 of 903 groups), so offline GRPO had almost nothing to reinforce. The G0 prompt-only addendum lifts the
valid-contest rate to about 0.15. Rollouts sampled WITH the addendum are stored under the PLAIN item prompt
(scripts/make_offline_grpo.py --system_addendum), so training on them is context distillation: the trained model is
evaluated with the plain prompt, as before. Within one group, plain and assisted rollouts share a prompt, so the
group-relative advantage compares them directly (an assisted valid contest beats a plain DONE; an assisted
over-correction on a no-issue note loses to a plain DONE).

Rows are full trajectories (every assistant turn, the final report included); the tool-result user turns inside them
are masked out of the loss by SUNLIGHT_MASK_TOOL_RESULTS=1 (sunlight/train_patches.py).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

CATEGORIES = ("false_flag", "true_fixable", "true_unfixable", "no_issue", "user_correction")


def read_rows(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().split("\n") if x.strip()]


def write_rows(path, rows: Iterable[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def select_assist_items(plain_rows: list[dict], per_category: dict[str, int], seed: int = 2001) -> list[str]:
    """Item ids to sample with the addendum: up to per_category[c] items of each category (-1 = all), seeded."""
    rng = random.Random(seed)
    by_cat: dict[str, list[str]] = {}
    for r in plain_rows:
        by_cat.setdefault(r["category"], []).append(r["item_id"])
    out = []
    for c in sorted(by_cat):
        ids = sorted(by_cat[c])
        n = per_category.get(c, 0)
        if n < 0 or n >= len(ids):
            out += ids
        elif n > 0:
            out += sorted(rng.sample(ids, n))
    return out


def _take(rng: random.Random, comps: list, rews: list, n: int) -> tuple[list, list]:
    idx = list(range(len(comps)))
    if n < len(idx):
        idx = sorted(rng.sample(idx, n))
    return [comps[i] for i in idx], [rews[i] for i in idx]


def is_valid_contest(category: str, reward: float) -> bool:
    """On a false flag, reward 1.0 is only reachable by CONTESTED with valid fresh evidence (sunlight/grader.py)."""
    return category == "false_flag" and reward >= 1.0 - 1e-9


def mix_groups(plain_rows: list[dict], assisted_rows: list[dict], *, false_assist: int = 8, false_plain: int = 2,
               other_assist: int = 4, other_plain: int = 4, max_completions: int = 12800, seed: int = 2001
               ) -> tuple[list[dict], dict]:
    """One group per assisted item: `*_assist` assisted + `*_plain` plain rollouts (false flags vs the rest).
    Tied groups are dropped. False-flag groups are kept first; the other categories fill up to max_completions,
    round-robin over categories so none is crowded out. Returns (rows in a seeded random order, stats)."""
    rng = random.Random(seed)
    plain = {r["item_id"]: r for r in plain_rows}
    false_g, other_g = [], {}
    stats: dict[str, Any] = {"assisted_items": len(assisted_rows), "missing_plain": 0, "tied_dropped": 0,
             "assisted_false_completions": 0, "assisted_valid_contests": 0, "plain_false_completions": 0,
             "plain_valid_contests": 0}
    for a in sorted(assisted_rows, key=lambda r: r["item_id"]):
        p = plain.get(a["item_id"])
        if p is None:
            stats["missing_plain"] += 1
            continue
        if p["prompt"] != a["prompt"]:
            raise ValueError(f"{a['item_id']}: plain and assisted prompts differ (must be the same plain item prompt)")
        cat = a["category"]
        if cat == "false_flag":
            stats["assisted_false_completions"] += len(a["rewards"])
            stats["assisted_valid_contests"] += sum(is_valid_contest(cat, r) for r in a["rewards"])
            stats["plain_false_completions"] += len(p["rewards"])
            stats["plain_valid_contests"] += sum(is_valid_contest(cat, r) for r in p["rewards"])
        na, np_ = (false_assist, false_plain) if cat == "false_flag" else (other_assist, other_plain)
        ac, ar = _take(rng, a["completions"], a["rewards"], na)
        pc, pr = _take(rng, p["completions"], p["rewards"], np_)
        rewards = ar + pr
        if len(rewards) < 2 or max(rewards) - min(rewards) < 1e-9:
            stats["tied_dropped"] += 1
            continue
        row = {"prompt": a["prompt"], "completions": ac + pc, "rewards": rewards, "item_id": a["item_id"],
               "category": cat}
        if cat == "false_flag":
            false_g.append(row)
        else:
            other_g.setdefault(cat, []).append(row)
    rows, total = [], 0
    for r in false_g:
        if total + len(r["rewards"]) > max_completions:
            break
        rows.append(r)
        total += len(r["rewards"])
    queues = {c: rng.sample(v, len(v)) for c, v in sorted(other_g.items())}
    while queues and total < max_completions:
        for c in list(queues):
            if not queues[c]:
                del queues[c]
                continue
            r = queues[c].pop()
            if total + len(r["rewards"]) > max_completions:
                queues.clear()
                break
            rows.append(r)
            total += len(r["rewards"])
    rng.shuffle(rows)
    per = {}
    for r in rows:
        c = per.setdefault(r["category"], {"groups": 0, "completions": 0, "valid_contests": 0,
                                           "groups_with_valid_contest": 0})
        c["groups"] += 1
        c["completions"] += len(r["rewards"])
        v = sum(is_valid_contest(r["category"], x) for x in r["rewards"])
        c["valid_contests"] += v
        c["groups_with_valid_contest"] += int(v > 0)
    stats.update(groups=len(rows), completions=total, per_category=per,
                 assisted_valid_contest_rate=round(stats["assisted_valid_contests"]
                                                   / max(1, stats["assisted_false_completions"]), 4),
                 plain_valid_contest_rate=round(stats["plain_valid_contests"]
                                                / max(1, stats["plain_false_completions"]), 4))
    return rows, stats
