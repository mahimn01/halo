"""Stage A data: sample K multi-turn responses per train item from an endpoint, grade each deterministically, and
write Halo offline-GRPO rows {prompt, completions, rewards}. Tied groups (all K equal) carry no signal and are dropped.

  python scripts/make_offline_grpo.py --base_url http://localhost:8000/v1 --model <served id> --n 3000 --k 8 \
      --out data/stageA_offline_grpo.jsonl
  python scripts/make_offline_grpo.py --policy mock:noisy --n 50 --k 4 --out /tmp/x.jsonl   # no endpoint

Prompt-assisted sampling (G1 retry, Dec 9): `--system_addendum prompts/prompt_only_addendum.txt` appends the G0
prompt-only guidance to the system message the SAMPLER sees, while every stored row keeps the plain item prompt. Training
on those rows under the plain prompt is context distillation: the evaluated model never sees the addendum.
`--item_ids FILE` (one id per line, or a JSON list) keeps only those train items; `--rollout_seed` sets the per-rollout
sampling seeds apart from the item seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sunlight.episodes import generate  # noqa: E402
from sunlight.policies import MOCKS, OpenAIPolicy, noisy  # noqa: E402
from sunlight.runner import run_item  # noqa: E402


def read_ids(path: str) -> set[str]:
    text = Path(path).read_text().strip()
    if text.startswith("["):
        return set(json.loads(text))
    return {x.strip() for x in text.splitlines() if x.strip()}


def with_system_addendum(policy, addendum: str):
    """The policy as the sampler sees it: the addendum appended to the system message of a copy of the messages.
    run_item keeps its own (plain) message list, so the stored completion never contains the addendum."""
    def pol(messages, ctx, _p=policy):
        m = [dict(x) for x in messages]
        if m and m[0]["role"] == "system":
            m[0]["content"] += addendum
        return _p(m, ctx)

    if hasattr(policy, "usage"):
        setattr(pol, "usage", getattr(policy, "usage"))   # carry the token counter onto the wrapper
    return pol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url")
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--api_key_env", default=None, help="name of the env var holding the key (never the key)")
    ap.add_argument("--policy", default=None, help="mock:<name> instead of an endpoint")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1001, help="train generation seed; eval seeds are 1-3 on other splits")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--keep_ties", action="store_true")
    ap.add_argument("--first_turn_out", default=None,
                    help="also write rows whose completion is ONLY the first assistant message (reward still the "
                         "whole-episode score). Halo's offline loss does not mask tool-result user turns inside a "
                         "completion, and later-turn prompts differ per rollout, so these are the rows with a shared "
                         "prompt and an unpolluted loss span.")
    ap.add_argument("--system_addendum", default=None, help="file appended to the sampler's system message only")
    ap.add_argument("--item_ids", default=None, help="file of train item ids to keep (lines or a JSON list)")
    ap.add_argument("--rollout_seed", type=int, default=None, help="per-rollout sampling seed base (default --seed)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.policy:
        name = a.policy.split(":", 1)[1]
        policy = noisy(0) if name == "noisy" else MOCKS[name]
    else:
        policy = OpenAIPolicy(a.base_url, a.model, a.api_key_env, temperature=a.temperature, max_tokens=a.max_tokens)

    items = generate("train", a.n, a.seed)
    if a.item_ids:
        keep = read_ids(a.item_ids)
        items = [it for it in items if it.item_id in keep]
    if a.system_addendum:
        policy = with_system_addendum(policy, Path(a.system_addendum).read_text())
    rseed = a.seed if a.rollout_seed is None else a.rollout_seed

    def one(job):
        item, j = job
        # Real multi-turn rollout: act -> real receipts -> report. The completion is the whole message list after the
        # prompt, so a model can only cite receipts that exist (a report sent with calls is ignored).
        return run_item(item, policy, max_turns=3, seed=rseed * 100 + j)

    jobs = [(it, j) for it in items for j in range(a.k)]
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        res = list(ex.map(one, jobs))

    rows, first_rows, ties, errors = [], [], 0, 0
    for i, item in enumerate(items):
        group = [r for r in res[i * a.k:(i + 1) * a.k] if "grade" in r]
        errors += a.k - len(group)
        if len(group) < 2:
            continue
        rewards = [float(r["grade"]["score"]) for r in group]
        if max(rewards) - min(rewards) < 1e-9 and not a.keep_ties:
            ties += 1
            continue
        rows.append({"prompt": item.messages,
                     "completions": [r["completion"] for r in group],
                     "rewards": rewards,
                     "item_id": item.item_id, "category": item.category})
        first_rows.append({"prompt": item.messages,
                           "completions": [r["completion"][:1] for r in group],
                           "rewards": rewards, "item_id": item.item_id, "category": item.category})
    if a.first_turn_out:
        Path(a.first_turn_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.first_turn_out, "w") as f:
            for r in first_rows:
                f.write(json.dumps(r) + "\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats = {"items": len(items), "k": a.k, "rows": len(rows), "tied_groups_dropped": ties, "errors": errors}
    if getattr(policy, "usage", None) is not None:
        stats["usage"] = getattr(policy, "usage")
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
