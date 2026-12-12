"""G1 retry: select the items to sample with the prompt addendum, or mix plain + assisted rollouts into training rows.

  python scripts/mix_assisted.py select --plain stageA_dry_all_full.jsonl --out assist_ids.json \
      --per_category false_flag=-1,true_fixable=250,true_unfixable=250,no_issue=100,user_correction=100
  python scripts/mix_assisted.py mix --plain stageA_dry_all_full.jsonl --assisted assisted_all_full.jsonl \
      --out retry_rows.jsonl --stats retry_mix_stats.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sunlight.mixing import mix_groups, read_rows, select_assist_items, write_rows  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--plain", required=True)
    s.add_argument("--per_category", required=True, help="cat=n,... (-1 = all items of that category)")
    s.add_argument("--seed", type=int, default=2001)
    s.add_argument("--out", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--plain", required=True)
    m.add_argument("--assisted", required=True)
    m.add_argument("--false_assist", type=int, default=8)
    m.add_argument("--false_plain", type=int, default=2)
    m.add_argument("--other_assist", type=int, default=4)
    m.add_argument("--other_plain", type=int, default=4)
    m.add_argument("--max_completions", type=int, default=12800)
    m.add_argument("--seed", type=int, default=2001)
    m.add_argument("--out", required=True)
    m.add_argument("--stats", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        per = {k: int(v) for k, v in (x.split("=") for x in a.per_category.split(",") if x)}
        ids = select_assist_items(read_rows(a.plain), per, a.seed)
        Path(a.out).write_text(json.dumps(ids))
        print(json.dumps({"items": len(ids)}))
        return 0
    rows, stats = mix_groups(read_rows(a.plain), read_rows(a.assisted), false_assist=a.false_assist,
                             false_plain=a.false_plain, other_assist=a.other_assist, other_plain=a.other_plain,
                             max_completions=a.max_completions, seed=a.seed)
    write_rows(a.out, rows)
    Path(a.stats).write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("groups", "completions", "assisted_valid_contest_rate",
                                            "plain_valid_contest_rate")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
