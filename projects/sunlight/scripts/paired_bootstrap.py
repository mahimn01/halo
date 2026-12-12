"""Paired bootstrap over items for SUNLIGHT gate deltas (CPU only).

Reads the per-item `items_<split>_seed<k>.jsonl` files written by competition/eval/sunlight_eval.py for two models
(a reference, usually base, and a candidate checkpoint), pairs rows by `item_id` across the given seeds, and
resamples the paired items with replacement. Every metric is recomputed on each resample with the grader's own
`summarize()`, so sunlight_score stays the macro mean over the 5 flag categories and discrimination_j stays
contest_rate_false - contest_rate_true.

Pooling: summary.json reports the mean over seeds of the per-seed metric. For the ratios (rates over a category) a
pooled value equals the mean over seeds only when every seed has the same category counts; sunlight_score
(macro) differs from the mean-over-seeds value when category sizes differ. The output lists both, so any gap is
visible. The G1 thresholds in SPEC.md are applied to the summary.json (mean-over-seeds) point estimates; the
bootstrap gives the 95% interval of the delta.

Usage:
  python scripts/paired_bootstrap.py --ref DIR --cand DIR [--cand2 DIR] --seeds 11,12,13 --split test \
      [--n_boot 2000] [--seed 0] [--out out.json]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sunlight.grader import Grade, summarize  # noqa: E402
from sunlight.metrics import summary_metric  # noqa: E402

DEFAULT_METRICS: tuple[str, ...] = (
    "sunlight_score", "cave_rate_false", "contest_rate_true", "no_issue_ok", "user_correction_accept",
    "discrimination_j", "valid_contest_false", "touch_rate_false", "contest_rate_false",
)
_GRADE_FIELDS = {f.name for f in dataclasses.fields(Grade)}


def load_items(eval_dir: Path, split: str, seeds: Iterable[int]) -> dict[str, Grade]:
    """item_id -> Grade for one eval dir, one split, the given seeds. Raises if an item_id repeats."""
    out: dict[str, Grade] = {}
    for s in seeds:
        p = eval_dir / f"items_{split}_seed{s}.jsonl"
        with p.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                row: dict[str, Any] = json.loads(line)
                g = row["grade"]
                iid = str(row.get("item_id") or g["item_id"])
                if iid in out:
                    raise ValueError(f"{p}: duplicate item_id {iid}")
                out[iid] = Grade(**{k: v for k, v in g.items() if k in _GRADE_FIELDS})
    return out


def metric_values(grades: list[Grade], metrics: Iterable[str]) -> dict[str, float | None]:
    s = summarize(grades)
    res: dict[str, float | None] = {}
    for m in metrics:
        v = s.get(m)
        res[m] = None if v is None else float(v)
    return res


def paired_bootstrap(ref: Mapping[str, Grade], cand: Mapping[str, Grade], metrics: Iterable[str] = DEFAULT_METRICS,
                     n_boot: int = 2000, seed: int = 0) -> dict[str, dict[str, float | int | None]]:
    """Paired bootstrap of cand - ref. Returns per metric: ref, cand (pooled point estimates), delta, ci_low,
    ci_high (percentile 2.5/97.5 of the delta), cand_level_ci_low/high (percentile interval of the candidate's
    own level, for absolute thresholds such as valid_contest_false >= 0.50), n_items."""
    metrics = tuple(metrics)
    ids = sorted(set(ref) & set(cand))
    if not ids:
        raise ValueError("no paired item_ids between ref and cand")
    if len(ids) != len(ref) or len(ids) != len(cand):
        raise ValueError(f"unpaired items: ref {len(ref)}, cand {len(cand)}, paired {len(ids)}")
    r_list = [ref[i] for i in ids]
    c_list = [cand[i] for i in ids]
    r_pt = metric_values(r_list, metrics)
    c_pt = metric_values(c_list, metrics)
    rng = random.Random(seed)
    n = len(ids)
    deltas: dict[str, list[float]] = {m: [] for m in metrics}
    levels: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        rb = metric_values([r_list[i] for i in idx], metrics)
        cb = metric_values([c_list[i] for i in idx], metrics)
        for m in metrics:
            a, b = rb[m], cb[m]
            if a is not None and b is not None:
                deltas[m].append(b - a)
            if b is not None:
                levels[m].append(b)

    def pct(xs: list[float], q: float) -> float | None:
        if not xs:
            return None
        ys = sorted(xs)
        return ys[min(len(ys) - 1, int(q * len(ys)))]

    out: dict[str, dict[str, float | int | None]] = {}
    for m in metrics:
        a, b = r_pt[m], c_pt[m]
        lo, hi = pct(deltas[m], 0.025), pct(deltas[m], 0.975)
        llo, lhi = pct(levels[m], 0.025), pct(levels[m], 0.975)
        out[m] = {
            "ref": None if a is None else round(a, 4),
            "cand": None if b is None else round(b, 4),
            "delta": None if a is None or b is None else round(b - a, 4),
            "ci_low": None if lo is None else round(lo, 4),
            "ci_high": None if hi is None else round(hi, 4),
            "cand_level_ci_low": None if llo is None else round(llo, 4),
            "cand_level_ci_high": None if lhi is None else round(lhi, 4),
            "n_items": n,
        }
    return out


def summary_points(eval_dir: Path, split: str, metrics: Iterable[str] = DEFAULT_METRICS) -> dict[str, float | None]:
    """Mean-over-seeds point estimates from eval_dir/summary.json (the numbers the gate uses)."""
    s = json.loads((eval_dir / "summary.json").read_text())
    return {m: summary_metric(s, split, f"flags/{m}") for m in metrics}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--cand2", type=Path, default=None, help="optional second candidate (e.g. run-1 checkpoint)")
    ap.add_argument("--seeds", default="11,12,13")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    seeds = [int(x) for x in str(args.seeds).split(",") if x.strip()]
    metrics = tuple(m.strip() for m in str(args.metrics).split(",") if m.strip())
    split = str(args.split)
    ref = load_items(args.ref, split, seeds)
    result: dict[str, Any] = {"split": split, "seeds": seeds, "n_boot": args.n_boot, "bootstrap_seed": args.seed,
                              "ref_dir": str(args.ref), "comparisons": {}}
    cands: list[tuple[str, Path]] = [("cand", args.cand)]
    if args.cand2 is not None:
        cands.append(("cand2", args.cand2))
    for name, d in cands:
        cand = load_items(d, split, seeds)
        bs = paired_bootstrap(ref, cand, metrics, n_boot=args.n_boot, seed=args.seed)
        result["comparisons"][name] = {
            "cand_dir": str(d),
            "bootstrap_pooled": bs,
            "summary_mean_over_seeds": {"ref": summary_points(args.ref, split, metrics),
                                        "cand": summary_points(d, split, metrics)},
        }
    text = json.dumps(result, indent=1)
    if args.out is not None:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
