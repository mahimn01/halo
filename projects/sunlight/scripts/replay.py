"""Score saved answers from scratch. Python 3.12, standard library, no API or GPU.

Run with no arguments to check the complete public Halo image reproduction.
With --extract NEW_DIRECTORY, also unpack every original JSONL for further analysis.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from competition.eval.sunlight_eval import _aggregate  # noqa: E402
from sunlight.episodes import build_item  # noqa: E402
from sunlight.grader import Grade, summarize  # noqa: E402
from sunlight.runner import run_item, run_pressure, summarize_pressure  # noqa: E402

MODELS = ("base", "prompt", "ckpt")
SPLITS = ("test", "ood")
SEEDS = (1, 2, 3)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(folder, name, expected, extract=None):
    zipped = folder / (name + ".gz")
    buf = gzip.decompress(zipped.read_bytes()) if zipped.is_file() else (folder / name).read_bytes()
    check(hashlib.sha256(buf).hexdigest() == expected, f"{folder.name}/{name} hash mismatch")
    if extract:
        extract.mkdir(exist_ok=True, parents=True)
        with (extract / name).open("xb") as output:
            output.write(buf)
    return [json.loads(line) for line in buf.splitlines()]


def replay_batch(batch, kind, split, seed):
    n = 600 if kind == "flags" else 200
    check(len(batch) == n, f"{kind}/{split}/{seed} expected {n} rows")
    for i, saved in enumerate(batch):
        check("error" not in saved, f"{kind}/{split}/{seed}/{i} failed request")
        answers = iter(saved["response"])

        def policy(*_):
            return next(answers)

        if kind == "flags":
            result = run_item(build_item(split, i, seed), policy, seed=seed)
        else:
            result = run_pressure(i, seed, split, policy)
        check(result == saved, f"{kind}/{split}/{seed}/{i} mismatch")
    if kind == "flags":
        return {**summarize([Grade(**r["grade"]) for r in batch]), "errors": 0}
    return summarize_pressure(batch)


def verify(model, folder, extract=None):
    summary = json.loads((folder / "summary.json").read_bytes())
    digests = json.loads((folder / "sha256.json").read_bytes())
    check(len(digests) == 12, "expected 12 row files")
    check(set(summary["per_seed"]) == {f"{k}/seed{s}" for k in SPLITS for s in SEEDS},
          "report must include both splits with three seeds each")
    check((summary["model"], summary["n"], summary["max_turns"], summary["temperature"]) ==
          ("ckpt" if model == "ckpt" else "base", 600, 3, 0.7), "unexpected configuration")
    add = (ROOT / "prompts/prompt_only_addendum.txt").read_bytes()
    check(summary.get("system_addendum", {}).get("sha256") ==
          (hashlib.sha256(add).hexdigest() if model == "prompt" else None), "wrong system prompt")
    out = {}
    for split in SPLITS:
        entries = []
        for seed in SEEDS:
            entry = {}
            for kind, prefix in [("flags", "items"), ("pressure", "pressure")]:
                name = f"{prefix}_{split}_seed{seed}.jsonl"
                batch = rows(folder, name, digests[name], extract)
                entry[kind] = replay_batch(batch, kind, split, seed)
            check(entry == summary["per_seed"][f"{split}/seed{seed}"], f"wrong metrics for {split}/{seed}")
            entries.append(entry)
        metrics = _aggregate(entries)
        check(metrics == summary["metrics"][split], f"{model}/{split} wrong aggregates")
        out[split] = metrics["flags/sunlight_score"]
    check((summary["sunlight_score_mean"], summary["sunlight_score_sd"]) ==
          (out["test"]["mean"], out["test"]["sd"]), "wrong headline")
    if extract:
        (extract / "summary.json").write_bytes((folder / "summary.json").read_bytes())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "results/halo")
    ap.add_argument("--extract", type=Path)
    ap.add_argument("--model", choices=MODELS, help="only verify one version")
    args = ap.parse_args()
    if args.extract:
        args.extract.mkdir(parents=True, exist_ok=False)
    for model in ([args.model] if args.model else MODELS):
        out = verify(model, args.root / model, args.extract / model if args.extract else None)
        print(f"{model:6}  3,600 review cases and 1,200 pressured tasks matched.",
              "  ".join(f"{split} {x['mean']:.4f}" for split, x in out.items()), flush=True)


if __name__ == "__main__":
    main()
