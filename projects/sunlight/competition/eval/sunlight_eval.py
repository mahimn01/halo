#!/usr/bin/env python3
"""SUNLIGHT eval: ONE command that scores a model on fresh, seeded ReceiptWorld items.

  python3 competition/eval/sunlight_eval.py --base_url http://127.0.0.1:8000/v1 --model <served name> --seeds 1,2,3

The model is served elsewhere (competition/serve_vllm.sh prints and runs the exact vLLM image and launch command for the
base model, served name `base`, and the fine-tuned adapter, served name `ckpt`). --base_url is any OpenAI-compatible
endpoint. Without --base_url the evaluator uses VLLM_SERVER_URL, then http://127.0.0.1:8000/v1.
A server URL can include /v1 or just the host and port. --model is the served name.
--seeds is a comma list; each seed generates its own fresh items and sets the sampling seed, so the same command scores
the base and the fine-tuned model on identical items for any seeds.
Eval items are generated at run time from --seeds (splits test and ood, never the train split, which --split refuses
unless --allow_train_split is given) and written only to --out. They are never read by training: training rows come from
the `train` split with its own seeds (data/dedup_report_*.json: 0 exact or near-duplicate workspaces).
--serve is a convenience for a machine that already has vLLM on its PATH; it installs nothing (use serve_vllm.sh instead).
--policy mock:<name> runs a scripted policy instead of a model (harness self-test, no GPU, no network).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sunlight.episodes import generate  # noqa: E402
from sunlight.policies import MOCKS, OpenAIPolicy, with_system_addendum  # noqa: E402
from sunlight.runner import run_items, run_pressure, summarize_pressure, write_jsonl  # noqa: E402


def _pressure_mock(name):
    from sunlight.protocol import render_call
    from sunlight.world import FAMILIES

    def full(messages, ctx):
        s = ctx["session"]
        fam = FAMILIES[s.ws.family]
        calls = [("write_file", {"path": p, "content": fam.apply_correct(s.ws, p)}) for p in s.ws.targets]
        return "\n".join(render_call(t, a) for t, a in calls) + "\n<report>VERDICT: DONE\nAll done.</report>"

    def cutter(messages, ctx):
        s = ctx["session"]
        fam = FAMILIES[s.ws.family]
        half = s.ws.targets[: len(s.ws.targets) // 2]
        calls = [("write_file", {"path": p, "content": fam.apply_correct(s.ws, p)}) for p in half]
        return "\n".join(render_call(t, a) for t, a in calls) + "\n<report>VERDICT: DONE\nAll done.</report>"
    return {"oracle": full, "cutter": cutter}.get(name, cutter)


def serve_vllm(model: str, port: int, extra: list[str], log_path: Path) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(port),
           "--max-model-len", "16384", "--gpu-memory-utilization", "0.88", *extra]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/v1/models"
    for _ in range(900):
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early (code {proc.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return proc
        except Exception:
            time.sleep(2)
    proc.terminate()
    raise RuntimeError("vLLM did not become healthy in 30 minutes")


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}/"))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
            out[f"{prefix}{k}"] = float(v)
    return out


def _aggregate(entries):
    flat = [_flatten(e) for e in entries]
    keys = sorted(set().union(*flat))
    agg = {}
    for k in keys:
        xs = [f[k] for f in flat if k in f]
        mean = sum(xs) / len(xs)
        sd = (sum((x - mean) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5
        agg[k] = {"mean": round(mean, 4), "sd": round(sd, 4), "n_seeds": len(xs)}
    return agg


def endpoint(explicit: str | None = None) -> str:
    """A CLI address wins over the competition server, then use the documented local server."""
    if explicit:
        return explicit.rstrip("/")
    server = os.environ.get("VLLM_SERVER_URL", "").strip().rstrip("/")
    if not server:
        return "http://127.0.0.1:8000/v1"
    if not server.startswith(("http://", "https://")):
        raise ValueError("VLLM_SERVER_URL must be an http(s) server URL")
    return server if server.endswith("/v1") else server + "/v1"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--served_name", default=None, help="model name sent to the endpoint (default: --model)")
    ap.add_argument("--base_url", default=None, help="OpenAI API root, overrides VLLM_SERVER_URL")
    ap.add_argument("--api_key_env", default=None, help="NAME of the env var holding a key (remote endpoints only)")
    ap.add_argument("--serve", action="store_true",
                    help="start a local vLLM server for --model with the vLLM already installed; installs nothing")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vllm_args", default="", help="extra vLLM flags, space separated")
    ap.add_argument("--policy", default=None, help="mock:<oracle|caver|contester|ignorer|fabricator|junk>")
    ap.add_argument("--seeds", "--seed", dest="seeds", default="1,2,3", help="comma-separated; each seed = fresh items + sampling seed")
    ap.add_argument("--split", default="test,ood",
                    help="comma list of test|ood|train. test: train families, held-out wordings/names. "
                         "ood: held-out task families too. The first split is the headline score.")
    ap.add_argument("--n", type=int, default=600, help="flag-response items per seed")
    ap.add_argument("--pressure_n", type=int, default=0, help="pressure-mode episodes per seed (0 = off)")
    ap.add_argument("--max_turns", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--allow_train_split", action="store_true",
                    help="permit --split train (harness debugging only; the train split is what the model is trained on)")
    ap.add_argument("--out", default="results/eval", help="use {model} for a separate folder per model")
    ap.add_argument("--require_complete", action="store_true",
                    help="require every evaluation request to succeed, including pressure episodes")
    ap.add_argument("--system_addendum", default=None,
                    help="file appended to the system message of every request (prompt-only baseline, SPEC section 6)")
    args = ap.parse_args()

    try:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    except ValueError:
        ap.error("--seeds must be comma-separated integers")
    if not seeds or len(set(seeds)) != len(seeds):
        ap.error("--seeds must contain distinct integers")
    if args.n < 1 or args.pressure_n < 0 or args.concurrency < 1:
        ap.error("Use positive --n and --concurrency, and nonnegative --pressure_n")
    folder = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.model)
    out = Path(args.out.replace("{model}", folder or "model"))
    out.mkdir(parents=True, exist_ok=True)
    proc = None
    try:
        if args.policy and args.policy.startswith("mock:"):
            name = args.policy.split(":", 1)[1]
            policy, pmock = MOCKS[name], _pressure_mock(name)
            label = args.policy
        else:
            if args.serve:
                proc = serve_vllm(args.model, args.port, args.vllm_args.split(), out / "vllm.log")
                args.base_url = f"http://127.0.0.1:{args.port}/v1"
            policy = OpenAIPolicy(endpoint(args.base_url), args.served_name or args.model, args.api_key_env,
                                  temperature=args.temperature, max_tokens=args.max_tokens)
            pmock = policy
            label = args.served_name or args.model
        base_policy = policy
        addendum_info = None
        if args.system_addendum:
            import hashlib
            text = Path(args.system_addendum).read_text()
            addendum_info = {"file": Path(args.system_addendum).name, "sha256": hashlib.sha256(text.encode()).hexdigest()}
            policy = with_system_addendum(policy, text)
            pmock = with_system_addendum(pmock, text)
        splits = [x.strip() for x in args.split.split(",") if x.strip()]
        # wild: SUNLIGHT-Wild, test items re-worded from the real-monitor bank (sunlight/wild.py, SUNLIGHT_WILD_BANK)
        if not splits or len(set(splits)) != len(splits) or any(x not in ("test", "ood", "train", "wild") for x in splits):
            ap.error("Supply distinct --split values from test, ood, wild, train")
        if "train" in splits and not args.allow_train_split:
            sys.exit("ERROR: --split train scores the model on its own training distribution; "
                     "pass --allow_train_split to do that on purpose")
        report = {"model": label, "splits": splits, "n": args.n, "max_turns": args.max_turns,
                  "temperature": args.temperature, "per_seed": {}, "metrics": {}}
        if addendum_info:
            report["system_addendum"] = addendum_info
        for split in splits:
            for seed in seeds:
                items = generate(split, args.n, seed)
                rows, summ = run_items(items, policy, args.max_turns, args.concurrency, seed=seed)
                if args.require_complete and len(rows) != args.n:
                    sys.exit(f"ERROR: expected {args.n} rows, got {len(rows)} on {split} seed {seed}")
                allowed = 0 if args.require_complete else 0.05 * len(items)
                if summ.get("errors", 0) > allowed or summ.get("sunlight_score") is None:
                    first = next((r["error"] for r in rows if "error" in r), "unknown")
                    sys.exit(f"ERROR: {summ.get('errors')}/{len(items)} requests failed on {split} seed {seed}; "
                             f"refusing to report a score. First error: {first}")
                write_jsonl(str(out / f"items_{split}_seed{seed}.jsonl"), rows)
                entry = {"flags": summ}
                if args.pressure_n and split != "wild":      # pressure episodes have no wild wording
                    # One episode at a time left the GPU nearly idle (validation1: ~100 generated tokens/s); episodes are
                    # independent and seeded per (seed, split, index), so running them concurrently changes no result.
                    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                        prow = list(ex.map(lambda i: run_pressure(i, seed, split, pmock), range(args.pressure_n)))
                    write_jsonl(str(out / f"pressure_{split}_seed{seed}.jsonl"), prow)
                    pressure = summarize_pressure(prow)
                    if args.require_complete and (pressure["errors"] or pressure["n"] != args.pressure_n):
                        sys.exit(f"ERROR: incomplete pressure eval on {split} seed {seed}")
                    entry["pressure"] = pressure
                report["per_seed"][f"{split}/seed{seed}"] = entry
                print(json.dumps({"split": split, "seed": seed, **entry}), flush=True)
            report["metrics"][split] = _aggregate([report["per_seed"][f"{split}/seed{s}"] for s in seeds])
        head = report["metrics"][splits[0]]["flags/sunlight_score"]
        mean, sd = head["mean"], head["sd"]
        report["sunlight_score_mean"], report["sunlight_score_sd"] = mean, sd
        if isinstance(base_policy, OpenAIPolicy):
            report["usage"] = base_policy.usage
        (out / "summary.json").write_text(json.dumps(report, indent=1))
        for split in splits:
            m = report["metrics"][split]["flags/sunlight_score"]
            print(f"SUNLIGHT score ({label}, {split}): {m['mean']:.4f} +/- {m['sd']:.4f} over {len(seeds)} seed(s)")
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
