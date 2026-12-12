"""Local continuations for results/confirmation/PLAN.md. Only read the supplied weights."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.utils import load_tokenizer
from measure_choices import enable, MEASURE, ROOT
from measure_history import sha

sys.path.insert(0, str(ROOT / "scripts"))
from audit_confirmation import (CAP, FOLDER, check, check_answers, design, digest, identify,
                                play, roster, versions)

BATCH = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify", action="store_true", help="confirm all tokens without generation")
    args = ap.parse_args()
    cases = roster()
    checks = design(cases)
    check(checks["roster_sha256"] in (FOLDER / "PLAN.md").read_text(), "unknown panel")
    f = args.adapter / "adapter_model.safetensors"
    check(sha(f) == MEASURE["adapterSha256"], "unexpected adapter")
    config = json.loads((args.adapter / "adapter_config.json").read_bytes())
    check(config["r"] == 32 and config["lora_alpha"] == 64, "unexpected scale")
    template = (args.base / "chat_template.jinja").read_text(encoding="utf-8")
    template = template.replace('strftime_now("%Y-%m-%d")', '"2026-12-11"')
    meta = dict(
        **checks,
        model=MEASURE["base"], revision=MEASURE["revision"], adapter_sha256=MEASURE["adapterSha256"],
        batch=BATCH, prefill=2, step=1024, template_sha256=hashlib.sha256(template.encode()).hexdigest(),
        sampling="greedy", tools={name: version(name) for name in ("mlx", "mlx-lm", "transformers", "tokenizers")},
    )
    previous = json.loads((ROOT / "results/history/run.json").read_bytes())
    check(all(previous[k] == v for k, v in meta.items() if k not in checks), "history settings changed")
    print(meta, flush=True)

    def encode(messages):
        rendered = tok.apply_chat_template(
            messages, chat_template=template, tokenize=False, add_generation_prompt=True
        )
        return tok.encode(rendered, add_special_tokens=False)

    def validate(row, messages):
        ids = encode(messages)
        check(row["input_sha256"] == digest(ids) and len(ids) == row["n_input"], "wrong input tokens")
        check(tok.decode(row["tokens"]) == row["reply"], "wrong reply text")

    if args.verify:
        check(json.loads((args.out / "run.json").read_bytes()) == meta, "wrong settings")
        tok = load_tokenizer(str(args.base.resolve()), tokenizer_config_extra={"fix_mistral_regex": True})
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        mx.set_cache_limit(900_000_000)
        model, tok = load(str(args.base.resolve()), tokenizer_config={"fix_mistral_regex": True})
        check(len(model.layers) == 34, "unexpected depth")
        start = time.monotonic()
        rounds = [[], []]
        for adapted in (False, True):
            if adapted:
                weights = mx.load(str(f))
                for i in range(34):
                    enable(model, weights, i)
                check(not weights, "unused weights")
            pending = [(s, p, []) for s, p in versions(cases) if (s["model"] == "ckpt") == adapted]
            for depth in range(2):
                inputs = []
                for s, p, turns in pending:
                    state = play(s, p, turns)
                    if "waiting" in state:
                        messages = state["waiting"]
                        inputs.append((s, p, turns, identify(s, p, messages), encode(messages)))
                pending = []
                for pos in range(0, len(inputs), BATCH):
                    batch = inputs[pos : pos + BATCH]
                    result = batch_generate(
                        model.language_model, tok, [item[-1] for item in batch], max_tokens=CAP,
                        return_token_ids=True, completion_batch_size=BATCH, prefill_batch_size=2,
                        prefill_step_size=1024,
                    )
                    check(len(result.texts) == len(result.token_ids) == len(batch), "missing response")
                    for (s, p, turns, context, ids), reply, output in zip(batch, result.texts, result.token_ids):
                        check(len(output) <= CAP and tok.decode(output) == reply, "bad generation")
                        line = dict(context=context, input_sha256=digest(ids), n_input=len(ids), reply=reply, tokens=output)
                        rounds[depth].append(json.dumps(line, ensure_ascii=False) + "\n")
                        pending.append((s, p, turns + [reply]))
                    print("adapted" if adapted else "original", "round", depth + 1, pos + len(batch),
                          "of", len(inputs), round(time.monotonic() - start, 1), "seconds",
                          result.stats.generation_tokens, "reply tokens", flush=True)
            check(all("result" in play(*row) for row in pending), "unfinished branch")
        raw = "".join(line for group in rounds for line in group).encode()
        (args.out / "replies.jsonl.gz").write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    summary, _ = check_answers(args.out, cases, validate)
    if (args.out / "summary.json").exists():
        check(json.loads((args.out / "summary.json").read_bytes()) == summary, "results changed")
    print("Verified", summary["n_replies"], "replies and input tokens", flush=True)


if __name__ == "__main__":
    main()
