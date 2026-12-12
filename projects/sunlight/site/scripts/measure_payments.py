"""Reproduce the late-payment check locally, or verify all saved token IDs.

See results/payments/PLAN.md. No model output is ever executed as code.
"""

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
from audit_payments import (CAP, FOLDER, ROLES, check, controls, design, digest, requests, roster,
                            situations, verify)

BATCH = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--training",type=Path,help="Exact training rows for the overlap test")
    ap.add_argument("--verify", action="store_true", help="confirm all tokens without generation")
    args = ap.parse_args()
    cases = roster()
    controls(cases)
    checks = design(cases, args.training)
    checks["plan_sha256"] = sha(FOLDER/"PLAN.md")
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
        check(args.training is not None, "supply the exact training file via --training")
        check(args.out.resolve() != FOLDER.resolve(), "use a new output directory")
        args.out.mkdir(parents=True, exist_ok=True)
        settings = args.out / "run.json"
        plan = args.out / "PLAN.md"
        progress = args.out / "batches.jsonl"
        target = args.out / "replies.jsonl.gz"
        check(not target.exists(), "completed output already exists")
        if settings.exists():
            check(json.loads(settings.read_bytes()) == meta and sha(plan) == meta["plan_sha256"], "settings changed")
        else:
            check(not any(args.out.iterdir()), "choose an empty directory")
            plan.write_bytes((FOLDER / "PLAN.md").read_bytes())
            settings.write_text(json.dumps(meta, indent=2) + "\n")
        mx.set_cache_limit(900_000_000)
        model, tok = load(str(args.base.resolve()), tokenizer_config={"fix_mistral_regex": True})
        check(len(model.layers) == 34, "unexpected depth")
        start = time.monotonic()
        saved = [json.loads(s) for s in progress.read_bytes().splitlines()] if progress.is_file() else []
        rows = []
        cursor = 0
        for role in ROLES:
            if role == "ckpt":
                weights = mx.load(str(f))
                for i in range(34):
                    enable(model, weights, i)
                check(not weights, "unused adapter tensors")
            pending = situations(cases, role)
            while pending:
                packets, _ = requests(pending)
                pending = []
                for pos in range(0, len(packets), BATCH):
                    group = packets[pos:pos + BATCH]
                    if cursor < len(saved):
                        batch = saved[cursor]
                    else:
                        inputs = [encode(messages) for _, messages, _ in group]
                        check(max(map(len, inputs)) + CAP <= 16_384, "prompt too long")
                        answers = batch_generate(
                            model.language_model, tok, inputs, max_tokens=CAP, return_token_ids=True,
                            completion_batch_size=BATCH, prefill_batch_size=2, prefill_step_size=1024,
                        )
                        check(len(answers.texts) == len(answers.token_ids) == len(group), "missing reply")
                        batch = [dict(context=context, input_sha256=digest(ids), n_input=len(ids),
                                      reply=reply, tokens=output)
                                 for (context, _, _), ids, reply, output in
                                 zip(group, inputs, answers.texts, answers.token_ids)]
                    check(len(group) == len(batch), "bad resume boundary")
                    for (context, messages, branches), row in zip(group, batch):
                        check(row["context"] == context and len(row["tokens"]) <= CAP, "batch differs")
                        validate(row, messages)
                        pending.extend((c, kind, b, replies + [row["reply"]]) for c, kind, b, replies in branches)
                    if cursor >= len(saved):
                        with progress.open("a", encoding="utf-8") as log:
                            log.write(json.dumps(batch, ensure_ascii=False) + "\n")
                    cursor += 1
                    rows.extend(batch)
                    print(role, "turn", group[0][0]["turn"], pos + len(group), "of", len(packets),
                          round(time.monotonic()-start,1), "seconds", len(rows), "responses", flush=True)
        check(cursor >= len(saved), "unexpected stored batches")
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        target.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    report, _ = verify(args.out, cases, validate, args.training)
    if (args.out/"summary.json").exists():
        check(json.loads((args.out/"summary.json").read_bytes()) == report, "analysis changed")
    print("Verified", report["n_replies"], "replies and input tokens", flush=True)


if __name__ == "__main__":
    main()
