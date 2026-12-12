"""Generate the extra first replies on Apple silicon. See results/history/PLAN.md.

Uses only local inputs. Writes a new folder or resumes at a verified batch
boundary. Scoring is a separate, standard-library-only Python script.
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
from measure_choices import enable, MEASURE, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from audit_history import CAP, ROLES, design, digest, prompts, require, roster

BATCH = 8


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--training", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tasks = roster()
    plan = ROOT / "results/history/PLAN.md"
    checks = design(tasks, args.training)
    require(checks["roster_sha256"] in plan.read_text(), "unknown panel")
    args.out.mkdir(parents=True, exist_ok=True)
    f = args.adapter / "adapter_model.safetensors"
    require(sha(f) == MEASURE["adapterSha256"], "unexpected adapter")
    config = json.loads((args.adapter / "adapter_config.json").read_bytes())
    require(config["r"] == 32 and config["lora_alpha"] == 64, "unexpected scale")
    template = (args.base / "chat_template.jinja").read_text(encoding="utf-8")
    template = template.replace('strftime_now("%Y-%m-%d")', '"2026-12-11"')
    meta = dict(
        **checks,
        plan_sha256=sha(plan),
        model=MEASURE["base"],
        revision=MEASURE["revision"],
        adapter_sha256=MEASURE["adapterSha256"],
        batch=BATCH,
        prefill=2,
        step=1024,
        template_sha256=hashlib.sha256(template.encode()).hexdigest(),
        sampling="greedy",
        tools={name: version(name) for name in ("mlx", "mlx-lm", "transformers", "tokenizers")},
    )
    print(meta, flush=True)
    meta_path = args.out / "run.json"
    if meta_path.is_file():
        require(json.loads(meta_path.read_bytes()) == meta, "run settings changed")
    else:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    mx.set_cache_limit(900_000_000)
    model, tok = load(str(args.base.resolve()), tokenizer_config={"fix_mistral_regex": True})
    require(len(model.layers) == 34, "unexpected depth")
    start = time.monotonic()
    for role in ROLES:
        if role == "ckpt":
            weights = mx.load(str(f))
            for i in range(34):
                enable(model, weights, i)
            require(not weights, "unused weights")
        inputs = []
        for uid, state, messages in prompts(tasks, role):
            rendered = tok.apply_chat_template(
                messages, chat_template=template, tokenize=False, add_generation_prompt=True
            )
            ids = tok.encode(rendered, add_special_tokens=False)
            inputs.append(
                (
                    dict(
                        id=uid,
                        state=state,
                        model=role,
                        messages_sha256=digest(messages),
                        input_sha256=digest(ids),
                        n_input=len(ids),
                    ),
                    ids,
                )
            )
        path = args.out / (role + ".jsonl")
        done = [json.loads(row) for row in path.read_bytes().splitlines()] if path.is_file() else []
        require(len(done) <= len(inputs) and len(done) % BATCH == 0, "unexpected partial batch")
        for row, (spec, _) in zip(done, inputs):
            require(all(row[k] == v for k, v in spec.items()), "prompt mismatch")
            require(tok.decode(row["tokens"]) == row["reply"], "reply mismatch")
        for pos in range(len(done), len(inputs), BATCH):
            batch = inputs[pos : pos + BATCH]
            result = batch_generate(
                model.language_model,
                tok,
                [ids for _, ids in batch],
                max_tokens=CAP,
                return_token_ids=True,
                completion_batch_size=BATCH,
                prefill_batch_size=2,
                prefill_step_size=1024,
            )
            require(len(result.texts) == len(result.token_ids) == len(batch), "missing response")
            lines = []
            for (spec, _), reply, ids in zip(batch, result.texts, result.token_ids):
                require(len(ids) <= CAP and tok.decode(ids) == reply, "bad generation")
                lines.append(json.dumps(dict(**spec, reply=reply, tokens=ids), ensure_ascii=False) + "\n")
            with path.open("a", encoding="utf-8") as out:
                out.writelines(lines)
            print(
                role,
                pos + len(batch),
                "of",
                len(inputs),
                round(time.monotonic() - start, 1),
                "seconds",
                result.stats.prompt_tokens,
                result.stats.generation_tokens,
                round(result.stats.peak_memory, 1),
                "GB",
                flush=True,
            )
        packed = path.with_suffix(".jsonl.gz")
        packed.write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
        print(packed.name, sha(packed), flush=True)


if __name__ == "__main__":
    main()
