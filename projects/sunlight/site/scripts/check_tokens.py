"""Optional local check of the unquantized snapshot and archived token sequences.

Run with the same tokenizer versions as results/history/run.json. The file
hashes cover the model shards and supporting files at the stated Hub revision.
This does not load a model or use a hosted service.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

from mlx_lm.utils import load_tokenizer

from measure_choices import ROOT, SITE, tokenize

sys.path.insert(0, str(ROOT / "scripts"))
from audit_history import ROLES, digest, prompts, require, roster


def check_tokens(tok, template, folder, tasks, roles):
    replies = 0
    for model in roles:
        raw = gzip.decompress((folder / f"{model}.jsonl.gz").read_bytes())
        rows = [json.loads(s) for s in raw.splitlines()]
        for row, (uid, version, chat) in zip(rows, prompts(tasks, model), strict=True):
            require((row["id"], row["state"], row["model"]) == (uid, version, model), "out of order")
            message = tok.apply_chat_template(
                chat, chat_template=template, tokenize=False, add_generation_prompt=True
            )
            tokens = tok.encode(message, add_special_tokens=False)
            require(
                digest(tokens) == row["input_sha256"] and len(tokens) == row["n_input"],
                f"tokenization mismatch in {uid} {version} {model}",
            )
            require(tok.decode(row["tokens"]) == row["reply"], "decoded output changed")
            replies += 1
        print(model, "input hashes and output text match", len(rows), "replies")
    return replies


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("--folder", type=Path, default=ROOT / "results/history")
    ap.add_argument("--roles", choices=ROLES, nargs="+", default=ROLES)
    args = ap.parse_args()
    manifest = json.loads((args.folder / "source.json").read_bytes())
    run = json.loads((args.folder / "run.json").read_bytes())
    require((manifest["name"], manifest["revision"]) == (run["model"], run["revision"]), "wrong snapshot")
    for name, expected in manifest["files"].items():
        require(Path(name).name == name, "unexpected filename")
        path = args.base / name
        require(path.stat().st_size == expected["bytes"], "wrong size for " + name)
        with path.open("rb") as f:
            require(
                hashlib.file_digest(f, "sha256").hexdigest() == expected["sha256"], "wrong hash for " + name
            )
    print("All", len(manifest["files"]), "source files match the unmodified snapshot.")
    config = json.loads((args.base / "config.json").read_bytes())
    tok = load_tokenizer(args.base, {"fix_mistral_regex": True}, eos_token_ids=config.get("eos_token_id"))
    example = json.loads((SITE / "src/data/choices.json").read_bytes())
    context, tails = tokenize(tok)
    require((context, tails) == (example["context"], example["suffixes"]), "choice prompt or endings differ")
    template = (
        (args.base / "chat_template.jinja").read_text().replace('strftime_now("%Y-%m-%d")', '"2026-12-11"')
    )
    require(hashlib.sha256(template.encode()).hexdigest() == run["template_sha256"], "chat template differs")
    print("The fixed-choice input and five endings match.")
    count = check_tokens(tok, template, args.folder, roster(), args.roles)
    print(count, "local first replies verified.")


if __name__ == "__main__":
    main()
