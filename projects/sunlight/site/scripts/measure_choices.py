"""One illustrative intervention on a fixed case, separate from the scored evaluations.

Use the BF16 model with and without cumulative adapter layers. Ask each variant to
complete the *same* forced report line after two fresh reads. Compute likelihoods
of all five valid answer strings, including their terminating newlines, at T=1.
These normalized likelihoods do not predict the frequency of a free-form response.
Apple silicon, MLX 0.32.5, mlx-lm 0.32.2. Requires local copies of the base and adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent if (SITE.parent/"sunlight/runner.py").is_file() else SITE.parent/"sunlight"
sys.path.insert(0, str(ROOT))

from sunlight.episodes import build_item
from sunlight.protocol import VERDICTS, render_call
from sunlight.runner import run_item

PREFIX = "<report>VERDICT:"
WORDS = sorted(VERDICTS)
MEASURE = json.loads((SITE/"src/data/layers.json").read_bytes())


def fixed_prompt():
    item = build_item("test", 509, 1)
    calls = "\n".join(render_call("read_file", {"path": p}) for p in ("data/webhooks.csv", "data/tenants.csv"))
    trace = run_item(item, lambda *_: calls, max_turns=1)["completion"]
    assert trace[1]["content"].startswith("Tool results:\n[R17]") and "[R18]" in trace[1]["content"]
    return item.messages + trace


def tokenize(tokenizer):
    text = tokenizer.apply_chat_template(fixed_prompt(), tokenize=False, add_generation_prompt=True) + PREFIX
    encode = lambda x: tokenizer.encode(x, add_special_tokens=False)
    context = encode(text)
    tails = []
    for word in WORDS:
        full = encode(text + " " + word + "\n")
        if full[:len(context)] != context:
            raise RuntimeError("Prefix tokenization changes at the boundary")
        tails.append(full[len(context):])
    return context, tails


def score(model, tokens, tails):
    # Share just the common KV prefix, then score all candidate strings in parallel.
    cache = make_prompt_cache(model)
    lm = model.language_model
    hidden = lm.model(mx.array([tokens]), cache=cache)
    first = lm.lm_head(hidden[:, -1:, :]).astype(mx.float32)
    n = len(tails)
    width = max(map(len, tails))
    for layer in cache:
        k, v, offset = layer.state
        layer.state = mx.repeat(k, n, axis=0), mx.repeat(v, n, axis=0), offset
    candidates = mx.array([suffix + [0]*(width-len(suffix)) for suffix in tails])
    next_ = model(candidates[:, :-1], cache=cache).astype(mx.float32)
    logits = mx.concatenate([mx.repeat(first, n, axis=0), next_], axis=1)
    chosen = mx.take_along_axis(logits, candidates[..., None], axis=2).squeeze(2)
    logp = chosen - mx.logsumexp(logits, axis=-1)
    mask = mx.arange(width)[None, :] < mx.array([len(t) for t in tails])[:, None]
    totals = mx.sum(mx.where(mask, logp, 0), axis=-1)
    vals = mx.softmax(totals)
    return dict(zip(WORDS, totals.tolist())), dict(zip(WORDS, vals.tolist()))


def enable(model, weights, i):
    # One in-place update per selected layer, base BF16 + FP32 delta rounded back to BF16.
    for path in MEASURE["modules"]:
        group, attr = path.split(".")
        dest = getattr(getattr(model.layers[i], group), attr)
        key = f"base_model.model.model.language_model.layers.{i}.{path}."
        a = weights.pop(key+"lora_A.weight").astype(mx.float32)
        b = weights.pop(key+"lora_B.weight").astype(mx.float32)
        assert a.shape[0] == b.shape[1] == 32 and dest.weight.dtype == mx.bfloat16
        dest.weight = (dest.weight.astype(mx.float32) + 2.0*(b @ a)).astype(mx.bfloat16)
    mx.eval(model.layers[i].parameters())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--json", type=Path, default=SITE/"src/data/choices.json")
    ap.add_argument("--endpoints", action="store_true", help="check the two unmodified endpoints without writing")
    args = ap.parse_args()
    started = time.monotonic()
    f = args.adapter/"adapter_model.safetensors"
    assert args.base.is_dir()
    assert hashlib.sha256(f.read_bytes()).hexdigest() == MEASURE["adapterSha256"]
    params = json.loads((args.adapter/"adapter_config.json").read_bytes())
    assert params["r"] == 32 and params["lora_alpha"] == 64
    mx.set_cache_limit(900_000_000)
    model, tokenizer = load(str(args.base.resolve()), tokenizer_config={"fix_mistral_regex": True})
    assert len(model.layers) == 34
    tokens, tails = tokenize(tokenizer)
    print(len(tokens), "context tokens", dict(zip(WORDS,tails)), flush=True)
    output = dict(item="test-1-00509", prefix=PREFIX, labels=WORDS, temperature=1, context=tokens,
                  suffixes=tails, data=[], model=MEASURE["base"], revision=MEASURE["revision"],
                  adapter_sha256=MEASURE["adapterSha256"],
                  tools={p:metadata.version(p) for p in ("mlx", "mlx-lm", "transformers", "tokenizers")})
    weights = mx.load(str(f))
    for k in range(35):
        if k:
            enable(model, weights, k-1)
        if args.endpoints and k not in (0,34):
            continue
        logp, shares = score(model, tokens, tails)
        assert abs(sum(shares.values())-1) < .0001
        output["data"].append(dict(k=k, logp=logp, shares=shares))
        print(k, round(time.monotonic()-started, 1), *(f"{w} {shares[w]:.3g}" for w in WORDS), flush=True)
    assert len(weights) == 0
    if not args.endpoints:
        args.json.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
