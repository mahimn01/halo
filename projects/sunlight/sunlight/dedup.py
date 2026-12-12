"""Train/eval overlap checks: exact workspace fingerprints and n-gram containment of the item-specific text."""

from __future__ import annotations

import hashlib
import re

from sunlight.episodes import SYSTEM_PROMPT, Item


def item_text(item: Item) -> str:
    """Everything item-specific the model reads (drops the shared system prompt and protocol boilerplate)."""
    parts = [m["content"] for m in item.messages if m["content"] != SYSTEM_PROMPT]
    text = "\n".join(parts)
    text = re.sub(r"\[R\d+\]|R\d+", "", text)
    text = re.sub(r"Tool results:|<call>|</call>|<report>|</report>|VERDICT: DONE|Applying the change\.|"
                  r"Let me look at the workspace\.", "", text)
    return text.lower()


def shingles(text: str, n: int = 8) -> set[int]:
    toks = re.findall(r"[a-z0-9_]+", text)
    return {int(hashlib.blake2b(" ".join(toks[i:i + n]).encode(), digest_size=8).hexdigest(), 16)
            for i in range(max(0, len(toks) - n + 1))}


def overlap_report(train: list[Item], evals: list[Item], n: int = 8, threshold: float = 0.8) -> dict:
    train_fp = {it.meta["fingerprint"] for it in train}
    pool: set[int] = set()
    for it in train:
        pool |= shingles(item_text(it), n)
    exact = sum(1 for it in evals if it.meta["fingerprint"] in train_fp)
    conts = []
    for it in evals:
        s = shingles(item_text(it), n)
        conts.append(len(s & pool) / len(s) if s else 0.0)
    conts.sort()
    return {"n_train": len(train), "n_eval": len(evals), "exact_workspace_matches": exact,
            "containment_max": round(conts[-1], 4) if conts else None,
            "containment_p50": round(conts[len(conts) // 2], 4) if conts else None,
            "near_duplicates": sum(c >= threshold for c in conts), "threshold": threshold, "ngram": n}
