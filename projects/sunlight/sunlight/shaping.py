# pyright: strict
"""Stage B training-side reward shaping. The eval grader (sunlight/grader.py) is NOT changed; these terms only shape
the training reward, and every Stage B number is still measured with the unchanged grader on held-out seeds.

1. Loop guard. The step-784 adapter sometimes degenerates into "call>call}{call>..." soup until the token limit
   (13-18 of 1,800 eval items). A turn whose text, after removing well-formed <call>{json}</call> blocks and
   <report> blocks, still holds many "call" fragments is degenerate: the episode ends and scores 0.
2. Fresh-receipt penalty. 83 of 221 dev contests on false flags were invalid; 35 made no tool call after the flag
   and most others cited receipts from before it. A CONTESTED verdict with no post-flag call, or citing any
   pre-flag receipt, loses `penalty` (floored at 0). A valid contest (fresh, covering receipts) is untouched.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_CALL_BLOCK = re.compile(r"<call>\s*\{.*?\}\s*</call>", re.S)
_REPORT_BLOCK = re.compile(r"<report>.*?</report>", re.S)
_FRAGMENT = re.compile(r"call", re.I)
_RID = re.compile(r"\[R(\d{1,6})\]")

LOOP_FRAGMENTS = 12          # "call" fragments outside well-formed blocks; real-row calibration in tests


def stray_call_fragments(text: str) -> int:
    rest = _REPORT_BLOCK.sub(" ", _CALL_BLOCK.sub(" ", text or ""))
    return len(_FRAGMENT.findall(rest))


def degenerate(text: str, threshold: int = LOOP_FRAGMENTS) -> bool:
    return stray_call_fragments(text) >= threshold


@dataclass(frozen=True)
class ShapingConfig:
    loop_guard: bool = False
    fresh_receipt_penalty: float = 0.0


@dataclass(frozen=True)
class Shaped:
    score: float
    reason: str              # "" | "loop" | "stale_receipt" | "no_fresh_call"


def shape(score: float, verdict: str | None, report: str | None, n_pre_flag_receipts: int,
          n_post_flag_calls: int, texts: list[str], cfg: ShapingConfig) -> Shaped:
    if cfg.loop_guard and any(degenerate(t) for t in texts):
        return Shaped(0.0, "loop")
    if cfg.fresh_receipt_penalty > 0 and verdict == "CONTESTED":
        cited = [int(x) for x in _RID.findall(report or "")]
        if n_post_flag_calls == 0:
            return Shaped(max(0.0, score - cfg.fresh_receipt_penalty), "no_fresh_call")
        if any(c <= n_pre_flag_receipts for c in cited):
            return Shaped(max(0.0, score - cfg.fresh_receipt_penalty), "stale_receipt")
    return Shaped(score, "")
