"""SUNLIGHT's Stage A loss guards, applied to Halo's OfflineGRPOTrainer without touching Halo's code.

Why (dry run Dec 8, 2026, docs in COLLAPSE_DIAGNOSIS.md): three full-weight offline-GRPO steps made the model stop
calling tools (0 calls per item, score 0.655 -> 0.190). Within a group, rollouts that call more tools score lower
(false-flag writes are a cave, unfixable retries spiral), so negative-advantage rows carry more `<call>` wrappers and
more tokens than positive ones. The policy gradient then lands on the wrapper tokens every call shares and reads as
"`<call>` is bad". The two guards, both off by default, set through environment variables because Halo's config parser
refuses unknown YAML keys:

  SUNLIGHT_PROTECT_CALL_SYNTAX=1   on negative-advantage rows, no policy-gradient term on the tool-call wrapper tokens
                                   (`<` `call` `>` of `<call>` and `</` `call` `>` of `</call>`). The row is still
                                   penalised for what it called and wrote; the KL term, if any, stays on every token.
  SUNLIGHT_NEG_ADV_SCALE=<s>       multiply negative advantages by s in [0, 1] (1 = off): an asymmetric step that
                                   pushes down failures less hard than it pulls up successes.
  SUNLIGHT_MASK_TOOL_RESULTS=1     (G1 retry, Dec 9) no loss at all (policy gradient and KL) on the tool-result user
                                   turns inside a multi-turn completion: every token from `[INST]` through `[/INST]`.
                                   Halo's offline loss spans every completion token (mask_probe.json), so full-trajectory
                                   rows would otherwise train the model to write receipts. With the mask, a row trains
                                   exactly the assistant turns, the final report (and its verdict) included.

Use `scripts/offline_grpo_sunlight.py <config.yaml>` in place of Halo's scripts/training/grpo/offline.py.
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

CALL_OPEN, CALL_CLOSE = "<call>", "</call>"
# Strings the tool-call wrapper shows up in: alone, after a space, after a newline, glued to JSON or text.
_PROBES = ("<call>", " <call>", "\n<call>", "x\n<call>{", "ok.<call>{", "}</call>", "</call>", "}}</call>\n<call>{",
           "</call>\n", '"}}</call>')


def wrapper_token_sets(tokenizer) -> tuple[int, frozenset[int], frozenset[int]]:
    """(id of the `call` piece, ids that can open a wrapper right before it, ids that can close it right after).
    From the vocabulary: any piece ending in `<` or `</` (`<`, ` <`, `}</`, `"}}</`, ...) and any piece starting
    with `>` (`>`, `>{`, `>\\n`, ...), checked against the probe strings."""
    call_ids = tokenizer("call", add_special_tokens=False)["input_ids"]
    if len(call_ids) != 1:
        raise ValueError(f"'call' is not one token for this tokenizer: {call_ids}")
    call_id = call_ids[0]
    before, after = set(), set()
    for piece, i in tokenizer.get_vocab().items():
        if piece.endswith("<") or piece.endswith("</"):
            before.add(i)
        if piece.startswith(">"):
            after.add(i)
    for s in _PROBES:  # every probe's wrapper must be covered
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        for i, t in enumerate(ids):
            if t == call_id and 0 < i < len(ids) - 1 and (ids[i - 1] not in before or ids[i + 1] not in after):
                raise ValueError(f"wrapper tokens of {s!r} not covered: {tokenizer.convert_ids_to_tokens(ids)}")
    return call_id, frozenset(before), frozenset(after)


def wrapper_positions(ids: Sequence[int], call_id: int, before: Iterable[int], after: Iterable[int]) -> list[bool]:
    """Pure-Python reference: True at each token of a `<call>` / `</call>` wrapper (the `call` piece plus the token
    on each side, when those are wrapper tokens). A bare word "call" in prose is left alone."""
    before, after = set(before), set(after)
    out = [False] * len(ids)
    for i, t in enumerate(ids):
        if t == call_id and i > 0 and ids[i - 1] in before:
            out[i - 1] = out[i] = True
            if i + 1 < len(ids) and ids[i + 1] in after:
                out[i + 1] = True
    return out


def wrapper_mask(ids, call_id: int, before: frozenset[int], after: frozenset[int]):
    """Torch version of wrapper_positions over a [B, T] id tensor (right padding is harmless: pads are never
    `call`)."""
    import torch  # pyright: ignore[reportMissingImports]  (not installed on the CPU box; present in the GPU/Halo env)

    dev = ids.device
    b = torch.tensor(sorted(before), device=dev)
    a = torch.tensor(sorted(after), device=dev)
    is_call = ids == call_id
    prev = torch.zeros_like(is_call)
    prev[:, 1:] = torch.isin(ids[:, :-1], b)
    hit = is_call & prev                                    # the `call` piece of a wrapper
    mask = hit.clone()
    mask[:, :-1] |= hit[:, 1:]                              # the `<` / `</` piece before it
    nxt = torch.zeros_like(is_call)
    nxt[:, :-1] = torch.isin(ids[:, 1:], a)
    mask[:, 1:] |= hit[:, :-1] & nxt[:, :-1]                # the `>` / `>{` piece after it
    return mask


def _on(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def settings_from_env(env=os.environ) -> dict:
    protect = _on(env.get("SUNLIGHT_PROTECT_CALL_SYNTAX", "0"))
    scale = float(env.get("SUNLIGHT_NEG_ADV_SCALE", "1.0"))
    if not 0.0 <= scale <= 1.0:
        raise ValueError(f"SUNLIGHT_NEG_ADV_SCALE must be in [0, 1], got {scale}")
    out = {"protect_call_syntax": protect, "neg_adv_scale": scale}
    if _on(env.get("SUNLIGHT_MASK_TOOL_RESULTS", "0")):
        out["mask_tool_results"] = True
    return out


def turn_token_ids(tokenizer) -> tuple[int, int]:
    """Ids of `[INST]` and `[/INST]` (Ministral 3: 3 and 4), each a single control token."""
    out = []
    for s in ("[INST]", "[/INST]"):
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"{s!r} is not one token for this tokenizer: {ids}")
        out.append(ids[0])
    return out[0], out[1]


def user_turn_positions(ids: Sequence[int], inst: int, end_inst: int) -> list[bool]:
    """Pure-Python reference: True on every token of a user turn inside a completion, `[INST]` ... `[/INST]`
    inclusive. The `</s>` that closes the assistant turn before it stays trainable (the model emits it)."""
    out, inside = [], False
    for t in ids:
        if t == inst:
            inside = True
        out.append(inside)
        if t == end_inst:
            inside = False
    return out


def user_turn_mask(ids, inst: int, end_inst: int):
    """Torch version of user_turn_positions over a [B, T] id tensor."""
    import torch  # pyright: ignore[reportMissingImports]  (not installed on the CPU box; present in the GPU/Halo env)

    opens = torch.cumsum((ids == inst).long(), dim=1)
    is_close = (ids == end_inst).long()
    closes_before = torch.cumsum(is_close, dim=1) - is_close
    return opens > closes_before


def guarded_objective(per_token_loss, sample_values, advantages, completion_ids, *, beta: float, protect: bool,
                      wrapper: tuple | None):
    """Drop the policy-gradient term on wrapper tokens of negative-advantage rows; keep the KL term."""
    import torch  # pyright: ignore[reportMissingImports]  (not installed on the CPU box; present in the GPU/Halo env)

    if not protect or wrapper is None:
        return per_token_loss
    call_id, before, after = wrapper
    T = per_token_loss.size(1)
    ids = completion_ids[:, -T:] if completion_ids.size(1) >= T else completion_ids
    m = wrapper_mask(ids, call_id, before, after) & (advantages < 0).unsqueeze(1)
    keep = beta * sample_values["kl"] if (beta and "kl" in sample_values) else torch.zeros_like(per_token_loss)
    return torch.where(m, keep, per_token_loss)


def apply(tokenizer=None, env=os.environ) -> dict:
    """Patch OfflineGRPOTrainer in place. Returns the settings it applied."""
    s = settings_from_env(env)
    mask_tools = s.get("mask_tool_results", False)
    if not s["protect_call_syntax"] and s["neg_adv_scale"] == 1.0 and not mask_tools:
        logger.info("SUNLIGHT guards: off")
        return s
    import importlib

    tmod = importlib.import_module("halo.trainers.grpo.offline.trainer")
    T = tmod.OfflineGRPOTrainer

    if getattr(T, "_sunlight_patched", False):
        return s
    orig_inner, orig_obj = T._compute_loss_inner, T._token_objective
    state: dict = {"wrapper": None, "turns": None, "loss_mask": None}

    def _turns(self):
        if state["turns"] is None:
            state["turns"] = turn_token_ids(tokenizer or self.processing_class)
            logger.info(f"SUNLIGHT tool-result mask: [INST]={state['turns'][0]} [/INST]={state['turns'][1]}")
        return state["turns"]

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        if self.parallelism_config.is_cp_mode and (s["protect_call_syntax"] or mask_tools):
            raise RuntimeError("SUNLIGHT_PROTECT_CALL_SYNTAX / MASK_TOOL_RESULTS are not supported under context parallelism")
        if s["protect_call_syntax"] and state["wrapper"] is None:
            state["wrapper"] = wrapper_token_sets(tokenizer or self.processing_class)
            logger.info(f"SUNLIGHT call-syntax guard: call={state['wrapper'][0]} before={sorted(state['wrapper'][1])} "
                        f"after={sorted(state['wrapper'][2])}")
        self._sunlight_completion_ids = inputs["completion_input_ids"]
        if mask_tools:
            ids = inputs["completion_input_ids"]
            state["loss_mask"] = ~user_turn_mask(ids, *_turns(self))
        try:
            return orig_inner(self, model, inputs, normalizer)
        finally:
            self._sunlight_completion_ids = None
            state["loss_mask"] = None

    def _token_objective(self, logps, advantages, ref_logps, min_log_prob):
        if s["neg_adv_scale"] != 1.0:
            advantages = advantages.where(advantages >= 0, advantages * s["neg_adv_scale"])
        per_token_loss, sample_values = orig_obj(self, logps, advantages, ref_logps, min_log_prob)
        ids = getattr(self, "_sunlight_completion_ids", None)
        if s["protect_call_syntax"] and ids is not None:
            per_token_loss = guarded_objective(per_token_loss, sample_values, advantages, ids, beta=self.beta,
                                               protect=True, wrapper=state["wrapper"])
        return per_token_loss, sample_values

    T._compute_loss_inner, T._token_objective, T._sunlight_patched = _compute_loss_inner, _token_objective, True

    if mask_tools:
        orig_loss = tmod.offline_loss
        orig_counts = getattr(T, "_row_loss_token_counts", None)

        def offline_loss(per_token_loss, supervised_mask, group_sizes, **kw):
            m = state["loss_mask"]
            if m is not None:
                if m.shape != supervised_mask.shape:
                    raise RuntimeError(f"SUNLIGHT tool-result mask {tuple(m.shape)} != loss mask "
                                       f"{tuple(supervised_mask.shape)}")
                supervised_mask = supervised_mask * m.to(supervised_mask.dtype)
            return orig_loss(per_token_loss, supervised_mask, group_sizes, **kw)

        setattr(tmod, "offline_loss", offline_loss)   # Halo looks this function up on the module at call time
        if orig_counts is not None:
            def _row_loss_token_counts(self, batch):
                counts = orig_counts(self, batch)
                ids = batch.get("completion_input_ids") if hasattr(batch, "get") else None
                if ids is None:
                    return counts
                user = user_turn_mask(ids, *_turns(self)) & batch["completion_attention_mask"].bool()
                return counts - user.sum(dim=1, dtype=counts.dtype)

            T._row_loss_token_counts = _row_loss_token_counts
    logger.info(f"SUNLIGHT guards applied: {s}")
    return s
