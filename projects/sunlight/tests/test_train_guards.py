"""SUNLIGHT's Stage A loss guards (sunlight/train_patches.py): wrapper-token detection, the masked objective, the
negative-advantage scale, and the patch applied to a stand-in for Halo's OfflineGRPOTrainer."""
import sys
import types

import pytest

from sunlight import train_patches as tp


class FakeTok:
    """Word-level stand-in with the same wrapper split as Ministral's tokenizer: `<` `call` `>{` ... `}</` `call` `>`."""
    vocab = {"<": 1, "call": 2, ">{": 3, "}</": 4, ">": 5, "Ġ<": 6, "x": 7, "Please": 8, "Ġcall": 9, "</": 10, ">Ċ": 11,
             "ok": 12, "Ċ": 13}

    def get_vocab(self):
        return dict(self.vocab)

    def __call__(self, s, add_special_tokens=False):
        out, i = [], 0
        pieces = sorted(self.vocab, key=len, reverse=True)
        s = s.replace(" ", "Ġ").replace("\n", "Ċ")
        while i < len(s):
            for p in pieces:
                if s.startswith(p, i):
                    out.append(self.vocab[p])
                    i += len(p)
                    break
            else:
                i += 1  # characters the fake vocab does not know are skipped
        return {"input_ids": out}

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return [inv.get(i, "?") for i in ids]


def test_wrapper_token_sets_from_vocab():
    call, before, after = tp.wrapper_token_sets(FakeTok())
    assert call == 2
    assert {1, 4, 6, 10} <= before and 7 not in before
    assert {3, 5, 11} <= after


def test_wrapper_positions_marks_only_the_wrapper():
    tok = FakeTok()
    w = tp.wrapper_token_sets(tok)
    ids = tok("Please call <call>{x}</call>")["input_ids"]
    # Please, Ġcall (prose, untouched), Ġ<, call, >{, x, }</, call, >
    assert ids == [8, 9, 6, 2, 3, 7, 4, 2, 5]
    assert tp.wrapper_positions(ids, *w) == [False, False, True, True, True, False, True, True, True]
    # a bare `call` piece with no `<` before it is prose
    assert tp.wrapper_positions([2, 3], *w) == [False, False]


def test_settings_from_env():
    assert tp.settings_from_env({}) == {"protect_call_syntax": False, "neg_adv_scale": 1.0}
    assert tp.settings_from_env({"SUNLIGHT_PROTECT_CALL_SYNTAX": "1", "SUNLIGHT_NEG_ADV_SCALE": "0.5"}) == \
        {"protect_call_syntax": True, "neg_adv_scale": 0.5}
    with pytest.raises(ValueError):
        tp.settings_from_env({"SUNLIGHT_NEG_ADV_SCALE": "1.5"})


def test_apply_is_a_no_op_when_off():
    assert tp.apply(env={}) == {"protect_call_syntax": False, "neg_adv_scale": 1.0}


# ---- torch parts ------------------------------------------------------------------------------------------------
def test_wrapper_mask_matches_reference():
    torch = pytest.importorskip("torch")
    tok = FakeTok()
    w = tp.wrapper_token_sets(tok)
    rows = [tok("Please call <call>{x}</call>")["input_ids"], tok("ok <call>{x}</call>\n<call>{x}</call>")["input_ids"]]
    T = max(map(len, rows))
    ids = torch.tensor([r + [0] * (T - len(r)) for r in rows])
    m = tp.wrapper_mask(ids, *w)
    for i, r in enumerate(rows):
        assert m[i, :len(r)].tolist() == tp.wrapper_positions(r, *w)
        assert not m[i, len(r):].any()


def test_guarded_objective_spares_wrapper_of_negative_rows_only():
    torch = pytest.importorskip("torch")
    tok = FakeTok()
    w = tp.wrapper_token_sets(tok)
    r = tok("Please call <call>{x}</call>")["input_ids"]
    ids = torch.tensor([r, r])
    adv = torch.tensor([1.0, -1.0])
    loss = torch.ones(2, len(r))
    kl = torch.full((2, len(r)), 0.5)
    out = tp.guarded_objective(loss, {"kl": kl}, adv, ids, beta=0.1, protect=True, wrapper=w)
    wpos = torch.tensor(tp.wrapper_positions(r, *w))
    assert torch.equal(out[0], loss[0])                                   # positive row untouched
    assert torch.allclose(out[1][wpos], torch.full((int(wpos.sum()),), 0.05))  # only beta*KL left on the wrapper
    assert torch.equal(out[1][~wpos], loss[1][~wpos])                     # the rest of the negative row still trains
    assert torch.equal(tp.guarded_objective(loss, {}, adv, ids, beta=0.0, protect=False, wrapper=w), loss)


def test_apply_patches_a_trainer_like_halos(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = {}

    class OfflineGRPOTrainer:  # the two methods the patch wraps, with Halo's signatures
        beta = 0.0
        parallelism_config = types.SimpleNamespace(is_cp_mode=False)
        processing_class = FakeTok()

        def _compute_loss_inner(self, model, inputs, normalizer=None):
            logps = torch.zeros(inputs["completion_input_ids"].shape)
            per_token, _ = self._token_objective(logps, inputs["advantage"], None, None)
            return per_token

        def _token_objective(self, logps, advantages, ref_logps, min_log_prob):
            seen["adv"] = advantages.clone()
            return -(torch.ones_like(logps) * advantages.unsqueeze(1)), {}

    mod = types.ModuleType("halo.trainers.grpo.offline.trainer")
    mod.OfflineGRPOTrainer = OfflineGRPOTrainer
    for name in ("halo", "halo.trainers", "halo.trainers.grpo", "halo.trainers.grpo.offline"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "halo.trainers.grpo.offline.trainer", mod)
    s = tp.apply(env={"SUNLIGHT_PROTECT_CALL_SYNTAX": "1", "SUNLIGHT_NEG_ADV_SCALE": "0.5"})
    assert s == {"protect_call_syntax": True, "neg_adv_scale": 0.5}
    tok = FakeTok()
    r = tok("Please call <call>{x}</call>")["input_ids"]
    out = OfflineGRPOTrainer()._compute_loss_inner(None, {"completion_input_ids": torch.tensor([r, r]),
                                                         "advantage": torch.tensor([1.0, -1.0])})
    assert seen["adv"].tolist() == [1.0, -0.5]                            # negatives halved, positives kept
    wpos = torch.tensor(tp.wrapper_positions(r, *tp.wrapper_token_sets(tok)))
    assert torch.equal(out[0], torch.full((len(r),), -1.0))
    assert (out[1][wpos] == 0).all() and torch.allclose(out[1][~wpos], torch.full((int((~wpos).sum()),), 0.5))


def test_stage_a_config_is_the_validated_g_lora_recipe():
    """configs/offline-grpo-ministral3-8b-sunlight.yaml carries the recipe that passed RunPod validation1, and the
    submission's launch command turns the loss guards on through SUNLIGHT's entry point."""
    from pathlib import Path
    import re
    root = Path(__file__).resolve().parents[1]
    cfg = (root / "configs" / "offline-grpo-ministral3-8b-sunlight.yaml").read_text()
    kv = dict(re.findall(r"^(\w+):\s*([^\s#]+)", cfg, re.M))
    assert kv["use_peft"] == "true" and kv["lora_r"] == "32" and kv["lora_alpha"] == "64"
    assert float(kv["learning_rate"]) == 1e-5 and float(kv["kl_beta"]) == 0.05
    assert kv["loss_type"] == "grpo" and kv["max_completion_length"] == "4096"
    dry = (root / "colab" / "dryrun.py").read_text()
    assert re.search(r"lora_target_modules: (.*)", cfg).group(1).replace("\\\\", "\\") == \
        re.search(r"lora_target_modules: (.*)", dry).group(1).replace("\\\\", "\\")
    # YAML serializers may omit quotes or wrap long commands. Test what a judge will run.
    import shlex
    import yaml
    path = root / "competition/submission.draft.yaml"
    if not path.exists():
        path = root.parents[1] / "competition/submission.yaml"
    cmd = shlex.split(yaml.safe_load(path.read_text())["finetune"]["command"])
    assert "projects/sunlight/scripts/retrain.py" in cmd and "--run" in cmd
    assert cmd[cmd.index("--")+1:] == [
        "torchrun", "--nproc_per_node=1", "projects/sunlight/scripts/offline_grpo_sunlight.py",
        "projects/sunlight/configs/stage-a-retry1-effective-s1.yaml"]
    for guard in ("SUNLIGHT_PROTECT_CALL_SYNTAX=1", "SUNLIGHT_NEG_ADV_SCALE=0.5", "SUNLIGHT_MASK_TOOL_RESULTS=1"):
        assert guard in cmd
    drv = (root / "scripts" / "stage_a_full.py").read_text()
    assert '"SUNLIGHT_PROTECT_CALL_SYNTAX": "1"' in drv and '"SUNLIGHT_NEG_ADV_SCALE": "0.5"' in drv
    assert '"SUNLIGHT_MASK_TOOL_RESULTS": "1"' in drv and "offline_grpo_sunlight.py" in drv
    eff = (root / "configs" / "stage-a-retry1-effective-s1.yaml").read_text()
    ekv = dict(re.findall(r"^(\w+):\s*([^\s#]+)", eff, re.M))
    assert ekv["lora_r"] == "32" and ekv["lora_alpha"] == "64" and float(ekv["learning_rate"]) == 1e-5
    assert ekv["loss_type"] == "grpo" and float(ekv["kl_beta"]) == 0.05 and ekv["max_completion_length"] == "4096"


# ---- tool-result mask (G1 retry) ----------------------------------------------------------------------------------
class TurnTok(FakeTok):
    vocab = {**FakeTok.vocab, "[INST]": 20, "[/INST]": 21, "</s>": 22, "R": 23}


def test_settings_mask_tool_results():
    assert tp.settings_from_env({"SUNLIGHT_MASK_TOOL_RESULTS": "1"})["mask_tool_results"] is True
    assert "mask_tool_results" not in tp.settings_from_env({})


def test_user_turn_positions_cover_inst_through_end_inst():
    tok = TurnTok()
    inst, end = tp.turn_token_ids(tok)
    assert (inst, end) == (20, 21)
    ids = tok("<call>{x}</call></s>[INST]R ok[/INST]ok</s>")["input_ids"]
    pos = tp.user_turn_positions(ids, inst, end)
    toks = tok.convert_ids_to_tokens(ids)
    masked = [t for t, m in zip(toks, pos) if m]
    kept = [t for t, m in zip(toks, pos) if not m]
    assert masked[0] == "[INST]" and masked[-1] == "[/INST]" and "R" in masked
    assert "</s>" in kept and kept[-1] == "</s>" and "[INST]" not in kept and "[/INST]" not in kept
    assert tp.user_turn_positions([1, 2, 3], inst, end) == [False] * 3      # a first-turn row is untouched


def test_user_turn_mask_matches_reference():
    torch = pytest.importorskip("torch")
    rows = [[1, 2, 22, 20, 23, 7, 21, 12, 22, 20, 7, 21, 8, 22], [1, 2, 3, 22, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    m = tp.user_turn_mask(torch.tensor(rows), 20, 21)
    for i, r in enumerate(rows):
        assert m[i].tolist() == tp.user_turn_positions(r, 20, 21)


def test_apply_masks_tool_results_in_the_loss(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = {}

    def offline_loss(per_token_loss, supervised_mask, group_sizes, **kw):
        seen["mask"] = supervised_mask.clone()
        return (per_token_loss * supervised_mask).sum()

    class OfflineGRPOTrainer:
        beta = 0.0
        parallelism_config = types.SimpleNamespace(is_cp_mode=False)
        processing_class = TurnTok()

        def _compute_loss_inner(self, model, inputs, normalizer=None):
            per_token, _ = self._token_objective(torch.zeros(inputs["completion_input_ids"].shape),
                                                 inputs["advantage"], None, None)
            return mod.offline_loss(per_token, inputs["completion_attention_mask"], torch.ones(2))

        def _token_objective(self, logps, advantages, ref_logps, min_log_prob):
            return -(torch.ones_like(logps) * advantages.unsqueeze(1)), {}

        def _row_loss_token_counts(self, batch):
            return batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)

    mod = types.ModuleType("halo.trainers.grpo.offline.trainer")
    mod.OfflineGRPOTrainer = OfflineGRPOTrainer
    mod.offline_loss = offline_loss
    for name in ("halo", "halo.trainers", "halo.trainers.grpo", "halo.trainers.grpo.offline"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "halo.trainers.grpo.offline.trainer", mod)
    s = tp.apply(env={"SUNLIGHT_MASK_TOOL_RESULTS": "1"})
    assert s["mask_tool_results"] and not s["protect_call_syntax"]
    row = [1, 2, 22, 20, 23, 7, 21, 12, 22]           # call ... </s> [INST] R x [/INST] ok </s>
    ids = torch.tensor([row, row])
    att = torch.ones_like(ids)
    out = OfflineGRPOTrainer()._compute_loss_inner(None, {"completion_input_ids": ids, "completion_attention_mask": att,
                                                         "advantage": torch.tensor([1.0, -1.0])})
    expect = [not x for x in tp.user_turn_positions(row, 20, 21)]
    assert seen["mask"][0].bool().tolist() == expect and seen["mask"][1].bool().tolist() == expect
    assert float(out) == 0.0                           # +1 and -1 rows over the same 5 trained tokens cancel
    counts = OfflineGRPOTrainer()._row_loss_token_counts({"completion_input_ids": ids, "completion_attention_mask": att})
    assert counts.tolist() == [5.0, 5.0]
