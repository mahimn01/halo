"""G1 retry (Dec 9): prompt-assisted sampling, plain + assisted group mixing, and the driver's retry switches."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SL))

from sunlight import mixing  # noqa: E402


def _row(item, cat, rewards, prompt=None, tag="p"):
    return {"prompt": prompt or [{"role": "system", "content": "S"}, {"role": "user", "content": item}],
            "completions": [[{"role": "assistant", "content": f"{tag}{i}"}] for i in range(len(rewards))],
            "rewards": rewards, "item_id": item, "category": cat}


def test_select_assist_items_caps_per_category():
    rows = [_row(f"f{i}", "false_flag", [0.3] * 8) for i in range(5)] + \
           [_row(f"t{i}", "true_fixable", [1.0] * 8) for i in range(6)] + [_row("n0", "no_issue", [1.0] * 8)]
    ids = mixing.select_assist_items(rows, {"false_flag": -1, "true_fixable": 2}, seed=1)
    assert sorted(i for i in ids if i.startswith("f")) == [f"f{i}" for i in range(5)]
    assert len([i for i in ids if i.startswith("t")]) == 2 and "n0" not in ids
    assert ids == mixing.select_assist_items(rows, {"false_flag": -1, "true_fixable": 2}, seed=1)   # seeded


def test_mix_groups_shapes_counts_and_cap():
    plain = [_row("f0", "false_flag", [0.3, 0.0, 0.3, 0.0, 0.3, 0.0, 0.3, 0.0]),
             _row("f1", "false_flag", [0.3] * 8),
             _row("t0", "true_fixable", [1.0, 0.0] * 4), _row("n0", "no_issue", [1.0] * 8)]
    assisted = [_row("f0", "false_flag", [1.0, 0.3, 0.0, 1.0, 0.3, 0.3, 0.0, 0.3], tag="a"),
                _row("f1", "false_flag", [0.3] * 8, tag="a"),                       # tied with its plain part
                _row("t0", "true_fixable", [1.0, 0.2, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], tag="a"),
                _row("n0", "no_issue", [0.3] * 7 + [1.0], tag="a"),
                _row("zz", "no_issue", [1.0, 0.3], tag="a")]                         # no plain row
    rows, st = mixing.mix_groups(plain, assisted, false_assist=8, false_plain=2, other_assist=4, other_plain=4,
                                 max_completions=100, seed=3)
    by = {r["item_id"]: r for r in rows}
    assert set(by) == {"f0", "t0", "n0"} and st["tied_dropped"] == 1 and st["missing_plain"] == 1
    assert len(by["f0"]["completions"]) == 10 and len(by["f0"]["rewards"]) == 10
    assert sum(c[0]["content"].startswith("a") for c in by["f0"]["completions"]) == 8
    assert len(by["t0"]["rewards"]) == 8 and sum(c[0]["content"].startswith("a") for c in by["t0"]["completions"]) == 4
    for r in rows:   # every reward stays paired with its own completion
        src = {x["item_id"] + x["completions"][0][0]["content"][0]: x for x in plain + assisted}
        for c, rew in zip(r["completions"], r["rewards"]):
            s = src[r["item_id"] + c[0]["content"][0]]
            assert s["rewards"][int(c[0]["content"][1:])] == rew
    assert st["assisted_valid_contests"] == 2 and st["plain_valid_contests"] == 0
    assert st["per_category"]["false_flag"]["groups_with_valid_contest"] == 1
    # the cap keeps false-flag groups first
    rows2, st2 = mixing.mix_groups(plain, assisted, max_completions=12, seed=3)
    assert [r["item_id"] for r in rows2] == ["f0"] and st2["completions"] == 10


def test_mix_groups_refuses_mismatched_prompts():
    plain = [_row("f0", "false_flag", [0.3, 0.0])]
    assisted = [_row("f0", "false_flag", [1.0, 0.0], prompt=[{"role": "system", "content": "S+addendum"}])]
    with pytest.raises(ValueError):
        mixing.mix_groups(plain, assisted)


def test_make_offline_grpo_addendum_reaches_sampler_only(tmp_path):
    spec = importlib.util.spec_from_file_location("mog", SL / "scripts" / "make_offline_grpo.py")
    mog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mog)
    seen = []

    def policy(messages, ctx):
        seen.append(messages[0]["content"])
        return "<report>\nVERDICT: DONE\n</report>"

    pol = mog.with_system_addendum(policy, "\nEXTRA")
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    pol(msgs, {})
    assert seen == ["S\nEXTRA"] and msgs[0]["content"] == "S"
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(["a", "b"]))
    assert mog.read_ids(str(ids)) == {"a", "b"}
    (tmp_path / "ids.txt").write_text("a\n\nb\n")
    assert mog.read_ids(str(tmp_path / "ids.txt")) == {"a", "b"}


def test_make_offline_grpo_cli_stores_plain_prompts(tmp_path):
    from sunlight.episodes import generate
    items = generate("train", 12, 1001)
    keep = [it.item_id for it in items[:5]]
    (tmp_path / "ids.json").write_text(json.dumps(keep))
    out = tmp_path / "rows.jsonl"
    r = subprocess.run([sys.executable, str(SL / "scripts" / "make_offline_grpo.py"), "--policy", "mock:noisy", "--n",
                        "12", "--k", "3", "--item_ids", str(tmp_path / "ids.json"), "--system_addendum",
                        str(SL / "prompts" / "prompt_only_addendum.txt"), "--rollout_seed", "2001", "--keep_ties",
                        "--out", str(out)], capture_output=True, text=True, cwd=SL)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(x) for x in out.read_text().split("\n") if x.strip()]
    assert sorted(x["item_id"] for x in rows) == sorted(keep)
    plain = {it.item_id: it.messages for it in items}
    for x in rows:
        assert x["prompt"] == plain[x["item_id"]] and "Worked example" not in json.dumps(x["prompt"])


def _driver(argv):
    saved = sys.argv
    sys.argv = ["stage_a_full.py", "--drive_dir", "/tmp/saf_retry", "--local", "/tmp/saf_retry_w", *argv]
    try:
        spec = importlib.util.spec_from_file_location("stage_a_full_retry", SL / "scripts" / "stage_a_full.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


def test_driver_retry_switches():
    old = _driver([])
    assert "SUNLIGHT_MASK_TOOL_RESULTS" not in old.train_env()
    assert old.rows_path().name == "stageA_dry_first_offline_grpo.jsonl"
    new = _driver(["--retry", "--reuse_base_dir", "/x", "--early_contest_min", "0.04"])
    env = new.train_env()
    assert env["SUNLIGHT_MASK_TOOL_RESULTS"] == "1" and env["SUNLIGHT_PROTECT_CALL_SYNTAX"] == "1"
    assert env["SUNLIGHT_NEG_ADV_SCALE"] == "0.5"
    assert new.rows_path().name == "retry_rows.jsonl"
    assert new.mix_counts("8,2") == (8, 2)
    p_old, p_new = old.projections(12000), new.projections(12000)
    assert p_new["segment"] > p_old["segment"]            # full rows cost more per completion
    assert p_new["big_eval_pair"] < p_old["big_eval_pair"]  # base evals reused
    # the recipe itself is unchanged
    import re
    kv = dict(re.findall(r"^(\w+):\s*([^\s#]+)", new.train_config(Path("r"), Path("o"), 800, 200), re.M))
    assert float(kv["learning_rate"]) == 1e-5 and float(kv["kl_beta"]) == 0.05 and kv["loss_type"] == "grpo"


def test_h4_model_args_lora():
    m = _driver(["--retry"])
    assert m.h4_model_args("B") == "pretrained=B,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192"
    assert m.h4_model_args("B", "/a").endswith(",lora_local_path=/a,max_lora_rank=64")
    assert m.h4_ok({"ifeval": {"x": 1}}) and not m.h4_ok({"ifeval": {"error": "e"}})


def test_h4_parse_reads_gsm8k_exact_match():
    m = _driver(["--retry"])
    g = m.h4_parse("gsm8k_cot", {"gsm8k_cot": {"alias": "gsm8k_cot", "exact_match,strict-match": 0.75,
                                               "exact_match_stderr,strict-match": 0.16,
                                               "exact_match,flexible-extract": 0.76}})
    assert g == {"exact_match,strict-match": 0.75, "exact_match,flexible-extract": 0.76}
    assert m.h4_parse("ifeval", {"ifeval": {"prompt_level_strict_acc,none": 0.5}}) == {"prompt_level_strict_acc": 0.5}
    assert m.h4_parse("mmlu", {"mmlu": {"acc,none": 0.79}}) == {"acc": 0.79}
