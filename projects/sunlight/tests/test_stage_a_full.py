"""scripts/stage_a_full.py: segment plan, training config (g_lora recipe) and the stop rule, all CPU-only."""
import importlib.util
import sys
from pathlib import Path

SL = Path(__file__).resolve().parents[1]


def load(argv):
    saved = sys.argv
    sys.argv = ["stage_a_full.py", "--drive_dir", "/tmp/saf_test", "--local", "/tmp/saf_test_w", *argv]
    try:
        spec = importlib.util.spec_from_file_location("stage_a_full", SL / "scripts" / "stage_a_full.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


def test_segment_ends_are_save_multiples_and_end_at_one_epoch():
    m = load([])
    ends = m.plan_segments(17280)          # 3,000 items x 8, 28% tied groups dropped
    assert ends == [270, 540, 810, 1080]
    ends = m.plan_segments(17000)
    assert ends[-1] == 17000 // 16 and all(e % ends[0] == 0 for e in ends[:-1])


def test_training_config_is_the_validated_g_lora_recipe():
    import re
    m = load([])
    cfg = m.train_config(Path("rows.jsonl"), Path("out"), 1080, 270)
    kv = dict(re.findall(r"^(\w+):\s*([^\s#]+)", cfg, re.M))
    assert kv["use_peft"] == "true" and kv["loss_type"] == "grpo" and float(kv["kl_beta"]) == 0.05
    assert float(kv["learning_rate"]) == 1e-5 and kv["lr_scheduler_type"] == "constant"
    assert kv["gradient_accumulation_steps"] == "16" and kv["max_steps"] == "1080" and kv["save_steps"] == "270"
    assert kv["save_only_model"] == "false"          # optimizer state kept, so a resumed segment is the same run
    assert kv["max_completion_length"] == "4096"
    ref = (SL / "configs" / "offline-grpo-ministral3-8b-sunlight.yaml").read_text()
    assert re.search(r"lora_target_modules: (.*)", cfg).group(1) == re.search(r"lora_target_modules: (.*)", ref).group(1)


def test_stop_rule():
    m = load([])
    base = {"sunlight_score": 0.609}
    assert m.stop_rule(base, {"sunlight_score": 0.68, "mean_tool_calls": 2.3})["pass"]
    assert not m.stop_rule(base, {"sunlight_score": 0.68, "mean_tool_calls": 1.9})["pass"]
    assert not m.stop_rule(base, {"sunlight_score": 0.60, "mean_tool_calls": 2.5})["pass"]
    m2 = load(["--score_margin", "0.03"])
    assert m2.stop_rule(base, {"sunlight_score": 0.60, "mean_tool_calls": 2.5})["pass"]
