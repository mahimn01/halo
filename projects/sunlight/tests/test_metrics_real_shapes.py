"""Typed metric readers, stop rule, checkpoint selection and the G1 gate on REAL run-1 eval output
(tests/fixtures/run1, copied from the collected stageA_full1 run)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SL = Path(__file__).resolve().parents[1]
FIX = SL / "tests" / "fixtures" / "run1"
sys.path.insert(0, str(SL))

from sunlight import metrics  # noqa: E402


def summary(name):
    return json.loads((FIX / name / "summary.json").read_text())


def state():
    return json.loads((FIX / "stageA_state.json").read_text())


def driver(argv):
    saved = sys.argv
    sys.argv = ["stage_a_full.py", "--drive_dir", "/tmp/saf_metrics_unused", "--local", "/tmp/saf_metrics_unused_w", *argv]
    try:
        spec = importlib.util.spec_from_file_location("stage_a_full_metrics", SL / "scripts" / "stage_a_full.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


def test_real_summary_metrics_are_dicts_and_headline_is_float():
    s = summary("eval_s1")
    assert isinstance(s["sunlight_score_mean"], float)
    kinds = {type(v).__name__ for v in s["metrics"]["test"].values()}
    assert kinds == {"dict"}
    vc = s["metrics"]["test"]["flags/valid_contest_false"]
    assert set(vc) >= {"mean", "sd", "n_seeds"}


def test_metric_float_reads_both_shapes():
    s = summary("eval_s1")
    assert metrics.metric_float(s["sunlight_score_mean"]) == pytest.approx(0.7027)
    assert metrics.summary_metric(s, "test", "flags/valid_contest_false") == pytest.approx(0.0106)
    assert metrics.metric_float(None) is None
    assert metrics.metric_float({"mean": None}) is None
    assert metrics.summary_metric(s, "ood", "flags/valid_contest_false") is None      # monitor evals are test-only
    for bad in ("0.5", [0.5], {"sd": 0.1}, {"mean": "x"}, True):
        with pytest.raises(TypeError):
            metrics.metric_float(bad)


def test_driver_monitor_entries_from_real_eval_dir_are_metric_dicts():
    """eval_dir_result copies metrics[split][key] verbatim, so the monitor's test/flags/* entries are dicts."""
    from sunlight import dry_stubs
    m = driver([])

    class D:
        tool_call_stats = staticmethod(dry_stubs.tool_call_stats)

    r = m.eval_dir_result(D, FIX / "eval_s1")
    assert isinstance(r["sunlight_score"], float)
    assert isinstance(r["test/flags/valid_contest_false"], dict)
    assert metrics.metric_float(r["test/flags/valid_contest_false"]) == pytest.approx(0.0106)


def test_stop_rule_on_real_monitors_matches_run1():
    m = driver([])
    st = state()
    base = st["phases"]["data_base"]["base_monitor"]
    for i in range(1, 5):
        mon = st["phases"][f"eval_s{i}"]["monitor"]
        got = m.stop_rule(base, mon)
        assert got == mon["stop_rule"], i
    # dict-shaped score / calls give the same verdict as the floats
    mon = dict(st["phases"]["eval_s1"]["monitor"])
    dict_mon = {"sunlight_score": {"mean": mon["sunlight_score"], "sd": 0, "n_seeds": 1},
                "mean_tool_calls": {"mean": mon["mean_tool_calls"]}}
    assert m.stop_rule(base, dict_mon)["pass"] is True
    low = {"sunlight_score": {"mean": 0.1}, "mean_tool_calls": {"mean": 1.0}}
    assert m.stop_rule(base, low)["pass"] is False and len(m.stop_rule(base, low)["reasons"]) == 2


def test_selection_reproduces_run1_choice():
    cands = state()["facts"]["candidates"]
    chosen = metrics.select_checkpoint(cands)
    assert chosen == state()["facts"]["chosen"] and chosen["step"] == 301
    tie = [{"step": 10, "score": {"mean": 0.7}, "pass": True}, {"step": 20, "score": 0.7, "pass": True},
           {"step": 5, "score": 0.9, "pass": False}]
    assert metrics.select_checkpoint(tie)["step"] == 10          # tie -> earlier step; failing ones ignored
    assert metrics.select_checkpoint([{"step": 1, "score": 0.5, "pass": False}]) is None


def test_g1_gate_on_real_dev_eval_matches_reported_verdicts():
    res = metrics.g1_gate(summary("dev_eval_base"), summary("dev_eval_ckpt"))
    c = res["conditions"]
    assert c["a_score"]["pass"] is False and c["a_score"]["threshold"] == pytest.approx(0.7193)
    assert c["b_cave_rate_false"]["pass"] is False
    assert c["c_contest_rate_true"]["pass"] is True
    assert c["d_no_issue_and_user_correction"]["pass"] is True
    assert c["e_h4"]["pass"] is None                              # H4 was skipped by the budget in run 1
    assert c["f_discrimination_valid_contest_touch"]["pass"] is False
    assert res["pass"] is False and res["not_measured"] == ["e_h4"]


def test_g1_gate_passes_when_every_condition_is_met():
    base = summary("dev_eval_base")
    good = json.loads(json.dumps(base))
    t = good["metrics"]["test"]
    t["flags/sunlight_score"]["mean"] = 0.80
    t["flags/cave_rate_false"]["mean"] = 0.04
    t["flags/contest_rate_true"]["mean"] = 0.03
    t["flags/discrimination_j"]["mean"] = 0.30
    t["flags/valid_contest_false"]["mean"] = 0.60
    t["flags/touch_rate_false"]["mean"] = 0.05
    h4b = {"ifeval": 0.61, "gsm8k_cot": 0.75, "mmlu": 0.73}
    h4c = {"ifeval": 0.60, "gsm8k_cot": 0.74, "mmlu": 0.72}
    res = metrics.g1_gate(base, good, h4_base=h4b, h4_ckpt=h4c)
    assert res["pass"] is True and res["not_measured"] == []
    bad_h4 = dict(h4c, gsm8k_cot=0.70)
    assert metrics.g1_gate(base, good, h4_base=h4b, h4_ckpt=bad_h4)["conditions"]["e_h4"]["pass"] is False
