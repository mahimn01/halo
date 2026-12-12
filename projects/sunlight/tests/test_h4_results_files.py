"""H4: the driver reads lm-eval's results_*.json from disk (h4_eval) and parses GSM8K-CoT / IFEval / MMLU."""
import importlib.util
import json
import sys
from pathlib import Path

SL = Path(__file__).resolve().parents[1]
LM = SL / "tests" / "fixtures" / "lmeval_shaped"


def driver(tmp_path):
    saved = sys.argv
    sys.argv = ["stage_a_full.py", "--retry", "--drive_dir", str(tmp_path / "drive"), "--local", str(tmp_path / "loc")]
    try:
        spec = importlib.util.spec_from_file_location("stage_a_full_h4", SL / "scripts" / "stage_a_full.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


class FakeD:
    VPY = "stub-python"

    def __init__(self, lm_root: Path, fail: set[str] | None = None):
        self.lm_root, self.fail = lm_root, fail or set()

    def run(self, cmd, log, env=None, cwd=None, timeout=None, quiet=False):
        argv = [str(c) for c in cmd]
        task = argv[argv.index("--tasks") + 1]
        if task in self.fail:
            return 1, ["stub failure"]
        out = Path(argv[argv.index("--output_path") + 1]) / "model_dir"
        out.mkdir(parents=True, exist_ok=True)
        src = sorted((self.lm_root / task).rglob("results_*.json"))[-1]
        (out / src.name).write_text(src.read_text())
        return 0, []

    def wait_gpu_free(self):
        return True


def test_h4_eval_reads_results_files_for_all_three_tasks(tmp_path, monkeypatch):
    m = driver(tmp_path)
    monkeypatch.setattr(m, "h4_install", lambda D: None)
    res = m.h4_eval(FakeD(LM), "model", "h4_ckpt")
    assert set(res) == {"ifeval", "gsm8k_cot", "mmlu"}
    assert "exact_match,strict-match" in res["gsm8k_cot"] and "exact_match,flexible-extract" in res["gsm8k_cot"]
    assert not any("stderr" in k for k in res["gsm8k_cot"])
    assert res["ifeval"]["prompt_level_strict_acc"] == 0.6123 and res["mmlu"]["acc"] == 0.7345
    assert m.h4_ok(res)
    copied = sorted((m.RUN / "h4_ckpt" / "gsm8k_cot").rglob("results_*.json"))
    assert copied, "raw lm-eval results are copied to the persistent run dir"


def test_h4_eval_records_a_failed_task_without_crashing(tmp_path, monkeypatch):
    m = driver(tmp_path)
    monkeypatch.setattr(m, "h4_install", lambda D: None)
    res = m.h4_eval(FakeD(LM, fail={"gsm8k_cot"}), "model", "h4_ckpt")
    assert "error" in res["gsm8k_cot"] and "error" not in res["mmlu"]
    assert not m.h4_ok(res)


def test_old_acc_only_gsm8k_filter_would_have_kept_nothing():
    r = json.loads(sorted((LM / "gsm8k_cot").rglob("results_*.json"))[-1].read_text())["results"]
    old = {k: v for k, v in r["gsm8k_cot"].items() if "acc" in k and "stderr" not in k}
    assert old == {}
