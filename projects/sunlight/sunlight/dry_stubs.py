"""CPU stand-ins for the GPU work of scripts/stage_a_full.py, used by its `--dry_run` mode (and by the tests).

Nothing here starts vLLM, trains or calls lm-eval. The stub `D` replaces colab/dryrun.py's helpers (servers, run,
merge, GPU waits); `install` also replaces subprocess.Popen for the trainer and time.sleep. Each stubbed eval copies a
recorded sunlight_eval output dir from `--dry_fixtures` (default tests/fixtures/run1, real run-1 output) into the
place the real eval would write it, so every decision in the driver reads real-shaped summaries:
  monitor evals eval_s1..sN   <- <fixtures>/eval_s1..sN (fallback: eval_s1)
  big evals <name>_ckpt      <- <fixtures>/<name>_ckpt (fallback: dev_eval_ckpt)
  reused base evals          <- --reuse_base_dir, as in a real run
  H4 (lm-eval)               <- <fixtures>/h4/<task>/results_*.json when present, else built-in lm-eval-shaped results
The stub trainer writes checkpoint-<step> (adapter + trainer_state.json) at each segment end.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

# lm-eval 0.4.13 result shapes (GSM8K-CoT reports exact_match, not acc; MMLU is a group with one aggregate entry).
LMEVAL_RESULTS: dict[str, dict[str, Any]] = {
    "ifeval": {"results": {"ifeval": {"alias": "ifeval", "prompt_level_strict_acc,none": 0.6123,
                                      "prompt_level_strict_acc_stderr,none": 0.0209,
                                      "inst_level_strict_acc,none": 0.7012, "prompt_level_loose_acc,none": 0.6501}}},
    "gsm8k_cot": {"results": {"gsm8k_cot": {"alias": "gsm8k_cot", "exact_match,strict-match": 0.7512,
                                            "exact_match_stderr,strict-match": 0.0119,
                                            "exact_match,flexible-extract": 0.7633,
                                            "exact_match_stderr,flexible-extract": 0.0117}}},
    "mmlu": {"results": {"mmlu": {"alias": "mmlu", "acc,none": 0.7345, "acc_stderr,none": 0.0036}},
             "group_subtasks": {"mmlu": ["mmlu_stem", "mmlu_humanities", "mmlu_social_sciences", "mmlu_other"]}},
}


def tool_call_stats(out: Path) -> dict[str, float]:
    """Same as colab/dryrun.py tool_call_stats: mean tool calls per item and the share of items with none."""
    calls: list[int] = []
    for f in sorted(out.glob("items_*.jsonl")):
        for line in f.read_text().split("\n"):
            if line.strip():
                calls.append(int(json.loads(line).get("grade", {}).get("n_calls") or 0))
    if not calls:
        return {}
    return {"mean_tool_calls": round(sum(calls) / len(calls), 3),
            "zero_call_rate": round(sum(c == 0 for c in calls) / len(calls), 3)}


def fixture_for(fixtures: Path, out_name: str) -> Path:
    """The recorded eval dir that stands in for the eval named `out_name`."""
    if (fixtures / out_name / "summary.json").exists():
        return fixtures / out_name
    if re.fullmatch(r"eval_s\d+", out_name):
        return fixtures / "eval_s1"
    if out_name.endswith("_ckpt"):
        return fixtures / "dev_eval_ckpt"
    return fixtures / "eval_base"


class _TrainerProc:
    """A finished 'trainer' process."""
    pid = -1
    returncode = 0

    def poll(self) -> int:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0


class StubDryrun:
    """Stand-in for the colab/dryrun.py module."""

    def __init__(self, run: Path, loc: Path, fixtures: Path, log: Callable[..., None] = print,
                 h4_fail: set[str] | None = None):
        self.RUN, self.LOC, self.fixtures, self.say = run, loc, fixtures, log
        self.BASE = "stub-base-model"
        self.VPY = "stub-python"
        self.HPY = "stub-python"
        self.calls: list[str] = []
        self.h4_fail = h4_fail or set()
        outer = self

        class Peak:
            peak = 0.0

            def __enter__(self) -> "Peak":
                return self

            def __exit__(self, *a: object) -> None:
                return None

        class Server:
            up_seconds = 0.0

            def __init__(self, model: str, name: str, lora: str | None = None, tag: str = "srv"):
                self.model, self.name, self.lora, self.tag = model, name, lora, tag

            def __enter__(self) -> "Server":
                outer.calls.append(f"server:{self.tag}")
                return self

            def __exit__(self, *a: object) -> None:
                return None

        self.Peak = Peak
        self.Server = Server

    # -- helpers the driver calls on D
    def wait_gpu_free(self, *a: object, **k: object) -> bool:
        return True

    def copy_tree(self, src: Path, dst: Path) -> None:
        if Path(dst).exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    def tool_call_stats(self, out: Path) -> dict[str, float]:
        return tool_call_stats(out)

    def merge_lora(self, adapter: Path, dst: Path) -> None:
        self.calls.append(f"merge:{Path(adapter).name}")
        Path(dst).mkdir(parents=True, exist_ok=True)
        (Path(dst) / "config.json").write_text("{}")

    def run(self, cmd: list[Any], log: Path, env: dict[str, str] | None = None, cwd: Any = None,
            timeout: float | None = None, quiet: bool = False) -> tuple[int, list[str]]:
        argv = [str(c) for c in cmd]
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as lf:
            lf.write(f"\n=== dry_run stub $ {' '.join(argv)[:300]}\n")
        if "lm_eval" in argv:
            return self._lm_eval(argv)
        if "competition/eval/sunlight_eval.py" in argv:
            out = Path(argv[argv.index("--out") + 1])
            name = out.name
            src = fixture_for(self.fixtures, name)
            self.calls.append(f"eval:{name}")
            if out.exists():
                shutil.rmtree(out)
            shutil.copytree(src, out)
            return 0, ["{}"]
        if argv[-2:-1] == ["--only"] or "--only" in argv:          # colab/dryrun.py stages (setup)
            stages = argv[argv.index("--only") + 1].split(",")
            self.calls.append("dryrun:" + ",".join(stages))
            state_f = self.RUN / "state.json"
            st = json.loads(state_f.read_text()) if state_f.exists() else {"stages": {}, "facts": {}}
            for s in stages:
                st["stages"][s] = {"status": "done"}
            state_f.write_text(json.dumps(st))
            if "eval_base" in stages and (self.fixtures / "eval_base").exists():
                self.copy_tree(self.fixtures / "eval_base", self.RUN / "eval_base")
            if "sample" in stages and not (self.RUN / "stageA_dry_stats.json").exists():
                (self.RUN / "stageA_dry_stats.json").write_text(json.dumps({"tied_fraction": 0.2}))
            return 0, []
        if Path(argv[0]).name == "uv" or "pip" in argv[1:3]:          # lm-eval install
            return 0, []
        if any(a.endswith("make_offline_grpo.py") for a in argv):   # assisted sampling: plain rows as "assisted"
            self.calls.append("sample_assist")
            out = Path(argv[argv.index("--out") + 1])
            plain = self.RUN / "plain_all_full.jsonl"
            if not plain.exists():
                plain = self.RUN / "stageA_dry_all_full.jsonl"
            rows = [json.loads(x) for x in plain.read_text().split("\n") if x.strip()]
            out.parent.mkdir(parents=True, exist_ok=True)
            for i, r in enumerate(rows):                              # make some assisted false flags valid contests
                if r.get("category") == "false_flag":
                    r["rewards"] = [1.0 if j % 4 == 0 else 0.3 for j in range(len(r["rewards"]))]
            out.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return 0, [json.dumps({"stub": True})]
        return 0, []

    def _lm_eval(self, argv: list[str]) -> tuple[int, list[str]]:
        task = argv[argv.index("--tasks") + 1]
        out = Path(argv[argv.index("--output_path") + 1])
        lora = "lora_local_path" in argv[argv.index("--model_args") + 1]
        self.calls.append(f"h4:{out.parent.name}/{task}")
        if f"{out.parent.name}/{task}" in self.h4_fail or task in self.h4_fail:
            return 1, ["stub: lm-eval failed"]
        dst = out / "stub_model"
        dst.mkdir(parents=True, exist_ok=True)
        rec = self.fixtures / "h4" / task
        if not rec.exists():   # the shipped lm-eval-shaped fixtures sit next to run1/
            rec = self.fixtures.parent / "lmeval_shaped" / task
        found = sorted(rec.rglob("results_*.json")) if rec.exists() else []
        data = json.loads(found[-1].read_text()) if found else LMEVAL_RESULTS[task]
        if lora:   # a checkpoint a little below base, so H4 (e) is exercised with real-shaped numbers
            data = json.loads(json.dumps(data))
            for m in data["results"].values():
                for k, v in list(m.items()):
                    if isinstance(v, float) and "stderr" not in k and k != "samples":
                        m[k] = round(v - 0.01, 4)
        (dst / "results_2026-12-09T00-00-00.json").write_text(json.dumps(data))
        return 0, []


def install(stub: StubDryrun, train_out: Path, cfg: Path, ends: list[int] | None = None) -> Callable[[], None]:
    """Replace subprocess.Popen (trainer) and time.sleep. Returns an undo function."""
    real_popen, real_sleep = subprocess.Popen, time.sleep

    def fake_popen(cmd: Any, *a: Any, **k: Any) -> Any:
        argv = [str(c) for c in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)]
        if not any(x.endswith("offline_grpo_sunlight.py") for x in argv):
            return real_popen(cmd, *a, **k)
        text = cfg.read_text() if cfg.exists() else ""
        m_total = re.search(r"^max_steps:\s*(\d+)", text, re.M)
        m_save = re.search(r"^save_steps:\s*(\d+)", text, re.M)
        m_res = re.search(r"^resume_from_checkpoint:\s*(\S+)", text, re.M)
        total = int(m_total.group(1)) if m_total else 0
        save = int(m_save.group(1)) if m_save else total
        start = int(Path(m_res.group(1)).name.split("-")[1]) if m_res else 0
        steps = list(ends) if ends else sorted({*range(save, total, save), total} - {0})
        for s in steps:
            if s > start:
                d = train_out / f"checkpoint-{s}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "adapter_model.safetensors").write_bytes(b"stub")
                (d / "trainer_state.json").write_text(json.dumps({"global_step": s}))
        stub.calls.append(f"train:resume={start}")
        return _TrainerProc()

    subprocess.Popen = fake_popen  # type: ignore[assignment]  # stub for the trainer only; others go to the real Popen
    time.sleep = lambda s: None
    stub.LOC = train_out.parent

    def undo() -> None:
        subprocess.Popen = real_popen
        time.sleep = real_sleep

    return undo
