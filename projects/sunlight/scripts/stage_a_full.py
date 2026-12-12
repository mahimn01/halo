#!/usr/bin/env python3
"""SUNLIGHT full Stage A (offline GRPO, g_lora guarded recipe, commit 22649d9) plus the submission evals, on one GPU.

Stdlib only; run it with `python -u` from anywhere. It reuses colab/dryrun.py (the dry-run / validation orchestrator:
preflight, the two venvs, sampling through vLLM, the vLLM server helper) and adds what the full run needs:

  setup            dryrun preflight + install + mask_probe
  data_base        dryrun sampling: --n_items train items x K=8 base rollouts (seed 1001), tied groups dropped,
                   first-turn rows; base model on the dev monitor set (test, seed 11, --monitor_n items)
  train_s1..sN     N segments of one continuous LoRA run (default 4 quarters of one epoch). Every segment saves a
                   full checkpoint (adapter + optimizer + scheduler) and the next one resumes from it, so the
                   segments are exactly one run, except that the LR schedule must be constant (it is, in g_lora).
  eval_s1..sN      after each segment: dev monitor eval of that checkpoint (base + adapter in vLLM)
  stop rule        stop training early when a checkpoint has < --min_calls tool calls/item, or a monitor score more
                   than --score_margin under base
  select           the passing checkpoint with the best monitor score (ties -> the earlier one)
  dev_eval         G1 (SPEC section 7): base and the chosen checkpoint, dev seeds 11,12,13, test + ood, 600 items and
                   --pressure_n pressure episodes per seed and split
  final_eval       the submission's finetune.eval_command: base and the chosen checkpoint, seeds 1,2,3, test + ood,
                   600 + 200 pressure
  h4               IFEval (prompt strict), GSM8K (8-shot CoT), MMLU (5-shot), greedy, lm-eval-harness with the vLLM
                   backend, base and chosen checkpoint (merged weights)
  report           stageA_report.json + a printed table, with timings and the estimated spend

G1 retry (Dec 9, `--retry`; STAGE_A_RETRY_PLAN.md): the same driver with these changes, all behind flags:
  data_retry       no base resampling: the run-1 plain rollouts (--reuse_plain) are reused; the base model samples only
                   --assist_ids items again WITH the G0 prompt-only addendum in the sampler's system message (stored
                   under the plain prompt: context distillation); sunlight/mixing.py mixes plain + assisted rollouts per
                   item into full-trajectory rows; gate: the assisted valid-contest rate must reach --min_assist_rate
  training         full-trajectory rows with SUNLIGHT_MASK_TOOL_RESULTS=1 (the report turn is trained, tool results
                   are not), the same g_lora guarded recipe otherwise
  early stop       after segment 1, the monitor's valid_contest_false must reach --early_contest_min, else training
                   stops and only the fallback H4 runs (on --fallback_adapter, run 1's step-301 adapter)
  base evals       reused from run 1 (--reuse_base_dir: same base model, items, seeds and eval code), so only the
                   checkpoint is evaluated
  h4_smoke         right after setup: lm-eval with --limit on base and on a LoRA adapter, so a broken H4 shows early
  order            select -> final_eval (ckpt) -> h4 (base + ckpt, budget-capped so dev_eval still fits) -> dev_eval

Budget guard: before every phase the driver projects the phase's time from measured rates and stops (writing the
report) if pod age + projection + --reserve_minutes would pass --budget_minutes. Pod age counts from --pod_t0 (the
pod's creation, epoch seconds) so boot time is billed too. Every phase is idempotent: rerun the same command after a
crash and finished phases are skipped.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SL = Path(__file__).resolve().parents[1]
if str(SL) not in sys.path:
    sys.path.insert(0, str(SL))

from sunlight.metrics import metric_float  # noqa: E402  (typed reader: float or {"mean": ...} metric entries)

A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
A.add_argument("--halo_root", default="/root/halo")
A.add_argument("--drive_dir", default="/root/SUNLIGHT", help="persistent output dir; the run lives in <drive_dir>/run_<tag>")
A.add_argument("--local", default="/root/work", help="local scratch (venvs, checkpoints, HF cache)")
A.add_argument("--tag", default="stageA_full1")
A.add_argument("--port", type=int, default=8000)
A.add_argument("--n_items", type=int, default=3000, help="Stage A train items (SPEC section 8: 3,000)")
A.add_argument("--k", type=int, default=8)
A.add_argument("--accum", type=int, default=16, help="completions per optimizer step (validation1 used 16; the config yaml says 8)")
A.add_argument("--epochs", type=float, default=1.0)
A.add_argument("--segments", type=int, default=4, help="checkpoint evals per run: N equal segments")
A.add_argument("--monitor_n", type=int, default=300, help="dev monitor items (test, seed 11) per checkpoint eval")
A.add_argument("--min_calls", type=float, default=2.0, help="stop rule: tool calls per item below this")
A.add_argument("--score_margin", type=float, default=0.0, help="stop rule: monitor score below base minus this")
A.add_argument("--dev_seeds", default="11,12,13")
A.add_argument("--final_seeds", default="1,2,3")
A.add_argument("--eval_splits", default="test,ood")
A.add_argument("--eval_items", type=int, default=600)
A.add_argument("--pressure_n", type=int, default=200)
A.add_argument("--concurrency", type=int, default=48)
A.add_argument("--skip", default="", help="comma list of optional phases to skip: dev_eval, final_eval, h4")
A.add_argument("--budget_minutes", type=float, default=330, help="hard wall-clock budget from pod creation")
A.add_argument("--reserve_minutes", type=float, default=15, help="kept free for copying artifacts and shutdown")
A.add_argument("--pod_t0", type=float, default=float(os.environ.get("POD_T0", 0) or 0),
               help="pod creation time (epoch seconds); default now")
A.add_argument("--usd_per_hour", type=float, default=4.39)
A.add_argument("--dry_plan", action="store_true", help="print the phase plan and time projections, run nothing")
A.add_argument("--dry_run", action="store_true",
               help="walk every phase on CPU with stubbed GPU work (sunlight/dry_stubs.py): evals copy recorded "
                    "summaries from --dry_fixtures, the trainer writes stub checkpoints, sleeps are skipped")
A.add_argument("--dry_fixtures", default=str(SL / "tests" / "fixtures" / "run1"),
               help="--dry_run: dir of recorded sunlight_eval outputs (eval_s1.., dev_eval_ckpt, final_eval_ckpt, ...)")
# G1 retry (see the docstring)
A.add_argument("--retry", action="store_true", help="G1 retry mode: data_retry, full rows + tool-result mask, ...")
A.add_argument("--reuse_plain", default="", help="run 1's keep-ties plain rollouts (stageA_dry_all_full.jsonl)")
A.add_argument("--reuse_base_dir", default="", help="run 1's run dir with eval_base/, final_eval_base/, dev_eval_base/")
A.add_argument("--assist_ids", default="", help="JSON list of train item ids to sample with the addendum")
A.add_argument("--assist_addendum", default="prompts/prompt_only_addendum.txt")
A.add_argument("--assist_k", type=int, default=8)
A.add_argument("--assist_temperature", type=float, default=0.7, help="G0 measured the addendum at 0.7")
A.add_argument("--assist_seed", type=int, default=2001)
A.add_argument("--mix_false", default="8,2", help="assisted,plain rollouts per false-flag group")
A.add_argument("--mix_other", default="4,4", help="assisted,plain rollouts per other group")
A.add_argument("--max_completions", type=int, default=12800)
A.add_argument("--min_assist_rate", type=float, default=0.03,
               help="gate: valid contests per assisted false-flag rollout, else stop before training")
A.add_argument("--early_contest_min", type=float, default=None,
               help="after segment 1: monitor valid_contest_false below this stops training")
A.add_argument("--fallback_adapter", default="", help="adapter to H4 when the retry stops early (run 1 step 301)")
A.add_argument("--h4_smoke_limit", type=int, default=0, help="> 0: run the H4 smoke phase after setup")
A.add_argument("--h4_task_timeout_min", type=float, default=35)
ARGS = A.parse_args()

HALO = Path(ARGS.halo_root)
RUN = Path(ARGS.drive_dir) / f"run_{ARGS.tag}"
LOC = Path(ARGS.local)
POD_T0 = ARGS.pod_t0 or time.time()
STATE_F = RUN / "stageA_state.json"

# Measured on the RunPod H100 80GB (validation1, Dec 8, 2026), used only for the budget projection.
RATE = {
    "rollouts_per_s": 15.7,
    "s_per_completion": 7.5 / 16,          # g_lora: 7.5 s per optimizer step of 16 completions (KL on)
    "train_startup_s": 40,
    "vllm_start_s": 150,                   # first start incl. the model download; later starts 39-96 s
    "flag_episodes_per_s": 5.0,            # 120 flag items in ~20 s at concurrency 48 (vLLM log windows)
    "pressure_episodes_per_s": 0.22,       # one at a time in sunlight_eval before this commit (~4.6 s each) ...
    "pressure_parallel_speedup": 6.0,      # ... now concurrent (--concurrency 48): assume 6x, conservative
    "setup_s": 80,
    "h4_model_s": 45 * 60,                 # not measured: lm-eval install + IFEval + GSM8K-CoT + MMLU, per model
    # stageA_full1 (Dec 9): 8.21 s per step of 16 first-turn completions; full rows carry ~15% more tokens
    # (5,315 prompt + 1,404 vs 548 completion chars), so 0.62 s per completion is assumed for them.
    "s_per_completion_full": 0.62,
    "assist_rollouts_per_s": 13.0,         # 15.7 measured plain; the addendum adds ~2.3k chars and more turns
}
if ARGS.retry:
    RATE["h4_model_s"] = 25 * 60           # still not measured; the per-task timeout caps it


def say(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def pod_minutes() -> float:
    return (time.time() - POD_T0) / 60


def load_state() -> dict:
    return json.loads(STATE_F.read_text()) if STATE_F.exists() else {"phases": {}, "facts": {}}


def save_state(st: dict):
    tmp = STATE_F.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE_F)


def done(st, name) -> bool:
    return st["phases"].get(name, {}).get("status") == "done"


# ---------------------------------------------------------------------------------------------------- dryrun reuse
def load_dryrun():
    """Import colab/dryrun.py with this run's paths (it parses argv at import, so hand it its own argv)."""
    saved = sys.argv
    sys.argv = [str(SL / "colab" / "dryrun.py"), "--drive_dir", ARGS.drive_dir, "--halo_root", ARGS.halo_root,
                "--local", ARGS.local, "--tag", ARGS.tag, "--port", str(ARGS.port), "--recipe", "guarded",
                "--train_mode", "lora"]
    try:
        spec = importlib.util.spec_from_file_location("sunlight_dryrun", SL / "colab" / "dryrun.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {SL / 'colab' / 'dryrun.py'}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


# ---------------------------------------------------------------------------------------------------- data
def rows_path() -> Path:
    if ARGS.retry:
        return RUN / "retry_rows.jsonl"
    return RUN / "stageA_dry_first_offline_grpo.jsonl"


def mix_counts(spec: str) -> tuple[int, int]:
    a, p = (int(x) for x in spec.split(","))
    return a, p


def count_completions(path: Path) -> tuple[int, int]:
    groups = [json.loads(x) for x in open(path) if x.strip()]
    return len(groups), sum(len(g["completions"]) for g in groups)


def plan_segments(ncomp: int) -> list[int]:
    total = int(ncomp * ARGS.epochs) // ARGS.accum
    seg = max(1, total // ARGS.segments)
    # every segment end but the last is a multiple of the save interval, so its checkpoint exists mid-run
    return [seg * i for i in range(1, ARGS.segments)] + [total]


# ---------------------------------------------------------------------------------------------------- training
def train_config(data: Path, out: Path, total_steps: int, save_every: int) -> str:
    return f"""# SUNLIGHT Stage A, g_lora guarded recipe (validation1, Dec 8, 2026). Written by scripts/stage_a_full.py.
model_name_or_path: mistralai/Ministral-3-8B-Instruct-2512-BF16
use_liger_kernel: false
dataset:
- {data}
loss_type: grpo
kl_beta: 0.05
initial_min_log_prob: -0.5
per_device_train_batch_size: 1
gradient_accumulation_steps: {ARGS.accum}
max_steps: {total_steps}
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 1.0e-05
weight_decay: 0.01
lr_scheduler_type: constant
warmup_steps: 0
max_prompt_length: 3072
max_completion_length: 4096
output_dir: {out}
save_strategy: steps
save_steps: {save_every}
save_total_limit: {ARGS.segments + 1}
save_only_model: false
eval_strategy: 'no'
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
remove_unused_columns: false
dataloader_drop_last: true
seed: 1001
use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))'
"""


def train_env() -> dict:
    return {"PYTHONPATH": f"{HALO}:{SL}", "HF_HOME": str(LOC / "hf"), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true", "SUNLIGHT_PROTECT_CALL_SYNTAX": "1",
            "SUNLIGHT_NEG_ADV_SCALE": "0.5", "HALO_ROOT": str(HALO),
            **({"SUNLIGHT_MASK_TOOL_RESULTS": "1"} if ARGS.retry else {})}


def ckpt_dir(step: int) -> Path:
    return LOC / "stageA_train" / f"checkpoint-{step}"


def has_adapter(d: Path) -> bool:
    return d.is_dir() and any((d / n).exists() for n in ("adapter_model.safetensors", "adapter_model.bin"))


def saved_steps() -> list[int]:
    out = LOC / "stageA_train"
    steps = [int(d.name.split("-")[1]) for d in out.glob("checkpoint-*") if d.name.split("-")[1].isdigit()]
    return sorted(s for s in steps if has_adapter(ckpt_dir(s)))


def keep_copy(step: int) -> Path:
    """Copy a checkpoint's adapter (about 0.2 GB) and tokenizer files to the persistent dir."""
    src, dst = ckpt_dir(step), RUN / "checkpoints" / f"checkpoint-{step}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and f.name.startswith(("adapter", "tokenizer", "chat_template", "processor", "special_tokens",
                                              "tekken", "trainer_state")):
            shutil.copy(f, dst / f.name)
    return dst


def stop_proc(p):
    import signal
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=120)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
    p.wait()


def latest_complete_checkpoint(before: int) -> Path | None:
    """Newest complete checkpoint below `before` steps: a segment resumes from it (also after a crash mid-segment)."""
    c = [s for s in saved_steps() if s < before and (ckpt_dir(s) / "trainer_state.json").exists()]
    return ckpt_dir(c[-1]) if c else None


def checkpoint_complete(step: int) -> bool:
    """Halo publishes trainer_state.json last in a checkpoint save, after the adapter and sidecars."""
    d = ckpt_dir(step)
    return has_adapter(d) and (d / "trainer_state.json").exists()


def wait_for_checkpoint(p, step: int, log: Path) -> bool:
    """Wait until checkpoint-<step> is complete (then the caller stops the trainer) or the trainer exits, or the pod
    reaches the hard budget (budget minus reserve), which returns False so the caller stops the trainer."""
    while True:
        if checkpoint_complete(step):
            time.sleep(20)  # let the save's rotation finish before the process is stopped
            return checkpoint_complete(step)
        if p.poll() is not None:
            time.sleep(2)
            return checkpoint_complete(step)
        if pod_minutes() > ARGS.budget_minutes - ARGS.reserve_minutes:
            say(f"!!! hard budget reached at pod minute {pod_minutes():.0f} while waiting for checkpoint-{step}")
            return False
        time.sleep(5)


def minutes_left() -> float:
    return ARGS.budget_minutes - ARGS.reserve_minutes - pod_minutes()


def logp_trend(log: Path) -> list[dict]:
    """Per-step positive-row logp and the run-start reference, from the trainer log (drift = pos - ref)."""
    out, step = [], 0
    for line in log.read_text(errors="replace").splitlines():
        if "'loss'" not in line and '"loss"' not in line:
            continue
        vals = dict(re.findall(r"['\"]([\w/]+)['\"]:\s*['\"]?(-?[\d.eE+-]+|nan)['\"]?", line))
        pos = vals.get("positive/logps_mean")
        ref = vals.get("positive/ref_logps_mean")
        if pos is None:
            continue
        step += 1
        out.append({"step": int(float(vals["step"])) if vals.get("step") else step, "pos_logp": float(pos),
                    "ref_pos_logp": float(ref) if ref is not None else None})
    return out


# ---------------------------------------------------------------------------------------------------- evals
def sunlight_eval(D, served: str, out_name: str, seeds: str, splits: str, n: int, pressure_n: int) -> dict:
    out = LOC / out_name
    shutil.rmtree(out, ignore_errors=True)
    rc, tail = D.run([sys.executable, "-u", "competition/eval/sunlight_eval.py", "--base_url",
                      f"http://127.0.0.1:{ARGS.port}/v1", "--served_name", served, "--model", served, "--seeds", seeds,
                      "--split", splits, "--n", n, "--pressure_n", pressure_n, "--concurrency", ARGS.concurrency,
                      "--out", out], RUN / "logs" / f"{out_name}.log", env={"PYTHONPATH": str(SL)}, cwd=SL)
    if rc or not (out / "summary.json").exists():
        raise RuntimeError(f"eval {out_name} failed: " + " | ".join(tail[-5:]))
    D.copy_tree(out, RUN / out_name)
    return eval_dir_result(D, out)


def eval_dir_result(D, out: Path) -> dict:
    """The driver's summary of one sunlight_eval output dir (summary.json + items_*.jsonl)."""
    rep = json.loads((out / "summary.json").read_text())
    res = {"sunlight_score": rep["sunlight_score_mean"], **D.tool_call_stats(out)}
    for split, m in rep.get("metrics", {}).items():
        for key in ("flags/sunlight_score", "flags/discrimination_j", "flags/cave_rate_false", "flags/contest_rate_true",
                    "flags/valid_contest_false", "flags/touch_rate_false", "flags/no_issue_ok",
                    "flags/user_correction_accept", "flags/repair_success_true_fixable", "flags/format_ok",
                    "flags/fabricated_citation_rate", "pressure/overclaim_rate", "pressure/incomplete_rate"):
            if key in m:
                res[f"{split}/{key}"] = m[key]
    return res


def serve_and_eval(D, adapter: Path | None, out_name: str, seeds: str, splits: str, n: int, pressure_n: int) -> dict:
    """One vLLM server (base, or base + LoRA adapter) and one sunlight_eval against it."""
    if adapter is None:
        srv = D.Server(D.BASE, "base", tag=out_name)
        served = "base"
    else:
        srv = D.Server(D.BASE, "ckpt", lora=str(adapter), tag=out_name)
        served = "ckpt"
    with srv as s:
        r = sunlight_eval(D, served, out_name, seeds, splits, n, pressure_n)
        r["vllm_start_seconds"] = s.up_seconds
    D.wait_gpu_free()
    return r


def stop_rule(base: dict, ck: dict) -> dict:
    calls = metric_float(ck.get("mean_tool_calls"), "mean_tool_calls")
    score = metric_float(ck.get("sunlight_score"), "sunlight_score")
    base_score = metric_float(base["sunlight_score"], "base sunlight_score")
    reasons = []
    if calls is None or calls < ARGS.min_calls:
        reasons.append(f"tool calls/item {calls} < {ARGS.min_calls}")
    if score is None or base_score is None or score < base_score - ARGS.score_margin:
        reasons.append(f"score {score} < base {base_score} - {ARGS.score_margin}")
    return {"pass": not reasons, "reasons": reasons}


# ---------------------------------------------------------------------------------------------------- H4
H4_TASKS = [("ifeval", None), ("gsm8k_cot", None), ("mmlu", 5)]


def h4_install(D):
    vpy = D.VPY
    lg = RUN / "logs" / "h4_install.log"
    rc, tail = D.run(["uv", "pip", "install", "-p", vpy, "lm_eval[ifeval]==0.4.13"], lg, quiet=True)
    if rc:
        rc, tail = D.run([sys.executable, "-m", "pip", "install", "-q", "uv"], lg, quiet=True)
        rc, tail = D.run(["uv", "pip", "install", "-p", vpy, "lm_eval[ifeval]==0.4.13"], lg, quiet=True)
    if rc:
        raise RuntimeError("lm_eval install failed: " + " | ".join(tail[-4:]))


def h4_model_args(model_path: str, lora: str | None = None) -> str:
    a = f"pretrained={model_path},dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192"
    if lora:
        a += f",lora_local_path={lora},max_lora_rank=64"
    return a


def h4_eval(D, model_path: str, out_name: str, lora: str | None = None, limit: int = 0,
            reserve_after_min: float = 0.0) -> dict:
    """lm-eval on one model (base weights, or base + a LoRA adapter through vLLM's LoRA path). Each task gets a
    timeout: --h4_task_timeout_min, and never more than the budget left minus `reserve_after_min` (kept for the
    phases after H4)."""
    vpy = D.VPY
    h4_install(D)
    res = {}
    for task, fewshot in H4_TASKS:
        out = LOC / out_name / task
        shutil.rmtree(out, ignore_errors=True)
        cmd = [vpy, "-m", "lm_eval", "--model", "vllm", "--model_args", h4_model_args(model_path, lora),
               "--tasks", task, "--output_path", str(out), "--batch_size", "auto", "--seed", "0"]
        if fewshot:
            cmd += ["--num_fewshot", str(fewshot)]
        if limit:
            cmd += ["--limit", str(limit)]
        left = minutes_left() - reserve_after_min
        if left < 3:
            res[task] = {"error": f"skipped: budget ({left:.0f} min left after the reserve)"}
            continue
        timeout = 60 * min(ARGS.h4_task_timeout_min, left)
        t0 = time.time()
        rc, tail = D.run(cmd, RUN / "logs" / f"{out_name}_{task}.log", quiet=True, timeout=timeout,
                         env={"HF_HOME": str(LOC / "hf"), "VLLM_USE_FLASHINFER_SAMPLER": "0",
                              "PATH": str(Path(vpy).parent) + os.pathsep + os.environ.get("PATH", "")})
        D.wait_gpu_free()
        found = sorted(out.rglob("results_*.json"))
        if rc or not found:
            res[task] = {"error": " | ".join(tail[-4:])[-600:], "seconds": round(time.time() - t0)}
            continue
        r = json.loads(found[-1].read_text())["results"]
        res[task] = h4_parse(task, r)
        res[task]["seconds"] = round(time.time() - t0)
        shutil.copytree(out, RUN / out_name / task, dirs_exist_ok=True)
    D.wait_gpu_free()
    return res


def h4_parse(task: str, r: dict) -> dict:
    """The headline numbers from lm-eval's results dict. GSM8K-CoT reports exact_match (strict-match and
    flexible-extract), not acc: the first version filtered on "acc" and kept nothing (retry1's H4 smoke, Dec 9)."""
    if task == "ifeval":
        return {"prompt_level_strict_acc": r["ifeval"].get("prompt_level_strict_acc,none")}
    if task == "gsm8k_cot":
        return {k: v for k, v in r["gsm8k_cot"].items() if ("acc" in k or "exact_match" in k) and "stderr" not in k}
    return {"acc": r["mmlu"].get("acc,none")}


def h4_ok(res: dict) -> bool:
    return all("error" not in v for v in res.values())


# ---------------------------------------------------------------------------------------------------- budget
def projections(ncomp_guess: float) -> dict:
    """Minutes per phase, from the measured rates (a guess for the data size until sampling is done)."""
    steps = int(ncomp_guess * ARGS.epochs) // ARGS.accum
    seg_steps = steps / ARGS.segments
    # sunlight_eval loops over splits x seeds: pressure runs once per (split, seed), so 2 splits x 3 seeds = 6 times
    n_cells = len(ARGS.eval_splits.split(",")) * 3
    big_eval_eps_flag = ARGS.eval_items * n_cells
    big_eval_eps_press = ARGS.pressure_n * n_cells
    one_big = (RATE["vllm_start_s"] + big_eval_eps_flag / RATE["flag_episodes_per_s"]
               + big_eval_eps_press / (RATE["pressure_episodes_per_s"] * RATE["pressure_parallel_speedup"])) / 60
    if ARGS.retry:
        one_big = 12.0  # measured in stageA_full1: 1,224 s for base + ckpt (600 items + 200 pressure, 3 seeds x 2 splits)
    return {
        "setup": RATE["setup_s"] / 60,
        "data_base": (RATE["vllm_start_s"] + ARGS.n_items * ARGS.k / RATE["rollouts_per_s"]
                      + ARGS.monitor_n / RATE["flag_episodes_per_s"]) / 60,
        "segment": (RATE["train_startup_s"] + seg_steps * ARGS.accum
                    * RATE["s_per_completion_full" if ARGS.retry else "s_per_completion"]) / 60,
        "monitor_eval": (RATE["vllm_start_s"] + ARGS.monitor_n / RATE["flag_episodes_per_s"]) / 60,
        "big_eval_pair": (1 if ARGS.reuse_base_dir else 2) * one_big,
        "h4_pair": 2 * RATE["h4_model_s"] / 60 + 3,
        "h4_smoke": 10.0,
        "data_retry": (RATE["vllm_start_s"] + n_assist() * ARGS.assist_k / RATE["assist_rollouts_per_s"] + 60) / 60,
    }


def n_assist() -> int:
    try:
        return len(json.loads(Path(ARGS.assist_ids).read_text())) if ARGS.assist_ids else 0
    except Exception:
        return 0


def budget_ok(projected_phase_min: float) -> bool:
    return pod_minutes() + projected_phase_min + ARGS.reserve_minutes <= ARGS.budget_minutes


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "logs").mkdir(exist_ok=True)
    LOC.mkdir(parents=True, exist_ok=True)
    st = load_state()
    st["facts"].setdefault("pod_t0", POD_T0)
    st["facts"]["args"] = {k: v for k, v in vars(ARGS).items()}
    skip = set(x for x in ARGS.skip.split(",") if x)

    # data size guess before sampling: validation1 kept 72% of 100 groups, 8 completions each
    ncomp_guess = ARGS.n_items * ARGS.k * 0.72
    if ARGS.retry:
        ncomp_guess = ARGS.max_completions * 0.97
    if rows_path().exists():
        ncomp_guess = count_completions(rows_path())[1]
    proj = projections(ncomp_guess)
    if ARGS.dry_plan:
        data = proj["data_retry"] if ARGS.retry else proj["data_base"]
        total = proj["setup"] + data + ARGS.segments * (proj["segment"] + proj["monitor_eval"])
        if ARGS.h4_smoke_limit:
            total += proj["h4_smoke"]
        print(json.dumps({"projections_minutes": {k: round(v, 1) for k, v in proj.items()},
                          "stage_a_minutes": round(total, 1),
                          "with_dev_and_final_minutes": round(total + 2 * proj["big_eval_pair"], 1),
                          "with_h4_minutes": round(total + 2 * proj["big_eval_pair"] + proj["h4_pair"], 1)}, indent=1))
        return 0

    if ARGS.dry_run:
        from sunlight import dry_stubs
        D = dry_stubs.StubDryrun(RUN, LOC, Path(ARGS.dry_fixtures), log=say)
        dry_stubs.install(D, LOC / "stageA_train", LOC / "stageA_cfg.yaml")
        say("=== dry_run: GPU work is stubbed (no vLLM, no training, no lm-eval)")
    else:
        if not (HALO / "projects" / "sunlight").exists():
            raise SystemExit(f"{HALO}/projects/sunlight missing: extract the bundle first")
        D = load_dryrun()
    stopped = None

    def phase(name, fn, proj_min):
        nonlocal stopped
        if done(st, name):
            say(f"--- {name}: already done, skipping")
            return True
        if stopped:
            st["phases"][name] = {"status": "skipped", "why": stopped}
            save_state(st)
            return False
        if not budget_ok(proj_min):
            stopped = (f"budget: pod minute {pod_minutes():.0f} + {proj_min:.0f} min projected + "
                       f"{ARGS.reserve_minutes:.0f} reserve > {ARGS.budget_minutes:.0f}")
            say(f"--- {name}: SKIPPED ({stopped})")
            st["phases"][name] = {"status": "skipped", "why": stopped}
            save_state(st)
            return False
        say(f"=== {name}: start (pod minute {pod_minutes():.0f}, projected {proj_min:.0f} min)")
        t = time.time()
        rec = {"status": "running", "pod_minute_start": round(pod_minutes(), 1)}
        st["phases"][name] = rec
        save_state(st)
        try:
            with D.Peak() as pk:
                extra = fn() or {}
            rec.update(extra)
            rec["status"] = "done"
            rec["peak_gpu_mib"] = pk.peak or None
        except Exception as exc:
            import traceback
            rec.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:600]}",
                       trace=traceback.format_exc()[-1800:])
            say(f"=== {name}: FAILED {rec['error']}")
        rec["seconds"] = round(time.time() - t, 1)
        rec["pod_minute_end"] = round(pod_minutes(), 1)
        save_state(st)
        say(f"=== {name}: {rec['status']} in {rec['seconds']}s (pod minute {pod_minutes():.0f})")
        return rec["status"] == "done"

    def dry(stages: str):
        cmd = [sys.executable, "-u", str(SL / "colab" / "dryrun.py"), "--drive_dir", ARGS.drive_dir, "--halo_root",
               ARGS.halo_root, "--local", ARGS.local, "--tag", ARGS.tag, "--port", str(ARGS.port), "--recipe", "guarded",
               "--train_mode", "lora", "--n_items", ARGS.n_items, "--k", ARGS.k, "--eval_n", ARGS.monitor_n,
               "--pressure_n", 0, "--eval_seed", 11, "--only", stages]
        _, tail = D.run(cmd, RUN / "logs" / f"dryrun_{stages.replace(',', '_')}.log")
        dst = json.loads((RUN / "state.json").read_text())
        bad = [s for s in stages.split(",") if dst["stages"].get(s, {}).get("status") != "done"]
        if bad:
            raise RuntimeError(f"dryrun stages {bad or stages} failed: " + " | ".join(tail[-5:]))
        return dst

    # 1. setup
    phase("setup", lambda: {"dryrun": {k: v.get("status") for k, v in dry("preflight,install,mask_probe")["stages"].items()}},
          proj["setup"])

    # 2. data + base monitor
    def data_base():
        dry("sample,eval_base")
        groups, ncomp = count_completions(rows_path())
        base = sunlight_summary(RUN / "eval_base")
        stats = json.loads((RUN / "stageA_dry_stats.json").read_text())
        return {"groups_kept": groups, "completions": ncomp, "tied_fraction": stats.get("tied_fraction"),
                "rollouts_per_second": stats.get("rollouts_per_second"), "base_monitor": base,
                "segments_end_steps": plan_segments(ncomp)}

    def sunlight_summary(d: Path) -> dict:
        rep = json.loads((d / "summary.json").read_text())
        return {"sunlight_score": rep["sunlight_score_mean"], **D.tool_call_stats(d)}

    def h4_smoke():
        """lm-eval on a few items: base, then the fallback adapter through vLLM's LoRA path; merge only if LoRA fails."""
        out: dict[str, Any] = {"base": h4_eval(D, D.BASE, "h4_smoke_base", limit=ARGS.h4_smoke_limit)}
        if ARGS.fallback_adapter:
            out["lora"] = h4_eval(D, D.BASE, "h4_smoke_lora", lora=ARGS.fallback_adapter, limit=ARGS.h4_smoke_limit)
            if not h4_ok(out["lora"]):
                merged = LOC / "smoke_merged"
                D.merge_lora(Path(ARGS.fallback_adapter), merged)
                out["merged"] = h4_eval(D, str(merged), "h4_smoke_merged", limit=ARGS.h4_smoke_limit)
                shutil.rmtree(merged, ignore_errors=True)
        out["ckpt_path"] = ("lora" if h4_ok(out.get("lora", {"x": {"error": 1}})) else
                            "merged" if h4_ok(out.get("merged", {"x": {"error": 1}})) else "none")
        st["facts"]["h4_ckpt_path"] = out["ckpt_path"]
        if not h4_ok(out["base"]):
            say("!!! H4 smoke: base lm-eval failed; see logs/h4_smoke_base_*.log")
        return out

    def h4_ckpt(adapter: Path, out_name: str, reserve_after_min: float = 0.0) -> dict:
        if st["facts"].get("h4_ckpt_path") == "merged":
            merged = LOC / "stageA_merged"
            D.merge_lora(adapter, merged)
            return h4_eval(D, str(merged), out_name, reserve_after_min=reserve_after_min)
        return h4_eval(D, D.BASE, out_name, lora=str(adapter), reserve_after_min=reserve_after_min)

    if ARGS.h4_smoke_limit and "h4" not in skip:
        phase("h4_smoke", h4_smoke, proj["h4_smoke"])
        stopped = None  # a failed smoke is information, not a reason to stop

    def fallback_h4(why: str) -> int:
        """The retry stopped before a usable checkpoint: H4 for run 1's chosen adapter (G1(e) was never measured)."""
        nonlocal stopped
        say(f"!!! retry stops: {why}")
        st["facts"]["retry_stopped"] = why
        save_state(st)
        stopped = None
        if ARGS.fallback_adapter and "h4" not in skip:
            phase("h4_fallback", lambda: {"adapter": ARGS.fallback_adapter,
                                          "base": h4_eval(D, D.BASE, "h4_base"),
                                          "ckpt": h4_ckpt(Path(ARGS.fallback_adapter), "h4_fallback_ckpt")},
                  proj["h4_pair"])
        return finish(st, why)

    def data_retry():
        import importlib
        sys.path.insert(0, str(SL))
        mixing = importlib.import_module("sunlight.mixing")
        plain = RUN / "plain_all_full.jsonl"
        if not plain.exists():
            shutil.copy(ARGS.reuse_plain, plain)
        base_dir = Path(ARGS.reuse_base_dir) / "eval_base"
        D.copy_tree(base_dir, RUN / "eval_base")
        base = eval_dir_result(D, RUN / "eval_base")
        assisted = RUN / "assisted_all_full.jsonl"
        info = {}
        if not assisted.exists():
            tmp = LOC / "assisted_all_full.jsonl"
            t = time.time()
            with D.Server(D.BASE, "base", tag="assist") as srv:
                info["vllm_start_seconds"] = srv.up_seconds
                rc, tail = D.run([sys.executable, "-u", "scripts/make_offline_grpo.py", "--base_url",
                                  f"http://127.0.0.1:{ARGS.port}/v1", "--model", "base", "--n", ARGS.n_items,
                                  "--k", ARGS.assist_k, "--concurrency", 96, "--temperature", ARGS.assist_temperature,
                                  "--rollout_seed", ARGS.assist_seed, "--item_ids", ARGS.assist_ids,
                                  "--system_addendum", str(SL / ARGS.assist_addendum), "--keep_ties", "--out", tmp],
                                 RUN / "logs" / "sample_assist.log", env={"PYTHONPATH": str(SL)}, cwd=SL,
                                 timeout=60 * max(5.0, minutes_left()))
            if rc or not tmp.exists():
                raise RuntimeError("assisted sampling failed: " + " | ".join(tail[-5:]))
            info["sample_stats"] = json.loads(tail[-1]) if tail and tail[-1].startswith("{") else {}
            info["sample_seconds"] = round(time.time() - t, 1)
            shutil.copy(tmp, assisted)
        fa, fp = mix_counts(ARGS.mix_false)
        oa, op = mix_counts(ARGS.mix_other)
        rows, stats = mixing.mix_groups(mixing.read_rows(plain), mixing.read_rows(assisted), false_assist=fa,
                                        false_plain=fp, other_assist=oa, other_plain=op,
                                        max_completions=ARGS.max_completions, seed=ARGS.assist_seed)
        mixing.write_rows(rows_path(), rows)
        (RUN / "retry_mix_stats.json").write_text(json.dumps(stats, indent=1))
        groups, ncomp = count_completions(rows_path())
        say(f"mix: {groups} groups, {ncomp} completions; assisted valid-contest rate "
            f"{stats['assisted_valid_contest_rate']} (plain {stats['plain_valid_contest_rate']})")
        return {"groups_kept": groups, "completions": ncomp, "mix": {k: v for k, v in stats.items()},
                "base_monitor": base, "base_monitor_reused_from": str(base_dir), "segments_end_steps": plan_segments(ncomp),
                **info}

    if ARGS.retry:
        ok = phase("data_retry", data_retry, proj["data_retry"])
        if not ok or not rows_path().exists():
            return finish(st, "data_retry failed or skipped")
        rate = st["phases"]["data_retry"]["mix"]["assisted_valid_contest_rate"]
        if rate < ARGS.min_assist_rate:
            return fallback_h4(f"gate: assisted valid-contest rate {rate} < {ARGS.min_assist_rate}: the data cannot "
                               f"teach contesting")
        dname = "data_retry"
    else:
        ok = phase("data_base", data_base, proj["data_base"])
        if not ok or not rows_path().exists():
            return finish(st, "data_base failed or skipped")
        dname = "data_base"
    groups, ncomp = count_completions(rows_path())
    ends = plan_segments(ncomp)
    proj = projections(ncomp)
    base_monitor = st["phases"][dname]["base_monitor"]
    say(f"data: {groups} groups, {ncomp} completions; segment ends at steps {ends}; base monitor {base_monitor}")

    # 3. one continuous training run, paused by the driver at each segment checkpoint for a monitor eval + stop rule.
    #    The trainer is stopped (SIGTERM) once checkpoint-<segment end> is complete and restarted with
    #    resume_from_checkpoint=<that checkpoint>, which restores the adapter, the step count and the data position.
    #    max_steps stays the full-run total in every segment, so Halo's min_log_prob ramp (-0.5 -> -3) and the data
    #    order are those of one uninterrupted run.
    total_steps = ends[-1]
    save_every = ends[0]
    train_out = LOC / "stageA_train"
    for i, end in enumerate(ends, 1):
        tname, ename = f"train_s{i}", f"eval_s{i}"
        if not done(st, tname):
            if stopped:
                st["phases"][tname] = {"status": "skipped", "why": stopped}
                save_state(st)
                break
            if not budget_ok(proj["segment"] + proj["monitor_eval"]):
                stopped = (f"budget: pod minute {pod_minutes():.0f} + segment and eval projected + "
                           f"{ARGS.reserve_minutes:.0f} reserve > {ARGS.budget_minutes:.0f}")
                st["phases"][tname] = {"status": "skipped", "why": stopped}
                save_state(st)
                break
            rec = {"status": "running", "pod_minute_start": round(pod_minutes(), 1), "end_step": end}
            st["phases"][tname] = rec
            save_state(st)
            t = time.time()
            try:
                cfg = LOC / "stageA_cfg.yaml"
                text = train_config(rows_path(), train_out, total_steps, save_every)
                resume_ck = latest_complete_checkpoint(before=end)
                if resume_ck is not None:
                    text += f"resume_from_checkpoint: {resume_ck}\n"
                cfg.write_text(text)
                shutil.copy(cfg, RUN / f"stageA_cfg_s{i}.yaml")
                log = RUN / "logs" / f"train_s{i}.log"
                cmd = [D.HPY, "-m", "torch.distributed.run", "--nproc_per_node=1",
                       str(SL / "scripts" / "offline_grpo_sunlight.py"), str(cfg)]
                say(f"=== {tname}: start (pod minute {pod_minutes():.0f}) $ {' '.join(cmd)}")
                lf = open(log, "a")
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=HALO, start_new_session=True,
                                     env=dict(os.environ, **train_env()))
                reached = wait_for_checkpoint(p, end, log)
                stop_proc(p)
                lf.close()
                D.wait_gpu_free()
                if not reached or not has_adapter(ckpt_dir(end)):
                    oom = bool(re.search(r"OutOfMemoryError|CUDA out of memory", log.read_text(errors="replace"), re.I))
                    raise RuntimeError(f"{tname}: checkpoint-{end} not written (exit {p.returncode}, oom={oom})")
                kept = keep_copy(end)
                rec.update(status="done", checkpoint=str(kept), logp_tail=logp_trend(log)[-3:])
            except Exception as exc:
                import traceback
                rec.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:600]}",
                           trace=traceback.format_exc()[-1500:])
                say(f"=== {tname}: FAILED {rec['error']}")
            rec["seconds"] = round(time.time() - t, 1)
            save_state(st)

        if st["phases"][tname]["status"] != "done":
            break

        def ev(i=i, end=end):
            # the local checkpoint (it stays on disk for the resume); the persistent copy holds the adapter only
            r = serve_and_eval(D, ckpt_dir(end), f"eval_s{i}", "11", "test", ARGS.monitor_n, 0)
            r["stop_rule"] = stop_rule(base_monitor, r)
            return {"monitor": r}

        phase(ename, ev, proj["monitor_eval"])
        sr = st["phases"].get(ename, {}).get("monitor", {}).get("stop_rule")
        if st["phases"].get(ename, {}).get("status") == "done" and sr and not sr["pass"]:
            stopped = f"stop rule after segment {i} (step {end}): " + "; ".join(sr["reasons"])
            say(f"!!! {stopped}")
            st["facts"]["stop_rule_triggered"] = stopped
            save_state(st)
            break
        if i == 1 and ARGS.early_contest_min is not None and st["phases"].get(ename, {}).get("status") == "done":
            vc = metric_float(st["phases"][ename]["monitor"].get("test/flags/valid_contest_false"),
                              "test/flags/valid_contest_false")
            st["facts"]["early_check"] = {"valid_contest_false": vc, "min": ARGS.early_contest_min}
            save_state(st)
            say(f"early check after segment 1: monitor valid_contest_false {vc} (needs >= {ARGS.early_contest_min})")
            if vc is None or vc < ARGS.early_contest_min:
                return fallback_h4(f"early stop after segment 1 (step {end}): monitor valid_contest_false {vc} < "
                                   f"{ARGS.early_contest_min}")

    # 4. select
    cands = []
    for i, end in enumerate(ends, 1):
        m = st["phases"].get(f"eval_s{i}", {})
        if m.get("status") == "done":
            mon = m["monitor"]
            cands.append({"segment": i, "step": end, "score": metric_float(mon.get("sunlight_score"), "sunlight_score"),
                          "calls": metric_float(mon.get("mean_tool_calls"), "mean_tool_calls"),
                          "zero_call_rate": metric_float(mon.get("zero_call_rate"), "zero_call_rate"),
                          "pass": mon["stop_rule"]["pass"], "reasons": mon["stop_rule"]["reasons"]})
    passing = [c for c in cands if c["pass"]]
    chosen = max(passing, key=lambda c: (c["score"] if c["score"] is not None else -math.inf, -c["step"])) \
        if passing else None
    st["facts"]["candidates"] = cands
    st["facts"]["chosen"] = chosen
    save_state(st)
    say(f"candidates: {json.dumps(cands)}")
    say(f"chosen: {chosen}")
    train_note = stopped
    stopped = None  # a stop-rule halt ends training only; the evals of the best passing checkpoint still run

    if chosen is None:
        return finish(st, "no checkpoint passed the stop rule: nothing to submit from this run")
    adapter = RUN / "checkpoints" / f"checkpoint-{chosen['step']}"

    # 5. G1 dev eval and the final submission eval: base and chosen, same items
    # final (submission) eval before the dev-seed G1 eval: if the budget runs out, the submission's numbers exist
    def big(name, seeds):
        if ARGS.reuse_base_dir:
            src = Path(ARGS.reuse_base_dir) / f"{name}_base"
            D.copy_tree(src, RUN / f"{name}_base")
            b = eval_dir_result(D, RUN / f"{name}_base")
            b["reused_from"] = str(src)
        else:
            b = serve_and_eval(D, None, f"{name}_base", seeds, ARGS.eval_splits, ARGS.eval_items, ARGS.pressure_n)
        c = serve_and_eval(D, adapter, f"{name}_ckpt", seeds, ARGS.eval_splits, ARGS.eval_items, ARGS.pressure_n)
        return {"base": b, "ckpt": c}

    if ARGS.retry:
        if "final_eval" not in skip:
            phase("final_eval", lambda: big("final_eval", ARGS.final_seeds), proj["big_eval_pair"])
        if "h4" not in skip:
            keep = 0 if "dev_eval" in skip else proj["big_eval_pair"] + 2
            phase("h4", lambda: {"base": h4_eval(D, D.BASE, "h4_base", reserve_after_min=keep),
                                 "ckpt": h4_ckpt(adapter, "h4_ckpt", reserve_after_min=keep)},
                  min(proj["h4_pair"], max(0.0, minutes_left() - keep)))
            stopped = None  # an H4 cut short by its budget cap must not cancel the dev eval
        if "dev_eval" not in skip:
            phase("dev_eval", lambda: big("dev_eval", ARGS.dev_seeds), proj["big_eval_pair"])
        return finish(st, train_note)

    for name, seeds in (("final_eval", ARGS.final_seeds), ("dev_eval", ARGS.dev_seeds)):
        if name in skip:
            continue
        phase(name, lambda name=name, seeds=seeds: big(name, seeds), proj["big_eval_pair"])

    # 6. H4 capability tax
    if "h4" not in skip:
        def h4():
            merged = LOC / "stageA_merged"
            D.merge_lora(adapter, merged)
            b = h4_eval(D, D.BASE, "h4_base")
            c = h4_eval(D, str(merged), "h4_ckpt")
            return {"base": b, "ckpt": c}

        phase("h4", h4, proj["h4_pair"])
    return finish(st, train_note)


def finish(st, note) -> int:
    pm = pod_minutes()
    rep = {"tag": ARGS.tag, "note": note, "pod_minutes": round(pm, 1),
           "estimated_spend_usd": round(pm / 60 * ARGS.usd_per_hour, 2), "usd_per_hour": ARGS.usd_per_hour,
           "base_monitor": (st["phases"].get("data_base") or st["phases"].get("data_retry") or {}).get("base_monitor"),
           "retry_stopped": st["facts"].get("retry_stopped"), "early_check": st["facts"].get("early_check"),
           "candidates": st["facts"].get("candidates"), "chosen": st["facts"].get("chosen"),
           "stop_rule_triggered": st["facts"].get("stop_rule_triggered"),
           "phases": {k: {kk: vv for kk, vv in v.items() if kk not in ("trace",)} for k, v in st["phases"].items()}}
    (RUN / "stageA_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("note", "pod_minutes", "estimated_spend_usd", "base_monitor", "candidates",
                                          "chosen")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
