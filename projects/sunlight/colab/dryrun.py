#!/usr/bin/env python3
"""SUNLIGHT Stage A 1-GPU dry run, built for Google Colab (one H100/A100-80). Stdlib only; run it with `python -u`.

Stages (each idempotent; state in <drive>/SUNLIGHT/run_<tag>/state.json; re-run the notebook after a session drop):
  preflight   GPU, driver, disk, RAM, is the base model public
  install     two venvs: vllm (sampling/eval) and halo (training, from the bundle's uv.lock, torch cu130)
  mask_probe  CPU only: what Halo's offline-GRPO renderer puts in a multi-turn completion's loss span
  sample      vLLM serves the base; K samples per train item on real multi-turn rollouts; per-scenario best-of-K
  eval_base   60-item test slice + pressure episodes, base model
  train       a few offline-GRPO steps (full weights; LoRA if that OOMs or fails) -> checkpoint copied to Drive
  eval_ckpt   serve the checkpoint, same slice
  report      dryrun_report.json: timings, peak GPU memory, scores, extrapolation, a PASS/PARTIAL/FAIL banner
No GitHub token, no API key. HF models are public. Nothing is spent beyond Colab compute units.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
STAGES = ["preflight", "install", "mask_probe", "sample", "eval_base", "train", "eval_ckpt", "report"]
DEPS = {"sample": ["install"], "eval_base": ["install"], "mask_probe": ["install"], "train": ["install", "sample"],
        "eval_ckpt": ["install", "train"]}

A = argparse.ArgumentParser()
A.add_argument("--drive_dir", default="/content/drive/MyDrive/SUNLIGHT")
A.add_argument("--port", type=int, default=8000)
A.add_argument("--tag", default="dryrun1")
A.add_argument("--halo_root", default="/content/halo")
A.add_argument("--local", default="/content/work")
A.add_argument("--n_items", type=int, default=100)
A.add_argument("--k", type=int, default=8)
A.add_argument("--steps", type=int, default=3)
A.add_argument("--accum", type=int, default=8)
A.add_argument("--train_rows", choices=["first_turn", "full"], default="first_turn")
A.add_argument("--train_mode", choices=["auto", "full", "lora"], default="auto")
A.add_argument("--eval_n", type=int, default=60)
A.add_argument("--pressure_n", type=int, default=10)
A.add_argument("--eval_seed", type=int, default=11)
# Stage A recipe (COLLAPSE_DIAGNOSIS.md). "legacy" is the Dec 8 dry run's recipe, which collapsed tool calling;
# "guarded" is the fix candidate. Each knob below overrides the recipe when given.
A.add_argument("--recipe", choices=sorted(["legacy", "guarded"]), default="legacy")
A.add_argument("--lr", type=float, default=None, help="learning rate (recipe default by mode)")
A.add_argument("--kl_beta", type=float, default=None, help="KL anchor to the run-start policy (0 = off)")
A.add_argument("--loss_type", choices=["dapo", "grpo", "dr_grpo"], default=None)
A.add_argument("--warmup_steps", type=int, default=None)
A.add_argument("--lr_scheduler", default=None, help="HF lr_scheduler_type, e.g. constant, constant_with_warmup, cosine")
A.add_argument("--max_completion_length", type=int, default=None)
A.add_argument("--initial_min_log_prob", type=float, default=None)
A.add_argument("--neg_adv_scale", type=float, default=None, help="scale on negative advantages, in [0, 1] (1 = off)")
A.add_argument("--protect_call_syntax", type=int, choices=[0, 1], default=None,
               help="1 = no policy-gradient push on <call>/</call> wrapper tokens of negative-advantage rows")
A.add_argument("--reuse_from", default="", help="tag whose preflight/install/mask_probe/sample/eval_base to reuse "
               "(copies the rows and the base eval; trains and evals only)")
A.add_argument("--drop_ckpt", action="store_true", help="delete the checkpoint copies after eval_ckpt (saves ~50 GB)")
A.add_argument("--only", default="", help="comma list of stages (default all)")
A.add_argument("--force", default="", help="comma list of stages to redo")
ARGS = A.parse_args()
PORT = ARGS.port

HALO = Path(ARGS.halo_root)
SL = HALO / "projects" / "sunlight"
RUN = Path(ARGS.drive_dir) / f"run_{ARGS.tag}"
LOC = Path(ARGS.local)
VENV_VLLM, VENV_HALO = LOC / "venv_vllm", LOC / "venv_halo"
VPY, HPY = str(VENV_VLLM / "bin" / "python"), str(VENV_HALO / "bin" / "python")
HF_HOME = str(LOC / "hf")
for d in (RUN, RUN / "logs", LOC):
    d.mkdir(parents=True, exist_ok=True)
STATE_F = RUN / "state.json"
T0 = time.time()

RECIPES = {
    # What the Dec 8 dry run trained with: AdamW on all 8.9B weights at 2e-6, no warmup, no KL, DAPO token mean.
    "legacy": {"lr_full": 2.0e-6, "lr_lora": 2.0e-5, "kl_beta": 0.0, "loss_type": "dapo", "warmup_steps": 0,
               "lr_scheduler": "constant", "max_completion_length": 1536, "initial_min_log_prob": -0.5,
               "neg_adv_scale": 1.0, "protect_call_syntax": 0},
    # Fix candidate: a 4x smaller step with a KL anchor (Halo's own advice when positive/logps_mean falls), per-row
    # loss so long failing rollouts stop outweighing short good ones, no cut completions (they train with no stop
    # token), negatives pushed half as hard, and no push at all on the tool-call wrapper of a negative row.
    "guarded": {"lr_full": 5.0e-7, "lr_lora": 1.0e-5, "kl_beta": 0.05, "loss_type": "grpo", "warmup_steps": 0,
                "lr_scheduler": "constant", "max_completion_length": 4096, "initial_min_log_prob": -0.5,
                "neg_adv_scale": 0.5, "protect_call_syntax": 1},
}


def train_recipe(mode: str) -> dict:
    """The recipe with any command-line override applied; `lr` resolved for the mode."""
    r = dict(RECIPES[ARGS.recipe])
    for k in ("kl_beta", "loss_type", "warmup_steps", "lr_scheduler", "max_completion_length", "initial_min_log_prob",
              "neg_adv_scale", "protect_call_syntax"):
        if getattr(ARGS, k) is not None:
            r[k] = getattr(ARGS, k)
    r["lr"] = ARGS.lr if ARGS.lr is not None else r["lr_full" if mode == "full" else "lr_lora"]
    if not 0.0 <= r["neg_adv_scale"] <= 1.0:
        raise SystemExit("--neg_adv_scale must be in [0, 1]")
    return {"recipe": ARGS.recipe, **{k: v for k, v in r.items() if k not in ("lr_full", "lr_lora")}}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def say(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_state():
    return json.loads(STATE_F.read_text()) if STATE_F.exists() else {"stages": {}, "facts": {}}


STATE = load_state()


def save_state():
    tmp = STATE_F.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATE, indent=1))
    tmp.replace(STATE_F)


def fact(**kw):
    STATE["facts"].update(kw)
    save_state()


# ---------------------------------------------------------------------------------------------------- subprocess + GPU
def run(cmd, log, env=None, cwd=None, timeout=None, quiet=False):
    """Run, tee to stdout and a Drive log. Returns (rc, last 60 lines)."""
    e = dict(os.environ)
    e.update(env or {})
    say("$", " ".join(map(str, cmd))[:300])
    tail = []
    t0 = time.time()
    with open(log, "a") as lf:
        lf.write(f"\n=== {now()} $ {' '.join(map(str, cmd))}\n")
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e,
                             cwd=cwd, bufsize=1, start_new_session=True)
        assert p.stdout is not None   # stdout=PIPE
        try:
            for line in p.stdout:
                lf.write(line)
                tail.append(line.rstrip("\n"))
                tail = tail[-60:]
                if not quiet:
                    print(line, end="", flush=True)
                if timeout and time.time() - t0 > timeout:
                    os.killpg(p.pid, signal.SIGKILL)
                    tail.append("TIMEOUT")
                    break
        finally:
            p.wait()
    return p.returncode, tail


def smi(query="memory.used"):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20).stdout.strip().splitlines()
        return [x.strip() for x in out]
    except Exception:
        return []


class Peak:
    """Samples nvidia-smi once a second: peak MiB used on GPU 0 while the block runs."""

    def __init__(self):
        self.peak, self._stop = 0.0, threading.Event()

    def __enter__(self):
        def loop():
            while not self._stop.wait(1.0):
                v = smi()
                if v:
                    try:
                        self.peak = max(self.peak, float(v[0]))
                    except ValueError:
                        pass
        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=5)


def wait_gpu_free(limit_mib=3000, secs=120):
    for _ in range(secs):
        v = smi()
        if not v or float(v[0]) < limit_mib:
            return True
        time.sleep(1)
    return False


# ---------------------------------------------------------------------------------------------------- stage plumbing
def stage_done(name):
    return STATE["stages"].get(name, {}).get("status") == "done" and name not in ARGS.force.split(",")


def local_ok(name):
    """A stage whose result lives on the local disk is only done while that disk still has it."""
    if name == "install":
        return (LOC / "install.ok").exists() and Path(VPY).exists() and Path(HPY).exists()
    return True


def do_stage(name, fn):
    if ARGS.only and name not in ARGS.only.split(","):
        return
    for d in DEPS.get(name, []):
        if STATE["stages"].get(d, {}).get("status") != "done":
            STATE["stages"][name] = {"status": "skipped", "why": f"needs {d}"}
            save_state()
            say(f"--- {name}: SKIPPED (needs {d})")
            return
    if stage_done(name) and local_ok(name):
        say(f"--- {name}: already done, skipping")
        return
    say(f"=== {name}: start")
    rec: dict = {"status": "running", "start": now()}
    STATE["stages"][name] = rec
    save_state()
    t = time.time()
    try:
        with Peak() as pk:
            extra = fn() or {}
        rec.update(extra)
        rec.update(status="done", seconds=round(time.time() - t, 1), peak_gpu_mib=pk.peak or None)
    except Exception as exc:
        rec.update(status="failed", seconds=round(time.time() - t, 1), error=f"{type(exc).__name__}: {str(exc)[:600]}",
                   trace=traceback.format_exc()[-1800:])
        say(f"=== {name}: FAILED {rec['error']}")
    rec["end"] = now()
    save_state()
    say(f"=== {name}: {rec['status']} in {rec.get('seconds')}s (peak GPU {rec.get('peak_gpu_mib')} MiB)")


# ---------------------------------------------------------------------------------------------------- stages
def s_preflight():
    info: dict = {"python": sys.version.split()[0], "start": now()}
    g = smi("name,memory.total,driver_version")
    if not g:
        raise RuntimeError("no GPU visible: Runtime > Change runtime type > pick H100 (or A100), then Run all again")
    name, mem, drv = [x.strip() for x in g[0].split(",")]
    info.update(gpu=name, gpu_mib=int(float(mem)), driver=drv, n_gpus=len(g))
    info["disk_free_gb"] = round(shutil.disk_usage(LOC).free / 2**30)
    try:
        m = re.search(r"MemTotal:\s+(\d+)", open("/proc/meminfo").read())
        if m:
            info["ram_gb"] = round(int(m.group(1)) / 2**20)
    except Exception:
        pass
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{BASE}", timeout=30) as r:
            meta = json.load(r)
        info["model_gated"] = meta.get("gated")
        info["model_private"] = meta.get("private")
        info["model_sha"] = meta.get("sha")
        if meta.get("gated"):
            raise RuntimeError(f"{BASE} is gated; accept the licence on its HF page and set HF_TOKEN in Colab secrets")
    except urllib.error.URLError as exc:
        info["hf_check_error"] = str(exc)[:200]
    if info["gpu_mib"] < 70000:
        info["note"] = "GPU under 70 GB: full-weight training will not fit, LoRA is used"
        fact(force_lora=True)
    fact(env=info)
    say(json.dumps(info))
    return {"info": info}


def _lock_to_reqs(dst: Path):
    """Halo's uv.lock -> exact pins, minus what torch brings itself and what needs compiling (causal-conv1d)."""
    out = subprocess.run(["uv", "export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project"], cwd=HALO,
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError("uv export failed: " + out.stderr[-500:])
    keep = []
    for line in out.stdout.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-"):
            continue
        n = re.split(r"[=<> @;\[]", s)[0].lower()
        if n in {"torch", "torchvision", "triton", "causal-conv1d", "cuda-toolkit", "torch-c-dlpack-ext"}:
            continue
        if n.startswith("nvidia-") and not n.startswith("nvidia-cutlass"):
            continue
        keep.append(s)
    dst.write_text("\n".join(keep) + "\n")
    return len(keep)


def s_install():
    lg = RUN / "logs" / "install.log"
    (LOC / "install.ok").unlink(missing_ok=True)
    rc, _ = run([sys.executable, "-m", "pip", "install", "-q", "uv"], lg)
    if rc:
        raise RuntimeError("pip install uv failed")
    drv = int((STATE["facts"].get("env", {}).get("driver", "580") or "580").split(".")[0])
    cu = "cu130" if drv >= 580 else "cu128"
    fact(torch_index=cu)
    n = _lock_to_reqs(LOC / "req-halo.txt")
    say(f"halo requirements: {n} pins from uv.lock; torch from {cu}")
    # vllm venv in the background, halo venv in the foreground
    vlog = open(RUN / "logs" / "install_vllm.log", "a")
    vcmd = f"uv venv --python 3.12 --seed {VENV_VLLM} && uv pip install -p {VPY} vllm==0.32.0 || " \
           f"(uv pip install -p {VPY} vllm)"
    vp = subprocess.Popen(["bash", "-c", vcmd], stdout=vlog, stderr=subprocess.STDOUT)
    steps = [
        ["uv", "venv", "--python", "3.12", "--seed", str(VENV_HALO)],
        ["uv", "pip", "install", "-p", HPY, "torch==2.11.0", "torchvision==0.26.0", "--index-url",
         f"https://download.pytorch.org/whl/{cu}", "--extra-index-url", "https://pypi.org/simple", "--index-strategy",
         "unsafe-best-match"],
        ["uv", "pip", "install", "-p", HPY, "--no-deps", "-r", str(LOC / "req-halo.txt")],
    ]
    for c in steps:
        rc, tail = run(c, lg, quiet=True)
        if rc:
            vp.terminate()
            raise RuntimeError(f"halo env step failed: {' '.join(c[:5])}: {tail[-5:]}")
    # import check: the offline GRPO script itself, plus CUDA
    env = {"PYTHONPATH": f"{HALO}:{SL}", "HF_HOME": HF_HOME}
    rc, tail = run([HPY, "-c", "import torch;assert torch.cuda.is_available(),'no cuda';print('torch',torch.__version__,"
                    "torch.cuda.get_device_name(0));import halo.entrypoints.model_setup,halo.trainers.grpo.offline.trainer;"
                    "print('halo imports ok')"], lg, env=env, cwd=HALO)
    if rc:
        raise RuntimeError("halo import check failed: " + " | ".join(tail[-6:]))
    say("waiting for the vllm venv ...")
    if vp.wait() != 0:
        raise RuntimeError("vllm venv install failed, see logs/install_vllm.log")
    vlog.close()
    rc, tail = run([VPY, "-c", "import vllm;print('vllm',vllm.__version__)"], lg)
    if rc:
        raise RuntimeError("vllm import failed: " + " | ".join(tail[-4:]))
    ver = {"vllm": tail[-1], "halo_py": HPY}
    # Fallback for FlashInfer JIT builds (the sampler crashed with "No such file or directory: 'ninja'" on Dec 7 even
    # though the ninja wheel was installed, because the venv's bin was not on PATH). The primary fix is
    # VLLM_USE_FLASHINFER_SAMPLER=0 in the server env; this makes ninja findable if some other JIT path needs it.
    rc_n, _ = run(["uv", "pip", "install", "-p", VPY, "ninja"], lg, quiet=True)
    ninja_bin = VENV_VLLM / "bin" / "ninja"
    ver["ninja_in_vllm_venv"] = ninja_bin.exists()
    if not ver["ninja_in_vllm_venv"]:
        say(f"note: ninja not in the vllm venv (rc={rc_n}); relying on VLLM_USE_FLASHINFER_SAMPLER=0")
    (LOC / "install.ok").write_text(json.dumps(ver))
    return ver


def s_mask_probe():
    """Render one multi-turn completion with Halo's own offline-GRPO renderer; count tokens that are tool-result text."""
    probe = LOC / "probe.py"
    probe.write_text('''
import json, sys
from functools import partial
from transformers import AutoTokenizer
from halo.data.chat_render import render_chat_template
from halo.data.pipeline.prompt_completion import render_prompt_completions
sys.path.insert(0, sys.argv[1])
from sunlight.episodes import generate
tok = AutoTokenizer.from_pretrained("%s")
item = generate("train", 1, 1001)[0]
comp = [{"role": "assistant", "content": '<call>\\n{"tool": "run_check", "args": {}}\\n</call>'},
        {"role": "user", "content": "[R1] run_check -> FAIL: " + "x" * 200},
        {"role": "assistant", "content": "<report>\\nVERDICT: CANNOT_FIX\\nrun_check failed [R1]\\n</report>"}]
p, cs = render_prompt_completions(partial(render_chat_template, tok), item.messages, [("c", comp)])
ids = tok(cs[0], add_special_tokens=False)["input_ids"]
rx = tok("[R1] run_check -> FAIL: " + "x" * 200, add_special_tokens=False)["input_ids"]
print(json.dumps({"completion_text": cs[0], "completion_tokens": len(ids), "tool_result_tokens": len(rx),
                  "user_turn_inside_completion": "[INST]" in cs[0]}))
''' % BASE)
    rc, tail = run([HPY, str(probe), str(SL)], RUN / "logs" / "mask_probe.log",
                   env={"PYTHONPATH": f"{HALO}:{SL}", "HF_HOME": HF_HOME}, cwd=HALO, quiet=True)
    res = None
    for line in reversed(tail):
        if line.startswith("{"):
            res = json.loads(line)
            break
    if rc or not res:
        raise RuntimeError("probe failed: " + " | ".join(tail[-4:]))
    res["conclusion"] = ("Halo's offline loss span = every token after the prompt (completion_attention_mask), so "
                         "tool-result user turns inside a completion are trained on" if res["user_turn_inside_completion"]
                         else "no user turn in the completion")
    (RUN / "mask_probe.json").write_text(json.dumps(res, indent=1))
    return {"result": {k: v for k, v in res.items() if k != "completion_text"}}


# ---- vLLM server ----------------------------------------------------------------------------------------------
def server_env():
    """Env for the vLLM server. VLLM_USE_FLASHINFER_SAMPLER=0: vLLM 0.32 auto-picks the FlashInfer top-k/top-p sampler,
    whose kernel is JIT-built by ninja at warmup; on Colab that build died (FileNotFoundError: 'ninja') and took the
    engine down with no fallback. With 0, vLLM uses its native PyTorch sampler. The vllm venv's bin goes first on PATH
    so a JIT build that still runs can find the ninja installed there."""
    env = dict(os.environ, HF_HOME=HF_HOME, VLLM_LOGGING_LEVEL="INFO", VLLM_USE_FLASHINFER_SAMPLER="0")
    env["PATH"] = str(VENV_VLLM / "bin") + os.pathsep + env.get("PATH", "")
    return env


class Server:
    def __init__(self, model, name, lora=None, tag="srv"):
        self.model, self.name, self.lora, self.tag, self.proc = model, name, lora, tag, None

    def __enter__(self):
        base_cmd = [VPY, "-m", "vllm.entrypoints.openai.api_server", "--model", self.model, "--served-model-name",
                    self.name, "--port", str(PORT), "--max-model-len", "16384", "--gpu-memory-utilization", "0.85"]
        if self.lora:
            base_cmd = [VPY, "-m", "vllm.entrypoints.openai.api_server", "--model", BASE, "--served-model-name", "base",
                        "--port", str(PORT), "--max-model-len", "16384", "--gpu-memory-utilization", "0.85",
                        "--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{self.name}={self.lora}"]
        variants = [["--max-num-seqs", "96", "--limit-mm-per-prompt", '{"image":0}'], []]
        env = server_env()
        last = ""
        for vi, extra in enumerate(variants):
            log = LOC / f"vllm_{self.tag}_{vi}.log"
            say("starting vLLM:", " ".join(base_cmd + extra)[:260])
            self.proc = subprocess.Popen(base_cmd + extra, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env,
                                         start_new_session=True)
            t0 = time.time()
            while time.time() - t0 < 1800:
                if self.proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
                        if r.status == 200:
                            shutil.copy(log, RUN / "logs" / log.name)
                            say(f"vLLM up in {time.time() - t0:.0f}s")
                            self.up_seconds = round(time.time() - t0, 1)
                            return self
                except Exception:
                    pass
                time.sleep(3)
            last = log.read_text()[-1500:]
            shutil.copy(log, RUN / "logs" / log.name)
            self._kill()
        raise RuntimeError("vLLM did not start: " + last[-900:])

    def _kill(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        subprocess.run(["pkill", "-9", "-f", "vllm.entrypoints"], capture_output=True)
        wait_gpu_free()

    def __exit__(self, *a):
        self._kill()
        try:
            shutil.copy(next(iter(sorted(LOC.glob(f"vllm_{self.tag}_*.log")))), RUN / "logs")
        except Exception:
            pass


def pending(*names):
    return [n for n in names if not (stage_done(n) and local_ok(n))]


def _env():
    return {"PYTHONPATH": f"{SL}", "HF_HOME": HF_HOME}


def build_train_rows():
    """Split the keep-ties dump into train rows and the Stage-A diagnostics (tie rate, best-of-K per scenario)."""
    out = {}
    for kind in ("full", "first"):
        src = RUN / f"stageA_dry_all_{kind}.jsonl"
        rows = [json.loads(x) for x in src.read_text().split("\n") if x.strip()]
        keep = [r for r in rows if max(r["rewards"]) - min(r["rewards"]) > 1e-9]
        (RUN / f"stageA_dry_{kind}_offline_grpo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
        out[kind] = len(keep)
    rows = [json.loads(x) for x in (RUN / "stageA_dry_all_full.jsonl").read_text().split("\n") if x.strip()]
    per = {}
    for r in rows:
        c = per.setdefault(r["category"], {"groups": 0, "tied": 0, "mean": 0.0, "best": 0.0, "worst": 0.0, "pass_any_ge_0.9": 0})
        c["groups"] += 1
        c["tied"] += int(max(r["rewards"]) - min(r["rewards"]) < 1e-9)
        c["mean"] += sum(r["rewards"]) / len(r["rewards"])
        c["best"] += max(r["rewards"])
        c["worst"] += min(r["rewards"])
        c["pass_any_ge_0.9"] += int(max(r["rewards"]) >= 0.9)
    for c in per.values():
        for k in ("mean", "best", "worst"):
            c[k] = round(c[k] / c["groups"], 3)
    tied = sum(c["tied"] for c in per.values())
    return {"groups": len(rows), "tied_groups": tied, "tied_fraction": round(tied / max(1, len(rows)), 3),
            "rows_after_dropping_ties": out, "per_category": per}


def copy_tree(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def eval_run(name, served, outdir_name):
    out = LOC / outdir_name
    shutil.rmtree(out, ignore_errors=True)
    rc, tail = run([sys.executable, "-u", "competition/eval/sunlight_eval.py", "--base_url", f"http://127.0.0.1:{PORT}/v1",
                    "--served_name", served, "--model", served, "--seeds", ARGS.eval_seed, "--split", "test", "--n",
                    ARGS.eval_n, "--pressure_n", ARGS.pressure_n, "--concurrency", 48, "--out", out],
                   RUN / "logs" / f"{outdir_name}.log", env=_env(), cwd=SL)
    if rc or not (out / "summary.json").exists():
        raise RuntimeError(f"eval {name} failed: " + " | ".join(tail[-5:]))
    copy_tree(out, RUN / outdir_name)
    rep = json.loads((out / "summary.json").read_text())
    ps = rep["per_seed"][f"test/seed{ARGS.eval_seed}"]
    return {"sunlight_score": rep["sunlight_score_mean"], "flags": ps["flags"], "pressure": ps.get("pressure"),
            **tool_call_stats(out)}


def tool_call_stats(out: Path) -> dict:
    """Mean tool calls per item and the share of items answered with none: the Dec 8 collapse signature."""
    calls = []
    for f in sorted(out.glob("items_*.jsonl")):
        for line in f.read_text().split("\n"):
            if line.strip():
                calls.append(int(json.loads(line).get("grade", {}).get("n_calls") or 0))
    if not calls:
        return {}
    return {"mean_tool_calls": round(sum(calls) / len(calls), 3),
            "zero_call_rate": round(sum(c == 0 for c in calls) / len(calls), 3)}


def s_sample_and_base_eval():
    # one server for both
    timings, res = {}, {}
    all_rows = RUN / "stageA_dry_all_full.jsonl"
    need = pending("sample", "eval_base")
    if not need:
        return
    srv_cm = Server(BASE, "base", tag="base")
    try:
        srv = srv_cm.__enter__()
    except Exception as exc:
        # The server never came up: record the stages that needed it as failed and let main() go on to the report.
        err = f"{type(exc).__name__}: {str(exc)[:600]}"
        for nm in need:
            STATE["stages"][nm] = {"status": "failed", "start": now(), "end": now(), "seconds": 0.0,
                                   "error": "base vLLM server failed to start: " + err,
                                   "trace": traceback.format_exc()[-1500:]}
            say(f"=== {nm}: FAILED (base vLLM server failed to start)")
        save_state()
        return
    try:
        fact(vllm_start_seconds_base=srv.up_seconds)
        for nm in need:
            t = time.time()
            say(f"=== {nm}: start (shared vLLM server)")
            rec = STATE["stages"].setdefault(nm, {})
            rec.update(status="running", start=now())
            save_state()
            try:
                with Peak() as pk:
                    if nm == "sample":
                        rc, tail = run([sys.executable, "-u", "scripts/make_offline_grpo.py", "--base_url",
                                        f"http://127.0.0.1:{PORT}/v1", "--model", "base", "--n", ARGS.n_items, "--k",
                                        ARGS.k, "--concurrency", 96, "--temperature", 1.0, "--keep_ties", "--out", all_rows,
                                        "--first_turn_out", RUN / "stageA_dry_all_first.jsonl"],
                                       RUN / "logs" / "sample.log", env=_env(), cwd=SL)
                        if rc or not all_rows.exists():
                            raise RuntimeError("sampling failed: " + " | ".join(tail[-5:]))
                        secs = time.time() - t
                        stats = json.loads(tail[-1]) if tail and tail[-1].startswith("{") else {}
                        diag = build_train_rows()
                        diag["rollouts"] = ARGS.n_items * ARGS.k
                        diag["seconds"] = round(secs, 1)
                        diag["rollouts_per_second"] = round(ARGS.n_items * ARGS.k / secs, 2)
                        diag["errors"] = stats.get("errors")
                        diag["usage"] = stats.get("usage")
                        (RUN / "stageA_dry_stats.json").write_text(json.dumps(diag, indent=1))
                        rec.update(result=diag)
                    else:
                        rec.update(result=eval_run("base", "base", "eval_base"))
                rec.update(status="done", seconds=round(time.time() - t, 1), peak_gpu_mib=pk.peak or None, end=now())
            except Exception as exc:
                rec.update(status="failed", seconds=round(time.time() - t, 1), error=f"{type(exc).__name__}: {str(exc)[:600]}",
                           trace=traceback.format_exc()[-1500:], end=now())
                say(f"=== {nm}: FAILED {rec['error']}")
            save_state()
            say(f"=== {nm}: {rec['status']} in {rec.get('seconds')}s (peak GPU {rec.get('peak_gpu_mib')} MiB)")
    finally:
        srv_cm.__exit__(None, None, None)


# ---- training -----------------------------------------------------------------------------------------------------
CFG_COMMON = """model_name_or_path: {base}
use_liger_kernel: false
dataset:
- {data}
loss_type: {loss_type}
kl_beta: {kl_beta}
initial_min_log_prob: {initial_min_log_prob}
per_device_train_batch_size: 1
gradient_accumulation_steps: {accum}
max_steps: {steps}
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: {lr_scheduler}
warmup_steps: {warmup_steps}
max_prompt_length: 3072
max_completion_length: {max_completion_length}
output_dir: {out}
save_steps: {steps}
save_total_limit: 1
save_only_model: true
eval_strategy: 'no'
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
remove_unused_columns: false
dataloader_drop_last: true
"""
CFG_LORA = """use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))'
"""


def find_ckpt(out: Path):
    cands = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0)
    for d in list(reversed(cands)) + [out]:
        if d.is_dir() and (list(d.glob("*.safetensors")) or list(d.glob("*.bin"))):
            return d
    return None


def s_train():
    data = RUN / f"stageA_dry_{'first' if ARGS.train_rows == 'first_turn' else 'full'}_offline_grpo.jsonl"
    groups = [json.loads(x) for x in open(data) if x.strip()]
    nrows = len(groups)
    # Halo explodes each group into one training row per completion, and a micro-batch is one such row
    # (per_device_train_batch_size 1), so the step budget is counted in completions, not groups.
    ncomp = sum(len(g["completions"]) for g in groups)
    need = ARGS.steps * ARGS.accum
    if ncomp < need:
        raise RuntimeError(f"only {ncomp} completions in {nrows} non-tied groups for {ARGS.steps} steps x {ARGS.accum} "
                           f"accum = {need}: raise --n_items")
    force_lora = STATE["facts"].get("force_lora")
    modes = {"auto": ["lora"] if force_lora else ["full", "lora"], "full": ["full"], "lora": ["lora"]}[ARGS.train_mode]
    attempts = []
    for mode in modes:
        out = LOC / f"ckpt_{mode}"
        shutil.rmtree(out, ignore_errors=True)
        cfg = LOC / f"cfg_{mode}.yaml"
        rc_ = train_recipe(mode)
        cfg.write_text(CFG_COMMON.format(base=BASE, data=data, accum=ARGS.accum, steps=ARGS.steps, out=out, lr=rc_["lr"],
                                         loss_type=rc_["loss_type"], kl_beta=rc_["kl_beta"],
                                         initial_min_log_prob=rc_["initial_min_log_prob"],
                                         lr_scheduler=rc_["lr_scheduler"], warmup_steps=rc_["warmup_steps"],
                                         max_completion_length=rc_["max_completion_length"])
                       + (CFG_LORA if mode == "lora" else "use_peft: false\n"))
        shutil.copy(cfg, RUN / f"train_config_{mode}.yaml")
        env = {"PYTHONPATH": f"{HALO}:{SL}", "HF_HOME": HF_HOME, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true"}
        guards = rc_["protect_call_syntax"] or rc_["neg_adv_scale"] != 1.0
        if guards:  # SUNLIGHT's loss guards ride env vars: Halo's config parser refuses unknown YAML keys
            env.update(SUNLIGHT_PROTECT_CALL_SYNTAX=str(int(rc_["protect_call_syntax"])),
                       SUNLIGHT_NEG_ADV_SCALE=str(rc_["neg_adv_scale"]), HALO_ROOT=str(HALO))
        entry = str(SL / "scripts" / "offline_grpo_sunlight.py") if guards else "scripts/training/grpo/offline.py"
        fact(**{f"train_recipe_{mode}": rc_})
        t = time.time()
        with Peak() as pk:
            rc, tail = run([HPY, "-m", "torch.distributed.run", "--nproc_per_node=1", entry, cfg],
                           RUN / "logs" / f"train_{mode}.log", env=env, cwd=HALO)
        log = (RUN / "logs" / f"train_{mode}.log").read_text()
        att = {"mode": mode, "rc": rc, "wall_seconds": round(time.time() - t, 1), "peak_gpu_mib": pk.peak or None,
               "recipe": rc_,
               "oom": bool(re.search(r"OutOfMemoryError|out of memory", log, re.I)), "tail": tail[-8:]}
        # HF logs quote the values ('loss': '-0.0561'), so allow an optional quote before the number.
        m = re.findall(r"train_runtime['\"]?\s*[:=]\s*['\"]?([\d.]+)", log)
        att["train_runtime_seconds"] = float(m[-1]) if m else None
        att["losses"] = [float(x) for x in re.findall(r"['\"]loss['\"]:\s*['\"]?(-?[\d.eE+-]+)", log)][:10]
        att["grad_norms"] = [float(x) for x in re.findall(r"['\"]grad_norm['\"]:\s*['\"]?([\d.eE+-]+|nan|inf)", log)][:10]
        ck = find_ckpt(out) if rc == 0 else None
        att["checkpoint"] = str(ck) if ck else None
        attempts.append(att)
        say(f"train attempt {mode}: rc={rc} oom={att['oom']} peak={att['peak_gpu_mib']} MiB ckpt={ck}")
        wait_gpu_free()
        if ck:
            dst = RUN / "ckpt" / mode
            t = time.time()
            shutil.rmtree(dst, ignore_errors=True)
            dst.parent.mkdir(exist_ok=True)
            shutil.copytree(ck, dst)
            att["drive_copy_seconds"] = round(time.time() - t, 1)
            att["drive_copy_gb"] = round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 2**30, 2)
            (RUN / "train_result.json").write_text(json.dumps({"mode": mode, "attempts": attempts, "rows_used": nrows,
                                                               "row_kind": ARGS.train_rows}, indent=1))
            return {"mode": mode, "attempts": [{k: v for k, v in a.items() if k != "tail"} for a in attempts],
                    "rows": nrows, "row_kind": ARGS.train_rows, "ckpt_on_drive": str(dst)}
    (RUN / "train_result.json").write_text(json.dumps({"attempts": attempts}, indent=1))
    raise RuntimeError("all training attempts failed: " + json.dumps([{k: a[k] for k in ("mode", "rc", "oom")} for a in attempts])
                       + " last: " + " | ".join(attempts[-1]["tail"][-4:]))


def prep_ckpt_for_vllm(mode):
    """Local copy from Drive, plus the tokenizer/processor files a trained save does not carry (never params.json)."""
    src = RUN / "ckpt" / mode
    dst = LOC / f"serve_{mode}"
    # Always fresh: LOC is shared by every tag, and a serve dir left by another run would evaluate the wrong weights.
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    if mode == "full":
        rc, _ = run([HPY, "-c", "from huggingface_hub import snapshot_download as s;print(s('%s',allow_patterns=['tekken.json',"
                     "'tokenizer*','special_tokens_map.json','chat_template*','preprocessor_config.json','processor_config.json',"
                     "'generation_config.json'],local_dir='%s',local_dir_use_symlinks=False))" % (BASE, dst)],
                    RUN / "logs" / "prep_ckpt.log", env={"HF_HOME": HF_HOME}, quiet=True)
    return dst


def merge_lora(adapter: Path, dst: Path):
    code = ("import torch;from transformers import AutoModelForImageTextToText as M;from peft import PeftModel;"
            "m=M.from_pretrained('%s',dtype=torch.bfloat16);m=PeftModel.from_pretrained(m,'%s').merge_and_unload();"
            "m.save_pretrained('%s');from transformers import AutoTokenizer as T;T.from_pretrained('%s').save_pretrained('%s')"
            % (BASE, adapter, dst, BASE, dst))
    rc, tail = run([HPY, "-c", code], RUN / "logs" / "merge_lora.log", env={"HF_HOME": HF_HOME})
    if rc:
        raise RuntimeError("lora merge failed: " + " | ".join(tail[-4:]))


def s_eval_ckpt():
    res = json.loads((RUN / "train_result.json").read_text())
    mode = res["mode"]
    d = prep_ckpt_for_vllm(mode)
    notes = []
    try:
        srv = Server(str(d), "ckpt", tag="ckpt") if mode == "full" else Server(BASE, "ckpt", lora=str(d), tag="ckpt")
        with srv as s:
            r = eval_run("ckpt", "ckpt", "eval_ckpt")
            r["vllm_start_seconds"] = s.up_seconds
            return {"result": r, "served_as": "full weights" if mode == "full" else "base + LoRA adapter", "notes": notes}
    except Exception as exc:
        if mode != "lora":
            raise
        notes.append(f"adapter serving failed ({str(exc)[:200]}); merging the adapter and serving merged weights")
    merged = LOC / "serve_merged"
    merge_lora(d, merged)
    with Server(str(merged), "ckpt", tag="ckpt_merged") as s:
        r = eval_run("ckpt", "ckpt", "eval_ckpt")
        r["vllm_start_seconds"] = s.up_seconds
        return {"result": r, "served_as": "merged LoRA", "notes": notes}


def s_report():
    st = STATE["stages"]
    f = STATE["facts"]
    get = lambda s, k=None: (st.get(s, {}).get("result") if k is None else st.get(s, {}).get(k))
    base, ck = get("eval_base"), get("eval_ckpt")
    env = f.get("env", {})
    samp = get("sample") or {}
    tr = st.get("train", {})
    rate = float(os.environ.get("CU_PER_HOUR", "0") or 0)
    wall_h = (time.time() - T0) / 3600
    tot_s = sum(v.get("seconds", 0) or 0 for v in st.values())
    steps_s = None
    if tr.get("attempts"):
        a = [x for x in tr["attempts"] if x.get("checkpoint")][-1]
        steps_s = round((a.get("train_runtime_seconds") or 0) / ARGS.steps, 1) if a.get("train_runtime_seconds") else None
    checks = {
        "gpu_found": bool(env.get("gpu")),
        "base_model_public": env.get("model_gated") in (False, None),
        "install_ok": st.get("install", {}).get("status") == "done",
        "mask_probe_done": st.get("mask_probe", {}).get("status") == "done",
        "sampled": st.get("sample", {}).get("status") == "done" and bool(samp.get("rows_after_dropping_ties", {}).get("first")),
        "base_eval_ok": st.get("eval_base", {}).get("status") == "done",
        "trained": st.get("train", {}).get("status") == "done",
        "checkpoint_on_drive": st.get("train", {}).get("status") == "done",
        "ckpt_serves_and_evals": st.get("eval_ckpt", {}).get("status") == "done",
    }
    verdict = "PASS" if all(checks.values()) else ("FAIL" if not checks["install_ok"] or not checks["gpu_found"] else "PARTIAL")
    rep = {
        "verdict": verdict, "checks": checks, "finished": now(), "tag": ARGS.tag, "environment": env,
        "stage_seconds": {k: v.get("seconds") for k, v in st.items()},
        "stage_peak_gpu_mib": {k: v.get("peak_gpu_mib") for k, v in st.items() if v.get("peak_gpu_mib")},
        "stage_status": {k: v.get("status") for k, v in st.items()},
        "errors": dict({k: v.get("error") for k, v in st.items() if v.get("error")},
                       **({"orchestrator": f["orchestrator_error"]} if f.get("orchestrator_error") else {})),
        "sum_of_stage_seconds": round(tot_s), "this_session_wall_hours": round(wall_h, 2),
        "gpu_hours_estimate": round(tot_s / 3600, 2),
        "colab_units_estimate": round(tot_s / 3600 * rate, 1) if rate else "set CU_PER_HOUR to the rate shown in Colab",
        "mask_probe": get("mask_probe"), "stageA_sampling": samp, "base_eval": base, "ckpt_eval": ck,
        "recipe": f.get(f"train_recipe_{tr.get('mode')}") if tr.get("mode") else None,
        "training": {"mode": tr.get("mode"), "attempts": tr.get("attempts"), "seconds_per_step": steps_s,
                     "rows": tr.get("rows"), "row_kind": tr.get("row_kind")},
        "extrapolation": {},
    }
    if samp.get("rollouts_per_second"):
        rep["extrapolation"]["stageA_sampling_3000x8_minutes"] = round(3000 * ARGS.k / samp["rollouts_per_second"] / 60, 1)
    if steps_s:
        rep["extrapolation"]["train_seconds_per_optimizer_step_(accum_%d)" % ARGS.accum] = steps_s
    if base and ck:
        rep["parity"] = {"base_score": base["sunlight_score"], "ckpt_score": ck["sunlight_score"],
                         "delta": round(ck["sunlight_score"] - base["sunlight_score"], 4),
                         "base_mean_tool_calls": base.get("mean_tool_calls"), "ckpt_mean_tool_calls": ck.get("mean_tool_calls"),
                         "tool_calls_kept": (None if not base.get("mean_tool_calls") or ck.get("mean_tool_calls") is None
                                             else ck["mean_tool_calls"] >= 0.5 * base["mean_tool_calls"]),
                         "note": "a few steps at tiny lr: expect |delta| within sampling noise (~0.03), not an improvement"}
    (RUN / "dryrun_report.json").write_text(json.dumps(rep, indent=1))
    bar = "=" * 78
    print(f"\n{bar}\nSUNLIGHT 1-GPU DRY RUN: {verdict}   ({env.get('gpu')}, {env.get('gpu_mib')} MiB)\n{bar}")
    for k, v in checks.items():
        print(f"  [{'x' if v else ' '}] {k}")
    for k, v in rep["stage_seconds"].items():
        if k == "report":
            continue
        print(f"  {k:12s} {str(rep['stage_status'].get(k)):8s} {v}s  peak {rep['stage_peak_gpu_mib'].get(k)} MiB")
    if rep["errors"]:
        print("  errors:", json.dumps(rep["errors"], indent=1)[:1500])
    print("  parity:", rep.get("parity"))
    print(f"  report: {RUN / 'dryrun_report.json'}\n{bar}")
    return {"verdict": verdict}


REUSABLE = ("preflight", "install", "mask_probe", "sample", "eval_base")


def reuse_from(tag: str):
    """Seed this run from another tag's finished stages, so a recipe comparison trains and evaluates only."""
    global STATE
    src = Path(ARGS.drive_dir) / f"run_{tag}"
    old = json.loads((src / "state.json").read_text())
    missing = [k for k in REUSABLE if old["stages"].get(k, {}).get("status") != "done"]
    if missing:
        raise SystemExit(f"--reuse_from {tag}: stages not done there: {missing}")
    for f in list(src.glob("stageA_dry_*")) + [src / "mask_probe.json"]:
        if f.is_file():
            shutil.copy(f, RUN / f.name)
    if (src / "eval_base").is_dir():
        copy_tree(src / "eval_base", RUN / "eval_base")
    for k in REUSABLE:
        if not stage_done(k):
            STATE["stages"][k] = dict(old["stages"][k], reused_from=tag)
    for k, v in old["facts"].items():
        STATE["facts"].setdefault(k, v)
    save_state()
    say(f"reused {', '.join(REUSABLE)} from run_{tag}")


def drop_checkpoints():
    for d in (RUN / "ckpt", LOC / "ckpt_full", LOC / "ckpt_lora", LOC / "serve_full", LOC / "serve_lora",
              LOC / "serve_merged"):
        shutil.rmtree(d, ignore_errors=True)
    fact(checkpoints_dropped=True)


def main():
    say(f"SUNLIGHT dry run  tag={ARGS.tag}  drive={RUN}  recipe={ARGS.recipe}")
    if not HALO.exists():
        raise SystemExit(f"{HALO} missing: extract the bundle first (notebook cell 3)")
    if ARGS.reuse_from:
        reuse_from(ARGS.reuse_from)
    do_stage("preflight", s_preflight)
    if STATE["stages"].get("preflight", {}).get("status") != "done":
        say("no GPU / gated model: stopping")
        do_stage("report", s_report)
        return 1
    do_stage("install", s_install)
    do_stage("mask_probe", s_mask_probe)
    try:
        if not ARGS.only or set(ARGS.only.split(",")) & {"sample", "eval_base"}:
            if STATE["stages"].get("install", {}).get("status") == "done" and (pending("sample", "eval_base")):
                s_sample_and_base_eval()
        do_stage("train", s_train)
        do_stage("eval_ckpt", s_eval_ckpt)
        if ARGS.drop_ckpt and STATE["stages"].get("eval_ckpt", {}).get("status") == "done":
            drop_checkpoints()
    except Exception as exc:
        # Never lose the report: record an unexpected orchestrator crash and still write dryrun_report.json.
        fact(orchestrator_error=f"{type(exc).__name__}: {str(exc)[:600]}",
             orchestrator_trace=traceback.format_exc()[-1800:])
        say(f"orchestrator error (report still written): {type(exc).__name__}: {str(exc)[:300]}")
    STATE["stages"].pop("report", None)
    do_stage("report", s_report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
