#!/usr/bin/env python3
"""Restage the original four-segment Halo run. Without --run, only check and prepare files.

Run this from the Halo root. Supply SUNLIGHT_DATA=/path/to/retry_rows.jsonl for
an offline data copy or use the public dataset named by the finished manifest.
All generated files go into a new directory. Only our child process group is stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

PROJECT = Path(__file__).resolve().parents[1]
HALO = PROJECT.parents[1]
ORIGINAL_DATA = "/root/SUNLIGHT/run_retry1/retry_rows.jsonl"
ORIGINAL_OUT = "/root/work/stageA_train"
EXPECTED = (196, 392, 588, 784)
DIGEST = "cc5035cdad883c5d18afeb54ff936d489609e8fb26db56f2a4769d2e34362f35"
LIMIT = 25_837_843
ENV = {
    "HALO_ROOT": ".", "PYTHONPATH": ".:projects/sunlight",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false",
    "SUNLIGHT_PROTECT_CALL_SYNTAX": "1", "SUNLIGHT_NEG_ADV_SCALE": "0.5", "SUNLIGHT_MASK_TOOL_RESULTS": "1",
}
TRAIN = ["torchrun", "--nproc_per_node=1", "projects/sunlight/scripts/offline_grpo_sunlight.py",
         "projects/sunlight/configs/stage-a-retry1-effective-s1.yaml"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def original_configs():
    manifest = (PROJECT / "results/retry1/sha256_pod_run_retry1.txt").read_text()
    for segment, end in enumerate(EXPECTED, 1):
        path = PROJECT / f"configs/stage-a-retry1-effective-s{segment}.yaml"
        content = path.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        check(f"{sha}  SUNLIGHT/run_retry1/stageA_cfg_s{segment}.yaml" in manifest,
              f"Wrong input recipe for segment {segment}")
        yield end, content.decode()


def dataset(file=None, repo=None):
    if file:
        data = Path(file).read_bytes()
    else:
        if not repo:
            import yaml  # pyright: ignore[reportMissingModuleSource]
            manifest = HALO / "competition/submission.yaml"
            check(manifest.is_file(), "Supply --data or SUNLIGHT_DATA in a standalone checkout")
            repo = yaml.safe_load(manifest.read_text())["finetune"]["dataset"]
        check(isinstance(repo, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", repo),
              "Supply SUNLIGHT_DATA or a public Hugging Face dataset ID")
        with urlopen(f"https://huggingface.co/datasets/{repo}/resolve/main/retry_rows.jsonl", timeout=120) as request:
            data = request.read(LIMIT + 1)
    check(len(data) == LIMIT and hashlib.sha256(data).hexdigest() == DIGEST, "Unexpected training data")
    return data


def prepare(data, directory=None):
    """Original config bytes are verified above. Change only filesystem locations."""
    check(hashlib.sha256(data).hexdigest() == DIGEST, "Unexpected training bytes")
    templates = list(original_configs())
    if directory is None:
        root = Path(tempfile.mkdtemp(prefix="sunlight-")).resolve()
    else:
        root = Path(directory).resolve()
        root.mkdir(parents=True, exist_ok=False)
    source, dest = root/"retry_rows.jsonl", root/"stageA_train"
    source.write_bytes(data)
    configs = []
    for i, (step, template) in enumerate(templates):
        text = template.replace(ORIGINAL_DATA, json.dumps(str(source)))
        text = text.replace("output_dir: " + ORIGINAL_OUT, "output_dir: " + json.dumps(str(dest)))
        if i > 0:
            previous = str(dest / f"checkpoint-{EXPECTED[i-1]}")
            text = text.replace(f"{ORIGINAL_OUT}/checkpoint-{EXPECTED[i-1]}", json.dumps(previous))
        check(ORIGINAL_OUT not in text and ORIGINAL_DATA not in text, "Unexpected input recipe")
        file = root / f"segment-{i+1}.yaml"
        file.write_text(text)
        configs.append((step, file))
    return dest, configs


def ready(folder, step):
    directory = folder / f"checkpoint-{step}"
    try:
        state = json.loads((directory / "trainer_state.json").read_bytes())
        return (state["global_step"] == step and (directory / "adapter_config.json").is_file() and
                (directory / "adapter_model.safetensors").stat().st_size > 0 and
                (directory / "optimizer.pt").is_file() and (directory / "scheduler.pt").is_file())
    except (OSError, KeyError, json.JSONDecodeError):
        return False


def stop(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def train(dest, configs, timeout):
    started = time.monotonic()
    for step, file in configs:
        print(f"Training to {step} with {file}", flush=True)
        cmd = [*TRAIN[:-1], str(file)]
        proc = subprocess.Popen(cmd, cwd=HALO, env={**os.environ, **ENV}, start_new_session=True)
        try:
            while not ready(dest, step):
                if proc.poll() is not None:
                    check(ready(dest, step), f"Trainer exited {proc.returncode} before a complete checkpoint-{step}")
                    break
                if time.monotonic()-started > timeout*60:
                    raise TimeoutError(f"No complete checkpoint-{step} within {timeout} minutes")
                time.sleep(5)
            # As in the original driver, allow checkpoint rotation to finish before pausing.
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
        finally:
            stop(proc)
        check(ready(dest, step), f"Incomplete checkpoint-{step}")
        print(f"Verified checkpoint-{step}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--data", type=Path)
    group.add_argument("--repo", help="public dataset ID, for an anonymous download")
    parser.add_argument("--work", type=Path, help="new directory only, defaults to a fresh temporary directory")
    parser.add_argument("--run", action="store_true", help="launch the full GPU training job")
    parser.add_argument("--minutes", type=int, default=240, help="overall wall time limit once training starts")
    parser.add_argument("launch", nargs=argparse.REMAINDER, help="optional documented torchrun invocation")
    args = parser.parse_args()
    if args.launch and args.launch != ["--", *TRAIN]:
        parser.error("Expected the documented torchrun invocation")
    if args.run:
        check((HALO/"scripts/training/grpo/offline.py").is_file() and
              (HALO/TRAIN[-2]).resolve() == (PROJECT/"scripts/offline_grpo_sunlight.py").resolve(),
              "Run training inside a Halo checkout, with this project in projects/sunlight")
        check(args.minutes > 0, "The wall limit must be positive")
    local = args.data or (None if args.repo else os.environ.get("SUNLIGHT_DATA"))
    dest, configs = prepare(dataset(local, args.repo), args.work)
    print("Verified all four original recipes and retry_rows.jsonl")
    print("Work directory", dest.parent, flush=True)
    if args.run:
        train(dest, configs, args.minutes)
        print("Final adapter", dest/"checkpoint-784")
    else:
        print("Preparation only. No trainer launched.")


if __name__ == "__main__":
    main()
