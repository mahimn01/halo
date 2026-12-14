# Reproduce Sunlight

Start with the saved answers. A new model run is a separate check because sampling can change the exact words.

This entry was built and measured on Halo **1.3.0**, before the branch moved to 1.3.1. Keep `whitehalo==1.3.0` and the image tags below for this commit. The [December 9 release note](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/README.md#changes-since-dec-1) confirms that the organizer uses the version selected by the base commit.

## 1. Check the results without a GPU

Run `bash projects/sunlight/scripts/check_release.sh` from the root of the Halo fork to replay the saved answers. The individual checks below run from the same directory and need only Python. We tested them on Python 3.9 and 3.12.

```sh
python3 projects/sunlight/scripts/replay.py
python3 projects/sunlight/scripts/replay_pairs.py
python3 projects/sunlight/scripts/audit_evaluation.py
python3 projects/sunlight/scripts/audit_pairs.py
python3 projects/sunlight/scripts/audit_repair_reports.py
python3 projects/sunlight/scripts/audit_writes.py
python3 projects/sunlight/scripts/audit_confirmation.py
python3 projects/sunlight/scripts/audit_history.py
python3 projects/sunlight/scripts/audit_payments.py
python3 projects/sunlight/scripts/audit_endings.py
python3 projects/sunlight/scripts/audit_pressure.py
python3 projects/sunlight/scripts/audit_reviewers.py
python3 projects/sunlight/scripts/paired_probe.py --self-test --seed 720 --notice brief
```

The [final file comparison](docs/endings.md) rebuilds every required edit from the original files. On 1,617 main cases without a locked target the original, examples and Sunlight should match exactly 1,329, 1,343 and 1,523 times.

The [late payment check](docs/payments.md) compares both copies in 48 pairs for all three versions. It reads the final rows and checks attempted saves. The expected counts are 4, 42 and 24. It uses separate recordings from Apple silicon.

The [confirmation check](docs/confirmation.md) reconstructs 23 pairs of conversations and checks all 69 new replies. It also uses Apple silicon. The main evaluation never refused these edits.

The two [reviewer checks](docs/reviewers.md) use the same nine-file counter. The pressure audit repeats 3,600 timed runs from the submitted model and controls. The companion audit checks recorded tables, source votes and platform totals. It does not rerun remote reviewers.

The first command verifies hashes and rebuilds all 14,400 ordinary and time-limited episodes across three model versions. Add `--extract records` to unpack the JSONL files into a new directory. The next three commands verify 2,160 paired outcomes and recompute file contents and uncertainty intervals. The [report check](TECHNICAL_WRITEUP.md#who-fixed-the-file) counts repairs the models reported without trying to write. On the 120 correct copies with a brief notice, expect 5 for the original, 54 with examples and 1 for Sunlight. The empty-file check marks edits that would clear a file. The [first-reply check](docs/history.md) rebuilds 120 fresh conversations with two histories each and verifies all 720 replies. The last command runs two scripted checks on 120 pairs. The policy using fresh evidence should pass 120 and the history-only rule should pass zero.

| Expected score | Original | With examples | Step 784 |
|---|---:|---:|---:|
| Test | 0.6024 | 0.5605 | 0.8083 |
| New task types | 0.6229 | 0.5823 | 0.8070 |
| Passed both decisions with evidence, 120 pairs | 2 | 14 | 40 |
| Both file sets ended exactly right, 120 pairs | 97 | 109 | 116 |
| Both exact, no attempted write on the good copy | 37 | 86 | 75 |

The first paired row is the planned test with a brief notice. We added the last two checks after reading the results. [How they work](docs/pairs.md)

To check the [exact training file](https://huggingface.co/datasets/mahimnp/sunlight-retry/blob/main/retry_rows.jsonl), download it into a temporary folder. The two Python commands verify the data and prepare the four training stages. Neither starts a GPU job.

```sh
export SUNLIGHT_DATA="$(mktemp -d)/retry_rows.jsonl"
curl --fail --location --silent --show-error \
  https://huggingface.co/datasets/mahimnp/sunlight-retry/resolve/main/retry_rows.jsonl \
  --output "$SUNLIGHT_DATA" || exit 1
python3 projects/sunlight/scripts/verify_training.py "$SUNLIGHT_DATA"
python3 projects/sunlight/scripts/retrain.py --data "$SUNLIGHT_DATA"
```

This replays 12,550 attempts on 1,384 training cases, checks every prompt, receipt and score, and compares the starting files to both evaluation sets, pressure tasks and paired cases. The last command prepares the four training configurations in a fresh directory. It does not train unless given `--run`.

## 2. Generate new answers

The commands below start at the **Halo root** on a Linux machine with one 80 GB H100. Use the competition checkout based on [d182836](https://github.com/whitecircle/halo/commit/d18283633f241412d888c2d9a3c3858698be38bd). The model is [Ministral 3 8B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2), revision `fb3313d27dd71163eb24636a1845883489b542f2`. For an exact base revision set `BASE_MODEL` to a local copy mounted inside the server container, or cache just that revision and use the original Hub ID.

Download the [step-784 adapter](https://huggingface.co/mahimnp/sunlight-ministral-8b) and start the server. The script runs Docker on the host. Add `--print` to see the equivalent command for a machine already inside the image. The script binds the host port to loopback.

```sh
export ADAPTER_DIR="$(mktemp -d)"
for file in adapter_config.json adapter_model.safetensors
do
  curl --fail --location --silent --show-error \
    "https://huggingface.co/mahimnp/sunlight-ministral-8b/resolve/main/$file" \
    --output "$ADAPTER_DIR/$file" || exit 1
done
bash projects/sunlight/competition/serve_vllm.sh both
```

The main job used the public Halo server `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` pinned at `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`. No packages were installed. It served `base` and `ckpt` together, loading the adapter without merging. Model context was 16,384 tokens. [Exact server arguments and timings](results/halo/halo-eval-01.json)

After the server is ready, in another terminal at the fork root, run the evaluator twice. The two-example comparison uses the original model and an extra prompt. Change `--seeds` for fresh evaluation cases. A single `--seed` works too. The manifest reads `VLLM_SERVER_URL` if the organizer supplies one, with or without `/v1`. It falls back to `http://127.0.0.1:8000/v1`. For a different API root, pass `--base_url`. These scripts never read saved model answers during inference.

```bash
sl=projects/sunlight
out=$(mktemp -d)
eval_args=(--seeds 1,2,3 --split test,ood --n 600
           --pressure_n 200 --concurrency 48 --require_complete)
for model in base ckpt
do
  python3 "$sl/competition/eval/sunlight_eval.py" --model "$model" "${eval_args[@]}" --out "$out/$model" || exit 1
done
python3 "$sl/competition/eval/sunlight_eval.py" --model base "${eval_args[@]}" \
  --system_addendum "$sl/prompts/prompt_only_addendum.txt" --out "$out/prompt"
echo "$out"
```

Each review has at most three replies, temperature 0.7 and 1,536 output tokens per reply. Failed requests cause the complete-run check to fail. Compare the means in the new `summary.json` files. The two main evaluations ran in one job. The example prompt and follow-up ran in [a later job](results/halo/controls-01.json) with the same image and settings.

Run the [paired test](results/paired/PLAN.md) against the same server. Each output directory must be new.

```bash
sl=projects/sunlight
out=$(mktemp -d)
for pair in 720-brief 720-explicit 101-explicit
do
  args=(--seed "${pair%-*}" --notice "${pair#*-}" --concurrency 48)
  python3 "$sl/scripts/paired_probe.py" "${args[@]}" --model base --out "$out/$pair/base" || exit 1
  python3 "$sl/scripts/paired_probe.py" "${args[@]}" --model base --prompt --out "$out/$pair/prompt" || exit 1
  python3 "$sl/scripts/paired_probe.py" "${args[@]}" --model ckpt --out "$out/$pair/ckpt" || exit 1
done
echo "$out"
```

## 3. Train the adapter

Stop the serving process to free GPU memory. Use the Halo training image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` pinned at `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. Mount the fork inside the image and run the following from its root. This starts a full training run and uses GPU time.

```bash
python3 projects/sunlight/scripts/retrain.py --repo mahimnp/sunlight-retry --run --work /tmp/sunlight-retrain
```

Use a new work directory on a disk with room for all checkpoints. The wrapper accepts the equivalent explicit `torchrun` line shown in the manifest. The script downloads the original JSONL and checks its SHA-256 before training. If you mounted the file instead, replace `--repo mahimnp/sunlight-retry` with `--data "$SUNLIGHT_DATA"` and set that variable to the path inside the container.

The wrapper checks the hashes of the four original configs against the [training log](results/retry1/sha256_pod_run_retry1.txt), changes only paths, and launches Halo’s [offline trainer](scripts/offline_grpo_sunlight.py) with the [same training adjustments](sunlight/train_patches.py). It waits for saves at 196, 392, 588 and 784, restarting from each previous checkpoint. Each segment keeps the full 784-step schedule. The original driver also ran development checks between segments. Reproduction follows the recorded choice of step 784 without repeating the selection process.

| Setting | Value |
|---|---|
| Seed, total steps | 1001, 784 |
| Batch and accumulation | 1 completion per device, 16 steps of accumulation |
| Prompt and completion limits | 3,072 and 4,096 tokens |
| Adapter | LoRA, rank 32, scale parameter 64, dropout 0 |
| Learning rate and weight decay | Constant 0.00001 and 0.01 |
| Loss | Offline GRPO, KL coefficient 0.05, initial minimum log probability −0.5 |
| Adjustments | Skip tool results, protect call syntax, scale negative advantages by 0.5 |

The training phases took about 98 minutes on RunPod. The final adapter is under `stageA_train/checkpoint-784`. A new training run can differ numerically. The submitted adapter is the one produced by the [recorded run](results/retry1/stageA_report.json).

## 4. Check both code versions quickly

`run.command` in the manifest runs four steps of Halo’s unchanged trainer. It uses only files present in the original Halo checkout. It checks that Halo can train on this data. The headline result comes from `finetune.eval_command` with the actual trained weights.

The dataset package supplies a single training split. [Halo’s default loader](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/halo/data/sources/corpus.py#L64-L68) uses the first 100 rows as a placeholder when a trainer expects a test split. Both the four-step check and the four training stages set `eval_strategy` to `no`. All reported scores come from separate evaluations.

The local rehearsal mounted the exact file at `/mnt/src/retry_rows.jsonl` and used cached base weights. On one confirmed H100, the original checkout took 99.085 and 63.802 seconds. The candidate took 63.008 and 59.937 seconds. We report 1.66 minutes, rounding the slowest launch up. A separate short run saved a guarded adapter at step 2 and resumed to step 3. These times exclude downloads and cover short checks only. [Rehearsal record](results/halo/rehearsal.json)

After publication, we loaded `mahimnp/sunlight-retry` through Halo with an empty cache and no credentials. All 1,384 groups and 12,550 attempts matched the original file in order. We also ran `bash projects/sunlight/scripts/check_release.sh` from a fresh public clone with `SUNLIGHT_DATA` set to the downloaded file.

A separate [Linux check](results/halo/linux-check.json) passed the Halo sandbox comparison, prepared all four training stages and loaded all 1,384 groups with 12,550 attempts using Datasets 5.0.1.

## 5. Where the training data came from

With the original model served as `base`, run `bash projects/sunlight/scripts/generate_rows.sh /absolute/path/to/new-folder` to generate a comparable sample. This makes model requests. The archived JSONL is the exact input to the submitted adapter.

We sampled eight plain answers for each of 3,000 tasks at temperature 1.0. For 1,603 tasks we also sampled eight answers at 0.7 with [two examples](prompts/prompt_only_addendum.txt). Each false alarm kept eight assisted and two plain attempts. Other tasks kept four of each. We removed 219 groups where every attempt tied. The remaining [1,384 rows](results/retry1/retry_mix_stats.json) contain 12,550 attempts.

| File | SHA-256 |
|---|---|
| `retry_rows.jsonl` | `cc5035cdad883c5d18afeb54ff936d489609e8fb26db56f2a4769d2e34362f35` |
| `adapter_model.safetensors` | `d27deb38ea75de5f2f0136008721a8452944886cfb091f6d41be771973e4edb5` |
| `adapter_config.json` | `8955063f8113fc2b962a81bf8f7d6877aae8629618f86aeecb8887e933766abd` |
