#!/usr/bin/env bash
# Regenerate a comparable dataset from a running original model. Sampling
# varies with the runtime. Use the archived training file for an exact rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:?usage: bash scripts/generate_rows.sh /path/to/new-directory}"
mkdir "$out"
base_url="${BASE_URL:-http://127.0.0.1:8000/v1}"
export PYTHONPATH=".:${PYTHONPATH:-}"
sample=(python3 scripts/make_offline_grpo.py --base_url "$base_url" --model base --seed 1001 --n 3000
        --k 8 --max_tokens 1536 --concurrency 96 --keep_ties)
"${sample[@]}" --temperature 1.0 --out "$out/plain.jsonl"
python3 scripts/mix_assisted.py select --plain "$out/plain.jsonl" --out "$out/ids.json" --seed 2001 \
  --per_category false_flag=-1,true_fixable=250,true_unfixable=250,no_issue=100,user_correction=100
"${sample[@]}" --temperature 0.7 --rollout_seed 2001 --item_ids "$out/ids.json" \
  --system_addendum prompts/prompt_only_addendum.txt --out "$out/assisted.jsonl"
python3 scripts/mix_assisted.py mix --plain "$out/plain.jsonl" --assisted "$out/assisted.jsonl" \
  --out "$out/retry_rows.jsonl" --stats "$out/retry_mix_stats.json" --seed 2001
