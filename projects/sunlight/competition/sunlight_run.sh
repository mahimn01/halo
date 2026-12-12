#!/usr/bin/env bash
# A short SUNLIGHT eval of 60 items (a few minutes) for checking the harness by hand. FORK-ONLY: it is NOT run.command
# (run.command must also run on the unmodified Halo base commit; the scoring command is finetune.eval_command). Call it through bash.
#   SUNLIGHT_BASE_URL=http://host:8000/v1 MODEL=<served name> bash projects/sunlight/competition/sunlight_run.sh
#   (no URL: serves MODEL with a vLLM that is already on PATH, nothing is installed; SUNLIGHT_MOCK=1 uses the scripted
#   mock server: harness test only. To serve the real models use competition/serve_vllm.sh.)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
N="${N:-60}"
OUT="${OUT:-results/run}"
ARGS=(--n "$N" --seeds 1,2,3 --split test,ood --pressure_n "${PRESSURE_N:-20}" --out "$OUT")
if [ -n "${SUNLIGHT_BASE_URL:-}" ]; then
  exec python3 competition/eval/sunlight_eval.py --base_url "$SUNLIGHT_BASE_URL" --model "$MODEL" "${ARGS[@]}"
elif command -v vllm >/dev/null 2>&1; then
  exec python3 competition/eval/sunlight_eval.py --serve --model "$MODEL" "${ARGS[@]}"
elif [ "${SUNLIGHT_MOCK:-0}" = "1" ]; then
  PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])")
  python3 -m sunlight.mock_server "$PORT" >/dev/null 2>&1 &
  PID=$!; trap 'kill $PID 2>/dev/null || true' EXIT; sleep 1
  python3 competition/eval/sunlight_eval.py --base_url "http://127.0.0.1:$PORT/v1" --model mock-heuristic "${ARGS[@]}"
else
  echo "no SUNLIGHT_BASE_URL, no vllm on PATH, SUNLIGHT_MOCK unset: refusing to report a score" >&2
  exit 2
fi
