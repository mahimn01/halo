#!/usr/bin/env bash
# Serve the models that competition/eval/sunlight_eval.py scores, from Halo's public vLLM image. Installs nothing.
# (Paths below are relative to projects/sunlight/ in the Halo fork.)
#
#   bash competition/serve_vllm.sh base            # base model only, served name `base`
#   ADAPTER_DIR=/path/to/checkpoint-784 bash competition/serve_vllm.sh both
#                                                  # base (`base`) AND the fine-tuned LoRA (`ckpt`) on ONE server
#   bash competition/serve_vllm.sh base --print    # print the docker command and the in-image `vllm serve` command only
#
# Then score either model with the same command (3 seeds), changing only --model:
#   python3 competition/eval/sunlight_eval.py --base_url http://127.0.0.1:8000/v1 --model base --seeds 1,2,3 ...
#   python3 competition/eval/sunlight_eval.py --base_url http://127.0.0.1:8000/v1 --model ckpt --seeds 1,2,3 ...
#
# The image: Halo 1.3.0's vLLM 0.32.0 server (upstream vllm/vllm-openai:v0.32.0 plus Halo's weight-sync and parsers),
# the release of the competition base commit. Its entrypoint is `vllm serve`; the arguments below replace its default
# command (the RL weight-transfer flags), so this is a plain OpenAI server. Pulled by digest, so the tag cannot move.
# The adapter is a PEFT LoRA (r=32, alpha 64; sha256 of adapter_model.safetensors:
# d27deb38ea75de5f2f0136008721a8452944886cfb091f6d41be771973e4edb5), served with --enable-lora, no merge.
# Main measurement: this Halo image on a single H100. The original and trained models used the same server.
# Earlier plain vLLM results are retained separately. See REHEARSAL.md.
set -euo pipefail

IMAGE="${IMAGE:-public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db}"  # tag vllm-0.32.0-1.3.0
BASE_MODEL="${BASE_MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
PORT="${PORT:-8000}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
MODE="${1:-base}"
PRINT_ONLY=0
[ "${2:-}" = "--print" ] && PRINT_ONLY=1

# vllm serve arguments, the same as the measured runs (sunlight/modal_jobs.py vllm_command, colab/dryrun.py Server).
VLLM_ARGS=("$BASE_MODEL" --served-model-name base --port "$PORT" --max-model-len 16384 --gpu-memory-utilization 0.85
           --max-num-seqs 96 --limit-mm-per-prompt '{"image":0}')
DOCKER_MOUNTS=(-v "$HF_CACHE:/root/.cache/huggingface")
case "$MODE" in
  base) ;;
  both)
    : "${ADAPTER_DIR:?set ADAPTER_DIR to the checkpoint-784 folder (adapter_config.json + adapter_model.safetensors)}"
    VLLM_ARGS+=(--enable-lora --max-lora-rank 64 --lora-modules ckpt=/adapter)
    DOCKER_MOUNTS+=(-v "$ADAPTER_DIR:/adapter:ro")
    ;;
  *) echo "usage: [ADAPTER_DIR=...] bash competition/serve_vllm.sh base|both [--print]" >&2; exit 2 ;;
esac

q() { for a in "$@"; do if [[ "$a" =~ ^[A-Za-z0-9_./:=@,-]+$ ]]; then printf '%s ' "$a"; else printf "'%s' " "$a"; fi; done; echo; }
DOCKER=(docker run --rm --gpus all --ipc=host -p "127.0.0.1:$PORT:$PORT" "${DOCKER_MOUNTS[@]}"
        -e VLLM_SERVER_DEV_MODE=0 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=0 -e VLLM_LOGGING_LEVEL=INFO -e VLLM_USE_FLASHINFER_SAMPLER=0 "$IMAGE" "${VLLM_ARGS[@]}")
echo "# docker:"; q "${DOCKER[@]}"
echo "# the same server from inside the image (adapter mounted at /adapter):"; q vllm serve "${VLLM_ARGS[@]}"
[ "$PRINT_ONLY" -eq 1 ] && exit 0
exec "${DOCKER[@]}"
