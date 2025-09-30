export REPO_FOLDER_NAME="$(cd "$(dirname "$0")/.." && pwd)"
export MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
export GRPO_PORT=8020
export CHAT_TEMPLATE="${REPO_FOLDER_NAME}/evals/qwen2.5-7b.jinja"


export GRPO_MODEL_NAME="grpo_sotopia_rl"
export GRPO_MODEL_PATH="/data/user_data/ayudhs/textarena/sotopia-rl/models/sotopia-rl-qwen-2.5-7B-grpo"


# Command 2: Launch the VLLM API server with LoRA enabled.
CUDA_VISIBLE_DEVICES=2 python /data/user_data/ayudhs/textarena/verifiers/verifiers/inference/vllm_server.py \
    --model $MODEL_PATH \
    --port "$GRPO_PORT" \
    --max-lora-rank 64 \
    --chat-template $CHAT_TEMPLATE \
    --served-model-name qwen25-7b-instruct \
    --enable-lora \
    --lora-modules "$GRPO_MODEL_NAME=$GRPO_MODEL_PATH"