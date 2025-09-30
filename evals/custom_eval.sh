
export GRPO_PORT=8000
export ENV_MODEL="custom/env_model@http://localhost:8020/v1"
export GRPO_MODEL_NAME="qwen_base_model"
export TAG="gpt-4o-mini_vs_gpt-4o-mini_sotopia_hard_20_turns_mental_window_2_turns"
export MODEL_A="gpt-4o-mini"
# export MODEL_A=custom/${GRPO_MODEL_NAME}@http://localhost:${GRPO_PORT}/v1
export MODEL_B="gpt-4o-mini"

# Mental state options: NO_MENTAL_STATE, ZEROTH_ORDER_MENTAL_STATE, FIRST_ORDER_MENTAL_STATE, FIRST_ORDER_MENTAL_STATE_WITH_GROUND_TRUTH
export AGENT1_MS=FIRST_ORDER_MENTAL_STATE_WITH_GROUND_TRUTH
export AGENT2_MS=ZEROTH_ORDER_MENTAL_STATE

# Optional: mental state window sizes (number of past turns to include). Use None to disable.
export AGENT1_MS_WINDOW=2
export AGENT2_MS_WINDOW=2

# Command 3: Run experiment evaluations.
python experiment_eval.py \
  --gin_file sotopia_conf/generation_utils_conf/generate.gin \
  --gin_file sotopia_conf/server_conf/server.gin \
  --gin_file sotopia_conf/run_async_server_in_batch.gin \
  --gin.BATCH_SIZE=10 \
  --gin.PUSH_TO_DB=True \
  '--gin.ENV_IDS=["01H7VFHNV13MHN97GAH73E3KM8", "01H7VFHN5WVC5HKKVBHZBA553R", "01H7VFHN9W0WAFZCBT09PKJJNK", "01H7VFHPDZVVCDZR3AARA547CY", "01H7VFHPQQQY6H4DNC6NBQ8XTG", "01H7VFHN7WJK7VWVRZZTQ6DX9T", "01H7VFHPS5WJW2694R1MNC8JFY", "01H7VFHNN7XTR99319DS8KZCQM", "01H7VFHQ11NAMZS4A2RDGDB01V", "01H7VFHPSWGDGEYRP63H2DJKV0", "01H7VFHNF4G18PC9JHGRC8A1R6", "01H7VFHNNYH3W0VRWVY178K2TK", "01H7VFHP8AN5643B0NR0NP00VE", "01H7VFHN7A1ZX5KSMT2YN9RXC4"]' \
  "--gin.ENV_MODEL='${ENV_MODEL}'" \
  "--gin.AGENT1_MODEL='${MODEL_A}'" \
  "--gin.AGENT2_MODEL='${MODEL_B}'" \
  "--gin.TAG='${TAG}'" \
  "--gin.agent_mental_state_generation={'agent1': '${AGENT1_MS}', 'agent2': '${AGENT2_MS}'}" \
  "--gin.agent_mental_state_window={'agent1': ${AGENT1_MS_WINDOW}, 'agent2': ${AGENT2_MS_WINDOW}}" \
  
