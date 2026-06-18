
# export AGENT_API_BASE="http://127.0.0.1:35032/v1"  # 配置要测试 模型 url，作用在 /datas/zxd/tau-benchmark/tau_bench/agents/llm_endpoint.py 中
# export AGENT_MODEL_PATH="/dev/shm/models/Qwen3-4B-Instruct-2507"  # sglang 或者 vllm 起服务的served name 默认为 模型路径


export AGENT_API_BASE="http://127.0.0.1:35031/v1"  # 配置要测试 模型 url，作用在 /datas/zxd/tau-benchmark/tau_bench/agents/llm_endpoint.py 中
export AGENT_MODEL_PATH="/dev/shm/Qwen3-4B-tau-Iter-20steps"  # sglang 或者 vllm 起服务的served name 默认为 模型路径

export USER_SIMULATOR_API_BASE="http://127.0.0.1:6028/v1" # 配置 user 模型， 作用在 /datas/zxd/tau-benchmark/tau_bench/envs/user.py
export USER_MODEL_PATH="/opt/models/Qwen3.5-122B-A10B"

export OPENAI_API_KEY="EMPTY"
nohup python run.py --agent-strategy tool-calling --env retail --model ${AGENT_MODEL_PATH} --model-provider openai --user-model ${USER_MODEL_PATH} --user-model-provider openai --user-strategy llm --max-concurrency 10 > test1.log 2>&1 &