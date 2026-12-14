#!/usr/bin/env bash
# Generic PII-free 2-node ConnectX-7 Direct TP2 launcher for ROAR on spark-ds41f:1209.
set -euo pipefail

IMAGE="${IMAGE:-spark-ds41f:1209}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to DeepSeek-V4.1-Flash-1017 directory}"
CACHE_DIR="${CACHE_DIR:?Set CACHE_DIR to writable host NVMe cache directory}"
ROAR_DSPARK_MARKOV_PATH="${ROAR_DSPARK_MARKOV_PATH:-}"
NODE_RANK="${NODE_RANK:?Set NODE_RANK (0 or 1)}"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR (node0 RoCE IP, e.g. 10.0.0.1)}"
MASTER_PORT="${MASTER_PORT:-9999}"
ROCE_IFNAME="${ROCE_IFNAME:-enp1s0f0np0}"
ROCE_HCA="${ROCE_HCA:-=rocep1s0f0,roceP2p1s0f0}"
ROCE_SUBNETS="${ROCE_SUBNETS:-{\"rocep1s0f0\":\"10.0.0.0/24\",\"roceP2p1s0f0\":\"10.0.1.0/24\"}}"
ROCE_PEER_HCAS="${ROCE_PEER_HCAS:-{\"$((1 - NODE_RANK))\":[\"rocep1s0f0\",\"roceP2p1s0f0\"]}}"
HOST_IP="${HOST_IP:-$MASTER_ADDR}"
EXPERT_GLOBAL_SLOTS="${EXPERT_GLOBAL_SLOTS:-10120}"
ROW_COST="${ROW_COST:-0.12}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-8168}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-430080}"
SPARK_DS41F_MOE_SPEC_CAP_B="${SPARK_DS41F_MOE_SPEC_CAP_B:-24}"
SPARK_DS41F_MOE_SPEC_FLOOR="${SPARK_DS41F_MOE_SPEC_FLOOR:-2}"
PATCH_REPO="${PATCH_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PKG_SRC="$PATCH_REPO/packages/spark_ds41/spark_ds41"
PKG_DST="/usr/local/lib/python3.14/dist-packages/spark_ds41"

MARKOV_ARGS=()
if [[ -n "$ROAR_DSPARK_MARKOV_PATH" ]]; then
  MARKOV_ARGS=(-v "$ROAR_DSPARK_MARKOV_PATH:/roar/roar-dspark-markov-bf16.safetensors:ro" -e "ROAR_DSPARK_MARKOV_PATH=/roar/roar-dspark-markov-bf16.safetensors")
fi

EXTRA_SERVE_ARGS=()
if [[ "$NODE_RANK" != "0" ]]; then
  EXTRA_SERVE_ARGS+=(--headless)
fi

docker rm -f spark-ds41f >/dev/null 2>&1 || true

exec docker run -d --init --name spark-ds41f --restart no --network host \
  --ipc host --cgroupns private --shm-size 17179869184 \
  --cap-add CAP_IPC_LOCK --security-opt seccomp=unconfined --security-opt label=disable \
  --device /dev/infiniband:/dev/infiniband:rwm \
  --ulimit core=0:0 --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --gpus all \
  -v "$MODEL_DIR:/models:ro" \
  -v "$CACHE_DIR:/cache:rw" \
  -v "$PKG_SRC/model/dspark.py:$PKG_DST/model/dspark.py:ro" \
  -v "$PKG_SRC/model/moe.py:$PKG_DST/model/moe.py:ro" \
  -v "$PKG_SRC/tilelang/mhc.py:$PKG_DST/tilelang/mhc.py:ro" \
  -v "$PKG_SRC/tilelang/pdl.py:$PKG_DST/tilelang/pdl.py:ro" \
  -v "$PKG_SRC/scheduler/mixin.py:$PKG_DST/scheduler/mixin.py:ro" \
  -v "$PKG_SRC/sampling/tilelang_copy.py:$PKG_DST/sampling/tilelang_copy.py:ro" \
  -v "$PKG_SRC/tilelang/moe.py:$PKG_DST/tilelang/moe.py:ro" \
  -v "$PKG_SRC/expert_slots/cache.py:$PKG_DST/expert_slots/cache.py:ro" \
  -v "$PKG_SRC/expert_slots/_reader.c:$PKG_DST/expert_slots/_reader.c:ro" \
  "${MARKOV_ARGS[@]}" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_HOST_IP="$HOST_IP" \
  -e GLOO_SOCKET_IFNAME="$ROCE_IFNAME" -e TP_SOCKET_IFNAME="$ROCE_IFNAME" -e NCCL_SOCKET_IFNAME="$ROCE_IFNAME" \
  -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA="$ROCE_HCA" -e NCCL_IB_MERGE_NICS=1 \
  -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
  -e NCCL_ALGO=Ring -e NCCL_MAX_NCHANNELS=6 -e NCCL_MIN_NCHANNELS=6 -e NCCL_CROSS_NIC=1 \
  -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 -e NCCL_GIN_ENABLE=0 \
  -e NCCL_MNNVL_ENABLE=0 -e NCCL_NVLS_ENABLE=0 -e NCCL_RMA_DISABLE=1 -e NCCL_NET_PLUGIN=none \
  -e 'NCCL_PROTO=^LL128' -e NCCL_BUFFSIZE=4194304 \
  -e SPARKNET_ROCE_TOPOLOGY=direct -e SPARKNET_ROCE_SUBNETS="$ROCE_SUBNETS" -e SPARKNET_ROCE_PEER_HCAS="$ROCE_PEER_HCAS" \
  -e SPARKNET_ROCE_PROXY_CPU=big -e SPARKNET_ROCE_HOST_WAKE=1 -e SPARKNET_ROCE_PREFILL_POLL_BUSY=1 \
  -e VLLM_DS41_EXPERT_GLOBAL_POOL=1 -e VLLM_DS41_EXPERT_GLOBAL_SLOTS="$EXPERT_GLOBAL_SLOTS" \
  -e VLLM_DS41_EXPERT_SLOTS=240 -e VLLM_DS41_EXPERT_STATIC_SLOTS=0 -e VLLM_DS41_EXPERT_HALF_LIFE=32 \
  -e VLLM_DS41_EXPERT_HOTLIST=multidomain -e VLLM_DS41_EXPERT_HOTLIST_MODE=pure \
  -e VLLM_DS41_EXPERT_LOOKAHEAD=1 -e VLLM_DS41_EXPERT_LOOKAHEAD_CAP=2 -e VLLM_DS41_EXPERT_LOOKAHEAD_TOPK=6 \
  -e VLLM_DS41_EXPERT_LRU_WINDOW_FRAC=0.50 -e VLLM_DS41_EXPERT_PREFILL_PROTECT_ROWS=24 \
  -e VLLM_DS41_EXPERT_PRIORITY_IO=1 -e VLLM_DS41_EXPERT_FAST_HOST_ROUTE=1 \
  -e VLLM_DS41_EXPERT_CACHE_DIR=/cache/ds41_expert_slots \
  -e VLLM_L2_PREFETCH_KERNELS=tilelang -e VLLM_L2_PREFETCH_GRID=2 \
  -e VLLM_DS41_L2_PREFETCH_FFN_MB=12 -e VLLM_DS41_L2_PREFETCH_NEXT_MB=12 \
  -e VLLM_DS41_L2_PREFETCH_WO_MB=15 -e VLLM_DS41_L2_PREFETCH_WO_BANDS=17-32=12 \
  -e VLLM_DS41_PACKED_BF16_LM_HEAD=1 -e VLLM_DS41_HEAD_DTYPE=float32 \
  -e SPARK_DS41F_MOE_SPEC_CAP_B="$SPARK_DS41F_MOE_SPEC_CAP_B" -e SPARK_DS41F_MOE_SPEC_FLOOR="$SPARK_DS41F_MOE_SPEC_FLOOR" \
  -e SPARK_DS41F_DSPARK_MAIN_PROJ_TP=1 -e SPARK_DS41F_DSPARK_VOCAB_PARALLEL=1 \
  -e SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.30 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 -e VLLM_LATE_ADMISSION_LAYER=30 \
  "$IMAGE" \
  /models --served-model-name deepseek-v4.1-flash \
  --host 0.0.0.0 --port 8000 --tokenizer-mode deepseek_v41 --dtype bfloat16 \
  --tensor-parallel-size 2 --load-format direct --block-size 256 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-per-request-metrics --enable-chunked-prefill \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 4 --max-parallel-prefills 1 \
  --gpu-memory-utilization 0.82 --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --kv-cache-memory-bytes 3221225472 --max-cudagraph-capture-size 24 \
  --generation-config vllm --override-generation-config '{"temperature":1.0,"top_p":1.0}' \
  --engram-config '{"table_memory":"disk","disk_resident_scales":false,"projection_tp":true}' \
  --attention-backend TILELANG --linear-backend tilelang --moe-backend tilelang \
  --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_tensor_parallel_size\":2,\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":${ROW_COST},\"adaptive_verification_single_req_row_cost_scale\":1.0,\"adaptive_verification_c1_concave\":true,\"copy_drafts_max_drafts\":15}" \
  --jit-monitor-mode off \
  --compilation-config '{"cudagraph_mode":"PIECEWISE","custom_ops":["all"],"cudagraph_capture_sizes":[1,2,3,4,6,8,12,16,20,24]}' \
  --prefix-cache-retention-interval 8192 --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD" \
  --async-scheduling --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --distributed-executor-backend mp --nnodes 2 --no-scheduler-reserve-full-isl --no-enable-flashinfer-autotune \
  --limit-mm-per-prompt '{"image":67}' --mm-processor-cache-gb 0 \
  --prefill-yield short --prefill-yield-limit-s 10 --renderer-num-workers 2 \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  "${EXTRA_SERVE_ARGS[@]}" \
  --default-chat-template-kwargs '{"thinking":false}'
