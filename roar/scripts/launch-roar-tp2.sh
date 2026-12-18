#!/usr/bin/env bash
# Two-node ConnectX-7 Direct TP2 launcher for ROAR on spark-ds41f:1214.
set -euo pipefail

IMAGE="${IMAGE:-spark-ds41f:1214}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to DeepSeek-V4.1-Flash-1214 directory}"
CACHE_DIR="${CACHE_DIR:?Set CACHE_DIR to writable host NVMe cache directory}"
ROAR_DSPARK_MARKOV_PATH="${ROAR_DSPARK_MARKOV_PATH:-}"
NODE_RANK="${NODE_RANK:?Set NODE_RANK (0 or 1)}"
[[ "$NODE_RANK" == 0 || "$NODE_RANK" == 1 ]] || { echo "NODE_RANK must be 0 or 1" >&2; exit 1; }
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR (node0 RoCE IP, e.g. 10.0.0.1)}"
MASTER_PORT="${MASTER_PORT:-9999}"
ROCE_IFNAME="${ROCE_IFNAME:-enp1s0f0np0}"
ROCE_HCA="${ROCE_HCA:-=rocep1s0f0,roceP2p1s0f0}"
if [[ -z "${ROCE_SUBNETS:-}" ]]; then
  ROCE_SUBNETS="{\"rocep1s0f0\":\"10.0.0.0/24\",\"roceP2p1s0f0\":\"10.0.1.0/24\"}"
fi
if [[ -z "${ROCE_PEER_HCAS:-}" ]]; then
  ROCE_PEER_HCAS="{\"$((1 - NODE_RANK))\":[\"rocep1s0f0\",\"roceP2p1s0f0\"]}"
fi
if [[ "$NODE_RANK" == 0 ]]; then
  HOST_IP="${HOST_IP:-$MASTER_ADDR}"
else
  : "${HOST_IP:?Set HOST_IP to the local rank 1 RoCE address}"
fi
: "${S2_DIR:=$CACHE_DIR/roar_w12_s2}"
[[ -d "$MODEL_DIR" && -f "$MODEL_DIR/tokenizer.json" && -d "$CACHE_DIR" ]] || {
  echo "Check MODEL_DIR, tokenizer.json and CACHE_DIR" >&2
  exit 1
}
if [[ "${ROAR_REQUIRE_P0:-1}" == 1 && "$(sysctl -n vm.compaction_proactiveness)" != 0 ]]; then
  echo "Set vm.compaction_proactiveness=0 on both hosts for profa+k32, or set ROAR_REQUIRE_P0=0 to opt out" >&2
  exit 1
fi
manifest_sha=(
  4e22ee9d49f6497ff1a49b2b91a4c478981d1947d3075436d24fc472ad5a04a1
  18a12cf9e7f81cc1712389e5f5cf1d82831ea36136c548fadc93e63d74e6fc6f
)
printf '%s  %s\n' "${manifest_sha[NODE_RANK]}" "$S2_DIR/tp2-rank$NODE_RANK/manifest.json" | sha256sum --check --status || {
  echo "Missing or unexpected S2 manifest. Pack the 1214 shard for this rank first." >&2
  exit 1
}
EXPERT_GLOBAL_SLOTS=10266
ROW_COST="${ROW_COST:-0.10}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-8144}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-430080}"
SPARK_DS41F_MOE_SPEC_CAP_B="${SPARK_DS41F_MOE_SPEC_CAP_B:-24}"
SPARK_DS41F_MOE_SPEC_FLOOR="${SPARK_DS41F_MOE_SPEC_FLOOR:-2}"
PATCH_REPO="${PATCH_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PKG_SRC="$PATCH_REPO/roar/overlays/spark_ds41"
PKG_DST="/usr/local/lib/python3.14/dist-packages/spark_ds41"

NET_SRC="$PATCH_REPO/packages/sparknet/sparknet"
NET_DST="/usr/local/lib/python3.14/dist-packages/sparknet"
VLLM_SRC="$PATCH_REPO/roar/vllm_overlay"
VLLM_DST="/opt/spark-ds41f/candidate/vllm/vllm"

# SM121 S6. Set the same overrides on both ranks.
ROAR_SM121_X1_FAST_DISPATCH="${ROAR_SM121_X1_FAST_DISPATCH:-1}"
ROAR_SM121_X2_MOE_FP4="${ROAR_SM121_X2_MOE_FP4:-0}"
ROAR_SM121_X3_GEMM_MXFP8_DECODE="${ROAR_SM121_X3_GEMM_MXFP8_DECODE:-1}"
ROAR_SM121_X4_ACT="${ROAR_SM121_X4_ACT:-0}"
ROAR_SM121_X4_MHC="${ROAR_SM121_X4_MHC:-0}"
ROAR_SM121_X4_VOCAB="${ROAR_SM121_X4_VOCAB:-0}"
ROAR_SM121_Y2_FAST_DISPATCH_V2="${ROAR_SM121_Y2_FAST_DISPATCH_V2:-1}"
ROAR_SM121_Y4_ROUTER="${ROAR_SM121_Y4_ROUTER:-0}"
ROAR_SM121_Z1_KERNEL="${ROAR_SM121_Z1_KERNEL:-1}"
ROAR_SM121_Z1_PROXY="${ROAR_SM121_Z1_PROXY:-1}"
ROAR_SM121_Z1_ROCE_FAST="${ROAR_SM121_Z1_ROCE_FAST:-1}"
ROAR_SM121_Z2_CACHE="${ROAR_SM121_Z2_CACHE:-1}"
ROAR_SM121_Z2_DISPATCH_V3="${ROAR_SM121_Z2_DISPATCH_V3:-1}"
ROAR_SM121_Z2_READER="${ROAR_SM121_Z2_READER:-1}"
ROAR_SM121_Z2_REFRESH="${ROAR_SM121_Z2_REFRESH:-1}"
ROAR_SM121_Z2_SYNC="${ROAR_SM121_Z2_SYNC:-0}"

MARKOV_ARGS=()
if [[ -n "$ROAR_DSPARK_MARKOV_PATH" ]]; then
  MARKOV_ARGS=(-v "$ROAR_DSPARK_MARKOV_PATH:/roar/roar-dspark-markov-bf16.safetensors:ro" -e "ROAR_DSPARK_MARKOV_PATH=/roar/roar-dspark-markov-bf16.safetensors")
fi

EXTRA_SERVE_ARGS=()
if [[ "$NODE_RANK" != "0" ]]; then
  EXTRA_SERVE_ARGS+=(--headless)
fi

ORDER="$PATCH_REPO/roar/assets/frspec_order_w16.npz"
printf '%s  %s\n' d55a0412380148530e777c5dda7b9d3648e0cb1dbed23fe1723860a9aedc48d8 "$ORDER" | sha256sum --check --status
MOUNTS=(-v "$ORDER:/tmp/frspec_order_w16.npz:ro" -v "$S2_DIR:/cache/roar_w12_s2:ro")
mount_sources() {
  local src=$1 dst=$2 file
  shift 2
  for file in "$@"; do
    [[ -f "$src/$file" ]] || { echo "Missing overlay $src/$file" >&2; exit 1; }
    MOUNTS+=(-v "$src/$file:$dst/$file:ro")
  done
}
mount_sources "$PKG_SRC" "$PKG_DST" \
  expert_slots/_reader.c \
  expert_slots/cache.py \
  expert_slots/s2_format.py \
  model/dspark.py \
  model/moe.py \
  sampling/copy_drafts.py \
  sampling/sink.py \
  sampling/tilelang_copy.py \
  sampling/w16_copy.py \
  sampling/w16_ring.py \
  sampling/w17_gate.py \
  scheduler/mixin.py \
  spec_decode/adaptive_verification.py \
  spec_decode/dflash.py \
  spec_decode/dspark.py \
  spec_decode/w16_context.py \
  tilelang/frspec.py \
  tilelang/frspec_history.py \
  tilelang/frspec_kernels.py \
  tilelang/gemm.py \
  tilelang/mhc.py \
  tilelang/moe.py \
  tilelang/pdl.py \
  tilelang/vocab.py
mount_sources "$NET_SRC" "$NET_DST" \
  oneshot/_allgather_tilelang.py \
  oneshot/_device.py \
  oneshot/_oneshot_tilelang.py \
  oneshot/_proxy.py \
  oneshot/_roce_proxy.c
mount_sources "$VLLM_SRC" "$VLLM_DST" \
  renderers/base.py \
  tokenizers/deepseek_v41.py \
  v1/worker/gpu/model_runner.py


exec docker run -d --init --name spark-ds41f --restart no --network host \
  --ipc host --cgroupns private --shm-size 17179869184 \
  --cap-add CAP_IPC_LOCK --security-opt seccomp=unconfined --security-opt label=disable \
  --device /dev/infiniband:/dev/infiniband:rwm \
  --ulimit core=0:0 --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --gpus all \
  -v "$MODEL_DIR:/models:ro" \
  -v "$CACHE_DIR:/cache:rw" \
  "${MOUNTS[@]}" \
  "${MARKOV_ARGS[@]}" \
  -e VLLM_SINK_REJECTION=1 -e SPARK_DS41F_SINK_THRESHOLD=65000.0 \
  -e SPARK_DS41F_MARGINAL_TAU=1 -e SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU=0 \
  -e ROAR_PR1418_PREFILL_K64=1 -e SPARK_DS41F_WOA_MXFP8=0 \
  -e VLLM_FLOAT32_MATMUL_PRECISION=highest \
  -e XDG_CACHE_HOME=/cache/spark-ds41f/jit -e CUDA_CACHE_PATH=/cache/spark-ds41f/jit/nv-compute \
  -e TILELANG_CACHE_DIR=/cache/spark-ds41f/jit/tilelang -e TRITON_CACHE_DIR=/cache/spark-ds41f/jit/triton \
  -e VLLM_CACHE_ROOT=/cache/spark-ds41f/jit/vllm -e VLLM_CACHE_DIR=/cache/spark-ds41f/jit/vllm \
  -e ROAR_W12_S2_PACK_DIR=/cache/roar_w12_s2 -e ROAR_S2_VERIFY_MODE="${ROAR_S2_VERIFY_MODE:-fast}" \
  -e ROAR_W16_SUFFIXSKIP=1 -e ROAR_W16_COPYSKIP_MODE=head_skip -e ROAR_W16_GLOBAL_RING=1 \
  -e ROAR_W16_FRSPEC_MODE=compact -e ROAR_W16_FRSPEC_ORDER=/tmp/frspec_order_w16.npz \
  -e ROAR_W16_CORE_TOKENS_R0=18432 -e ROAR_W16_CORE_TOKENS_R1=18432 -e ROAR_W16_TILES=0 \
  -e ROAR_W17_FRSPEC_SMART_GATE=1 -e ROAR_W17_LOCAL3GRAM_TAIL_MAX=0 \
  -e ROAR_W17_COLDMISS_WARMUP=0 -e ROAR_W17_LOOKAHEAD_TUNING=off \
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
  -e NCCL_COLLNET_ENABLE=0 \
  -e NCCL_PAT_ENABLE=0 \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e NCCL_RUNTIME_CONNECT=1 \
  -e NCCL_PROXY_CPUSET=0-4 \
  -e SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 \
  -e VLLM_SHARE_PYNCCL_COMMS=1 \
  -e VLLM_DISABLE_PYNCCL=0 \
  -e VLLM_ENABLE_PCIE_ALLREDUCE=0 \
  -e VLLM_IDLE_BURST_QUIET_MS=0.4 \
  -e VLLM_IDLE_BURST_COALESCE_MS=20 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_MAX_IMAGE_PIXELS=16777216 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900 \
  -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES=4194304 \
  -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=2097152 \
  -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=2097152 \
  -e SPARKNET_ROCE_IDLE_SPIN_MS=25 \
  -e SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304 \
  -e SPARKNET_ROCE_TIMEOUT_MS=60000 \
  -e ROAR_SM121_X1_FAST_DISPATCH="$ROAR_SM121_X1_FAST_DISPATCH" \
  -e ROAR_SM121_X2_MOE_FP4="$ROAR_SM121_X2_MOE_FP4" \
  -e ROAR_SM121_X3_GEMM_MXFP8_DECODE="$ROAR_SM121_X3_GEMM_MXFP8_DECODE" \
  -e ROAR_SM121_X4_ACT="$ROAR_SM121_X4_ACT" \
  -e ROAR_SM121_X4_MHC="$ROAR_SM121_X4_MHC" \
  -e ROAR_SM121_X4_VOCAB="$ROAR_SM121_X4_VOCAB" \
  -e ROAR_SM121_Y2_FAST_DISPATCH_V2="$ROAR_SM121_Y2_FAST_DISPATCH_V2" \
  -e ROAR_SM121_Y4_ROUTER="$ROAR_SM121_Y4_ROUTER" \
  -e ROAR_SM121_Z1_KERNEL="$ROAR_SM121_Z1_KERNEL" \
  -e ROAR_SM121_Z1_PROXY="$ROAR_SM121_Z1_PROXY" \
  -e ROAR_SM121_Z1_ROCE_FAST="$ROAR_SM121_Z1_ROCE_FAST" \
  -e ROAR_SM121_Z2_CACHE="$ROAR_SM121_Z2_CACHE" \
  -e ROAR_SM121_Z2_DISPATCH_V3="$ROAR_SM121_Z2_DISPATCH_V3" \
  -e ROAR_SM121_Z2_READER="$ROAR_SM121_Z2_READER" \
  -e ROAR_SM121_Z2_REFRESH="$ROAR_SM121_Z2_REFRESH" \
  -e ROAR_SM121_Z2_SYNC="$ROAR_SM121_Z2_SYNC" \
  "$IMAGE" \
  /models --served-model-name deepseek-v4.1-flash DeepSeek-V4.1-Flash-TF deepseek-v4-flash-vision-exp \
  --host 0.0.0.0 --port 8000 --tokenizer-mode deepseek_v41 --dtype bfloat16 \
  --tensor-parallel-size 2 --load-format direct --block-size 256 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-per-request-metrics --enable-chunked-prefill \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 4 --max-parallel-prefills 1 \
  --gpu-memory-utilization 0.82 --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --kv-cache-memory-bytes 3221225472 --max-cudagraph-capture-size 43 \
  --generation-config vllm --override-generation-config '{"temperature":1.0,"top_p":1.0}' \
  --engram-config '{"table_memory":"disk","disk_resident_scales":false,"projection_tp":true}' \
  --attention-backend TILELANG --linear-backend tilelang --moe-backend tilelang \
  --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_tensor_parallel_size\":2,\"attention_backend\":\"TILELANG\",\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":${ROW_COST},\"adaptive_verification_single_req_row_cost_scale\":1.0,\"adaptive_verification_c1_concave\":true,\"copy_drafts_max_drafts\":15}" \
  --jit-monitor-mode off \
  --compilation-config '{"cudagraph_mode":"PIECEWISE","custom_ops":["all"],"cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,12,14,15,16,18,20,21,24,27,28,32,36,40,43]}' \
  --prefix-cache-retention-interval 8192 --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD" \
  --async-scheduling --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --distributed-executor-backend mp --nnodes 2 --no-scheduler-reserve-full-isl --no-enable-flashinfer-autotune \
  --limit-mm-per-prompt '{"image":67}' --mm-processor-cache-gb 0 \
  --prefill-yield short --prefill-yield-limit-s 10 --renderer-num-workers 2 \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  "${EXTRA_SERVE_ARGS[@]}" \
  --default-chat-template-kwargs '{"thinking":false}'
