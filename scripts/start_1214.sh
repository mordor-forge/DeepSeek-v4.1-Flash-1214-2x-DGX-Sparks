#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (Podman default, Docker optional, shell-agnostic SSH).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CFG="${CONFIG_ENV:-$SCRIPT_DIR/config.env}"
RUNTIME_OVERRIDE=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CFG="$2"; shift 2 ;;
    --runtime) RUNTIME_OVERRIDE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--config PATH] [--runtime podman|docker|auto] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CFG" ]]; then
  echo "Missing $CFG. Run ./scripts/spark-setup wizard or copy scripts/config.env.example to scripts/config.env." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CFG"

# Pure POSIX /bin/sh quoting (never uses bash-only printf %q, safe when worker shell is zsh/fish/bash)
posix_quote() {
  local s="$1"
  printf "'%s'" "${s//\'/\'\"\'\"\'}"
}

posix_join() {
  local out=""
  local arg
  for arg in "$@"; do
    if [[ -n "$out" ]]; then
      out+=" "
    fi
    out+="$(posix_quote "$arg")"
  done
  printf '%s' "$out"
}

# Resolve container runtime: Podman default, Docker optional, legacy DOCKER_CMD supported
REQ_RUNTIME="${RUNTIME_OVERRIDE:-${CONTAINER_RUNTIME:-}}"
if [[ -z "$REQ_RUNTIME" && -n "${DOCKER_CMD:-}" ]]; then
  case "$(basename "$DOCKER_CMD")" in
    *docker*) REQ_RUNTIME="docker" ;;
    *) REQ_RUNTIME="podman" ;;
  esac
fi
REQ_RUNTIME="${REQ_RUNTIME:-podman}"

if [[ "$REQ_RUNTIME" == "auto" ]]; then
  if command -v podman >/dev/null 2>&1; then
    RT_FLAVOR="podman"
  elif command -v docker >/dev/null 2>&1; then
    RT_FLAVOR="docker"
  else
    RT_FLAVOR="podman"
  fi
elif [[ "$REQ_RUNTIME" == "podman" || "$REQ_RUNTIME" == "docker" ]]; then
  RT_FLAVOR="$REQ_RUNTIME"
else
  echo "Unsupported runtime: $REQ_RUNTIME (expected podman, docker, or auto)" >&2
  exit 2
fi

RT_CMD="${CONTAINER_CMD:-${DOCKER_CMD:-$RT_FLAVOR}}"
if [[ -n "$RUNTIME_OVERRIDE" ]]; then
  RT_CMD="$RT_FLAVOR"
fi

# Verified v1214-spark-rc2.9 defaults (1M ctx, 1.5M KV pool, 4 GiB RAM cache, 128 GiB chunk-slab NVMe spill, lossless MoE)
MODE="${MODE:-direct-fp8}"
WEIGHT_PROFILE="${WEIGHT_PROFILE:-direct-fp8-1214-37L}"
TENSORFOLD_FORK_TAG="${TENSORFOLD_FORK_TAG:-v1214-spark-rc2.9}"
ENGRAM_REPO="${ENGRAM_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
CONTEXT_TOKENS="${CONTEXT_TOKENS:-1048576}"
KV_POOL_TOKENS="${KV_POOL_TOKENS:-1572864}"
STREAMS="${STREAMS:-4}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-4}"
PROMPT_CACHE_GRID="${PROMPT_CACHE_GRID:-512}"
DECODE_CACHE_COMMIT="${DECODE_CACHE_COMMIT:-1}"
SLAB_INIT_HEADROOM="${SLAB_INIT_HEADROOM:-16384}"
PREFILL_INTERLEAVE_CHUNK="${PREFILL_INTERLEAVE_CHUNK:-1024}"
PREFILL_INTERLEAVE_MS="${PREFILL_INTERLEAVE_MS:-50}"
NVME_SPILL_GIB="${NVME_SPILL_GIB:-128}"
SPILL_MIN_TOKENS="${SPILL_MIN_TOKENS:-4096}"
MOE_TOP_P="${MOE_TOP_P:-1.0}"
GRAPH_CAP="${GRAPH_CAP:-512}"
VISION_ENABLED="${VISION_ENABLED:-1}"
VISION_PREP_CACHE="${VISION_PREP_CACHE:-1}"
VISION_PREP_CACHE_MIB="${VISION_PREP_CACHE_MIB:-256}"
ENGINE_NCCL_TRIM="${ENGINE_NCCL_TRIM:-1}"
ENGINE_MALLOC_TUNING="${ENGINE_MALLOC_TUNING:-1}"
TF_DS_ENGRAM_AIO_TIMEOUT_MS="${TF_DS_ENGRAM_AIO_TIMEOUT_MS:-30000}"
TF_SERVER_KEEP_NONE_TOOLS="${TF_SERVER_KEEP_NONE_TOOLS:-1}"
TF_SERVER_DSML_NESTED="${TF_SERVER_DSML_NESTED:-1}"
TF_DS_PREIMAGE_MARK="${TF_DS_PREIMAGE_MARK:-1}"
TF_DS_TOPK_RADIX_V2="${TF_DS_TOPK_RADIX_V2:-1}"
TF_DS_TOPK_FUSED_GATHER="${TF_DS_TOPK_FUSED_GATHER:-1}"
TF_DS_INDEX_SCORE_U32="${TF_DS_INDEX_SCORE_U32:-1}"
TF_DS_L2_PERSIST="${TF_DS_L2_PERSIST:-1}"
TF_DS_TREE_PDL="${TF_DS_TREE_PDL:-1}"
TF_DS_LOOP_PDL="${TF_DS_LOOP_PDL:-1}"
TF_DS_PROMPT_CACHE_TRIE="${TF_DS_PROMPT_CACHE_TRIE:-1}"
TF_DS_SPILL_TRIE="${TF_DS_SPILL_TRIE:-1}"
TF_DS_SLAB_FAST_PLACE="${TF_DS_SLAB_FAST_PLACE:-1}"
TF_DS_TOK_FAST="${TF_DS_TOK_FAST:-1}"
TF_DS_VISION_FAST="${TF_DS_VISION_FAST:-1}"
TF_DS_SUFFIX_FLAT="${TF_DS_SUFFIX_FLAT:-1}"
TF_DS_DENSE_V4="${TF_DS_DENSE_V4:-1}"
TF_DS_SPARSE_MLA_EF="${TF_DS_SPARSE_MLA_EF:-1}"
TF_DS_VISION_PAR_PREP="${TF_DS_VISION_PAR_PREP:-1}"
TF_DS_VISION_ASYNC="${TF_DS_VISION_ASYNC:-1}"
TF_DS_VISION_DP2="${TF_DS_VISION_DP2:-1}"
TF_DS_ENGRAM_ASYNC_COMM="${TF_DS_ENGRAM_ASYNC_COMM:-1}"
TF_DS_SPILL_CHUNK_ENGINE="${TF_DS_SPILL_CHUNK_ENGINE:-1}"
TF_DS_SPILL_CHUNK_AIO="${TF_DS_SPILL_CHUNK_AIO:-1}"
TF_DS_SPILL_CHUNK_COMPACT="${TF_DS_SPILL_CHUNK_COMPACT:-1}"
TF_DS_TFQ3_FP8_GU_OPT="${TF_DS_TFQ3_FP8_GU_OPT:-1}"
TF_DS_GRAMMAR_SPEC="${TF_DS_GRAMMAR_SPEC:-1}"
TF_DS_GRAMMAR_SPEC_PRUNE="${TF_DS_GRAMMAR_SPEC_PRUNE:-1}"
TF_SERVER_DSML_HOLD_MAX_BYTES="${TF_SERVER_DSML_HOLD_MAX_BYTES:-131072}"
TF_SERVER_SSE_DATA_KEEPALIVE_S="${TF_SERVER_SSE_DATA_KEEPALIVE_S:-15}"
TF_DS_REP_GUARD="${TF_DS_REP_GUARD:-1}"
CDI_GPU_DEVICE="${CDI_GPU_DEVICE:-nvidia.com/gpu=all}"
PODMAN_SECURITY_OPT="${PODMAN_SECURITY_OPT:-label=disable}"
EXPERIMENTAL_LOOPING="${EXPERIMENTAL_LOOPING:-0}"
LOOP_MODE="${LOOP_MODE:-off}"
LOOP_DEPTH="${LOOP_DEPTH:-1}"
LOOP_ADAPTER_DIR="${LOOP_ADAPTER_DIR:-}"
LOOP_AUTO_ONLY="${LOOP_AUTO_ONLY:-1}"
LOOP_THINK_ONLY="${LOOP_THINK_ONLY:-1}"
LOOP_MIN_THINK_TOKENS="${LOOP_MIN_THINK_TOKENS:-128}"
LOOP_THINK_ESCAPE="${LOOP_THINK_ESCAPE:-1}"
LOOP_REPLAY_CUT="${LOOP_REPLAY_CUT:-1}"
LOOP_TREE3="${LOOP_TREE3:-1}"
LITETREE_PATH="${LITETREE_PATH:-}"
LOOP_MVT_T1_BASE="${LOOP_MVT_T1_BASE:-2700}"
LOOP_MVT_T1_DELTA="${LOOP_MVT_T1_DELTA:-275}"
LOOP_MVT_T2_BASE="${LOOP_MVT_T2_BASE:-3320}"
LOOP_MVT_T2_DELTA="${LOOP_MVT_T2_DELTA:-327}"
LOOP_MVT_T3_BASE="${LOOP_MVT_T3_BASE:-3848}"
LOOP_MVT_T3_DELTA="${LOOP_MVT_T3_DELTA:-600}"
ENABLE_CARVEOUT="${ENABLE_CARVEOUT:-0}"
DRM_CARD="${DRM_CARD:-/dev/dri/card0}"
CARVEOUT_MIB="${CARVEOUT_MIB:-1792}"
R0_SPILL_DIR="${R0_SPILL_DIR:-/srv/models/dsv41-1214-spill}"
R1_SPILL_DIR="${R1_SPILL_DIR:-/srv/models/dsv41-1214-spill}"

# Guard against loading adapters trained on earlier 1017 checkpoints onto 1214
if [[ -n "$LOOP_ADAPTER_DIR" && "$LOOP_ADAPTER_DIR" =~ (1017|r5[-_]?a|R5[-_]?A) ]]; then
  echo "ERROR: Refusing 1017 loop adapter '$LOOP_ADAPTER_DIR' on DeepSeek-V4.1-Flash-1214." >&2
  exit 2
fi
if [[ "$EXPERIMENTAL_LOOPING" == "1" && "$LOOP_DEPTH" -ge 2 && -z "$LOOP_ADAPTER_DIR" ]]; then
  echo "ERROR: LOOP_ADAPTER_DIR is required when EXPERIMENTAL_LOOPING=1 and LOOP_DEPTH >= 2." >&2
  exit 2
fi

DEFAULT_ENV_PROFILE="engine/env.direct-fp8-1214.example"
ENV_PROFILE_PATH="${ENV_PROFILE:-$DEFAULT_ENV_PROFILE}"
if [[ "$ENV_PROFILE_PATH" != /* ]]; then
  ENV_PROFILE_PATH="$REPO_DIR/$ENV_PROFILE_PATH"
fi

if [[ "$DRY_RUN" == "0" && ! -f "$API_KEY_FILE" ]]; then
  mkdir -p "$(dirname "$API_KEY_FILE")"
  python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$API_KEY_FILE"
  chmod 600 "$API_KEY_FILE"
fi

GPU_FLAGS=()
if [[ "$RT_FLAVOR" == "podman" ]]; then
  GPU_FLAGS+=(--device "$CDI_GPU_DEVICE")
  if [[ -n "$PODMAN_SECURITY_OPT" ]]; then
    GPU_FLAGS+=(--security-opt "$PODMAN_SECURITY_OPT")
  fi
else
  GPU_FLAGS+=(--gpus all)
fi
if [[ "$ENABLE_CARVEOUT" == "1" ]]; then
  GPU_FLAGS+=(--device "$DRM_CARD")
fi

COMMON_FLAGS=(
  "${GPU_FLAGS[@]}"
  --ipc=host --network host
  --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK
  --device /dev/infiniband
)

declare -A ENV_MAP=()
EXTRA_MOUNTS=()
TFPW_MOUNT="/tfpw"

if [[ "$MODE" != "exl3" ]]; then
  EXTRA_MOUNTS+=(
    -v "$TFQ3_TABLES_DIR:/tfq3:ro"
    -v "$TFFPW_DIR:$TFPW_MOUNT:ro"
  )
  if [[ -f "$ENV_PROFILE_PATH" ]]; then
    while IFS= read -r line; do
      [[ -z "$line" || "$line" == \#* ]] && continue
      key="${line%%=*}"
      val="${line#*=}"
      ENV_MAP["$key"]="$val"
    done < "$ENV_PROFILE_PATH"
  fi
  ENV_MAP["TF_DS_TFQ3_DIR"]="/tfq3"
  ENV_MAP["TF_DS_TFQ3_FP8_DIR"]="$TFPW_MOUNT"
fi

# Core RDMA, NCCL, and v1214-spark-rc2.9 serving pool settings
ENV_MAP["HF_HUB_OFFLINE"]="1"
ENV_MAP["TENSORFOLD_CUDA_KERNELS"]="/kit/aot"
ENV_MAP["NCCL_SOCKET_IFNAME"]="$SOCKET_IFNAME"
ENV_MAP["NCCL_IB_HCA"]="$RDMA_HCAS"
ENV_MAP["NCCL_IB_GID_INDEX"]="$RDMA_GID_INDEX"
ENV_MAP["NCCL_NET_PLUGIN"]="spcx"
ENV_MAP["TF_RDMA_GID_INDEX"]="$RDMA_GID_INDEX"
ENV_MAP["TF_RDMA_IDLE_S"]="2"
ENV_MAP["TF_RDMA_NAP_US"]="500"
ENV_MAP["TF_DS_RDMA_CPUS"]="0"
ENV_MAP["TF_DS_REPLAY_FLOOR"]="1"
ENV_MAP["TF_DS_STREAMS"]="$STREAMS"
ENV_MAP["TF_DS_POOL"]="$KV_POOL_TOKENS"
ENV_MAP["TF_DS_WINDOW"]="$CONTEXT_TOKENS"
ENV_MAP["TF_DS_KV_SHARD"]="0"
ENV_MAP["TF_DS_ROUND_ROWS"]="16"
ENV_MAP["TF_DS_PROMPT_WINDOW_ROWS"]="128"
ENV_MAP["TF_DS_PROMPT_CACHE_GIB"]="$PROMPT_CACHE_GIB"
ENV_MAP["TF_DS_PROMPT_CACHE_GRID"]="$PROMPT_CACHE_GRID"
ENV_MAP["TF_DS_DECODE_CACHE_COMMIT"]="$DECODE_CACHE_COMMIT"
ENV_MAP["TF_DS_SLAB_INIT_HEADROOM"]="$SLAB_INIT_HEADROOM"
ENV_MAP["TF_DS_PREFILL_INTERLEAVE_CHUNK"]="$PREFILL_INTERLEAVE_CHUNK"
ENV_MAP["TF_DS_PREFILL_INTERLEAVE_MS"]="$PREFILL_INTERLEAVE_MS"
ENV_MAP["TF_DS_VISION"]="$VISION_ENABLED"
if [[ "$VISION_ENABLED" == "1" && "$VISION_PREP_CACHE" == "1" ]]; then
  ENV_MAP["TF_DS_VISION_PREP_CACHE"]="1"
else
  ENV_MAP["TF_DS_VISION_PREP_CACHE"]="0"
fi
ENV_MAP["TF_DS_VISION_PREP_CACHE_MIB"]="$VISION_PREP_CACHE_MIB"
ENV_MAP["TF_DS_ENGRAM_AIO_TIMEOUT_MS"]="$TF_DS_ENGRAM_AIO_TIMEOUT_MS"
ENV_MAP["TF_SERVER_KEEP_NONE_TOOLS"]="$TF_SERVER_KEEP_NONE_TOOLS"
ENV_MAP["TF_SERVER_DSML_NESTED"]="$TF_SERVER_DSML_NESTED"
ENV_MAP["TF_DS_PREIMAGE_MARK"]="$TF_DS_PREIMAGE_MARK"
ENV_MAP["TF_DS_TOPK_RADIX_V2"]="$TF_DS_TOPK_RADIX_V2"
ENV_MAP["TF_DS_TOPK_FUSED_GATHER"]="$TF_DS_TOPK_FUSED_GATHER"
ENV_MAP["TF_DS_INDEX_SCORE_U32"]="$TF_DS_INDEX_SCORE_U32"
ENV_MAP["TF_DS_L2_PERSIST"]="$TF_DS_L2_PERSIST"
ENV_MAP["TF_DS_TREE_PDL"]="$TF_DS_TREE_PDL"
ENV_MAP["TF_DS_LOOP_PDL"]="$TF_DS_LOOP_PDL"
ENV_MAP["TF_DS_PROMPT_CACHE_TRIE"]="$TF_DS_PROMPT_CACHE_TRIE"
ENV_MAP["TF_DS_SPILL_TRIE"]="$TF_DS_SPILL_TRIE"
ENV_MAP["TF_DS_SLAB_FAST_PLACE"]="$TF_DS_SLAB_FAST_PLACE"
ENV_MAP["TF_DS_TOK_FAST"]="$TF_DS_TOK_FAST"
ENV_MAP["TF_DS_SUFFIX_FLAT"]="$TF_DS_SUFFIX_FLAT"
ENV_MAP["TF_DS_DENSE_V4"]="$TF_DS_DENSE_V4"
ENV_MAP["TF_DS_SPARSE_MLA_EF"]="$TF_DS_SPARSE_MLA_EF"
ENV_MAP["TF_DS_ENGRAM_ASYNC_COMM"]="$TF_DS_ENGRAM_ASYNC_COMM"
ENV_MAP["TF_DS_TFQ3_FP8_GU_OPT"]="$TF_DS_TFQ3_FP8_GU_OPT"
ENV_MAP["TF_DS_GRAMMAR_SPEC"]="$TF_DS_GRAMMAR_SPEC"
ENV_MAP["TF_DS_GRAMMAR_SPEC_PRUNE"]="$TF_DS_GRAMMAR_SPEC_PRUNE"
ENV_MAP["TF_SERVER_DSML_HOLD_MAX_BYTES"]="$TF_SERVER_DSML_HOLD_MAX_BYTES"
ENV_MAP["TF_SERVER_SSE_DATA_KEEPALIVE_S"]="$TF_SERVER_SSE_DATA_KEEPALIVE_S"
ENV_MAP["TF_DS_REP_GUARD"]="$TF_DS_REP_GUARD"
if [[ "$VISION_ENABLED" == "1" ]]; then
  ENV_MAP["TF_DS_VISION_FAST"]="$TF_DS_VISION_FAST"
  ENV_MAP["TF_DS_VISION_PAR_PREP"]="$TF_DS_VISION_PAR_PREP"
  ENV_MAP["TF_DS_VISION_ASYNC"]="$TF_DS_VISION_ASYNC"
  ENV_MAP["TF_DS_VISION_DP2"]="$TF_DS_VISION_DP2"
else
  ENV_MAP["TF_DS_VISION_FAST"]="0"
  ENV_MAP["TF_DS_VISION_PAR_PREP"]="0"
  ENV_MAP["TF_DS_VISION_ASYNC"]="0"
  ENV_MAP["TF_DS_VISION_DP2"]="0"
fi

if [[ "$ENGINE_NCCL_TRIM" == "1" ]]; then
  : "${ENV_MAP[NCCL_MAX_NCHANNELS]:=4}"
  : "${ENV_MAP[NCCL_BUFFSIZE]:=2097152}"
  : "${ENV_MAP[NCCL_PROTO]:=Simple}"
else
  unset 'ENV_MAP[NCCL_MAX_NCHANNELS]'
  unset 'ENV_MAP[NCCL_BUFFSIZE]'
  unset 'ENV_MAP[NCCL_PROTO]'
fi

if [[ "$ENGINE_MALLOC_TUNING" == "1" ]]; then
  : "${ENV_MAP[MALLOC_ARENA_MAX]:=2}"
  : "${ENV_MAP[MALLOC_MMAP_THRESHOLD_]:=131072}"
  : "${ENV_MAP[MALLOC_TRIM_THRESHOLD_]:=131072}"
else
  unset 'ENV_MAP[MALLOC_ARENA_MAX]'
  unset 'ENV_MAP[MALLOC_MMAP_THRESHOLD_]'
  unset 'ENV_MAP[MALLOC_TRIM_THRESHOLD_]'
fi

if [[ "$MOE_TOP_P" != "1.0" && "$MOE_TOP_P" != "1" ]]; then
  ENV_MAP["TF_DS_EXPERT_TOPP"]="$MOE_TOP_P"
else
  unset 'ENV_MAP[TF_DS_EXPERT_TOPP]'
fi

R0_SPILL_MOUNTS=()
R1_SPILL_MOUNTS=()
R0_SPILL_CLI=()
R1_SPILL_CLI=()
if [[ "$NVME_SPILL_GIB" -gt 0 ]]; then
  R0_SPILL_MOUNTS+=(-v "$R0_SPILL_DIR:/spill:rw")
  R1_SPILL_MOUNTS+=(-v "$R1_SPILL_DIR:/spill:rw")
  R0_SPILL_CLI+=(--spill-dir /spill --spill-gib "$NVME_SPILL_GIB" --spill-min-tokens "$SPILL_MIN_TOKENS")
  R1_SPILL_CLI+=(--spill-min-tokens "$SPILL_MIN_TOKENS")
  ENV_MAP["TF_DS_ENGINE_ID"]="tensorfold@${TENSORFOLD_FORK_TAG}"
  ENV_MAP["TF_DS_RECIPE_PATCHES"]="$WEIGHT_PROFILE"
  ENV_MAP["TF_DS_MODEL_REVISION"]="${SERVED_NAME},quant=${WEIGHT_PROFILE}"
  ENV_MAP["TF_DS_ENGRAM_REVISION"]="${ENGRAM_REPO}@engram"
  ENV_MAP["TF_DS_SPILL_DIR"]="/spill"
  ENV_MAP["TF_DS_SPILL_GIB"]="$NVME_SPILL_GIB"
  ENV_MAP["TF_DS_SPILL_MIN_TOKENS"]="$SPILL_MIN_TOKENS"
  ENV_MAP["TF_DS_SPILL_STAGING_MIB"]="128"
  ENV_MAP["TF_DS_SPILL_ARM_CRC"]="1"
  ENV_MAP["TF_DS_SPILL_SLICED_CRC"]="1"
  ENV_MAP["TF_DS_SPILL_PROFITABILITY_GATE"]="1"
  ENV_MAP["TF_DS_SPILL_GATE_MIN_REUSE_HITS"]="2"
  ENV_MAP["TF_DS_SPILL_URING"]="0"
  ENV_MAP["TF_DS_SPILL_CHUNK_ENGINE"]="$TF_DS_SPILL_CHUNK_ENGINE"
  ENV_MAP["TF_DS_SPILL_CHUNK_AIO"]="$TF_DS_SPILL_CHUNK_AIO"
  ENV_MAP["TF_DS_SPILL_CHUNK_COMPACT"]="$TF_DS_SPILL_CHUNK_COMPACT"
else
  unset 'ENV_MAP[TF_DS_SPILL_DIR]'
  ENV_MAP["TF_DS_SPILL_GIB"]="0"
fi

if [[ "$EXPERIMENTAL_LOOPING" == "1" && "$LOOP_DEPTH" -ge 2 ]]; then
  EXTRA_MOUNTS+=(-v "$LOOP_ADAPTER_DIR:/loop-adapter:ro")
  EFFECTIVE_LOOP_MODE="$LOOP_MODE"
  if [[ "$EFFECTIVE_LOOP_MODE" != "auto" && "$EFFECTIVE_LOOP_MODE" != "always" ]]; then
    EFFECTIVE_LOOP_MODE="auto"
  fi
  ENV_MAP["TF_DS_LOOP_DIR"]="/loop-adapter"
  ENV_MAP["TF_DS_LOOP_MODE"]="$EFFECTIVE_LOOP_MODE"
  ENV_MAP["TF_DS_LOOP_DEPTH"]="$LOOP_DEPTH"
  ENV_MAP["TF_DS_LOOP_AUTO_ONLY"]="$LOOP_AUTO_ONLY"
  ENV_MAP["TF_DS_LOOP_THINK_ONLY"]="$LOOP_THINK_ONLY"
  ENV_MAP["TF_DS_LOOP_MIN_THINK_TOKENS"]="$LOOP_MIN_THINK_TOKENS"
  ENV_MAP["TF_DS_LOOP_THINK_ESCAPE"]="$LOOP_THINK_ESCAPE"
  ENV_MAP["TF_DS_LOOP_REPLAY_CUT"]="$LOOP_REPLAY_CUT"
  ENV_MAP["TF_DS_TREE_MVT"]="1"
  ENV_MAP["TF_DS_TREE_MVT_DEPTH"]="1"
  ENV_MAP["TF_DS_TREE_MVT_KEYED"]="0"
  ENV_MAP["TF_DS_TREE_MVT_ADAPTIVE"]="0"
  ENV_MAP["TF_DS_TREE_MVT_T1_BASE"]="$LOOP_MVT_T1_BASE"
  ENV_MAP["TF_DS_TREE_MVT_T1_DELTA"]="$LOOP_MVT_T1_DELTA"
  ENV_MAP["TF_DS_TREE_MVT_T2_BASE"]="$LOOP_MVT_T2_BASE"
  ENV_MAP["TF_DS_TREE_MVT_T2_DELTA"]="$LOOP_MVT_T2_DELTA"
  if [[ "$LOOP_DEPTH" == "3" && "$LOOP_TREE3" == "1" ]]; then
    ENV_MAP["TF_DS_R63B_TREE3"]="1"
    ENV_MAP["TF_DS_TREE_MVT_T3_BASE"]="$LOOP_MVT_T3_BASE"
    ENV_MAP["TF_DS_TREE_MVT_T3_DELTA"]="$LOOP_MVT_T3_DELTA"
  else
    ENV_MAP["TF_DS_R63B_TREE3"]="0"
  fi
else
  unset 'ENV_MAP[TF_DS_LOOP_DIR]'
  unset 'ENV_MAP[TF_DS_LOOP_MODE]'
  unset 'ENV_MAP[TF_DS_LOOP_DEPTH]'
  unset 'ENV_MAP[TF_DS_LOOP_AUTO_ONLY]'
  unset 'ENV_MAP[TF_DS_LOOP_THINK_ONLY]'
  unset 'ENV_MAP[TF_DS_LOOP_MIN_THINK_TOKENS]'
  unset 'ENV_MAP[TF_DS_LOOP_THINK_ESCAPE]'
  unset 'ENV_MAP[TF_DS_LOOP_REPLAY_CUT]'
  unset 'ENV_MAP[TF_DS_R63B_TREE3]'
fi

if [[ -n "$LITETREE_PATH" ]]; then
  EXTRA_MOUNTS+=(-v "$LITETREE_PATH:/litetree/litetree_dspark_v1.bin:ro")
  ENV_MAP["TF_DS_R66_LITETREE_PATH"]="/litetree/litetree_dspark_v1.bin"
fi

if [[ "$ENABLE_CARVEOUT" == "1" ]]; then
  ENV_MAP["TF_CUDA_CARVEOUT"]="1"
  ENV_MAP["TF_CUDA_CARVEOUT_MIB"]="$CARVEOUT_MIB"
  ENV_MAP["TF_DRM_CARD"]="$DRM_CARD"
fi

EXTRA_ENVS=()
while IFS= read -r k; do
  EXTRA_ENVS+=(-e "${k}=${ENV_MAP[$k]}")
done < <(printf '%s\n' "${!ENV_MAP[@]}" | LC_ALL=C sort)

R1_ARGS=(
  "$RT_CMD" run -d --name "$CONTAINER_NAME"
  "${COMMON_FLAGS[@]}"
  "${EXTRA_MOUNTS[@]}"
  "${EXTRA_ENVS[@]}"
  -v "$R1_MODEL_DIR:/model:ro"
  -v "$R1_RANK_CACHE_DIR:/rank-cache:ro"
  -v "$R1_ENGRAM_DIR:/engram:ro"
  -v "$R1_KIT_DIR:/kit:ro"
  "${R1_SPILL_MOUNTS[@]}"
  "$IMAGE"
  tf-dsv41-lanes /model /rank-cache 1 2 "$MASTER_ADDR" "$MASTER_PORT" /kit
  --engram /engram --token-map /kit/dsv41_token_map.json
  --pool "$KV_POOL_TOKENS" --streams "$STREAMS" --drafts 1 --graphs 1 --side 1 --prefetch 1 --aio 1 --graph-cap "$GRAPH_CAP"
  --rdma "$RDMA_HCAS"
  "${R1_SPILL_CLI[@]}"
)
R1_POSIX_SCRIPT=$'set -eu\n'"$(posix_join "${R1_ARGS[@]}")"$' </dev/null\n'

R0_ARGS=(
  "$RT_CMD" run -d --name "$CONTAINER_NAME"
  "${COMMON_FLAGS[@]}"
  "${EXTRA_MOUNTS[@]}"
  "${EXTRA_ENVS[@]}"
  -v "$R0_MODEL_DIR:/model:ro"
  -v "$R0_RANK_CACHE_DIR:/rank-cache:ro"
  -v "$R0_ENGRAM_DIR:/engram:ro"
  -v "$R0_KIT_DIR:/kit:ro"
  "${R0_SPILL_MOUNTS[@]}"
  -v "$API_KEY_FILE:/run/secrets/tensorfold-api-key:ro"
  -e TF_TP_WORLD=2
  -e "TF_TP_MASTER=$MASTER_ADDR"
  -e "TF_TP_PORT=$MASTER_PORT"
  -e TF_DS_RANK_CACHE=/rank-cache
  -e TF_DS_KIT=/kit
  -e TF_DS_ENGRAM=/engram
  -e TF_DS_TOKEN_MAP=/kit/dsv41_token_map.json
  -e TF_DS_GRAPHS=1
  -e "TF_DS_GRAPH_CAP=$GRAPH_CAP"
  -e TF_DS_HC_SIDE=1
  -e TF_DS_L2_PREFETCH=1
  -e TF_DS_ENGRAM_AIO=1
  -e "TF_RDMA_DEVICES=$RDMA_HCAS"
  "$IMAGE"
  tensorfold-native serve /model --backend cuda --host "$HOST" --port "$PORT"
  --name "$SERVED_NAME" --context "$CONTEXT_TOKENS" --parallel "$STREAMS" --max-tokens "$MAX_TOKENS"
  --temperature 1.0 --top-p 0.95 --top-k 20 --thinking
  --api-key-file /run/secrets/tensorfold-api-key
  "${R0_SPILL_CLI[@]}"
)

if (( DRY_RUN )); then
  echo "# Runtime: $RT_FLAVOR ($RT_CMD)"
  echo "# Worker ($WORKER) POSIX /bin/sh stdin script:"
  printf '%s' "$R1_POSIX_SCRIPT"
  echo "# Head (Rank 0) command:"
  printf '%s\n' "$(posix_join "${R0_ARGS[@]}")"
  exit 0
fi

echo "[start_1214] Stopping any existing $CONTAINER_NAME on both nodes..."
"$SCRIPT_DIR/stop_1214.sh" --config "$CFG" --runtime "$RT_FLAVOR" >/dev/null 2>&1 || true

echo "[start_1214] Launching rank 1 on $WORKER (runtime=$RT_FLAVOR, profile=$WEIGHT_PROFILE)..."
# Stream POSIX script over stdin to bare /bin/sh so zsh/fish/bash login shells parse zero syntax
ssh -o BatchMode=yes -T -- "$WORKER" /bin/sh <<< "$R1_POSIX_SCRIPT" >/dev/null

echo "[start_1214] Launching rank 0 locally on $HOST:$PORT..."
"${R0_ARGS[@]}" >/dev/null

echo "[start_1214] Waiting for http://$HOST:$PORT/health..."
t0=$SECONDS
while (( SECONDS - t0 < 240 )); do
  if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "[start_1214] Healthy after $((SECONDS - t0))s: http://$HOST:$PORT/v1 (model=$SERVED_NAME)"
    exit 0
  fi
  sleep 2
done
echo "[start_1214] ERROR: timed out waiting for health endpoint" >&2
exit 1
