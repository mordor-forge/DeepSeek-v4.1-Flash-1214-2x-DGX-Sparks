#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (Podman default, Docker optional, shell-agnostic SSH).
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || realpath "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CFG="${CONFIG_ENV:-$SCRIPT_DIR/config.env}"
RUNTIME_OVERRIDE=""
SPILL_MIN_FREE_OVERRIDE=""
SPILL_MIN_FREE_OVERRIDE_SET=0
DRY_RUN=0

require_opt_arg() {
  if [[ "$1" -lt 2 ]]; then
    echo "ERROR: Missing value for $2" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      require_opt_arg "$#" "$1"
      CFG="$2"
      shift 2
      ;;
    --runtime)
      require_opt_arg "$#" "$1"
      RUNTIME_OVERRIDE="$2"
      shift 2
      ;;
    --spill-min-free-gib)
      require_opt_arg "$#" "$1"
      SPILL_MIN_FREE_OVERRIDE="$2"
      SPILL_MIN_FREE_OVERRIDE_SET=1
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--config PATH] [--runtime podman|docker|auto] [--spill-min-free-gib N] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CFG" || ! -r "$CFG" ]]; then
  echo "Missing or unreadable $CFG. Run ./scripts/spark-setup wizard or copy scripts/config.env.example to scripts/config.env." >&2
  exit 1
fi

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
    out+="'${arg//\'/\'\"\'\"\'}'"
  done
  printf '%s' "$out"
}

trim_var() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

expand_home_path() {
  local p="$1"
  if [[ "$p" == "~" ]]; then
    p="${HOME}"
  elif [[ "$p" == \~/* ]]; then
    p="${HOME}/${p:2}"
  fi
  p="${p//\$\{HOME\}/${HOME}}"
  p="${p//\$HOME/${HOME}}"
  printf '%s' "$p"
}

_parse_posix_token() {
  local raw="$1"
  local out_var="$2"
  if [[ "$raw" =~ ^[A-Za-z0-9._/:,@+-]+$ ]]; then
    printf -v "$out_var" '%s' "$raw"
    return 0
  fi
  local len=${#raw}
  local i=0 ch="" next="" out=""
  local in_sq=0 in_dq=0 esc=0 started=0
  while (( i < len )); do
    ch="${raw:i:1}"
    if (( esc )); then
      out+="$ch"
      esc=0
      started=1
    elif (( in_sq )); then
      if [[ "$ch" == "'" ]]; then
        in_sq=0
      else
        out+="$ch"
      fi
    elif (( in_dq )); then
      if [[ "$ch" == '"' ]]; then
        in_dq=0
      elif [[ "$ch" == '\' && $((i + 1)) -lt len ]]; then
        next="${raw:i+1:1}"
        if [[ "$next" == '"' || "$next" == '\' || "$next" == '$' || "$next" == '`' ]]; then
          out+="$next"
          i=$((i + 1))
        else
          out+="$ch"
        fi
      else
        out+="$ch"
      fi
    else
      if [[ "$ch" == '#' ]]; then
        break
      elif [[ "$ch" == ' ' || "$ch" == $'\t' ]]; then
        if (( started )); then
          break
        fi
      elif [[ "$ch" == "'" ]]; then
        in_sq=1
        started=1
      elif [[ "$ch" == '"' ]]; then
        in_dq=1
        started=1
      elif [[ "$ch" == '\' ]]; then
        esc=1
        started=1
      else
        out+="$ch"
        started=1
      fi
    fi
    i=$((i + 1))
  done
  if (( in_sq || in_dq || esc )); then
    return 1
  fi
  printf -v "$out_var" '%s' "$out"
  return 0
}

load_env_file() {
  local filepath="$1"
  local -n _target_map="$2"
  local _track_set="${3:-}"
  local lineno=0 raw_line="" line="" key="" raw_val="" parsed_val=""
  while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    lineno=$((lineno + 1))
    raw_line="${raw_line%$'\r'}"
    line="${raw_line#"${raw_line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" == export[[:space:]]* ]]; then
      line="${line#export}"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    if [[ "$line" != *=* ]]; then
      echo "ERROR: ${filepath}:${lineno}: expected KEY=VALUE line, got '${raw_line}'" >&2
      return 2
    fi
    key="${line%%=*}"
    raw_val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    raw_val="${raw_val#"${raw_val%%[![:space:]]*}"}"
    raw_val="${raw_val%"${raw_val##*[![:space:]]}"}"
    if [[ ! "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      echo "ERROR: ${filepath}:${lineno}: invalid variable name '${key}'" >&2
      return 2
    fi
    if [[ -z "$raw_val" ]]; then
      parsed_val=""
    else
      if ! _parse_posix_token "$raw_val" parsed_val; then
        echo "ERROR: ${filepath}:${lineno}: unterminated quote or escape in value for '${key}'" >&2
        return 2
      fi
    fi
    _target_map["$key"]="$parsed_val"
    if [[ -n "$_track_set" ]]; then
      eval "${_track_set}[\"\$key\"]=1"
    fi
  done < "$filepath"
}

declare -A CFG_MAP=()
declare -A CFG_SET=()
load_env_file "$CFG" CFG_MAP CFG_SET

cfg_str_into() {
  local _out="$1" key="$2" def="$3" v=""
  if [[ -n "${CFG_SET[$key]:-}" ]]; then
    v="${CFG_MAP[$key]}"
    v="${v#"${v%%[![:space:]]*}"}"
    v="${v%"${v##*[![:space:]]}"}"
    if [[ -n "$v" ]]; then
      printf -v "$_out" '%s' "$v"
      return 0
    fi
  fi
  printf -v "$_out" '%s' "$def"
}

cfg_str_allow_empty_into() {
  local _out="$1" key="$2" def="$3" v=""
  if [[ -n "${CFG_SET[$key]:-}" ]]; then
    v="${CFG_MAP[$key]}"
    v="${v#"${v%%[![:space:]]*}"}"
    v="${v%"${v##*[![:space:]]}"}"
    printf -v "$_out" '%s' "$v"
  else
    printf -v "$_out" '%s' "$def"
  fi
}

cfg_bool_into() {
  local _out="$1" key="$2" def="$3" raw=""
  if [[ -z "${CFG_SET[$key]:-}" ]]; then
    printf -v "$_out" '%s' "$def"
    return 0
  fi
  raw="${CFG_MAP[$key]}"
  raw="${raw#"${raw%%[![:space:]]*}"}"
  raw="${raw%"${raw##*[![:space:]]}"}"
  if [[ -z "$raw" ]]; then
    printf -v "$_out" '%s' "$def"
    return 0
  fi
  case "${raw,,}" in
    1|true|yes|on) printf -v "$_out" '1' ;;
    0|false|no|off) printf -v "$_out" '0' ;;
    *)
      echo "ERROR: Invalid boolean value for $key: '${CFG_MAP[$key]}'" >&2
      exit 2
      ;;
  esac
}

cfg_int_into() {
  local _out="$1" key="$2" def="$3" min_val="${4:-}" max_val="${5:-}" val="$3" raw=""
  if [[ -n "${CFG_SET[$key]:-}" ]]; then
    raw="${CFG_MAP[$key]}"
    raw="${raw#"${raw%%[![:space:]]*}"}"
    raw="${raw%"${raw##*[![:space:]]}"}"
    if [[ -n "$raw" ]]; then
      val="$raw"
    fi
  fi
  if [[ ! "$val" =~ ^-?[0-9]+$ ]]; then
    echo "ERROR: Invalid integer for $key: '$val'" >&2
    exit 2
  fi
  if [[ -n "$min_val" ]] && (( val < min_val )); then
    echo "ERROR: $key must be >= $min_val, got $val" >&2
    exit 2
  fi
  if [[ -n "$max_val" ]] && (( val > max_val )); then
    echo "ERROR: $key must be <= $max_val, got $val" >&2
    exit 2
  fi
  printf -v "$_out" '%s' "$val"
}

infer_runtime_flavor_from_cmd() {
  local cmd
  cmd="$(trim_var "$1")"
  [[ -z "$cmd" ]] && return 0
  local base
  base="$(basename "$cmd")"
  base="${base,,}"
  local has_podman=0 has_docker=0
  if [[ "$base" == *podman* ]]; then
    has_podman=1
  fi
  if [[ "$base" == *docker* ]]; then
    has_docker=1
  fi
  if (( has_podman && !has_docker )); then
    printf 'podman'
  elif (( has_docker && !has_podman )); then
    printf 'docker'
  fi
}

# Authoritative WORKER precedence (matches spark_setup/config.py)
SSH_USER="ubuntu"
WORKER_ADDR="198.51.100.11"
raw_worker="$(trim_var "${CFG_MAP[WORKER]:-}")"
raw_user="$(trim_var "${CFG_MAP[SSH_USER]:-}")"
raw_waddr="$(trim_var "${CFG_MAP[WORKER_ADDR]:-}")"
if [[ -n "$raw_worker" ]]; then
  if [[ "$raw_worker" == *@* ]]; then
    w_user="${raw_worker%%@*}"
    w_host="${raw_worker#*@}"
  else
    w_user=""
    w_host="$raw_worker"
  fi
  if [[ -n "$raw_user" && -n "$w_user" && "$w_user" != "$raw_user" ]]; then
    echo "ERROR: Conflicting WORKER='$raw_worker' (SSH_USER='$raw_user' vs WORKER user '$w_user')." >&2
    exit 2
  fi
  if [[ -n "$raw_waddr" && -n "$w_host" && "$w_host" != "$raw_waddr" ]]; then
    echo "ERROR: Conflicting WORKER='$raw_worker' (WORKER_ADDR='$raw_waddr' vs WORKER host '$w_host')." >&2
    exit 2
  fi
  if [[ -n "$w_user" ]]; then
    SSH_USER="$w_user"
  elif [[ -n "$raw_user" ]]; then
    SSH_USER="$raw_user"
  else
    SSH_USER=""
  fi
  if [[ -n "$w_host" ]]; then
    WORKER_ADDR="$w_host"
  fi
else
  if [[ -n "$raw_user" ]]; then
    SSH_USER="$raw_user"
  fi
  if [[ -n "$raw_waddr" ]]; then
    WORKER_ADDR="$raw_waddr"
  fi
fi
if [[ -n "$SSH_USER" && ! "$SSH_USER" =~ ^[a-zA-Z_][a-zA-Z0-9._-]{0,63}$ ]]; then
  echo "ERROR: Invalid SSH_USER '$SSH_USER'" >&2
  exit 2
fi
if [[ -z "$WORKER_ADDR" || "$WORKER_ADDR" =~ [[:space:]] ]]; then
  echo "ERROR: Invalid WORKER_ADDR '$WORKER_ADDR'" >&2
  exit 2
fi
if [[ -n "$SSH_USER" ]]; then
  WORKER="${SSH_USER}@${WORKER_ADDR}"
else
  WORKER="$WORKER_ADDR"
fi

# Unified container runtime resolution contract (matches spark_setup/config.py & runtime.py)
raw_rt="$(trim_var "${CFG_MAP[CONTAINER_RUNTIME]:-}")"
raw_rt="${raw_rt,,}"
raw_cmd="$(trim_var "${CFG_MAP[CONTAINER_CMD]:-}")"
raw_legacy_cmd="$(trim_var "${CFG_MAP[DOCKER_CMD]:-}")"

REQ_RUNTIME="podman"
if [[ -n "$raw_rt" ]]; then
  REQ_RUNTIME="$raw_rt"
elif [[ -n "$raw_legacy_cmd" ]]; then
  inferred_legacy="$(infer_runtime_flavor_from_cmd "$raw_legacy_cmd")"
  REQ_RUNTIME="${inferred_legacy:-podman}"
fi

EXPLICIT_CMD=""
if [[ -n "$raw_cmd" ]]; then
  EXPLICIT_CMD="$raw_cmd"
elif [[ -n "$raw_legacy_cmd" && "${raw_legacy_cmd,,}" != "podman" && "${raw_legacy_cmd,,}" != "docker" ]]; then
  EXPLICIT_CMD="$raw_legacy_cmd"
elif [[ -n "$raw_legacy_cmd" && -n "$raw_rt" && "${raw_legacy_cmd,,}" != "$raw_rt" ]]; then
  EXPLICIT_CMD="$raw_legacy_cmd"
fi

if [[ -n "$RUNTIME_OVERRIDE" ]]; then
  REQ_RUNTIME="$(trim_var "$RUNTIME_OVERRIDE")"
  REQ_RUNTIME="${REQ_RUNTIME,,}"
  if [[ -n "$EXPLICIT_CMD" ]]; then
    inferred_cur="$(infer_runtime_flavor_from_cmd "$EXPLICIT_CMD")"
    if [[ ( "$REQ_RUNTIME" == "podman" || "$REQ_RUNTIME" == "docker" ) && -n "$inferred_cur" && "$inferred_cur" != "$REQ_RUNTIME" ]]; then
      EXPLICIT_CMD=""
    fi
  fi
fi

if [[ "$REQ_RUNTIME" != "podman" && "$REQ_RUNTIME" != "docker" && "$REQ_RUNTIME" != "auto" ]]; then
  echo "ERROR: Unsupported runtime: '$REQ_RUNTIME' (expected podman, docker, or auto)" >&2
  exit 2
fi

if [[ -n "$EXPLICIT_CMD" ]]; then
  if [[ "$EXPLICIT_CMD" =~ [[:space:]] ]]; then
    echo "ERROR: CONTAINER_CMD must be a single executable path/name without spaces or arguments, got '$EXPLICIT_CMD'" >&2
    exit 2
  fi
  inferred_cmd="$(infer_runtime_flavor_from_cmd "$EXPLICIT_CMD")"
  if [[ ( "$REQ_RUNTIME" == "podman" || "$REQ_RUNTIME" == "docker" ) && -n "$inferred_cmd" && "$inferred_cmd" != "$REQ_RUNTIME" ]]; then
    echo "ERROR: Contradictory runtime configuration: CONTAINER_RUNTIME='$REQ_RUNTIME' conflicts with CONTAINER_CMD='$EXPLICIT_CMD' (inferred flavor '$inferred_cmd')." >&2
    exit 2
  fi
  if [[ "$REQ_RUNTIME" == "auto" ]]; then
    if [[ -n "$inferred_cmd" ]]; then
      RT_FLAVOR="$inferred_cmd"
    elif command -v podman >/dev/null 2>&1; then
      RT_FLAVOR="podman"
    elif command -v docker >/dev/null 2>&1; then
      RT_FLAVOR="docker"
    else
      RT_FLAVOR="podman"
    fi
  else
    RT_FLAVOR="$REQ_RUNTIME"
  fi
  RT_CMD="$EXPLICIT_CMD"
else
  if [[ "$REQ_RUNTIME" == "auto" ]]; then
    if command -v podman >/dev/null 2>&1; then
      RT_FLAVOR="podman"
    elif command -v docker >/dev/null 2>&1; then
      RT_FLAVOR="docker"
    else
      RT_FLAVOR="podman"
    fi
  else
    RT_FLAVOR="$REQ_RUNTIME"
  fi
  RT_CMD="$RT_FLAVOR"
fi

# Verified v1214-spark-rc2.9 defaults (100% parity with spark_setup/defaults.py & config.py)
cfg_str_into MASTER_ADDR MASTER_ADDR "198.51.100.10"
cfg_int_into MASTER_PORT MASTER_PORT 29620 1 65535
cfg_str_into SOCKET_IFNAME SOCKET_IFNAME "enp1s0f1np1"
cfg_str_into RDMA_HCAS RDMA_HCAS "rocep1s0f1,roceP2p1s0f1"
cfg_int_into RDMA_GID_INDEX RDMA_GID_INDEX 3 0 15

cfg_str_into IMAGE IMAGE "localhost/tensorfold-dsv41:v1214-spark-rc2.9"
if [[ -z "$IMAGE" || "$IMAGE" =~ [[:space:]] ]]; then
  echo "ERROR: Invalid IMAGE '$IMAGE'" >&2
  exit 2
fi
cfg_str_into CONTAINER_NAME CONTAINER_NAME "tensorfold-dsv41-1214"
if [[ ! "$CONTAINER_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$ ]]; then
  echo "ERROR: Invalid CONTAINER_NAME '$CONTAINER_NAME' (must match ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$)" >&2
  exit 2
fi

cfg_str_into CDI_GPU_DEVICE CDI_GPU_DEVICE "nvidia.com/gpu=all"
cfg_str_allow_empty_into PODMAN_SECURITY_OPT PODMAN_SECURITY_OPT "label=disable"
cfg_str_into TENSORFOLD_FORK_TAG TENSORFOLD_FORK_TAG "v1214-spark-rc2.9"
cfg_str_into WEIGHT_PROFILE WEIGHT_PROFILE "direct-fp8-1214-37L"
cfg_str_into MODE MODE "direct-fp8"
MODE="${MODE,,}"
if [[ "$MODE" != "direct-fp8" && "$MODE" != "exl3" ]]; then
  echo "ERROR: MODE must be 'direct-fp8' or 'exl3', got '$MODE'" >&2
  exit 2
fi
cfg_str_into ENGRAM_REPO ENGRAM_REPO "deepseek-ai/DeepSeek-V4.1-Flash-1214"

cfg_str_into HOST HOST "127.0.0.1"
if [[ -z "$HOST" || "$HOST" =~ [[:space:]] ]]; then
  echo "ERROR: Invalid HOST '$HOST'" >&2
  exit 2
fi
cfg_int_into PORT PORT 8888 1 65535
cfg_str_into SERVED_NAME SERVED_NAME "DeepSeek-V4.1-Flash-1214"
cfg_str_into API_KEY_FILE_RAW API_KEY_FILE "\$HOME/.local/state/dsv41-1214/api-key"
API_KEY_FILE="$(expand_home_path "$API_KEY_FILE_RAW")"

cfg_int_into CONTEXT_TOKENS CONTEXT_TOKENS 1048576 4096
cfg_int_into KV_POOL_TOKENS KV_POOL_TOKENS 4194304 "$CONTEXT_TOKENS"
cfg_int_into STREAMS STREAMS 4 1 16
cfg_int_into MAX_TOKENS MAX_TOKENS 32768 1
cfg_int_into PROMPT_CACHE_GIB PROMPT_CACHE_GIB 3 0
cfg_int_into PROMPT_CACHE_GRID PROMPT_CACHE_GRID 512 256 2048
if [[ "$PROMPT_CACHE_GRID" != "256" && "$PROMPT_CACHE_GRID" != "512" && "$PROMPT_CACHE_GRID" != "1024" && "$PROMPT_CACHE_GRID" != "2048" ]]; then
  echo "ERROR: PROMPT_CACHE_GRID must be one of 256, 512, 1024, 2048; got $PROMPT_CACHE_GRID" >&2
  exit 2
fi
cfg_bool_into DECODE_CACHE_COMMIT DECODE_CACHE_COMMIT 1
cfg_int_into SLAB_INIT_HEADROOM SLAB_INIT_HEADROOM 16384 0
cfg_int_into PREFILL_INTERLEAVE_CHUNK PREFILL_INTERLEAVE_CHUNK 1024 0
if (( PREFILL_INTERLEAVE_CHUNK > 0 && PREFILL_INTERLEAVE_CHUNK % 2 != 0 )); then
  echo "ERROR: PREFILL_INTERLEAVE_CHUNK must be 0 or an even integer, got $PREFILL_INTERLEAVE_CHUNK" >&2
  exit 2
fi
cfg_int_into PREFILL_INTERLEAVE_MS PREFILL_INTERLEAVE_MS 50 0
cfg_int_into NVME_SPILL_GIB NVME_SPILL_GIB 128 0
SPILL_MIN_FREE_GIB=""
if (( SPILL_MIN_FREE_OVERRIDE_SET )); then
  SPILL_MIN_FREE_GIB="$(trim_var "$SPILL_MIN_FREE_OVERRIDE")"
elif [[ -n "${CFG_SET[SPILL_MIN_FREE_GIB]:-}" ]]; then
  SPILL_MIN_FREE_GIB="$(trim_var "${CFG_MAP[SPILL_MIN_FREE_GIB]}")"
fi
if [[ -n "$SPILL_MIN_FREE_GIB" ]]; then
  if [[ ! "$SPILL_MIN_FREE_GIB" =~ ^-?[0-9]+$ ]] || (( SPILL_MIN_FREE_GIB < 0 )); then
    echo "ERROR: SPILL_MIN_FREE_GIB must be an integer >= 0, got '$SPILL_MIN_FREE_GIB'" >&2
    exit 2
  fi
fi
cfg_int_into SPILL_MIN_TOKENS SPILL_MIN_TOKENS 4096 0
cfg_str_into MOE_TOP_P_RAW MOE_TOP_P "1.0"
if ! MOE_TOP_P_FMT="$(awk -v v="$MOE_TOP_P_RAW" 'BEGIN {
  if (v !~ /^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)$/) exit 1;
  x = v + 0.0;
  if (x <= 0.0 || x > 1.0) exit 1;
  if (x == 1.0) { print "ONE"; exit 0; }
  printf "%.12g", x;
}')"; then
  echo "ERROR: MOE_TOP_P must be in (0.0, 1.0], got '$MOE_TOP_P_RAW'" >&2
  exit 2
fi
cfg_int_into GRAPH_CAP GRAPH_CAP 512 0
cfg_bool_into VISION_ENABLED VISION_ENABLED 1
cfg_bool_into VISION_PREP_CACHE VISION_PREP_CACHE 1
cfg_int_into VISION_PREP_CACHE_MIB VISION_PREP_CACHE_MIB 256 0
cfg_bool_into ENGINE_NCCL_TRIM ENGINE_NCCL_TRIM 1
cfg_bool_into ENGINE_MALLOC_TUNING ENGINE_MALLOC_TUNING 1
cfg_int_into TF_DS_ENGRAM_AIO_TIMEOUT_MS TF_DS_ENGRAM_AIO_TIMEOUT_MS 30000 0
cfg_bool_into TF_SERVER_KEEP_NONE_TOOLS TF_SERVER_KEEP_NONE_TOOLS 1
cfg_bool_into TF_SERVER_DSML_NESTED TF_SERVER_DSML_NESTED 1
cfg_bool_into TF_DS_PREIMAGE_MARK TF_DS_PREIMAGE_MARK 1
cfg_bool_into TF_DS_TOPK_RADIX_V2 TF_DS_TOPK_RADIX_V2 1
cfg_bool_into TF_DS_TOPK_FUSED_GATHER TF_DS_TOPK_FUSED_GATHER 1
cfg_bool_into TF_DS_INDEX_SCORE_U32 TF_DS_INDEX_SCORE_U32 1
cfg_bool_into TF_DS_L2_PERSIST TF_DS_L2_PERSIST 1
cfg_bool_into TF_DS_TREE_PDL TF_DS_TREE_PDL 1
cfg_bool_into TF_DS_LOOP_PDL TF_DS_LOOP_PDL 1
cfg_bool_into TF_DS_PROMPT_CACHE_TRIE TF_DS_PROMPT_CACHE_TRIE 1
cfg_bool_into TF_DS_SPILL_TRIE TF_DS_SPILL_TRIE 1
cfg_bool_into TF_DS_SLAB_FAST_PLACE TF_DS_SLAB_FAST_PLACE 1
cfg_bool_into TF_DS_TOK_FAST TF_DS_TOK_FAST 1
cfg_bool_into TF_DS_VISION_FAST TF_DS_VISION_FAST 1
cfg_bool_into TF_DS_SUFFIX_FLAT TF_DS_SUFFIX_FLAT 1
cfg_bool_into TF_DS_DENSE_V4 TF_DS_DENSE_V4 1
cfg_bool_into TF_DS_SPARSE_MLA_EF TF_DS_SPARSE_MLA_EF 1
cfg_bool_into TF_DS_VISION_PAR_PREP TF_DS_VISION_PAR_PREP 1
cfg_bool_into TF_DS_VISION_ASYNC TF_DS_VISION_ASYNC 1
cfg_bool_into TF_DS_VISION_DP2 TF_DS_VISION_DP2 1
cfg_bool_into TF_DS_ENGRAM_ASYNC_COMM TF_DS_ENGRAM_ASYNC_COMM 1
cfg_bool_into TF_DS_SPILL_CHUNK_ENGINE TF_DS_SPILL_CHUNK_ENGINE 1
cfg_bool_into TF_DS_SPILL_CHUNK_AIO TF_DS_SPILL_CHUNK_AIO 1
cfg_bool_into TF_DS_SPILL_CHUNK_COMPACT TF_DS_SPILL_CHUNK_COMPACT 1
cfg_bool_into TF_DS_TFQ3_FP8_GU_OPT TF_DS_TFQ3_FP8_GU_OPT 1
cfg_bool_into TF_DS_GRAMMAR_SPEC TF_DS_GRAMMAR_SPEC 1
cfg_bool_into TF_DS_GRAMMAR_SPEC_PRUNE TF_DS_GRAMMAR_SPEC_PRUNE 1
cfg_int_into TF_SERVER_DSML_HOLD_MAX_BYTES TF_SERVER_DSML_HOLD_MAX_BYTES 131072 0
cfg_int_into TF_SERVER_SSE_DATA_KEEPALIVE_S TF_SERVER_SSE_DATA_KEEPALIVE_S 15 0
cfg_bool_into TF_DS_REP_GUARD TF_DS_REP_GUARD 1
cfg_int_into TF_DS_REP_GUARD_MIN_TOKENS TF_DS_REP_GUARD_MIN_TOKENS 192 2
cfg_int_into TF_DS_REP_GUARD_MIN_REPS TF_DS_REP_GUARD_MIN_REPS 8 2

if (( NVME_SPILL_GIB > 128 )) && [[ "$TF_DS_SPILL_CHUNK_ENGINE" == "0" ]]; then
  echo "ERROR: NVME_SPILL_GIB=$NVME_SPILL_GIB (> 128 GiB) requires TF_DS_SPILL_CHUNK_ENGINE=1 (legacy POSIX spill store must not exceed 128 GiB)." >&2
  exit 2
fi

cfg_bool_into EXPERIMENTAL_LOOPING EXPERIMENTAL_LOOPING 0
cfg_str_into LOOP_MODE LOOP_MODE "off"
LOOP_MODE="${LOOP_MODE,,}"
if [[ "$LOOP_MODE" != "off" && "$LOOP_MODE" != "auto" && "$LOOP_MODE" != "always" ]]; then
  echo "ERROR: LOOP_MODE must be one of off, auto, always; got '$LOOP_MODE'" >&2
  exit 2
fi
cfg_int_into LOOP_DEPTH LOOP_DEPTH 1 1 3
cfg_str_allow_empty_into LOOP_ADAPTER_DIR LOOP_ADAPTER_DIR ""
cfg_bool_into LOOP_AUTO_ONLY LOOP_AUTO_ONLY 1
cfg_bool_into LOOP_THINK_ONLY LOOP_THINK_ONLY 1
cfg_int_into LOOP_MIN_THINK_TOKENS LOOP_MIN_THINK_TOKENS 128 0
cfg_bool_into LOOP_THINK_ESCAPE LOOP_THINK_ESCAPE 1
cfg_bool_into LOOP_REPLAY_CUT LOOP_REPLAY_CUT 1
cfg_bool_into LOOP_TREE3 LOOP_TREE3 1
cfg_str_allow_empty_into LITETREE_PATH LITETREE_PATH ""
cfg_int_into LOOP_MVT_T1_BASE LOOP_MVT_T1_BASE 2700 0
cfg_int_into LOOP_MVT_T1_DELTA LOOP_MVT_T1_DELTA 275 0
cfg_int_into LOOP_MVT_T2_BASE LOOP_MVT_T2_BASE 3320 0
cfg_int_into LOOP_MVT_T2_DELTA LOOP_MVT_T2_DELTA 327 0
cfg_int_into LOOP_MVT_T3_BASE LOOP_MVT_T3_BASE 3848 0
cfg_int_into LOOP_MVT_T3_DELTA LOOP_MVT_T3_DELTA 600 0
cfg_bool_into ENABLE_CARVEOUT ENABLE_CARVEOUT 0
cfg_str_into DRM_CARD DRM_CARD "/dev/dri/card0"
cfg_int_into CARVEOUT_MIB CARVEOUT_MIB 1792 0
if [[ "$ENABLE_CARVEOUT" == "1" ]] && (( CARVEOUT_MIB <= 0 )); then
  echo "ERROR: CARVEOUT_MIB must be > 0 when ENABLE_CARVEOUT=1, got $CARVEOUT_MIB" >&2
  exit 2
fi

cfg_str_into R0_MODEL_DIR R0_MODEL_DIR "/srv/models/dsv41-1214-dense-overlay"
cfg_str_into R0_RANK_CACHE_DIR R0_RANK_CACHE_DIR "/srv/models/dsv41-1214-rank-cache"
cfg_str_into R0_ENGRAM_DIR R0_ENGRAM_DIR "/srv/models/dsv41-1214-engram"
cfg_str_into R0_KIT_DIR R0_KIT_DIR "/srv/models/dsv41-1214-kit"
cfg_str_into R0_SPILL_DIR R0_SPILL_DIR "/srv/models/dsv41-1214-spill"
cfg_str_into R1_MODEL_DIR R1_MODEL_DIR "/srv/models/dsv41-1214-dense-overlay"
cfg_str_into R1_RANK_CACHE_DIR R1_RANK_CACHE_DIR "/srv/models/dsv41-1214-rank-cache"
cfg_str_into R1_ENGRAM_DIR R1_ENGRAM_DIR "/srv/models/dsv41-1214-engram"
cfg_str_into R1_KIT_DIR R1_KIT_DIR "/srv/models/dsv41-1214-kit"
cfg_str_into R1_SPILL_DIR R1_SPILL_DIR "/srv/models/dsv41-1214-spill"
cfg_str_into TFFPW_DIR TFFPW_DIR "/srv/models/dsv41-1214-tfpw"
cfg_str_into TFQ3_TABLES_DIR TFQ3_TABLES_DIR "/srv/models/dsv41-1214-tables"

# Case-insensitive guard against loading adapters trained on earlier 1017 checkpoints onto 1214
if [[ -n "$LOOP_ADAPTER_DIR" && "${LOOP_ADAPTER_DIR,,}" =~ (1017|r5[-_]?a(@300)?|r5a[-_]?000300) ]]; then
  echo "ERROR: Refusing 1017 loop adapter '$LOOP_ADAPTER_DIR' on DeepSeek-V4.1-Flash-1214." >&2
  exit 2
fi
if [[ "$EXPERIMENTAL_LOOPING" == "1" ]] && (( LOOP_DEPTH >= 2 )); then
  if [[ -z "$LOOP_ADAPTER_DIR" ]]; then
    echo "ERROR: LOOP_ADAPTER_DIR is required when EXPERIMENTAL_LOOPING=1 and LOOP_DEPTH >= 2." >&2
    exit 2
  fi
  if (( LOOP_DEPTH == 3 )) && [[ "$LOOP_TREE3" == "1" ]]; then
    if (( LOOP_MVT_T3_BASE < 1 || LOOP_MVT_T3_BASE > 4080 )); then
      echo "ERROR: LOOP_MVT_T3_BASE must be 1..4080, got $LOOP_MVT_T3_BASE" >&2
      exit 2
    fi
    if (( LOOP_MVT_T3_DELTA < 1 || LOOP_MVT_T3_DELTA > 1023 )); then
      echo "ERROR: LOOP_MVT_T3_DELTA must be 1..1023, got $LOOP_MVT_T3_DELTA" >&2
      exit 2
    fi
  fi
fi

# Resolve and strictly verify ENV_PROFILE (never silently drop the production profile)
DEFAULT_ENV_PROFILE="engine/env.direct-fp8-1214.example"
cfg_str_into ENV_PROFILE_RAW ENV_PROFILE "$DEFAULT_ENV_PROFILE"
ENV_PROFILE_PATH="$(expand_home_path "$ENV_PROFILE_RAW")"
if [[ "$ENV_PROFILE_PATH" != /* ]]; then
  ENV_PROFILE_PATH="$REPO_DIR/$ENV_PROFILE_PATH"
fi
if [[ ! -f "$ENV_PROFILE_PATH" || ! -r "$ENV_PROFILE_PATH" ]]; then
  echo "ERROR: ENV_PROFILE is missing or unreadable: $ENV_PROFILE_PATH (refusing silent launch without verified production profile)." >&2
  exit 2
fi

# Safe atomic 0600 API key creation / permission repair
if (( DRY_RUN == 0 )); then
  mkdir -p "$(dirname "$API_KEY_FILE")"
  if [[ ! -s "$API_KEY_FILE" ]]; then
    tmp_key="$(dirname "$API_KEY_FILE")/.api-key.$$.tmp"
    (
      umask 077
      python3 -B -c 'import secrets; print(secrets.token_urlsafe(32))' > "$tmp_key"
      chmod 600 "$tmp_key"
    )
    mv -f "$tmp_key" "$API_KEY_FILE"
  else
    chmod 600 "$API_KEY_FILE"
  fi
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
  load_env_file "$ENV_PROFILE_PATH" ENV_MAP
  ENV_MAP["TF_DS_TFQ3_DIR"]="/tfq3"
  ENV_MAP["TF_DS_TFQ3_FP8_DIR"]="$TFPW_MOUNT"
  : "${ENV_MAP[TF_DS_TFQ3_LAYERS]:=0-19,23-39}"
  : "${ENV_MAP[TF_DS_TFQ3_SHARED_JOIN]:=1}"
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
TREE_MAX_STREAMS="$STREAMS"
if (( TREE_MAX_STREAMS > 4 )); then
  TREE_MAX_STREAMS=4
fi
ENV_MAP["TF_DS_TREE_MAX_STREAMS"]="$TREE_MAX_STREAMS"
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
if [[ "$TF_DS_REP_GUARD" == "1" ]]; then
  ENV_MAP["TF_DS_REP_GUARD_MIN_TOKENS"]="$TF_DS_REP_GUARD_MIN_TOKENS"
  ENV_MAP["TF_DS_REP_GUARD_MIN_REPS"]="$TF_DS_REP_GUARD_MIN_REPS"
else
  unset 'ENV_MAP[TF_DS_REP_GUARD_MIN_TOKENS]'
  unset 'ENV_MAP[TF_DS_REP_GUARD_MIN_REPS]'
fi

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

if [[ "$MOE_TOP_P_FMT" != "ONE" ]]; then
  ENV_MAP["TF_DS_EXPERT_TOPP"]="$MOE_TOP_P_FMT"
else
  unset 'ENV_MAP[TF_DS_EXPERT_TOPP]'
fi

R0_SPILL_MOUNTS=()
R1_SPILL_MOUNTS=()
R0_SPILL_CLI=()
R1_SPILL_CLI=()
if (( NVME_SPILL_GIB > 0 )); then
  R0_SPILL_MOUNTS+=(-v "$R0_SPILL_DIR:/spill:rw")
  R1_SPILL_MOUNTS+=(-v "$R1_SPILL_DIR:/spill:rw")
  R0_SPILL_CLI+=(--spill-dir /spill --spill-gib "$NVME_SPILL_GIB" --spill-min-tokens "$SPILL_MIN_TOKENS")
  R1_SPILL_CLI+=(--spill-min-tokens "$SPILL_MIN_TOKENS")
  if [[ -n "$SPILL_MIN_FREE_GIB" ]]; then
    R0_SPILL_CLI+=(--spill-min-free-gib "$SPILL_MIN_FREE_GIB")
    R1_SPILL_CLI+=(--spill-min-free-gib "$SPILL_MIN_FREE_GIB")
    ENV_MAP["TF_DS_SPILL_MIN_FREE_GIB"]="$SPILL_MIN_FREE_GIB"
  else
    unset 'ENV_MAP[TF_DS_SPILL_MIN_FREE_GIB]'
  fi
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
fi

if [[ -n "$LITETREE_PATH" ]]; then
  EXTRA_MOUNTS+=(-v "$LITETREE_PATH:/litetree/litetree_dspark_v1.bin:ro")
  ENV_MAP["TF_DS_R66_LITETREE_PATH"]="/litetree/litetree_dspark_v1.bin"
else
  unset 'ENV_MAP[TF_DS_R66_LITETREE_PATH]'
fi

if [[ "$EXPERIMENTAL_LOOPING" == "1" ]] && (( LOOP_DEPTH >= 2 )); then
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
  ENV_MAP["TF_DS_TREE_SPEC"]="1"
  ENV_MAP["TF_DS_TREE_TEMP_ONLY"]="1"
  ENV_MAP["TF_DS_TREE_MAX_STREAMS"]="$TREE_MAX_STREAMS"
  ENV_MAP["TF_DS_TREE_MVT"]="1"
  ENV_MAP["TF_DS_TREE_MVT_DEPTH"]="1"
  ENV_MAP["TF_DS_TREE_MVT_KEYED"]="0"
  ENV_MAP["TF_DS_TREE_MVT_ADAPTIVE"]="0"
  ENV_MAP["TF_DS_TREE_MVT_T1_BASE"]="$LOOP_MVT_T1_BASE"
  ENV_MAP["TF_DS_TREE_MVT_T1_DELTA"]="$LOOP_MVT_T1_DELTA"
  ENV_MAP["TF_DS_TREE_MVT_T2_BASE"]="$LOOP_MVT_T2_BASE"
  ENV_MAP["TF_DS_TREE_MVT_T2_DELTA"]="$LOOP_MVT_T2_DELTA"
  if (( LOOP_DEPTH == 3 )) && [[ "$LOOP_TREE3" == "1" ]]; then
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

if [[ "$ENABLE_CARVEOUT" == "1" ]]; then
  ENV_MAP["TF_CUDA_CARVEOUT"]="1"
  ENV_MAP["TF_CUDA_CARVEOUT_MIB"]="$CARVEOUT_MIB"
  ENV_MAP["TF_DRM_CARD"]="$DRM_CARD"
else
  unset 'ENV_MAP[TF_CUDA_CARVEOUT]'
fi

# Apply any additional TF_*, NCCL_*, MALLOC_* keys from config.env on top of ENV_PROFILE (P0-05)
declare -A KNOWN_CFG_KEYS=()
for _k in \
  SSH_USER WORKER MASTER_ADDR WORKER_ADDR MASTER_PORT SOCKET_IFNAME RDMA_HCAS RDMA_GID_INDEX \
  CONTAINER_RUNTIME CONTAINER_CMD DOCKER_CMD CDI_GPU_DEVICE PODMAN_SECURITY_OPT IMAGE CONTAINER_NAME \
  TENSORFOLD_FORK_URL TENSORFOLD_FORK_TAG WEIGHT_PROFILE MODE ENV_PROFILE HF_WEIGHTS_REPO ENGRAM_REPO \
  HOST PORT SERVED_NAME API_KEY_FILE CONTEXT_TOKENS KV_POOL_TOKENS STREAMS MAX_TOKENS \
  PROMPT_CACHE_GIB PROMPT_CACHE_GRID DECODE_CACHE_COMMIT SLAB_INIT_HEADROOM \
  PREFILL_INTERLEAVE_CHUNK PREFILL_INTERLEAVE_MS NVME_SPILL_GIB SPILL_MIN_FREE_GIB SPILL_MIN_TOKENS \
  MOE_TOP_P GRAPH_CAP VISION_ENABLED VISION_PREP_CACHE VISION_PREP_CACHE_MIB \
  ENGINE_NCCL_TRIM ENGINE_MALLOC_TUNING TF_DS_ENGRAM_AIO_TIMEOUT_MS \
  TF_SERVER_KEEP_NONE_TOOLS TF_SERVER_DSML_NESTED TF_DS_PREIMAGE_MARK \
  TF_DS_TOPK_RADIX_V2 TF_DS_TOPK_FUSED_GATHER TF_DS_INDEX_SCORE_U32 TF_DS_L2_PERSIST \
  TF_DS_TREE_PDL TF_DS_LOOP_PDL TF_DS_PROMPT_CACHE_TRIE TF_DS_SPILL_TRIE \
  TF_DS_SLAB_FAST_PLACE TF_DS_TOK_FAST TF_DS_VISION_FAST TF_DS_SUFFIX_FLAT \
  TF_DS_DENSE_V4 TF_DS_SPARSE_MLA_EF TF_DS_VISION_PAR_PREP TF_DS_VISION_ASYNC \
  TF_DS_VISION_DP2 TF_DS_ENGRAM_ASYNC_COMM TF_DS_SPILL_CHUNK_ENGINE TF_DS_SPILL_CHUNK_AIO \
  TF_DS_SPILL_CHUNK_COMPACT TF_DS_TFQ3_FP8_GU_OPT TF_DS_GRAMMAR_SPEC TF_DS_GRAMMAR_SPEC_PRUNE \
  TF_SERVER_DSML_HOLD_MAX_BYTES TF_SERVER_SSE_DATA_KEEPALIVE_S \
  TF_DS_REP_GUARD TF_DS_REP_GUARD_MIN_TOKENS TF_DS_REP_GUARD_MIN_REPS \
  R0_MODEL_DIR R0_RANK_CACHE_DIR R0_ENGRAM_DIR R0_KIT_DIR R0_SPILL_DIR \
  R1_MODEL_DIR R1_RANK_CACHE_DIR R1_ENGRAM_DIR R1_KIT_DIR R1_SPILL_DIR \
  TFFPW_DIR TFQ3_TABLES_DIR LITETREE_PATH LOOP_ADAPTER_DIR DRM_CARD \
  EXPERIMENTAL_LOOPING LOOP_MODE LOOP_DEPTH LOOP_AUTO_ONLY LOOP_THINK_ONLY \
  LOOP_MIN_THINK_TOKENS LOOP_THINK_ESCAPE LOOP_REPLAY_CUT LOOP_TREE3 \
  LOOP_MVT_T1_BASE LOOP_MVT_T1_DELTA LOOP_MVT_T2_BASE LOOP_MVT_T2_DELTA \
  LOOP_MVT_T3_BASE LOOP_MVT_T3_DELTA ENABLE_CARVEOUT CARVEOUT_MIB; do
  KNOWN_CFG_KEYS["$_k"]=1
done

for _k in "${!CFG_MAP[@]}"; do
  [[ -n "${KNOWN_CFG_KEYS[$_k]:-}" ]] && continue
  if [[ "$_k" == TF_* || "$_k" == NCCL_* || "$_k" == MALLOC_* ]]; then
    _v="$(trim_var "${CFG_MAP[$_k]}")"
    if [[ "$_k" == TF_* ]]; then
      case "${_v,,}" in
        true|yes|on) _v="1" ;;
        false|no|off) _v="0" ;;
      esac
    fi
    ENV_MAP["$_k"]="$_v"
  fi
done

# Clean NVME_SPILL_GIB=0 disable contract (P1-06): unset all 16 residual spill/chunk/CRC/uring flags
if (( NVME_SPILL_GIB == 0 )); then
  for _sk in \
    TF_DS_SPILL_DIR TF_DS_SPILL_MIN_FREE_GIB TF_DS_SPILL_MIN_TOKENS \
    TF_DS_SPILL_STAGING_MIB TF_DS_SPILL_ARM_CRC TF_DS_SPILL_SLICED_CRC \
    TF_DS_SPILL_PROFITABILITY_GATE TF_DS_SPILL_GATE_MIN_REUSE_HITS \
    TF_DS_SPILL_URING TF_DS_SPILL_CHUNK_ENGINE TF_DS_SPILL_CHUNK_AIO \
    TF_DS_SPILL_CHUNK_COMPACT TF_DS_SPILL_TRIE TF_DS_SPILL_QUOTA \
    TF_SPILL_TURNS TF_SPILL_FLUSH_MS; do
    unset "ENV_MAP[$_sk]"
  done
  ENV_MAP["TF_DS_SPILL_GIB"]="0"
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
  -v "$API_KEY_FILE:/run/secrets/tensorfold-api-key:ro"
  "${R0_SPILL_MOUNTS[@]}"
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

SSH_OPTS=(
  -o BatchMode=yes
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=3
  -o ConnectTimeout=10
  -T
)

# Preflight: verify container image exists on both Head and Worker before tearing down or launching
if ! "$RT_CMD" image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "[start_1214] ERROR: Container image '$IMAGE' not found on Head ($RT_CMD)." >&2
  echo "  Remediation: ./scripts/spark-setup build-engine" >&2
  exit 1
fi
INSPECT_REMOTE_SCRIPT="set -eu
$(posix_quote "$RT_CMD") image inspect $(posix_quote "$IMAGE") </dev/null >/dev/null 2>&1
"
set +e
INSPECT_REMOTE_OUT="$(ssh "${SSH_OPTS[@]}" -- "$WORKER" /bin/sh <<< "$INSPECT_REMOTE_SCRIPT" 2>&1)"
INSPECT_REMOTE_RC=$?
set -e
if (( INSPECT_REMOTE_RC != 0 )); then
  if (( INSPECT_REMOTE_RC == 255 )); then
    echo "[start_1214] ERROR: SSH to Worker ($WORKER) failed during image preflight: $INSPECT_REMOTE_OUT" >&2
  else
    echo "[start_1214] ERROR: Container image '$IMAGE' not found on Worker ($WORKER)." >&2
    echo "  Remediation: ./scripts/spark-setup build-engine --push-only" >&2
  fi
  exit 1
fi

echo "[start_1214] Stopping any existing $CONTAINER_NAME on both nodes..."
"$SCRIPT_DIR/stop_1214.sh" --config "$CFG" --runtime "$RT_FLAVOR" --container-cmd "$RT_CMD"

# Safe rollback trap on Rank-0 failure, /health timeout, or SIGINT/SIGTERM (P0-07)
LAUNCHED_R1=0
LAUNCHED_R0=0
HEALTHY=0
ROLLING_BACK=0

dump_failure_logs() {
  if (( LAUNCHED_R0 )); then
    echo "[start_1214] --- Head ($CONTAINER_NAME) recent logs ---" >&2
    "$RT_CMD" logs --tail 40 "$CONTAINER_NAME" >&2 2>&1 || true
  fi
  if (( LAUNCHED_R1 )); then
    echo "[start_1214] --- Worker ($WORKER / $CONTAINER_NAME) recent logs ---" >&2
    local logs_script=""
    logs_script="set -eu
$(posix_quote "$RT_CMD") logs --tail 40 $(posix_quote "$CONTAINER_NAME") </dev/null
"
    ssh "${SSH_OPTS[@]}" -- "$WORKER" /bin/sh <<< "$logs_script" >&2 2>&1 || true
  fi
}

rollback_launched() {
  if (( HEALTHY || ROLLING_BACK )); then
    return 0
  fi
  if (( !LAUNCHED_R1 && !LAUNCHED_R0 )); then
    return 0
  fi
  ROLLING_BACK=1
  echo "[start_1214] Startup failed or interrupted; collecting logs and rolling back launched container(s)..." >&2
  dump_failure_logs
  if (( LAUNCHED_R0 )); then
    "$RT_CMD" rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  if (( LAUNCHED_R1 )); then
    local rm_script=""
    rm_script="set -eu
$(posix_quote "$RT_CMD") rm -f $(posix_quote "$CONTAINER_NAME") </dev/null >/dev/null 2>&1 || true
"
    ssh "${SSH_OPTS[@]}" -- "$WORKER" /bin/sh <<< "$rm_script" >/dev/null 2>&1 || true
  fi
}

on_signal() {
  local sig="$1"
  rollback_launched
  if [[ "$sig" == "INT" ]]; then
    exit 130
  fi
  exit 143
}

trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'rollback_launched' EXIT

echo "[start_1214] Launching rank 1 on $WORKER (runtime=$RT_FLAVOR, profile=$WEIGHT_PROFILE)..."
# Stream POSIX script over stdin to bare /bin/sh so zsh/fish/bash login shells parse zero syntax
ssh "${SSH_OPTS[@]}" -- "$WORKER" /bin/sh <<< "$R1_POSIX_SCRIPT" >/dev/null
LAUNCHED_R1=1

echo "[start_1214] Launching rank 0 locally on $HOST:$PORT..."
"${R0_ARGS[@]}" >/dev/null
LAUNCHED_R0=1

# IPv6- and wildcard-safe health URL (P2-10)
if [[ "$HOST" == "0.0.0.0" ]]; then
  HEALTH_HOST="127.0.0.1"
elif [[ "$HOST" == "::" ]]; then
  HEALTH_HOST="[::1]"
elif [[ "$HOST" == *:* && "$HOST" != \[*\] ]]; then
  HEALTH_HOST="[$HOST]"
else
  HEALTH_HOST="$HOST"
fi
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/health"
HEALTH_TIMEOUT_S="${START_HEALTH_TIMEOUT_S:-240}"
HEALTH_POLL_S="${START_HEALTH_POLL_S:-2}"

echo "[start_1214] Waiting for $HEALTH_URL (timeout=${HEALTH_TIMEOUT_S}s)..."
t0=$SECONDS
while (( SECONDS - t0 < HEALTH_TIMEOUT_S )); do
  if curl -sf "$HEALTH_URL" >/dev/null 2>&1; then
    HEALTHY=1
    echo "[start_1214] Healthy after $((SECONDS - t0))s: http://${HEALTH_HOST}:${PORT}/v1 (model=$SERVED_NAME)"
    exit 0
  fi
  r0_running="$("$RT_CMD" inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)"
  if [[ "$r0_running" == "false" ]]; then
    echo "[start_1214] ERROR: Head container $CONTAINER_NAME exited before becoming healthy." >&2
    exit 1
  fi
  sleep "$HEALTH_POLL_S"
done
echo "[start_1214] ERROR: timed out waiting for $HEALTH_URL after ${HEALTH_TIMEOUT_S}s" >&2
exit 1
