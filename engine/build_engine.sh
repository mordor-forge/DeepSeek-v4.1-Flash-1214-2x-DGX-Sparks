#!/usr/bin/env bash
# Podman-default + Docker-optional engine image builder pinned to the audited TensorFold fork tag.
# Supports turnkey Head build + shell-agnostic SSH image streaming to Worker (--push-worker / --local-only / --push-only).
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || realpath "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CFG="${CONFIG_ENV:-$REPO_DIR/scripts/config.env}"
CFG_EXPLICIT=0

RUNTIME_OVERRIDE=""
CONTAINER_CMD_OVERRIDE=""
FORK_URL="https://github.com/Gdetrane/TensorFold.git"
FORK_URL_EXPLICIT=0
FORK_TAG="v1214-spark-rc2.9"
FORK_TAG_EXPLICIT=0
IMAGE=""
IMAGE_EXPLICIT=0
CONTAINERFILE="$SCRIPT_DIR/Containerfile"
WORKER_OVERRIDE=""
LOCAL_ONLY=0
PUSH_WORKER=0
PUSH_ONLY=0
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
      CFG_EXPLICIT=1
      shift 2
      ;;
    --runtime)
      require_opt_arg "$#" "$1"
      RUNTIME_OVERRIDE="$2"
      shift 2
      ;;
    --container-cmd)
      require_opt_arg "$#" "$1"
      CONTAINER_CMD_OVERRIDE="$2"
      shift 2
      ;;
    --fork-url)
      require_opt_arg "$#" "$1"
      FORK_URL="$2"
      FORK_URL_EXPLICIT=1
      shift 2
      ;;
    --fork-tag)
      require_opt_arg "$#" "$1"
      FORK_TAG="$2"
      FORK_TAG_EXPLICIT=1
      shift 2
      ;;
    --image)
      require_opt_arg "$#" "$1"
      IMAGE="$2"
      IMAGE_EXPLICIT=1
      shift 2
      ;;
    --containerfile)
      require_opt_arg "$#" "$1"
      CONTAINERFILE="$2"
      shift 2
      ;;
    --worker)
      require_opt_arg "$#" "$1"
      WORKER_OVERRIDE="$2"
      shift 2
      ;;
    --local-only)
      LOCAL_ONLY=1
      shift
      ;;
    --push-worker)
      PUSH_WORKER=1
      shift
      ;;
    --push-only)
      PUSH_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--config PATH] [--runtime podman|docker|auto] [--container-cmd PATH] [--fork-url URL] [--fork-tag TAG] [--image TAG] [--containerfile PATH] [--worker USER@HOST] [--local-only | --push-worker | --push-only] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if (( LOCAL_ONLY && (PUSH_WORKER || PUSH_ONLY) )); then
  echo "ERROR: --local-only cannot be combined with --push-worker or --push-only." >&2
  exit 2
fi

trim_var() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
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
  done < "$filepath"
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

declare -A CFG_MAP=()
CFG_LOADED=0
if [[ -f "$CFG" ]]; then
  if [[ ! -r "$CFG" ]]; then
    echo "ERROR: Config file is unreadable: $CFG" >&2
    exit 1
  fi
  load_env_file "$CFG" CFG_MAP
  CFG_LOADED=1
elif (( CFG_EXPLICIT )); then
  echo "ERROR: Specified config file not found: $CFG" >&2
  exit 1
fi

if (( CFG_LOADED )); then
  if (( !FORK_URL_EXPLICIT )) && [[ -n "${CFG_MAP[TENSORFOLD_FORK_URL]:-}" ]]; then
    FORK_URL="$(trim_var "${CFG_MAP[TENSORFOLD_FORK_URL]}")"
  fi
  if (( !FORK_TAG_EXPLICIT )) && [[ -n "${CFG_MAP[TENSORFOLD_FORK_TAG]:-}" ]]; then
    FORK_TAG="$(trim_var "${CFG_MAP[TENSORFOLD_FORK_TAG]}")"
  fi
  if (( !IMAGE_EXPLICIT )) && [[ -n "${CFG_MAP[IMAGE]:-}" ]]; then
    IMAGE="$(trim_var "${CFG_MAP[IMAGE]}")"
    IMAGE_EXPLICIT=1
  fi
fi

# Resolve optional WORKER target (authoritative WORKER precedence when config loaded)
WORKER=""
if [[ -n "$WORKER_OVERRIDE" ]]; then
  WORKER="$(trim_var "$WORKER_OVERRIDE")"
elif (( CFG_LOADED )); then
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
      WORKER="${w_user}@${w_host}"
    elif [[ -n "$raw_user" ]]; then
      WORKER="${raw_user}@${w_host}"
    else
      WORKER="$w_host"
    fi
  elif [[ -n "$raw_waddr" ]]; then
    if [[ -n "$raw_user" ]]; then
      WORKER="${raw_user}@${raw_waddr}"
    else
      WORKER="$raw_waddr"
    fi
  fi
fi

# Determine whether to push image to Worker:
# - Explicit --local-only: never push
# - Explicit --push-worker or --push-only: require WORKER
# - Default: push if WORKER is configured; stay local-only when standalone with no WORKER
SHOULD_PUSH=0
if (( LOCAL_ONLY )); then
  SHOULD_PUSH=0
elif (( PUSH_WORKER || PUSH_ONLY )); then
  if [[ -z "$WORKER" ]]; then
    echo "ERROR: --push-worker / --push-only requires a Worker target (pass --worker USER@HOST or configure scripts/config.env)." >&2
    exit 2
  fi
  SHOULD_PUSH=1
elif [[ -n "$WORKER" ]]; then
  SHOULD_PUSH=1
fi

if (( SHOULD_PUSH )) && [[ "$WORKER" =~ [[:space:]] ]]; then
  echo "ERROR: Invalid WORKER target: '$WORKER'" >&2
  exit 2
fi

if (( !IMAGE_EXPLICIT )) || [[ -z "$IMAGE" ]]; then
  IMAGE="localhost/tensorfold-dsv41:${FORK_TAG}"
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
  if [[ -n "$EXPLICIT_CMD" && -z "$CONTAINER_CMD_OVERRIDE" ]]; then
    inferred_cur="$(infer_runtime_flavor_from_cmd "$EXPLICIT_CMD")"
    if [[ ( "$REQ_RUNTIME" == "podman" || "$REQ_RUNTIME" == "docker" ) && -n "$inferred_cur" && "$inferred_cur" != "$REQ_RUNTIME" ]]; then
      EXPLICIT_CMD=""
    fi
  fi
fi

if [[ -n "$CONTAINER_CMD_OVERRIDE" ]]; then
  EXPLICIT_CMD="$(trim_var "$CONTAINER_CMD_OVERRIDE")"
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

BUILD_CMD=(
  "$RT_CMD" build
  -f "$CONTAINERFILE"
  -t "$IMAGE"
  --build-arg "TENSORFOLD_FORK_URL=$FORK_URL"
  --build-arg "TENSORFOLD_FORK_TAG=$FORK_TAG"
  "$SCRIPT_DIR"
)

SSH_OPTS=(
  -o BatchMode=yes
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=3
  -o ConnectTimeout=10
  -T
)

if (( DRY_RUN )); then
  if (( !PUSH_ONLY )); then
    printf '[dry-run] '
    printf '%q ' "${BUILD_CMD[@]}"
    printf '\n'
  fi
  if (( SHOULD_PUSH )); then
    printf '[dry-run] %q save %q | ssh %s -- %q %q load\n' \
      "$RT_CMD" "$IMAGE" "${SSH_OPTS[*]}" "$WORKER" "$RT_CMD"
  fi
  exit 0
fi

if (( !PUSH_ONLY )); then
  "${BUILD_CMD[@]}"
fi

if (( SHOULD_PUSH )); then
  echo "[build_engine] Streaming image $IMAGE from Head to Worker ($WORKER) via $RT_CMD..."
  "$RT_CMD" save "$IMAGE" | ssh "${SSH_OPTS[@]}" -- "$WORKER" "$RT_CMD" load
  echo "[build_engine] Image $IMAGE loaded on $WORKER."
fi
