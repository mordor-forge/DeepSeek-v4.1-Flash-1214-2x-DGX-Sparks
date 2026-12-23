#!/usr/bin/env bash
# Cleanly stop DeepSeek-V4.1-Flash-1214 containers on both DGX Sparks (Podman default, Docker optional, shell-agnostic SSH).
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || realpath "${BASH_SOURCE[0]}" 2>/dev/null || printf '%s' "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
CFG="${CONFIG_ENV:-$SCRIPT_DIR/config.env}"
RUNTIME_OVERRIDE=""
CONTAINER_CMD_OVERRIDE=""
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
    --container-cmd)
      require_opt_arg "$#" "$1"
      CONTAINER_CMD_OVERRIDE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--config PATH] [--runtime podman|docker|auto] [--container-cmd PATH] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CFG" || ! -r "$CFG" ]]; then
  echo "Missing or unreadable config: $CFG" >&2
  exit 1
fi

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

declare -A CFG_MAP=()
load_env_file "$CFG" CFG_MAP

trim_var() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

posix_quote() {
  local s="$1"
  printf "'%s'" "${s//\'/\'\"\'\"\'}"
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
if [[ -n "$SSH_USER" ]]; then
  WORKER="${SSH_USER}@${WORKER_ADDR}"
else
  WORKER="$WORKER_ADDR"
fi
if [[ -z "$WORKER" || "$WORKER" =~ [[:space:]] ]]; then
  echo "ERROR: Invalid WORKER target: '$WORKER'" >&2
  exit 2
fi

CONTAINER_NAME="$(trim_var "${CFG_MAP[CONTAINER_NAME]:-tensorfold-dsv41-1214}")"
if [[ ! "$CONTAINER_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$ ]]; then
  echo "ERROR: Invalid CONTAINER_NAME '$CONTAINER_NAME' (must match ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$)" >&2
  exit 2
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

REMOTE_SCRIPT="set -eu
$(posix_quote "$RT_CMD") rm -f $(posix_quote "$CONTAINER_NAME") </dev/null
"

if (( DRY_RUN )); then
  echo "# Runtime: $RT_FLAVOR ($RT_CMD)"
  echo "# Head: $(posix_quote "$RT_CMD") rm -f $(posix_quote "$CONTAINER_NAME")"
  echo "# Worker ($WORKER) POSIX /bin/sh stdin:"
  printf '%s' "$REMOTE_SCRIPT"
  exit 0
fi

is_container_not_found() {
  local lower="${1,,}"
  if [[ "$lower" == *"command not found"* || "$lower" == *"permission denied"* || "$lower" == *"cannot connect"* || "$lower" == *"connection refused"* ]]; then
    return 1
  fi
  [[ "$lower" == *"no such container"* || "$lower" == *"no container with name or id"* || "$lower" == *"container not found"* || "$lower" == *"no containers found"* ]]
}

SSH_OPTS=(
  -o BatchMode=yes
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=3
  -o ConnectTimeout=10
  -T
)

echo "[stop_1214] Stopping $CONTAINER_NAME on head and worker ($WORKER) via $RT_CMD..."
FAIL=0

set +e
LOCAL_OUT="$("$RT_CMD" rm -f "$CONTAINER_NAME" 2>&1)"
LOCAL_RC=$?
set -e
if (( LOCAL_RC != 0 )); then
  if (( LOCAL_RC != 127 )) && is_container_not_found "$LOCAL_OUT"; then
    : # Already absent on Head
  else
    echo "[stop_1214] ERROR: Head stop failed (rc=$LOCAL_RC): $LOCAL_OUT" >&2
    FAIL=1
  fi
fi

set +e
REMOTE_OUT="$(ssh "${SSH_OPTS[@]}" -- "$WORKER" /bin/sh <<< "$REMOTE_SCRIPT" 2>&1)"
REMOTE_RC=$?
set -e
if (( REMOTE_RC != 0 )); then
  if (( REMOTE_RC != 255 && REMOTE_RC != 127 )) && is_container_not_found "$REMOTE_OUT"; then
    : # Already absent on Worker
  else
    echo "[stop_1214] ERROR: Worker ($WORKER) stop failed (rc=$REMOTE_RC): $REMOTE_OUT" >&2
    FAIL=1
  fi
fi

if (( FAIL != 0 )); then
  exit 1
fi
echo "[stop_1214] Done."
