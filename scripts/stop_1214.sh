#!/usr/bin/env bash
# Cleanly stop DeepSeek-V4.1-Flash-1214 containers on both DGX Sparks (Podman default, Docker optional, shell-agnostic SSH).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
  echo "Missing $CFG" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CFG"

posix_quote() {
  local s="$1"
  printf "'%s'" "${s//\'/\'\"\'\"\'}"
}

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
  echo "Unsupported runtime: $REQ_RUNTIME" >&2
  exit 2
fi

RT_CMD="${CONTAINER_CMD:-${DOCKER_CMD:-$RT_FLAVOR}}"
if [[ -n "$RUNTIME_OVERRIDE" ]]; then
  RT_CMD="$RT_FLAVOR"
fi

REMOTE_SCRIPT="set -eu
$(posix_quote "$RT_CMD") rm -f $(posix_quote "$CONTAINER_NAME") </dev/null >/dev/null 2>&1 || true
"

if (( DRY_RUN )); then
  echo "# Runtime: $RT_FLAVOR ($RT_CMD)"
  echo "# Head: $(posix_quote "$RT_CMD") rm -f $(posix_quote "$CONTAINER_NAME")"
  echo "# Worker ($WORKER) POSIX /bin/sh stdin:"
  printf '%s' "$REMOTE_SCRIPT"
  exit 0
fi

echo "[stop_1214] Stopping $CONTAINER_NAME on head and worker ($WORKER) via $RT_CMD..."
"$RT_CMD" rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
ssh -o BatchMode=yes -T -- "$WORKER" /bin/sh <<< "$REMOTE_SCRIPT" || true
echo "[stop_1214] Done."
