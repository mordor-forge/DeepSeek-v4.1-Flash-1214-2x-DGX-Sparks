#!/usr/bin/env bash
# Podman-default + Docker-optional engine image builder pinned to the audited TensorFold fork tag.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CFG="${CONFIG_ENV:-$REPO_DIR/scripts/config.env}"

RUNTIME="podman"
FORK_URL="https://github.com/Gdetrane/TensorFold.git"
FORK_TAG="v1214-spark-rc2.9"
IMAGE=""
IMAGE_EXPLICIT=0
CONTAINERFILE="$SCRIPT_DIR/Containerfile"
DRY_RUN=0

if [[ -f "$CFG" ]]; then
  # shellcheck disable=SC1090
  source "$CFG"
  RUNTIME="${CONTAINER_RUNTIME:-$RUNTIME}"
  FORK_URL="${TENSORFOLD_FORK_URL:-$FORK_URL}"
  FORK_TAG="${TENSORFOLD_FORK_TAG:-$FORK_TAG}"
  if [[ -n "${IMAGE:-}" ]]; then
    IMAGE_EXPLICIT=1
  fi
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runtime) RUNTIME="$2"; shift 2 ;;
    --fork-url) FORK_URL="$2"; shift 2 ;;
    --fork-tag) FORK_TAG="$2"; shift 2 ;;
    --image) IMAGE="$2"; IMAGE_EXPLICIT=1; shift 2 ;;
    --containerfile) CONTAINERFILE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--runtime podman|docker|auto] [--fork-url URL] [--fork-tag TAG] [--image TAG] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$IMAGE_EXPLICIT" == "0" || -z "$IMAGE" ]]; then
  IMAGE="localhost/tensorfold-dsv41:${FORK_TAG}"
fi

if [[ "$RUNTIME" == "auto" ]]; then
  if command -v podman >/dev/null 2>&1; then
    RUNTIME="podman"
  elif command -v docker >/dev/null 2>&1; then
    RUNTIME="docker"
  else
    RUNTIME="podman"
  fi
fi

if [[ "$RUNTIME" != "podman" && "$RUNTIME" != "docker" ]]; then
  echo "Unsupported runtime: $RUNTIME (expected podman, docker, or auto)" >&2
  exit 2
fi

BUILD_CMD=(
  "$RUNTIME" build
  -f "$CONTAINERFILE"
  -t "$IMAGE"
  --build-arg "TENSORFOLD_FORK_URL=$FORK_URL"
  --build-arg "TENSORFOLD_FORK_TAG=$FORK_TAG"
  "$SCRIPT_DIR"
)

if (( DRY_RUN )); then
  printf '[dry-run] '
  printf '%q ' "${BUILD_CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${BUILD_CMD[@]}"
