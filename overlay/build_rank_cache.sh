#!/usr/bin/env bash
# Build TensorFold TP2 rank-cache files using Podman (default) or Docker (optional).
set -euo pipefail

RUNTIME="podman"
IMAGE="localhost/tensorfold-dsv41:v1214-spark-rc2.7"
MODEL_DIR=""
OUT_DIR=""
RANK="0"
WORLD="2"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runtime) RUNTIME="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    --world) WORLD="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 --model-dir DIR --out-dir DIR [--rank 0|1] [--world 2] [--runtime podman|docker|auto] [--image TAG] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MODEL_DIR" || -z "$OUT_DIR" ]]; then
  echo "Both --model-dir and --out-dir are required." >&2
  exit 2
fi
if [[ "$RANK" != "0" && "$RANK" != "1" ]]; then
  echo "--rank must be 0 or 1, got: $RANK" >&2
  exit 2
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

CMD=("$RUNTIME" run --rm --network none)
if [[ "$RUNTIME" == "podman" ]]; then
  CMD+=(--security-opt label=disable)
fi
CMD+=(
  -v "$MODEL_DIR:/model:ro"
  -v "$OUT_DIR:/out:rw"
  --entrypoint tf-dsv41-rank-cache
  "$IMAGE"
  /model /out "$RANK" "$WORLD"
)

if (( DRY_RUN )); then
  printf '[dry-run] '
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$OUT_DIR"
exec "${CMD[@]}"
