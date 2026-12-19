#!/usr/bin/env bash
# Resumable, bandwidth-throttled HuggingFace weight upload launcher.
#
# Designed for unattended weekend runs over slow residential uplinks
# (15-50 Mbps). Verifies local SHA-256 manifest before launching hf_upload.py,
# supports --dry-run with zero network calls, and never exposes tokens in CLI
# args, command history, or logs.
#
# Usage:
#   # Dry-run verification (no token or network needed):
#   ./scripts/hf/hf_upload.sh --stage-dir /srv/models/hf-pack \
#     --repo-id mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 \
#     --rate-limit-mbps 20 --private --dry-run
#
#   # Live unattended run (provide HF_TOKEN in child env only, never export globally):
#   HF_TOKEN="$(your-secret-manager-get-hf-token)" \
#     ./scripts/hf/hf_upload.sh --stage-dir /srv/models/hf-pack \
#     --repo-id mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 \
#     --rate-limit-mbps 20 --private
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STAGE_DIR=""
REPO_ID=""
REVISION="main"
RATE_LIMIT_MBPS="20"
CHECKPOINT_FILE=""
MANIFEST_FILE=""
PRIVATE_FLAG=0
DRY_RUN=0
SKIP_VERIFY=0
BUILD_MANIFEST=0
MAX_RETRIES="10"
TOKEN_ENV="HF_TOKEN"
EXTRA_ARGS=()

usage() {
  cat << 'EOF'
Usage: hf_upload.sh --stage-dir DIR --repo-id ORG/REPO [options]

Options:
  --stage-dir DIR           Directory containing staged HF weights & manifest
  --repo-id ORG/REPO        Target HuggingFace model repository ID
  --revision BRANCH         Target branch/revision (default: main)
  --rate-limit-mbps FLOAT   Upload cap in Mbps (0 = uncapped, default: 20)
  --checkpoint-file FILE    Resumable JSON checkpoint path
  --manifest FILE           Path to manifest.json (default: <stage-dir>/manifest.json)
  --build-manifest          Generate manifest.json + SHA256SUMS.txt before uploading
  --skip-verify             Skip pre-upload local SHA-256 verification
  --private                 Create/keep target HF repo private until launch
  --max-retries N           Retry attempts per commit batch (default: 10)
  --token-env VAR           Environment variable carrying HF token (default: HF_TOKEN)
  --include-group GROUP     Restrict upload to a specific group (repeatable)
  --dry-run                 Validate & print upload plan without calling HuggingFace
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage-dir)
      STAGE_DIR="${2:?missing value for --stage-dir}"
      shift 2
      ;;
    --repo-id)
      REPO_ID="${2:?missing value for --repo-id}"
      shift 2
      ;;
    --revision)
      REVISION="${2:?missing value for --revision}"
      shift 2
      ;;
    --rate-limit-mbps)
      RATE_LIMIT_MBPS="${2:?missing value for --rate-limit-mbps}"
      shift 2
      ;;
    --checkpoint-file)
      CHECKPOINT_FILE="${2:?missing value for --checkpoint-file}"
      shift 2
      ;;
    --manifest)
      MANIFEST_FILE="${2:?missing value for --manifest}"
      shift 2
      ;;
    --build-manifest)
      BUILD_MANIFEST=1
      shift
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      shift
      ;;
    --private)
      PRIVATE_FLAG=1
      shift
      ;;
    --max-retries)
      MAX_RETRIES="${2:?missing value for --max-retries}"
      shift 2
      ;;
    --token-env)
      TOKEN_ENV="${2:?missing value for --token-env}"
      shift 2
      ;;
    --include-group)
      EXTRA_ARGS+=(--include-group "${2:?missing value for --include-group}")
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --token|--hf-token|--api-key)
      echo "ERROR: Passing raw tokens via CLI flags is forbidden. Use environment variable HF_TOKEN." >&2
      exit 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$STAGE_DIR" || -z "$REPO_ID" ]]; then
  echo "ERROR: --stage-dir and --repo-id are required." >&2
  usage >&2
  exit 2
fi

if [[ ! -d "$STAGE_DIR" ]]; then
  echo "ERROR: Staging directory does not exist: $STAGE_DIR" >&2
  exit 2
fi

if [[ "$BUILD_MANIFEST" -eq 1 ]]; then
  echo "[hf_upload.sh] Building manifest.json and SHA256SUMS.txt in $STAGE_DIR..." >&2
  python3 "$SCRIPT_DIR/hf_manifest.py" build \
    --stage-dir "$STAGE_DIR" \
    --repo-id "$REPO_ID" \
    --estimate-mbps "$([[ "$RATE_LIMIT_MBPS" == "0" ]] && echo "50" || echo "$RATE_LIMIT_MBPS")" >&2
fi

if [[ "$SKIP_VERIFY" -eq 0 ]]; then
  echo "[hf_upload.sh] Verifying local SHA-256 manifest before upload..." >&2
  VERIFY_ARGS=(--stage-dir "$STAGE_DIR")
  if [[ -n "$MANIFEST_FILE" ]]; then
    VERIFY_ARGS+=(--manifest "$MANIFEST_FILE")
  fi
  python3 "$SCRIPT_DIR/hf_manifest.py" verify "${VERIFY_ARGS[@]}" >&2
fi

PY_ARGS=(
  "$SCRIPT_DIR/hf_upload.py"
  --stage-dir "$STAGE_DIR"
  --repo-id "$REPO_ID"
  --revision "$REVISION"
  --rate-limit-mbps "$RATE_LIMIT_MBPS"
  --max-retries "$MAX_RETRIES"
  --token-env "$TOKEN_ENV"
)

if [[ -n "$CHECKPOINT_FILE" ]]; then
  PY_ARGS+=(--checkpoint-file "$CHECKPOINT_FILE")
fi
if [[ -n "$MANIFEST_FILE" ]]; then
  PY_ARGS+=(--manifest "$MANIFEST_FILE")
fi
if [[ "$PRIVATE_FLAG" -eq 1 ]]; then
  PY_ARGS+=(--private)
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  PY_ARGS+=(--dry-run)
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  PY_ARGS+=("${EXTRA_ARGS[@]}")
fi

# When throttling is enabled, force HTTP LFS transport so Python's token bucket
# controls the exact wire rate rather than delegating to Rust Xet workers.
if [[ "$RATE_LIMIT_MBPS" != "0" && "$RATE_LIMIT_MBPS" != "0.0" ]]; then
  exec env HF_HUB_DISABLE_XET=1 python3 "${PY_ARGS[@]}"
else
  exec python3 "${PY_ARGS[@]}"
fi
