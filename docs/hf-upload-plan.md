# HuggingFace Weight Packaging & Resumable Upload Runbook

Maintainer runbook for staging, verifying, and uploading the plug-and-play Direct-FP8 weight pack (`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`, `336` files, `178.28 GiB`) over bandwidth-constrained links with resumable checkpoints and SHA-256 verification.

> **Safety guard:** Never run a live upload without explicit owner approval, and never pass `HF_TOKEN` on CLI flags or commit credentials to git.

---

## 1. Live Package Inventory (`336` Files, `178.28 GiB`)

Keeping the `189.1 GiB` official Engram N-gram tables external (downloaded directly from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) avoids duplicating unmodified upstream shards while shipping pre-built TP2 `rank-cache/` files so operators need **zero offline build step**.

| Repo Subpath | Files | Contents | On-Disk Size | Upload Priority |
|---|---:|---|---:|---:|
| `README.md` | `1` | Model card (`docs/HF_MODEL_CARD.md`) | `< 32 KiB` | `10` (first) |
| `tables/` | `2` | `pw_fp8_tables.bin` (`13,328 B`, E-Means 4-bit LUT `0a51fc71…`) + `pw_v3_tables.bin` (`16,384 B`, K=5 shared LUT `18f891cf…`) | `~29 KiB` | `20` |
| `kit/` | `225` | `dsv41_token_map.json`, `1M` RoPE tables, AOT/CUDA `sm_121` cubins, `vision/gate_bias_vl.safetensors`, `LICENSES/` | `0.62 GiB` | `30` |
| `adapters/` | `9` | Native `1214` loop adapter (`adapters/sushi-dsv41-loop-v1/`, `~135.1 MiB` FP32) + `LiteTree-DSpark` (`adapters/litetree_dspark_v1.bin` + `.json`, `457.7 KiB`) | `0.13 GiB` | `40` |
| `dense-overlay/` | `21` | `model-vision.safetensors` (`925.6 MiB`), `config.json`, `quantization_config.json`, tokenizer, TensorFold `chat_template.jinja`, `LICENSE`, `encoding/` | `0.97 GiB` | `50` |
| `rank-cache/` | `2` | Pre-built, stripped TP2 TensorFold EXL3 rank caches (`rank0of2-*.bin`, `rank1of2-*.bin`; `12.98 GiB`/rank) | `25.96 GiB` | `55` |
| `tfpw/` (Rank 0) | `37` | 37 Direct-FP8 shards (`layer_00..19,23..39.rank0.fp8.tffpw`) | `75.29 GiB` | `60` |
| `tfpw/` (Rank 1) | `37` | 37 Direct-FP8 shards (`layer_00..19,23..39.rank1.fp8.tffpw`) | `75.29 GiB` | `70` |
| `manifest.json`, `SHA256SUMS.txt` | `2` | Full package checksum manifest (committed **last** so partial uploads never advertise completion) | `< 140 KiB` | `95` (final) |
| **Total bundled** | **`336`** | **No Engram duplication** | **`178.28 GiB` (`191.42 GB`)** | — |
| *External (NOT uploaded)* | `2` | `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors` from `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `189.13 GiB` | External |

### Slow-Uplink Duration Estimates (`178.28 GiB` / `191.42 GB`)

Set `--rate-limit-mbps` slightly below your uplink ceiling so SSH and interactive traffic stay responsive:

| `--rate-limit-mbps` | Wire Rate | Estimated Duration |
|---:|---:|---:|
| `15 Mbps` | `1.88 MB/s` | `~28.4 h` |
| `20 Mbps` *(default)* | `2.50 MB/s` | `~21.3 h` |
| `30 Mbps` | `3.75 MB/s` | `~14.2 h` |
| `40 Mbps` | `5.00 MB/s` | `~10.6 h` |
| `50 Mbps` | `6.25 MB/s` | `~8.5 h` |

---

## 2. Pre-Flight Checklist

1. **Confirm target HF repository ID:** `mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8` (override via `--repo-id`).
2. **Confirm write-scoped HuggingFace token** is fetched from your secret manager into the child process environment only (never written to files, shell profiles, or CLI flags).
3. **Verify Python & `huggingface_hub`:**
   ```bash
   python3 --version
   python3 -c "import huggingface_hub; print(huggingface_hub.__version__)"
   ```
4. **Confirm `pw_fp8_tables.bin` is the Meta FAIR E-Means 4-bit LUT** (SHA-256 prefix `0a51fc71`) and `pw_v3_tables.bin` is the `K=5` shared-expert table (`18f891cf…`).

---

## 3. Step-by-Step Staging & Dry-Run (Zero Network)

### Step A — Zero-Copy Staging Tree (Symlinks)

`hf_manifest.py stage` builds a clean upload directory using symlinks (zero extra disk space) while automatically excluding `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors`, `.part`/`.tmp`/`.log` files, and secret files:

```bash
PACK_DIR="/srv/models/dsv41-1214-hf-pack"

python3 scripts/hf/hf_manifest.py stage \
  --stage-dir "$PACK_DIR" \
  --mode symlink \
  --model-card docs/HF_MODEL_CARD.md \
  --tfpw-dir /srv/models/dsv41-1214-tfpw \
  --tables-dir /srv/models/dsv41-1214-tables \
  --dense-dir /srv/models/dsv41-1214-dense-overlay \
  --rank-cache-dir /srv/models/dsv41-1214-rank-cache \
  --kit-dir /srv/models/dsv41-1214-kit \
  --adapter-dir /srv/models/sushi-dsv41-loop-v1 \
  --adapter-name sushi-dsv41-loop-v1 \
  --litetree-file /srv/models/litetree_dspark_v1.bin
```

### Step B — Build & Verify SHA-256 Manifest (`manifest.json` + `SHA256SUMS.txt`)

```bash
python3 scripts/hf/hf_manifest.py build \
  --stage-dir "$PACK_DIR" \
  --repo-id mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 \
  --require-complete-37l \
  --require-emeans-lut \
  --estimate-mbps 20

python3 scripts/hf/hf_manifest.py verify \
  --stage-dir "$PACK_DIR" \
  --strict
```

### Step C — Mandatory `--dry-run` Validation

Verify batch order, shard count, checkpoint path, and estimated hours with zero credentials or network activity:

```bash
./scripts/hf/hf_upload.sh \
  --stage-dir "$PACK_DIR" \
  --repo-id mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 \
  --checkpoint-file /srv/models/dsv41-upload.checkpoint.json \
  --rate-limit-mbps 20 \
  --private \
  --dry-run
```

Verify that:
- `pending_files` matches your staged count plus `manifest.json` and `SHA256SUMS.txt`.
- The **first** commit batch uploads `README.md`, then `tables/`, `kit/`, `adapters/`, `dense-overlay/`, `rank-cache/`, `tfpw/` Rank 0, `tfpw/` Rank 1.
- The **last** commit batch uploads `manifest.json` and `SHA256SUMS.txt`.
- Zero `model-00047-of-00048.safetensors` or `model-00048-of-00048.safetensors` entries appear in the plan.

---

## 4. Live Unattended Upload (Owner-Approved)

Run inside a persistent `tmux` session on the staging host. Pass `HF_TOKEN` **only** into the child process environment (never `export HF_TOKEN` globally and never pass `--token`):

```bash
tmux new -s hf-upload-dsv41
```

Inside `tmux`:

```bash
# Replace the subshell below with your secret manager lookup command
HF_TOKEN="$(secret-manager-read HF_WRITE_TOKEN)" \
  ./scripts/hf/hf_upload.sh \
    --stage-dir /srv/models/dsv41-1214-hf-pack \
    --repo-id mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 \
    --checkpoint-file /srv/models/dsv41-upload.checkpoint.json \
    --rate-limit-mbps 20 \
    --max-retries 12 \
    --private \
    2>&1 | tee -a /srv/models/dsv41-upload.log
```

### How Resumability & Throttling Work

- **Rate limiting:** When `--rate-limit-mbps > 0`, `hf_upload.sh` sets `HF_HUB_DISABLE_XET=1` so `huggingface_hub` streams via HTTP LFS through `ThrottledBinaryFile` (`TokenBucket`), capping wire bandwidth cleanly without slowing down pre-upload local SHA-256 checks.
- **Transient drops / HTTP 429 / 5xx:** `hf_upload.py` retries each batch with exponential backoff (`5 s → 300 s` ± 20% jitter) and persists checkpoint progress atomically (`tmp + fsync + os.replace`) after every commit.
- **Clean manual pause / restart:** Pressing `Ctrl-C` (`SIGINT`) or sending `SIGTERM` finishes the current commit cleanly and exits. Re-running the same command skips every file already recorded in `--checkpoint-file` (and verifies remote LFS SHA-256 OIDs via `list_repo_tree`).
- **Secret redaction:** Any `hf_*` or `Bearer` string inside transport exceptions is scrubbed to `hf_[REDACTED]` before printing or saving to the checkpoint JSON.

---

## 5. Post-Upload Verification

Verify every remote file's LFS SHA-256 and byte size against `manifest.json` without re-downloading `178.28 GiB`:

```bash
HF_TOKEN="$(secret-manager-read HF_READ_TOKEN)" python3 - << 'PY'
import json, os
from pathlib import Path
from huggingface_hub import HfApi

manifest = json.loads(Path("/srv/models/dsv41-1214-hf-pack/manifest.json").read_text())
api = HfApi(token=os.environ["HF_TOKEN"])
tree = {
    e.path: (getattr(e.lfs, "sha256", None) if getattr(e, "lfs", None) else getattr(e, "blob_id", None), e.size)
    for e in api.list_repo_tree("mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8", recursive=True)
    if getattr(e, "path", None)
}
missing, mismatch = [], []
for entry in manifest["files"]:
    p, sz, sha = entry["path"], entry["size_bytes"], entry["sha256"]
    if p not in tree:
        missing.append(p)
    else:
        rem_oid, rem_sz = tree[p]
        if rem_sz != sz or (sz > 5_000_000 and rem_oid != sha):
            mismatch.append((p, rem_sz, sz, rem_oid, sha))
print(f"Checked {len(manifest['files'])} files: missing={len(missing)}, mismatch={len(mismatch)}")
assert not missing and not mismatch, f"missing={missing[:5]} mismatch={mismatch[:5]}"
PY
```
