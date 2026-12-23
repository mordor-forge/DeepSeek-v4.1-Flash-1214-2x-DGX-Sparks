---
name: deploy-2x-spark
description: Preflight, configure, build, and deploy DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark (Podman default, Docker optional). Use when running spark-setup doctor checks, generating scripts/config.env, staging weights and official Engram shards 47-48, building the pinned TensorFold v1214-spark-rc2.9 container, or starting and stopping the two-Spark server.
---

Deploy [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (**552B MoE**, `8B` active prefill / `16B` active decode, `40` base layers `L00–L39` where `D = 1` = `40L` base depth) across **two NVIDIA DGX Spark (GB10, `sm_121`, `128.00 GiB` Unified Memory Architecture [UMA] each, `256 GiB` cluster total)** over Dual-Rail 200 GbE RoCEv2 using TensorFold **`v1214-spark-rc2.9`**.

> **Direct-FP8 (`-FP8`) naming & memory closure:** The weight pack [`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`](https://huggingface.co/mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8) is named `-FP8` because Blackwell Tensor Cores execute **Direct-FP8 (`E4M3`) compute** directly from custom quantized codebooks — **not** dense 8-bit FP8 weight storage. Active GPU-resident weights (`~84.5 GiB`/Spark, `~2.63 bpw` effective overall across `552B` resident parameters) combine **37 MoE layers in `2.56 bpw TFQ3` (TensorFold 3-bit-class codebook) Direct-FP8** (`75.29 GiB`/rank) with **`EXL3` dense/attention/head + `L20–L22` layers** (`~9.2 GiB`/rank active GPU memory loaded from `12.98 GiB`/rank pre-built `rank-cache/` files). The **`189.1 GiB`/node** official Engram N-gram lookup tables (`deepseek-ai/DeepSeek-V4.1-Flash-1214` shards `47–48`) are **NVMe-streamed** (never allocated in UMA), and the **`128 GiB`/node** NVMe Spill v2 cache is NVMe-backed.
>
> **Exact `128.00 GiB` per-node UMA closure (`v1214-spark-rc2.5`, `1M` ctx, `1.5M` MLA KV pool, with `ENGINE_NCCL_TRIM=1` + `ENGINE_MALLOC_TUNING=1` + 2-GPU Data-Parallel ViT `TF_DS_VISION_DP2=1`):** `6.31 GiB` HW-reserved + `94.46 GiB` symmetric non-ViT TensorFold CUDA startup (`84.50` resident weights + `1.30` `1.5M`-token MLA KV pool + `5.20` activation arena + `3.46` non-ViT CUDA runtime/graphs/MTP/staging) + `1.65 GiB` 32-layer ViT tower & staging on both ranks (`= 96.11 GiB`/rank symmetric CUDA w/ DP2; `0.00 GiB` on Rank 1 when `TF_DS_VISION_DP2=0`) + `7.55 GiB` (Rank 0) / `8.52 GiB` (Rank 1) Linux OS/host & trimmed NCCL shmem (`244 MiB`) + **`18.03 GiB` (Rank 0) / `17.06 GiB` (Rank 1) clean idle `MemAvailable`** = **`128.00 GiB` exact** (peak worst-case `11.51 / 11.00 GiB` Rank 0 / Rank 1 after full 17-suite stress incl. `4× 36.2K` KV slab + `128K` prefill + `17× 1080p` DP2 Vision — `2.2×` the `5.0 GiB` safety floor, `+6.0 GiB` headroom; with 18 `rc2.5` flags OFF [`DP2=0`], clean idle is `17.91 / 18.71 GiB`).

## Prerequisites

- **Repository (clone on Head Spark / Rank 0 only):** `https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git` (Apache-2.0; weights under MIT + Apache-2.0 per `NOTICE`).
- **Hardware & Fabric:** Two NVIDIA DGX Spark (GB10 `sm_121`, `128.00 GiB` UMA each) linked via direct-attach 200 GbE ConnectX-7 RoCEv2 (dual-rail recommended, `MTU >= 4200`, IPv4 `GID 3`), with passwordless OpenSSH from Head Spark (Rank 0) to Worker Spark (Rank 1).
- **Host Software (both Sparks):** NVIDIA DGX OS (Ubuntu 24.04 ARM64) with NVIDIA driver `>= 580` + CUDA `13.0+`, Python `3.10+`, rootless `podman` + NVIDIA Container Toolkit CDI (default) OR `docker` + NVIDIA Container Toolkit (user in `docker` group), `hf` / `huggingface-cli`, and internet access during Step 4 image builds.
- **NVMe Storage:** Steady-state rank-split footprint is **`~407.1 GiB`/node** (`90.0` rank weights/cache/overlay/kit/adapters + `189.1` NVMe-streamed Engram + `128.0` NVMe Spill v2 cap; plan `~425 GiB`/node free with container image). If downloading the full `178.28 GiB` 2-rank HF pack to Head Spark before syncing Rank 1 and pruning Rank 1 shards from Head, allow **`~495 GiB`** peak on Head with spill (`~367 GiB` before spill fills).

## Safety Guardrails

Apply every guardrail on every run:

1. **Read-only `doctor` first.** Start with `./scripts/spark-setup doctor --json` before proposing fixes, staging files, or launching containers.
2. **Explicit user confirmation before any host mutation.** Present exact commands and get explicit user approval before modifying desktop/systemd targets (`multi-user.target`), network IPs/MTUs, GPU clock locks (`nvidia-smi -lgc`), SSH keys (`authorized_keys`), `RLIMIT_MEMLOCK` limits, or stopping an active inference service.
3. **Trusted images and audited fork tags only.** Build locally from the pinned TensorFold fork tag (`./scripts/spark-setup build-engine`, pinned to `Gdetrane/TensorFold` `v1214-spark-rc2.9`) or verify a user-approved image tag/digest. Refuse untrusted third-party container images.
4. **Secret hygiene.** Authenticate HuggingFace through `HF_TOKEN` or `hf auth login` and keep API keys in `API_KEY_FILE` (`$HOME/.local/state/dsv41-1214/api-key`, `chmod 600`; auto-generated on first `start` if absent and bind-mounted read-only to `/run/secrets/tensorfold-api-key`). Keep tokens and keys out of CLI arguments, `scripts/config.env`, and logs.
5. **Model and adapter compatibility.** Keep experimental adaptive looping (`D = 1 / 2 / 3` & adaptive `40L↔52L` `@auto`) disabled unless the user explicitly opts in with the bundled native `1214` adapter (`adapters/sushi-dsv41-loop-v1`). Reject any adapter trained on the earlier `1017` DeepSeek-V4.1-Flash checkpoint revision.

## Deployment Procedure

### Step 0: Clone the recipe on Head Spark (Rank 0)

```bash
git clone https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks
```

### Step 1: Run read-only preflight (`doctor`)

Run on the Head Spark (Podman is the default runtime; pass `--runtime docker` only if the user prefers Docker):

```bash
./scripts/spark-setup doctor --json
```

Pass `--worker user@<worker-roce-ip> --master-ip <head-roce-ip>` if `scripts/config.env` does not exist yet, or `--skip-worker` to inspect only the local node.

- Exit `0`: all blocking checks passed.
- Exit `1`: one or more `FAIL` checks found. Summarize each failure with its `remediation` command and ask the user for confirmation before executing any host fix.
- Exit `3` (with `--strict`): warnings present; review with the user before proceeding.

**Done when:** every `FAIL` check is resolved and confirmed by a clean re-run (or explicitly waived by the user).

### Step 2: Generate `scripts/config.env`

Preview first with `--dry-run`, confirm settings with the user, then write `scripts/config.env` (replace the RFC 5737 example IPs `198.51.100.10`/`11` with your two Sparks' direct-attach RoCEv2 IPv4 addresses):

```bash
./scripts/spark-setup wizard --non-interactive \
  --master-ip 198.51.100.10 \
  --worker-ip 198.51.100.11 \
  --ssh-user <user> \
  --runtime podman \
  --dry-run
```

Re-run without `--dry-run` (or run interactive `./scripts/spark-setup wizard`) after confirmation.

Optional flags (only when explicitly requested by the user):
- `--runtime docker`: switch from Podman default to Docker + NVIDIA Container Toolkit.
- `--hf-repo <org/repo>`: override the live quantized weight pack repo ID (defaults to `mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`).
- `--litetree-path <path>`: opt in to `LiteTree-DSpark` (optional `457.7 KiB` BF16 speculative tree rescorer at `adapters/litetree_dspark_v1.bin`; must exist at the same host path on both Sparks).
- `--experimental-looping --loop-depth 2|3 --loop-adapter-dir <path>`: opt in to adaptive 3-depth looping (`D = 1 / 2 / 3` & adaptive `40L↔52L` `@auto`) using the bundled `adapters/sushi-dsv41-loop-v1/` (must exist at the same host path on both Sparks).
- `--spill-gib 512`: on `4 TB` DGX Sparks, raise the 3FS-inspired chunk-slab NVMe KV spill cap from `128` to `512 GiB` for multi-day cache retention (lazy `20 KiB` day-0 disk; ONLY enable `512 GiB` when `TF_DS_SPILL_CHUNK_ENGINE=1`).
- `--enable-carveout`: opt in to optional GB10 display-memory carveout reclaim (`TF_CUDA_CARVEOUT=1`, reclaiming `~1.75 GiB` UMA on headless hosts; not required for `v1214-spark-rc2.9`, which already leaves `18.03 / 17.06 GiB` clean idle UMA per Spark with `TF_DS_VISION_DP2=1`).

**Done when:** `scripts/config.env` exists and validates cleanly.

### Step 3: Stage weights and official Engram shards (`47-48`) — Zero Offline Rank-Cache Build

Print the exact staging checklist (note: **zero offline rank-cache build** is needed because `rank-cache/` ships pre-built, though the container image is still compiled from source in Step 4):

```bash
./scripts/spark-setup download-plan
```

Concrete download, checksum verification, and Rank-1 `rsync` sequence (adjust base path `/srv/models` to match `scripts/config.env`):

```bash
# 1. Download live 338-file pack (178.28 GiB) & verify top-level SHA256SUMS.txt (336/336 payload files)
hf download mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 --local-dir /srv/models/dsv41-1214-hf-pack
(cd /srv/models/dsv41-1214-hf-pack && sha256sum --check SHA256SUMS.txt)

# 2. Download external NVMe-streamed Engram shards 47-48 (189.1 GiB) from upstream DeepSeek
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json \
  --local-dir /srv/models/dsv41-1214-engram

# 3. Wire Head Spark (Rank 0) directories (run the ln -sfn commands printed by download-plan)
# 4. Sync Rank 1 artifacts to Worker Spark over 200 GbE RoCEv2 (replace user@<worker-roce-ip>)
rsync -avP /srv/models/dsv41-1214-hf-pack/tfpw/*rank1*.fp8.tffpw user@<worker-roce-ip>:/srv/models/dsv41-1214-tfpw/
rsync -avP /srv/models/dsv41-1214-hf-pack/rank-cache/rank1of2-*.bin user@<worker-roce-ip>:/srv/models/dsv41-1214-rank-cache/
rsync -avP /srv/models/dsv41-1214-hf-pack/dense-overlay/ user@<worker-roce-ip>:/srv/models/dsv41-1214-dense-overlay/
rsync -avP /srv/models/dsv41-1214-hf-pack/tables/ user@<worker-roce-ip>:/srv/models/dsv41-1214-tables/
rsync -avP /srv/models/dsv41-1214-hf-pack/kit/ user@<worker-roce-ip>:/srv/models/dsv41-1214-kit/
rsync -avP /srv/models/dsv41-1214-engram/ user@<worker-roce-ip>:/srv/models/dsv41-1214-engram/
# Optional: sync adapters/ if enabling LiteTree-DSpark or adaptive looping
```

Confirm both nodes hold:
- `tfpw/`: `75.29 GiB` Rank 0 shards on Head; `75.29 GiB` Rank 1 shards on Worker.
- `rank-cache/`: `12.98 GiB` pre-built `rank0of2-*.bin` on Head; `12.98 GiB` `rank1of2-*.bin` on Worker.
- `dense-overlay/` (`0.97 GiB`: `model-vision.safetensors`, config, tokenizer, `chat_template.jinja`, `encoding/` — must include `model-vision.safetensors` on BOTH nodes for 2-GPU Vision DP2 `TF_DS_VISION_DP2=1`), `tables/` (`~29 KiB`: Direct-FP8 lookup tables), `kit/` (`0.62 GiB`: `sm_121` cubins, `1M` RoPE tables, Engram token map, vision biases, licenses), and optional `adapters/` (`0.13 GiB`) on both nodes.
- Official NVMe-streamed Engram shards `47–48` (`189.1 GiB`) on both nodes.

*(Optional — only if rebuilding custom rank caches from scratch instead of using pre-built `rank-cache/`):*

```bash
./overlay/build_rank_cache.sh --runtime podman --model-dir <model-dir> --out-dir <rank-cache-dir> --rank 0 --dry-run
```

**Done when:** top-level `SHA256SUMS.txt` passes (`336/336`) and both Sparks have their rank artifacts staged.

### Step 4: Build or verify the TensorFold `v1214-spark-rc2.9` container image

Preview the build command pinned to the audited TensorFold fork tag (`v1214-spark-rc2.9`):

```bash
./scripts/spark-setup build-engine --dry-run
```

Obtain user confirmation before building (compiling CUDA/Zig kernels uses significant CPU/RAM and takes several minutes; never build while an active LLM is consuming UMA memory on the same Spark):

```bash
./scripts/spark-setup build-engine
# Stream the identical built image tag to Worker Spark (replace `podman` with `docker` for Docker):
podman save localhost/tensorfold-dsv41:v1214-spark-rc2.9 | ssh user@198.51.100.11 podman load
```

Verify the identical image tag (`localhost/tensorfold-dsv41:v1214-spark-rc2.9`) is present on both Head and Worker Sparks so both ranks run the exact same binary.

**Done when:** the identical tagged image exists on both Head and Worker Sparks.

### Step 5: Dry-run, launch, and smoke-test `/health` and `/v1/chat/completions`

Inspect the exact Rank 0 and Rank 1 commands first (confirming symmetric `TF_DS_SPILL_MIN_TOKENS=4096` + `--spill-min-tokens 4096`, `API_KEY_FILE` mount, and `v1214-spark-rc2.9` env defaults including `TF_DS_SPILL_CHUNK_ENGINE=1`, `TF_DS_TFQ3_FP8_GU_OPT=1`, `TF_DS_GRAMMAR_SPEC=1`, `TF_DS_GRAMMAR_SPEC_PRUNE=1`, `TF_SERVER_DSML_HOLD_MAX_BYTES=131072`, `TF_SERVER_SSE_DATA_KEEPALIVE_S=15`, and `TF_DS_REP_GUARD=1`):

```bash
./scripts/spark-setup start --dry-run
```

Confirm with the user (especially if `doctor` reported an existing server on port `8888`), then launch and verify health + a 1-shot completion (passing the bearer token read from `API_KEY_FILE` if auth is enabled):

```bash
./scripts/spark-setup start
./scripts/spark-setup status --json
curl -sf http://127.0.0.1:8888/health
API_KEY="$(cat "${API_KEY_FILE:-$HOME/.local/state/dsv41-1214/api-key}")"
curl -sf http://127.0.0.1:8888/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"Reply OK."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

**Done when:** `status --json` reports `"health_ok": true`, both Rank 0 and Rank 1 containers (`tensorfold-dsv41-1214`) are running, and the smoke completion succeeds.

### Step 6: Clean teardown

```bash
./scripts/spark-setup stop
```

**Done when:** `tensorfold-dsv41-1214` is removed on both Head and Worker Sparks.

## DGX Spark Gotchas Reference

- **Worker login shell (`zsh` / `fish` / `bash`):** `spark-setup` and `scripts/{start,stop}_1214.sh` stream pure POSIX `/bin/sh` scripts over SSH stdin (`ssh -T <worker> /bin/sh`), avoiding shell-quoting failures on `zsh` or `fish`.
- **Podman 4.9.x vs CDI `0.7.0+`:** Ubuntu 24.04's stock Podman 4.9.3 cannot parse NVIDIA Container Toolkit CDI `>= 0.7.0` specs. `doctor` detects this; resolve by upgrading Podman, configuring a CDI `0.6.0`-compatible spec via `--cdi-device`, or switching to `--runtime docker`.
- **Overlay-SSH `RLIMIT_MEMLOCK` cap:** Some SSH wrappers (such as Tailscale SSH) inherit an `8 MiB` memlock limit, causing rootless Podman RDMA/NCCL to fail. Launch from OpenSSH or a systemd unit with `LimitMEMLOCK=infinity`.
- **ConnectX-7 hot-plug degradation:** Hot-plugging the 200G QSFP DAC can wedge link rate near `13 Gb/s`. Cold-reseat and reboot both Sparks together if `network.roce_hcas` reports degraded speed.
- **Volatile GPU clocks:** `nvidia-smi -lgc 0,2200` resets on reboot. Keep both Sparks locked to identical caps for TP=2 consistency.
- **Contended `bs=4` prefill fallback:** Default `PREFILL_INTERLEAVE_CHUNK=1024` / `PREFILL_INTERLEAVE_MS=50` was verified on a live `2× DGX Spark` `read1(4096)` direct micro-benchmark (`bs=4`, `3 × 240`-tok `40L` `D=1` decodes + `12,227`-tok prefill, `2200 MHz` GPU lock, `n=2`, `666` intervals: `worst-stream overlap p95 = 386.7 ms`, `abs max = 422.5 ms`, `0/666 >= 500 ms`). Drop to `512` / `100` for heavy `bs=4` `D=2`/`D=3` or sustained `>12.2K` contended prefills if live ITL `p95 >= 500 ms`.
