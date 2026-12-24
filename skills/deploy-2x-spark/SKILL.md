---
name: deploy-2x-spark
description: Preflight, plan, configure, build, and deploy DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark (Podman default, Docker optional). Use when running spark-setup doctor drift checks, inspecting spark-setup plan, generating scripts/config.env, staging weights and official Engram shards 47-48, building and streaming the TensorFold v1214-spark-rc2.9 container to Worker, or starting and stopping the two-Spark server.
---

Deploy [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (**552B MoE**, `8B` active prefill / `16B` active decode, `40` base layers `L00–L39`, where loop depths `D = 1 / 2 / 3` execute `40L / 52L / 64L` layer visits) across **two NVIDIA DGX Spark (GB10, `sm_121`, `128.00 GiB` Unified Memory Architecture [UMA] each, `256 GiB` cluster total)** over Dual-Rail 200 GbE RoCEv2 using TensorFold **`v1214-spark-rc2.9`**.

> **Direct-FP8 (`-FP8`) naming & memory closure:** The weight pack [`mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`](https://huggingface.co/mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8) is named `-FP8` because Blackwell Tensor Cores execute **Direct-FP8 (`E4M3`) compute** directly from custom quantized codebooks — **not** dense 8-bit FP8 weight storage (`~514.1 GiB` for the `552B` MoE/dense parameters alone, or `~703.2 GiB` including Engram). Cluster-wide active GPU-resident weights total **`~169.0 GiB` across both Tensor Parallel 2 (TP2) ranks (`2 × ~84.5 GiB`/Spark)** covering **`~552B` cluster-wide resident parameters (`~276B`/Spark) = `~2.63 bpw` effective overall** (`169.0 × 2^30 × 8 / 552×10^9 = 2.630 bpw`): **37 MoE layers in `2.566 bpw` (`~2.56 bpw`) `TFQ3` (TensorFold 3-bit-class codebook) Direct-FP8** (`150.59 GiB` cluster / `75.29 GiB`/rank across `504.12B` parameters) paired with **`EXL3` dense/attention/head + `L20–L22` layers** (`~18.4 GiB` cluster / `~9.2 GiB`/rank active GPU memory loaded from `12.98 GiB`/rank pre-built `rank-cache/` files). The **`189.12 GiB`/node** official Engram N-gram lookup tables (`deepseek-ai/DeepSeek-V4.1-Flash-1214` shards `47–48`) are **NVMe-streamed** (never allocated in UMA), and the **`128 GiB`/node** NVMe Spill v2 cache is NVMe-backed.
>
> **Exact `128.00 GiB` per-node UMA closure (`1M` ctx, default `4.19M` MLA KV pool, `3 GiB` RAM prefix cache, `ENGINE_NCCL_TRIM=1` + `ENGINE_MALLOC_TUNING=1` + 2-GPU Data-Parallel ViT `TF_DS_VISION_DP2=1`):** `6.31 GiB` HW-reserved + `96.62 GiB` symmetric non-ViT TensorFold CUDA startup (`84.50` resident weights + `3.48` `4.19M`-token MLA KV pool [`3,560 MiB` exact] + `5.20` activation arena + `3.44` non-ViT CUDA runtime/graphs/MTP/staging) + `1.65 GiB` 32-layer ViT tower & staging on both ranks (`= 98.27 GiB`/rank symmetric CUDA w/ DP2; `0.00 GiB` on Rank 1 when `TF_DS_VISION_DP2=0`) + `7.31 GiB` (Head) / `8.15 GiB` (Worker) Linux OS/host & trimmed NCCL shmem (`244 MiB`) + **`16.11 GiB` (Head) / `15.27 GiB` (Worker) clean idle `MemAvailable`** = **`128.00 GiB` exact** (`PROMPT_CACHE_GIB=3` sits `~0.97 GiB` below TensorFold's `3.97 GiB` post-reserve cap at `4.19M`). Lowering `KV_POOL_TOKENS` to the historical `1.57M` (`1,572,864`) certification baseline reclaims `2,225 MiB` (`2.17 GiB`)/rank (`96.11 GiB` rounded CUDA, **`18.03 / 17.06 GiB`** clean idle w/ DP2, or `17.91 / 18.71 GiB` with `TF_DS_VISION_DP2=0`) and allows `PROMPT_CACHE_GIB=4`; on that `1.57M` / `4 GiB` baseline, lowest observed `MemAvailable` under peak multi-stream load was **`11.51 / 11.00 GiB` (Head / Worker)** across concurrent `4× 36.2K`-token KV-slab, `128K` cold prefill, and `17× 1080p` 2-GPU Vision workloads, and **`10.21 / 10.13 GiB` (Head / Worker)** after a `73.2`-minute 4-agent multi-turn soak reaching `505.3K` live context (`> 2.0×` the `5.0 GiB` safety floor).

## Prerequisites & Certified Baseline

Single source of truth: [`manifests/certified-v1214-spark-rc2.9.json`](../../manifests/certified-v1214-spark-rc2.9.json) (loaded automatically by `doctor` and `plan`).

- **Repository (clone on Head Spark / Rank 0 only):** `https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git` (Apache-2.0; weights under MIT + Apache-2.0 per `NOTICE`).
- **Hardware & Fabric:** Two NVIDIA DGX Spark (GB10 `sm_121`, `128.00 GiB` UMA each) linked via direct-attach 200 GbE ConnectX-7 RoCEv2 (dual-rail certified, single-rail non-blocking fallback; `MTU >= 4096` minimum recommended, **`4200` certified**; IPv4 `GID 3`), with passwordless OpenSSH from Head Spark (Rank 0) to Worker Spark (Rank 1).
- **Host Software (both Sparks):** Ubuntu `24.04` ARM64 / NVIDIA DGX OS `>= 7.2.0` (`Ubuntu 24.04.5 LTS`, `DGX OS 7.6.0`, kernel `7.0.0-1025-nvidia` certified; minimum kernel `>= 6.14.0`), NVIDIA driver **`>= 580`** (`580.178.04` certified) + CUDA **`>= 12.8`** minimum for `sm_121` (**`13.0` certified**), Python **`>= 3.10`** (`3.12.3` certified), `huggingface_hub >= 0.34` (`hf` CLI), rootless `podman` (`4.9.3` certified + NVIDIA Container Toolkit `1.20.1` + CDI spec `<= 0.6.0` on Podman `4.9.x`, or Podman `>= 5.0`) OR optional `docker` (`29.6.2` certified, user in `docker` group on both Sparks). Internet access is required on **Head Spark only** during Step 4 (`build-engine` streams the built image to Worker over SSH).
- **NVMe Storage:** Steady-state rank-split footprint is **`407.12 GiB`/node** (`90.0` rank weights/cache/overlay/kit/adapters + `189.12` NVMe-streamed Engram + `128.0` NVMe Spill v2 cap). Including the `~15.0 GiB` container image gives `422.12 GiB`/node (**plan `~425 GiB`/node** upfront minimum), **`~475 GiB`/node** (`472.12 GiB`) to fill all `128 GiB` spill above TensorFold's compiled `50 GiB` free-space floor, **`~525 GiB`/node** (`522.12 GiB`) with `SPILL_MIN_FREE_GIB=100`, and **`~910 GiB`/node** (`906.12 GiB`) for a `512 GiB` spill cap on `4 TB` Sparks with `SPILL_MIN_FREE_GIB=100`. Downloading the full `178.28 GiB` 2-rank HF pack to Head before syncing Rank 1 and pruning Rank-1-only files (`88.28 GiB`) requires **`510.4 GiB` exact (plan `~513 GiB`) peak on Head including container image** (`495.4 GiB` excluding image; `~367 GiB` before spill/image). Ensure `/srv/models` (or your chosen `--model-root`) exists and is user-writable on both Sparks.

## Safety Guardrails

Apply every guardrail on every run:

1. **Read-only `doctor` and `plan` first.** Run `./scripts/spark-setup doctor --json` before proposing host fixes, staging files, or launching containers, and preview changes with `./scripts/spark-setup plan --json` or `--dry-run`.
2. **Explicit user confirmation before any host mutation.** Present exact commands and obtain explicit user approval before modifying desktop/systemd targets (`sudo systemctl set-default multi-user.target && sudo systemctl isolate multi-user.target`, run over SSH/TTY), optional GB10 display-memory carveout reclaim (`~1.75 GiB` extra UMA via `--enable-carveout`), network IPs/MTUs, GPU clock locks (`sudo nvidia-smi -lgc 0,2200`), SSH keys (`authorized_keys`), `RLIMIT_MEMLOCK` limits, or stopping an active inference service.
3. **Trusted images and audited fork tags only.** Build locally from the pinned TensorFold fork tag (`./scripts/spark-setup build-engine`, pinned to `Gdetrane/TensorFold` `v1214-spark-rc2.9`, which compiles and audits 12 external `sm_121` fatbins — 11 mapped to `TF_DS_*_FATBIN` defaults in `engine/Containerfile` while `dsv41_dense3.fatbin` remains on disk for `TF_DS_DENSE_V4=0` fallback) or verify a user-approved image tag/digest. Refuse untrusted third-party container images.
4. **Secret hygiene.** Authenticate HuggingFace through `HF_TOKEN` or `hf auth login`. This recipe always mounts a `0600` `API_KEY_FILE` (`$HOME/.local/state/dsv41-1214/api-key`, auto-generated on first `start`), so **Bearer authentication is enabled by default on all `/v1/*`, `/tokenize`, and `/metrics` routes** (`GET /health` stays open). Pass credentials over stdin (`curl -K -`) or environment variables — keep tokens and keys out of CLI arguments, `scripts/config.env`, and logs.
5. **Model and adapter compatibility.** Keep experimental adaptive looping (`D = 1 / 2 / 3` [40/52/64 layer visits] & adaptive `40L↔52L` `@auto` mode) disabled unless the user explicitly opts in with the bundled native `1214` adapter (`adapters/sushi-dsv41-loop-v1`). Reject any adapter trained on the earlier `1017` DeepSeek-V4.1-Flash checkpoint revision.

## Deployment Procedure

All `sh` code blocks below are comment-free and run verbatim in interactive `bash`, `zsh`, and `fish`.

### Step 0: Clone the recipe on Head Spark (Rank 0)

```sh
git clone https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks
```

### Step 1: Run read-only preflight & certified-baseline drift check (`doctor`)

Run on the Head Spark (Podman is the default runtime; pass `--runtime docker` only if the user prefers Docker). On a fresh host before `scripts/config.env` exists, pass `--worker` and `--master-ip` (omit them once `scripts/config.env` is written; pass `--manifest <path|release-id>` to target another manifest, or `--skip-worker` to inspect only Head):

```sh
./scripts/spark-setup doctor --worker user@<worker-roce-ip> --master-ip <head-roce-ip> --json
```

- **Hard blockers (`FAIL`, exit `1`):** missing GPU/driver `<580`/CUDA `<12.8`, Podman `4.9.x` paired only with an incompatible CDI `>= 0.7.0` spec, broken SSH, insufficient NVMe/UMA, missing/unreadable `ENV_PROFILE` (`config.env_profile`), contradictory `CONTAINER_RUNTIME` + `CONTAINER_CMD`, `NVME_SPILL_GIB > 128` with `TF_DS_SPILL_CHUNK_ENGINE=0`, or Python `<3.10`. Summarize every `FAIL` with its `remediation` command and obtain user confirmation before running any host fix.
- **Non-blocking baseline drift (`INFO` / `WARN` in `certified_baseline` & `drift`; exit `0`, or exit `3` with `--strict`):** compares Head and Worker against `manifests/certified-v1214-spark-rc2.9.json` for OS/DGX OS (`7.6.0`), kernel, driver (`580.178.04`), CUDA (`13.0`), Podman `4.9.x` CDI spec `<= 0.6.0` compatibility, headless `multi-user.target` / GUI / optional GB10 display-memory carveout (`~1.75 GiB` extra UMA) guidance, RoCEv2 rails/MTU (`4200`)/GID `3`, `2200 MHz` GPU clock cap, `memlock`, Python (`3.12.3`), `huggingface_hub >= 0.34`, Head/Worker parity, and pre-build image presence (`runtime.engine_image`). Review warnings with the user before proceeding.

**Done when:** every `FAIL` check is resolved and confirmed by a clean re-run (or explicitly waived by the user).

### Step 2: Generate `scripts/config.env` and review `plan`

Preview `wizard` first with `--dry-run`, confirm settings with the user, then write `scripts/config.env` (replace the RFC 5737 example IPs `198.51.100.10`/`11` with your two Sparks' direct-attach RoCEv2 IPv4 addresses):

```sh
./scripts/spark-setup wizard --non-interactive \
  --master-ip 198.51.100.10 \
  --worker-ip 198.51.100.11 \
  --ssh-user <user> \
  --runtime podman \
  --dry-run
```

Re-run without `--dry-run` (or run interactive `./scripts/spark-setup wizard`) after confirmation, then inspect the full read-only deployment plan (fork/fatbin pin, mounts, `ENV_PROFILE` diff + `config.env` overrides, parameter tradeoffs, UMA/NVMe/RoCE budgets, and exact commands):

```sh
./scripts/spark-setup plan --json
```

Optional flags (only when explicitly requested by the user):
- `--runtime docker`: switch from Podman default to Docker + NVIDIA Container Toolkit.
- `--model-root <dir>`: override the default `/srv/models` base directory with a user-writable NVMe path on both Sparks.
- `--hf-repo <org/repo>`: override the live quantized weight pack repo ID (defaults to `mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8`).
- `--litetree-path <path>`: opt in to `LiteTree-DSpark` (optional `457.7 KiB` BF16 speculative tree rescorer at `adapters/litetree_dspark_v1.bin`; must exist at the same host path on both Sparks).
- `--experimental-looping --loop-depth 2|3 --loop-adapter-dir <path>`: opt in to adaptive 3-depth looping (`D = 1 / 2 / 3` & adaptive `40L↔52L` `@auto`) using the bundled `adapters/sushi-dsv41-loop-v1/` (must exist at the same host path on both Sparks).
- `--spill-gib 512 --spill-min-free-gib 100`: on `4 TB` DGX Sparks, raise the 3FS-inspired chunk-slab NVMe KV spill cap from `128` to `512 GiB` with a `100 GiB` free-space floor (lazy `20 KiB` day-0 disk; `NVME_SPILL_GIB > 128` is rejected if `TF_DS_SPILL_CHUNK_ENGINE=0`; set `--spill-gib 0` to cleanly disable NVMe spill and clear all 16 residual spill env vars).
- `--kv-pool 1572864 --prompt-cache-gib 4`: optionally revert from the default `4.19M` KV pool / `3 GiB` RAM cache (`16.11 / 15.27 GiB` clean idle UMA) to the historical `1.57M` / `4 GiB` preset (`18.03 / 17.06 GiB` clean idle UMA; `PROMPT_CACHE_GIB=4` requires `KV_POOL_TOKENS <= 3,145,728`).
- `--enable-carveout`: opt in to optional GB10 display-memory carveout reclaim (`TF_CUDA_CARVEOUT=1`, reclaiming `~1.75 GiB` UMA on headless hosts; not required for `v1214-spark-rc2.9`, which already leaves `16.11 / 15.27 GiB` clean idle UMA per Spark at the default `4.19M` KV pool [`18.03 / 17.06 GiB` at `1.57M`] with `TF_DS_VISION_DP2=1`).

Any additional `TF_*`, `NCCL_*`, or `MALLOC_*` keys added to `scripts/config.env` (for example `TF_DS_DENSE_V3="0"` or `TF_DS_REP_GUARD_MIN_TOKENS="256"`) override `ENV_PROFILE` cleanly in both `spark-setup` and `scripts/start_1214.sh`.

**Done when:** `scripts/config.env` exists, validates cleanly, and `plan --json` matches user intent.

### Step 3: Stage weights and official Engram shards (`47–48`) — Zero Offline Rank-Cache Build

Ensure `/srv/models` (or your configured `--model-root`) is user-writable on both Sparks. Preview the shell-agnostic staging checklist and turnkey `fetch` plan first (no offline rank-cache build is needed because `rank-cache/` ships pre-built):

```sh
./scripts/spark-setup download-plan
./scripts/spark-setup fetch --dry-run --sync-worker
```

After user confirmation, run turnkey staging (downloads the `338`-file pack + `189.12 GiB` official Engram shards `47–48`, verifies `SHA256SUMS.txt` `336/336`, wires Head Rank-0 symlinks, creates Worker directories, syncs real files via `rsync -aHL`, and runs `--checksum` verification):

```sh
./scripts/spark-setup fetch --sync-worker
```

Manual equivalent (adjust `/srv/models` and `user@<worker-roce-ip>` to match `scripts/config.env`):

1. Download the `338`-file pack (`178.28 GiB`) and verify `SHA256SUMS.txt` (`336/336` hashed payload files):
   ```sh
   hf download mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8 --local-dir /srv/models/dsv41-1214-hf-pack
   sh -c 'cd "$1" && sha256sum --check SHA256SUMS.txt' sh /srv/models/dsv41-1214-hf-pack
   ```

2. Download external NVMe-streamed Engram shards `47–48` (`189.12 GiB`) + index manifest from upstream DeepSeek:
   ```sh
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
     model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json \
     --local-dir /srv/models/dsv41-1214-engram
   ```

3. Wire Head Spark (Rank 0) directories (symlinking into the verified HF pack):
   ```sh
   mkdir -p /srv/models /srv/models/dsv41-1214-engram /srv/models/dsv41-1214-spill
   ln -sfn /srv/models/dsv41-1214-hf-pack/tfpw /srv/models/dsv41-1214-tfpw
   ln -sfn /srv/models/dsv41-1214-hf-pack/tables /srv/models/dsv41-1214-tables
   ln -sfn /srv/models/dsv41-1214-hf-pack/kit /srv/models/dsv41-1214-kit
   ln -sfn /srv/models/dsv41-1214-hf-pack/dense-overlay /srv/models/dsv41-1214-dense-overlay
   ln -sfn /srv/models/dsv41-1214-hf-pack/rank-cache /srv/models/dsv41-1214-rank-cache
   ```

4. Prepare Worker directories and sync Rank-1 real files directly from `/srv/models/dsv41-1214-hf-pack/` using `rsync -aHL` (dereferencing symlinks so Worker always receives self-contained files):
   ```sh
   ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=10 -T -- user@<worker-roce-ip> \
     mkdir -p /srv/models/dsv41-1214-tfpw /srv/models/dsv41-1214-tables /srv/models/dsv41-1214-rank-cache /srv/models/dsv41-1214-dense-overlay /srv/models/dsv41-1214-kit /srv/models/dsv41-1214-engram /srv/models/dsv41-1214-spill
   rsync -aHL --info=progress2 --include '*rank1*.fp8.tffpw' --exclude '*' /srv/models/dsv41-1214-hf-pack/tfpw/ user@<worker-roce-ip>:/srv/models/dsv41-1214-tfpw/
   rsync -aHL --info=progress2 --include 'rank1of2-*.bin' --exclude '*' /srv/models/dsv41-1214-hf-pack/rank-cache/ user@<worker-roce-ip>:/srv/models/dsv41-1214-rank-cache/
   rsync -aHL --info=progress2 /srv/models/dsv41-1214-hf-pack/dense-overlay/ user@<worker-roce-ip>:/srv/models/dsv41-1214-dense-overlay/
   rsync -aHL --info=progress2 /srv/models/dsv41-1214-hf-pack/tables/ user@<worker-roce-ip>:/srv/models/dsv41-1214-tables/
   rsync -aHL --info=progress2 /srv/models/dsv41-1214-hf-pack/kit/ user@<worker-roce-ip>:/srv/models/dsv41-1214-kit/
   rsync -aHL --info=progress2 /srv/models/dsv41-1214-engram/ user@<worker-roce-ip>:/srv/models/dsv41-1214-engram/
   ```

5. Verify Rank-1 copies on Worker (empty `--checksum --dry-run --itemize-changes` output confirms byte-identical files to verified Head; compare Engram SHA-256 digests on both Sparks):
   ```sh
   rsync -aHL --checksum --dry-run --itemize-changes --include '*rank1*.fp8.tffpw' --exclude '*' /srv/models/dsv41-1214-hf-pack/tfpw/ user@<worker-roce-ip>:/srv/models/dsv41-1214-tfpw/
   rsync -aHL --checksum --dry-run --itemize-changes --include 'rank1of2-*.bin' --exclude '*' /srv/models/dsv41-1214-hf-pack/rank-cache/ user@<worker-roce-ip>:/srv/models/dsv41-1214-rank-cache/
   rsync -aHL --checksum --dry-run --itemize-changes /srv/models/dsv41-1214-hf-pack/dense-overlay/ user@<worker-roce-ip>:/srv/models/dsv41-1214-dense-overlay/
   rsync -aHL --checksum --dry-run --itemize-changes /srv/models/dsv41-1214-hf-pack/tables/ user@<worker-roce-ip>:/srv/models/dsv41-1214-tables/
   rsync -aHL --checksum --dry-run --itemize-changes /srv/models/dsv41-1214-hf-pack/kit/ user@<worker-roce-ip>:/srv/models/dsv41-1214-kit/
   rsync -aHL --checksum --dry-run --itemize-changes /srv/models/dsv41-1214-engram/ user@<worker-roce-ip>:/srv/models/dsv41-1214-engram/
   ```

6. Optional: if enabling `LiteTree-DSpark` (`adapters/litetree_dspark_v1.bin`) or adaptive looping (`adapters/sushi-dsv41-loop-v1`), sync the HF pack's `adapters/` directory to the exact same host path on Worker:
   ```sh
   ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=10 -T -- user@<worker-roce-ip> mkdir -p /srv/models/dsv41-1214-hf-pack/adapters
   rsync -aHL --info=progress2 /srv/models/dsv41-1214-hf-pack/adapters/ user@<worker-roce-ip>:/srv/models/dsv41-1214-hf-pack/adapters/
   ```

7. Optional Head disk reclaim (`~88.28 GiB`): once Step 5 checksum verification passes on Worker, ask the user before pruning Rank-1-only files from Head (`/srv/models/dsv41-1214-hf-pack/tfpw/*rank1*.fp8.tffpw` and `/srv/models/dsv41-1214-hf-pack/rank-cache/rank1of2-*.bin`).

Confirm both nodes hold:
- `tfpw/`: `75.29 GiB` Rank 0 shards on Head; `75.29 GiB` Rank 1 shards on Worker.
- `rank-cache/`: `12.98 GiB` pre-built `rank0of2-*.bin` on Head; `12.98 GiB` `rank1of2-*.bin` on Worker.
- `dense-overlay/` (`0.97 GiB`: `model-vision.safetensors` required on BOTH nodes for 2-GPU Vision DP2 `TF_DS_VISION_DP2=1`, plus config/tokenizer/`chat_template.jinja`/`encoding/`), `tables/` (`~29 KiB`), `kit/` (`0.62 GiB`), and optional `adapters/` (`0.13 GiB`) on both nodes.
- Official NVMe-streamed Engram shards `47–48` (`189.12 GiB`) + `model.safetensors.index.json` on both nodes.

**Done when:** top-level `SHA256SUMS.txt` passes (`336/336`) and both Sparks have their rank artifacts staged and checksum-verified.

### Step 4: Build on Head and stream the `v1214-spark-rc2.9` image to Worker

Preview both the Head build and the SSH Head→Worker streaming pipeline (`podman save ... | ssh ... podman load`, or `docker` equivalent):

```sh
./scripts/spark-setup build-engine --dry-run
```

Obtain user confirmation before building (compiling CUDA/Zig kernels uses significant CPU/RAM and takes several minutes; build only when no active LLM is consuming UMA memory on the same Spark). The command below builds on Head AND automatically streams `localhost/tensorfold-dsv41:v1214-spark-rc2.9` to Worker over SSH (pass `--local-only` to build Head only, or `--push-only` to stream an already-built Head image to Worker):

```sh
./scripts/spark-setup build-engine
```

**Done when:** `build-engine` succeeds and `doctor` reports `runtime.engine_image` `PASS` on both Head and Worker Sparks.

### Step 5: Dry-run, launch (with rollback safety), and smoke-test `/health` and `/v1/chat/completions`

Inspect the exact Rank 0 and Rank 1 commands first — confirming symmetric `TF_DS_SPILL_MIN_TOKENS=4096` + `--spill-min-tokens 4096`, optional `SPILL_MIN_FREE_GIB`, `API_KEY_FILE` mount, and `v1214-spark-rc2.9` defaults: `TF_DS_SPILL_CHUNK_ENGINE=1` (chunk-slab NVMe spill), `TF_DS_TFQ3_FP8_GU_OPT=1` (80-register Direct-FP8 MoE gate/up kernels), `TF_DS_GRAMMAR_SPEC=1` & `TF_DS_GRAMMAR_SPEC_PRUNE=1` (grammar-aware MTP speculation), `TF_SERVER_DSML_HOLD_MAX_BYTES=131072` (DeepSeek Markup Language [DSML] stream hold fail-open cap), `TF_SERVER_SSE_DATA_KEEPALIVE_S=15` (OpenAI SSE keepalive), and `TF_DS_REP_GUARD=1` (token-cycle repetition breaker):

```sh
./scripts/spark-setup start --dry-run
```

Confirm with the user (especially if `doctor` reported an existing server on port `8888`), then launch. `start` verifies the container image exists on both Sparks, launches Rank 1 then Rank 0, waits for `/health`, and automatically captures container logs and rolls back launched ranks on failure, timeout, or signal. Verify status and run a 1-shot authenticated completion (Bearer auth is enabled by default via `API_KEY_FILE`; `curl -K -` passes the bearer header via stdin so the key stays out of process `argv`):

```sh
./scripts/spark-setup start
./scripts/spark-setup status --json
curl -sf http://127.0.0.1:8888/health
sh -c 'KEY="$(cat "${API_KEY_FILE:-$HOME/.local/state/dsv41-1214/api-key}")"; printf "header = \"Authorization: Bearer %s\"\n" "$KEY" | curl -sf -K - http://127.0.0.1:8888/v1/chat/completions -H "Content-Type: application/json" -d "$1"' sh '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"Reply OK."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

**Done when:** `status --json` exits `0` with `"ok": true`, `"health_ok": true`, `"head_running": true`, and `"worker_running": true`, and the authenticated smoke completion returns a valid response.

### Step 6: Clean teardown

```sh
./scripts/spark-setup stop
```

`stop` tolerates "container not found" cleanly and exits non-zero on real local/remote SSH or container-removal errors (supports `--dry-run` and `--skip-worker`).

**Done when:** `stop` exits `0` and `tensorfold-dsv41-1214` is removed on both Head and Worker Sparks.

## DGX Spark Gotchas Reference

- **Worker login shell (`zsh` / `fish` / `bash`):** `spark-setup` and `scripts/{start,stop}_1214.sh` stream pure POSIX `/bin/sh` scripts over SSH stdin (`ssh -T <worker> /bin/sh`), avoiding shell-quoting failures on `zsh` or `fish`.
- **Podman `4.9.x` vs CDI `0.7.0+`:** Ubuntu `24.04`'s stock Podman `4.9.3` cannot parse NVIDIA Container Toolkit CDI `>= 0.7.0` specs. `doctor` flags this as a hard `FAIL` when no compatible CDI `<= 0.6.0` spec exists; resolve by writing a `cdiVersion <= 0.6.0` CDI spec on disk, upgrading to Podman `>= 5.0`, or switching to `--runtime docker`.
- **Overlay-SSH `RLIMIT_MEMLOCK` cap:** Some SSH wrappers inherit an `8 MiB` memlock limit, causing rootless Podman RDMA/NCCL to fail. Launch from OpenSSH or a systemd unit with `LimitMEMLOCK=infinity`.
- **ConnectX-7 hot-plug degradation:** Hot-plugging the 200G QSFP DAC can wedge link rate near `13 Gb/s`. Cold-reseat and reboot both Sparks together if `network.roce_hcas` reports degraded speed.
- **Volatile GPU clocks:** `sudo nvidia-smi -lgc 0,2200` resets on reboot. Keep both Sparks locked to identical caps (within `50 MHz`) for TP2 RoCE barrier consistency.
- **Contended `bs=4` prefill fallback:** Default `PREFILL_INTERLEAVE_CHUNK=1024` / `PREFILL_INTERLEAVE_MS=50` keeps `bs=4` `40L` `12.2K`-token contended-prefill Inter-Token Latency (ITL) under `500 ms` (`worst-stream overlap p95 = 386.7 ms`, `abs max = 422.5 ms`). Reduce chunk size to `512` tokens and raise the interleave yield window to `100 ms` (`PREFILL_INTERLEAVE_CHUNK=512`, `PREFILL_INTERLEAVE_MS=100`) for heavy `bs=4` `D=2`/`D=3` or sustained `>12.2K`-token contended prefills if live ITL `p95 >= 500 ms`.
